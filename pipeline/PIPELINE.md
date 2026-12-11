# Pipeline reference — stage-by-stage detail
For the one-screen reproduction path, read `REPRODUCE.md` first; this file
is the replicator's reference for individual stages. Abbreviations: **TC** =
time control (base+increment clock format, a re-ranker input); SF =
Stockfish (`sf_*` names date from when it was the only annotation engine;
Lc0 engine-score files reuse the layout under `sf_sidecar_lc0`).

## Environment (do this first)
```sh
bash setup_venv.sh          # creates pipeline/.venv from requirements.txt
source .venv/bin/activate   # or prefix commands with .venv/bin/python
```
Python 3.12; exact package pins in `requirements.txt`, including Maia-3 pinned
to the git revision used for all featurization
(`CSSLab/maia3@1e13597`). Maia-3 weights download from HuggingFace on first
use into `HF_HOME` (set it if you want them inside the repo:
`export HF_HOME=$PWD/data/hf_cache`). Cluster: the reference env used a nightly
for Apple-Silicon MPS; any MPS-capable ≥2.6 build works (the pinned-seed
training numbers reproduce to ~3 decimals either way). Also required: the
`zstd` CLI (extraction) and `tectonic` (paper build). Do NOT copy a venv from
another machine or repo — venvs are not relocatable; always recreate via
`setup_venv.sh`. Training on Apple-Silicon MPS; featurization/extraction on CPU;
Stockfish annotation on Cloud Run (worker + Dockerfile here). Seeds are hard-coded
(selection 7/11, hi2800 shuffle 13, hi3k shuffle 17, training 0). Data layout:
`data/lichess/` (dumps), `data/positions/<name>/` (decisions),
`data/movehead_cache/<name>/` (npz + models, `sf_sidecar/` alongside).

What the data looks like: `tools/make_data_samples.py` writes one markdown per
dataset (schema, dtypes and first rows) from your local data:
`.venv/bin/python tools/make_data_samples.py --out data_samples`. The samples
are not shipped in this repository because they contain rows of player data.

## 0. Raw dumps
12 months 2025-06..2026-05 (main window) + extra months for the 3K tranche
(2023-*, 2024-06..2025-05), from https://database.lichess.org/standard/.

## 1. Extraction (usernames + time control + clock)
What a month of extraction keeps: rated Blitz and Rapid games only (matched on
the Event header prefix, so arena/tournament/swiss games are included and
casual games are not), where BOTH players are at or above the tranche's Elo
floor. From each kept game we emit one row per move ("decision") starting at
ply 2 (each side's first move is skipped), up to a per-player monthly cap.
Each row records the position, the played move, both Elos, the time control
parsed into `(tc_base, tc_inc)` seconds, and `clk_self` — the mover's clock
reading right after the move. The zstd stream's exit code is checked so a
truncated download cannot silently produce a short month, and each finished
month writes a `_DONE` marker so re-runs skip it.
```sh
.venv/bin/python extract/extract_style_players.py --month 2026-05 --out-name style_raw_tc
# GM tranche: mover >= 2800, cap 3000/player/month
.venv/bin/python extract/extract_style_players.py --month 2026-05 --out-name hi2800_raw --mover-min-elo 2800 --cap-per-player 3000
# 3K tranche (older months): mover >= 3000, cap 6000/player/month
.venv/bin/python extract/extract_style_players.py --month 2024-12 --out-name hi3k_raw --mover-min-elo 3000 --cap-per-player 6000
# low-Elo STYLE tranche: hash-sampled players (crc32 % 500 == 0 -> full per-player
# depth for ~0.2% of players; rejected at the header stage), mover 1000-2500
.venv/bin/python extract/extract_style_players.py --month 2026-05 --out-name lostyle_raw \
  --min-elo 1000 --mover-min-elo 1000 --mover-max-elo 2500 --player-hash-mod 500
# low-Elo band tranches (6 bands 1000-2500, per-band monthly quota; anonymous —
# base-preservation eval/mix only, player_id = -1)
.venv/bin/python extract/extract_loelo_eval.py --month 2026-05                              # eval: 6k/band/month
.venv/bin/python extract/extract_loelo_eval.py --month 2026-04 --out-name loelo_train --per-band 25000
```

## 2. Selection + splits
How players and rows are selected from the raw tranche:
1. A player qualifies if they have at least 600 decisions in the window.
2. 10% of qualifying players are set aside entirely ("heldout"): none of
   their rows are ever used for training, so they test generalization to
   unseen players.
3. Each remaining player contributes at most 1,500 rows, sampled evenly
   across game phases so opening moves don't dominate.
4. Each player's rows are then split BY TIME: the earliest 85% become
   "support" (training) and the latest 15% become "query" (evaluation), so
   evaluation is always on a player's later games.
5. Everything left over (rows of non-qualifying players, and qualifying
   players' rows beyond the cap) goes to `base_extra` (at most 650k rows per
   month) — extra training data for the base model only, never evaluated.
One caveat to know: splits separate ROWS, not GAMES. If two pool players meet
each other, player A's moves from that game can be in training while player
B's moves from the same game are in evaluation. The audits appendix measures
this "opponent-sibling" channel directly (it turns out to be immaterial), but
it is a property of the design worth knowing before you extend it.
```sh
.venv/bin/python extract/select_style_players_tc.py --raw-name style_raw_tc
.venv/bin/python extract/select_lostyle_players.py
# -> lostyle_support / lostyle_query / lostyle_heldout + lostyle_manifest.json
#    HASH-SALTING MATTERS for exact reproduction: lostyle extraction pre-selects
#    players by crc32(name) % 500 == 0, so its 10% holdout draw uses a SALTED
#    hash crc32(name + "\x00holdout") % 10 — an unsalted % 10 test would mark
#    every hash-sampled player heldout (500 ≡ 0 mod 10). Keep both hashes and
#    salts exactly as in the scripts or the player sets will not match.
# -> style_support_tc / style_query_tc / style_heldout_tc / base_extra + style_players_tc.json
.venv/bin/python extract/process_hi2800.py
# -> hi2800_support / hi2800_query / hi2800_heldout + hi2800_manifest.json
#    (dedupes (player,fen,move) vs ALL existing splits; keeps pid continuity; new GM pids appended)
.venv/bin/python extract/process_hi3k.py
# -> hi3k_support / hi3k_query / hi3k_heldout + hi3k_manifest.json
#    (same recipe; pid space chains style -> hi2800 -> hi3k; dedupes vs hi2800 too)
```
Before any Stockfish engine-score file is trusted, we verify the split parquets and the
featurized npz shards are row-identical (same row order, same values in every
shared column, across all shards) — the engine-score files index rows by position, so
any drift here would silently attach engine features to the wrong moves. The
historical verification transcript is preserved in

## 3. Maia-3 featurization (CPU pool or MPS)
```sh
.venv/bin/python extract/featurize_maia3_only.py --positions data/positions/style_support_tc \
  --out data/movehead_cache/style_support --shard-start 0 --shard-count 116 --device cpu
# repeat over disjoint ranges / other dirs (hi2800_*, hi3k_*, loelo_*);
# --manifest <txt> for month-named files; --device mps when the GPU is free
```
The featurizer runs Maia-3 23M — the 23M-parameter Chessformer variant,
pinned to git revision `CSSLab/maia3@1e13597` in `requirements.txt` (the 79M
variant is only marginally stronger on our benchmark and is not used
anywhere). Two domain caveats to keep in mind whenever Maia-3 features or
baselines appear: Maia-3 is trained on blitz games only (our rapid rows
are out of its training domain — the paper reports blitz-only and rapid
columns separately for exactly this reason), and its rating conditioning
bins all ratings above 2600 into one bucket (why its top-band accuracy
saturates and where the embedding absorbs within-bin skill).

Per row the featurizer stores: maia_logits/hidden/importance (fp16),
legal_mask, top-16 candidates (idx/logit/valid), target, elos, ply, phase,
player_id, tc_base, tc_inc.

## 4. Stockfish annotation (Cloud Run — the only paid step)
Each position gets ONE Stockfish search, restricted to exactly the 16 Maia-3
candidate moves (`root_moves`) with `multipv=16`, budgeted at depth 14 or 10
seconds, whichever binds first — so every candidate gets a centipawn score
and a rank from the same search. A deterministic subsample (~181k rows) is
additionally searched at depth 21 / 30 s; comparing the two depths is the
depth-sensitivity sample analyzed in `eval/eval_dual_depth.py`. The depth
actually reached is recorded per row.
```sh
.venv/bin/python annotate/build_sf_tasks.py --out data/sf_tasks/wave1 --rows-per-task 3000            # 2800+ rows
.venv/bin/python annotate/build_sf_tasks.py --out data/sf_tasks/wave4_rapid --rows-per-task 3000 \
  --min-elo 2500 --rapid-only --dual-mod 1000000                                    # 2500+ rapid
.venv/bin/python annotate/build_sf_tasks.py --out data/sf_tasks/wave3a_eval --rows-per-task 3000 \
  --sources hi2800_query,hi2800_heldout                                             # GM eval rows
.venv/bin/python annotate/build_sf_tasks.py --out data/sf_tasks/wave3b_support --rows-per-task 3000 \
  --dual-mod 1000000 --sources hi2800_support                                       # GM support rows
# upload task parquets to gs://<your-bucket>/sf_tasks/<wave>/, then:
# gcloud run jobs update sf-annotate-v2 --region us-central1 --tasks <N> \
#   --update-env-vars INPUT_URI=...,OUTPUT_URI=... && gcloud run jobs execute sf-annotate-v2 ...
# container: Dockerfile.sf_annotate + sf_annotate_worker.py (this dir); job: tasks=N files,
# parallelism<=195, task-timeout 43200, idempotent (skip-if-output-exists), max-retries 1.
.venv/bin/python annotate/join_sf_sidecars.py     # GCS outputs -> per-shard engine-score files (sf_cp/sf_rank/sf_depth/sf_valid)
```

### CANONICAL MODEL (2026-07-12): Matilda = base_3k + style_token_3k
The paper's single model Matilda is `checkpoints/base_elite/base_3k.pt`
with style vectors `checkpoints/base_elite/style_token_3k.pt` (trained on the
frozen base_3k: `BASE_CKPT=... STYLE_OUT=... train/train_style_token_hi.py`).
It dominates the intermediate `base_hi` on every band and metric
(`band_eval_elite.json` vs `band_eval_hi.json`; appendix table
`basevsmatilda`). All canonical eval artifacts carry the `_elite` suffix
(band_eval_elite, cis_elite, perplayer_*_elite, breakdowns_elite,
famous_players_elite, band_eval_seenkey_elite, robustness_slices_elite,
disentangle_probe_elite, posthoc_lostyle_3k*); Base-era artifacts remain for
the training appendix. One-shot re-derivation: `bash run_matilda_cascade.sh`
(perplayer dumps -> posthoc + k-shot fits -> CIs). Row-universe note: audit
masks built over raw parquets are bridged to the human loader universe by
`exclusion_bridge_main.npy` (loader-exact, elo-verified).

### 4b. Engine-family robustness wave (Lc0) — tab:engines
Tests that the candidate-feature mechanism is not Stockfish-specific: the
twin-gate subset re-annotated with a different engine family (MCTS +
policy/value net vs alpha-beta + NNUE), then a third twin trained on those
features. Engine provenance (pinned in `annotate/Dockerfile.lc0_annotate`):
Lc0 v0.31.2, CPU/openblas backend, net
`t1-256x10-distilled-swa-2432500.pb.gz` (`NET_URL` overridable),
fixed 800-node budget (`LIMIT_NODES=800`; ~13.9 s/pos @1 vCPU) — same worker script as Stockfish, `root_moves` = the 16 Maia-3
candidates, `multipv=16`. Tasks are built human-only (BOT/TOS rows
dropped at build via the canonical exclusion masks — the raw twin subset was
47.5% engine/TOS rows):
```sh
.venv/bin/python annotate/build_sf_tasks.py --out data/sf_tasks/wave6_lc0_human --min-elo 2800 \
  --rows-per-task 1500 --dual-mod 1000000000 --human-only \
  --sources "style_support=style_support_tc,style_query=style_query_tc,base_extra=base_extra"
# 447,758 rows / 299 tasks (twin train+eval rows; heldout excluded — unused by the gate)
# image: us-central1-docker.pkg.dev/<project>/player-style/lc0-annotate:v0312
gcloud run jobs update lc0-annotate --region us-central1 --tasks 299 --parallelism 100 \
  --task-timeout 24h --max-retries 1 --update-env-vars \
  INPUT_URI=gs://<your-bucket>/sf_tasks/wave6_lc0_human,\
OUTPUT_URI=gs://<your-bucket>/engine_lc0/wave6_human,LIMIT_NODES=800
gcloud run jobs execute lc0-annotate --region us-central1   # ~1,730 vCPU-h, ~$50 (the second paid step)
gsutil -m cp -r "gs://<your-bucket>/engine_lc0/wave6_human" data/engine_lc0/
.venv/bin/python annotate/join_sf_sidecars.py --src "data/engine_lc0/wave*" --out sf_sidecar_lc0  # NEVER into sf_sidecar
.venv/bin/python train/train_sf_smoke.py B 3 lc0   # twin C: identical data/seed, Lc0 features
.venv/bin/python eval/eval_engine_twins.py         # -> engine_twins.json -> tables/engines.tex
```
Coverage: waves 1+2 = all 2800+ rows of the main pool (853,573); wave 4 = all
2500+ rapid rows (992,337); wave 3a = hi2800 query+heldout (1,321,210); wave 3b =
hi2800_support (4,545,358); wave 5 = hi3k support+query+heldout (2,570,291).
Total: 10.28M Stockfish-annotated rows across five waves.

## 5. Training
```sh
.venv/bin/python train/train_base_tc.py 4            # TC-conditioned base, no SF (ablation twin / parent)
.venv/bin/python train/train_sf_smoke.py A 3         # +/-SF gate twins on 2800+ rows (A=no SF, B=SF)
.venv/bin/python train/train_sf_smoke.py B 3         #   -> the SF marginal on the real architecture
.venv/bin/python train/train_base_hi.py 4 4          # CANONICAL base: scratch, SF native (sf_valid-gated),
                                     #   rapid oversampled 4x, low-Elo mix, TC pair -> base_hi.pt
.venv/bin/python train/train_style_token_tc.py 4 32  # style token on frozen base_h8_tc (TC-era)
.venv/bin/python train/train_style_token_hi.py 4 32  # CANONICAL token: frozen base_hi + hi2800 support/query
                                     #   -> style_token_hi.pt
```

## 6. Evaluation & probes
```sh
.venv/bin/python eval/eval_bands.py               # TC-era band table (base_h8_tc + style_token_tc) -> band_eval.json
.venv/bin/python eval/eval_bands_hi.py            # CANONICAL band table: Maia-3/base/generic/personal,
                                   #   bands to 3000+, blitz/rapid splits, style_query +
                                   #   hi2800_query with engine-score files -> band_eval_hi.json
.venv/bin/python eval/probe_style_disentanglement.py
.venv/bin/python eval/probe_elo_response.py   # rating-input probe (appendix): clamp/interp fact + TV response above 2600 -> elo_response_probe.json
BASE_CKPT=.../base_hi_pre3b.pt STYLE_CKPT=.../style_token_hi_pre3b.pt \
  OUT_JSON=data/movehead_cache/band_eval_pre3b_clean.json .venv/bin/python eval/eval_bands_hi.py
                                    # wave-3b coverage ablation on the CURRENT benchmark
                                    # (the appendix quotes these clean numbers)
```
Eval sets (never trained): style_query (2500+ temporal), hi2800_query (GM bands),
loelo_eval (1000-2500 preservation check), heldout players, and the
reference-convention slice (ply >= 10, clk_self >= 30) for Maia-3-paper comparability.
NOTE the GM bands mix style_query + hi2800_query; hi2800_query is harder for Maia-3
(NLL 1.21-1.34 vs 1.09-1.13) — report the style_query-only slice alongside.

## 7. Figures
`figures/make_scaling_laws_figure.py`, `figures/make_stockfish_gain_figure.py`,
`figures/make_famous_style_figure.py` (famous GMs in the Matilda style space,
fig:famousspace, now in the technical supplement's qualitative appendix);
architecture diagram: `tectonic ../../v1_reanalysis/architecture.tex`.

## Provenance ledger (which numbers come from where)
Artifact pointers only — the VALUES live in the JSONs and are rendered by
`RESULTS.md` / locked by `verify_paper_numbers.py`; hardcoded values in this
table rotted twice (pre-exclusion gate numbers survived here long after the
bot audit) and are not repeated.
| paper artifact | producer | output |
| --- | --- | --- |
| engine-family twin marginals (tab:engines) | step 5 twins + `eval_engine_twins.py` | `engine_twins.json` (seed-paired; human benchmark) |
| main band table (tab:mainbands, tab:blitzonly) | base_3k + `eval_bands_hi.py` | `band_eval_elite.json`; CIs `cis_elite.json` |
| identity / decomposition | style_token_3k + cascade | `cis_elite.json`, `band_eval_elite.json` |
| disentanglement R² | `probe_disentangle.py` | `disentangle_probe_elite.json` (+ `_proto` variant) |
| dual-depth sample (tab:dualdepth) | `eval_dual_depth.py` | `dual_depth.json` (human-masked) |
| search-allocation probe | `search_policy_{dump,fit}.py` | `search_policy_demo.json`, `search_cost_receipt.json` |
| corrected v1 tables | `../v1_reanalysis/run_corrected_paper2.py` | `corrected_results.{json,csv}` |

Historical note: the 2026-07-05/06 gate-era values (twin marginals
+5.1/+15.7/+21.3; band table +8.2/+21.4/+25.6; identity +0.31) were computed
BEFORE the bot-account exclusion and survive only in the twin/base training
logs as the annotation funding-decision record. Every current number is on
the verified-human benchmark.

## Seeds & determinism (complete)
| what | value | where |
| --- | --- | --- |
| style-pool player holdout (10%) | `np.random.RandomState(7)` | select_style_players_tc.py |
| shard write shuffles | style 11 / hi2800 13 / hi3k 17 / lostyle 19 | the four split scripts |
| ALL training loops (shard + batch order) | `np.random.RandomState(0)` | every train_*.py / fit_*.py |
| lostyle player sampling | `crc32(name) % 500 == 0`, header stage | extract_style_players.py |
| lostyle 10% holdout | `crc32(name + "\x00holdout") % 10 == 0` — SALTED (§2) | select_lostyle_players.py |
| temporal split | first 85% / last 15% per player, row-level, chronological | split scripts |
| Maia-3 | model `23m`, top-16 candidates, fp16 (pin the HF revision you record) | featurize_maia3_only.py |
| Stockfish | depth 14 / 10s, multipv=16, `searchmoves`=the 16 candidates; dual d21/30s | sf_annotate_worker.py env |
| evaluation | deterministic; Elo bands closed-open `[lo, hi)` | eval scripts |
| known nondeterminism | MPS training reproduces to ~3 decimals, not bit-for-bit | — |

## Known caveats (stated in the paper)
- Splits separate ROWS, not GAMES: a game can contribute one side's rows to
  training and the other side's to evaluation. The game-identity sibling
  audit quantifies this channel; the top-band gains are statistically
  unchanged on the sibling-free slice (technical supplement).
- Training on Apple-Silicon MPS reproduces to ~3 decimals, not bit-for-bit;
  data selection and evaluation are exact.
- The legacy 14M-decision distribution (`all_m3`) predates the documented
  benchmark and appears only in the training appendix's history.

## Related: Go generalization experiment

`../go_pipeline/` hosts the focused Go transfer experiment (KGS, same
re-ranking architecture over KataGo's rank-conditioned human model). Its
stages, filters, and reproduction path are documented separately in
`../go_pipeline/REPRODUCE.md`.
