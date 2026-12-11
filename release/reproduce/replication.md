# Prospective replication on June–November 2026 games  (run prefix: `rp_`)

**Paper:** supplement subsection "Replication on later games";
table `paper/shared/tables/cam_replication.tex`. `numbers.json` section `replication` ->
`\NReplication...` macros (`camera/make_numbers.py replication`).

**Inputs:**
- Lichess standard rated monthly dumps 2026-06 … 2026-11, downloaded from
  `https://database.lichess.org/standard/lichess_db_standard_rated_<YYYY-MM>.pgn.zst`
  (fetched 2026-12-09; sizes 28.2, 29.1, 30.1, 29.2, 31.0, 30.9 GB as served that day; staged
  temporarily, deleted after extraction).
- Training splits on the cluster (`code/data/positions/{style_support_tc,base_extra,hi2800_support,hi3k_support}`)
  for the seen-player flag and the (player, fen, move) dedupe.
- Frozen checkpoints: `runs/e1w_W_s{0,1,2}/base_3k.pt` (Matilda), `runs/e1w_N_s{0,1,2}/base_3k.pt`
  (no-engine model). Maia-3 23M (HF cache `env/hf_maia`). Stockfish 17.1 (`env/sf/17-1`).
- Lichess users API, re-queried on the date recorded in `rp_masks/_meta.json`.

**Steps (exact commands, in order; all on the cluster from `$RUN_ROOT/code`):**
Common sbatch flags (written `$F` below):
`--account=$SLURM_ACCOUNT -p $PARTITION --requeue --comment="$PREEMPT_COMMENT"`
1. Extract: `sbatch $F --array=0-5 rebuttal/replication/rp_extract.sbatch` — one 4-CPU job per
   month. The dump is fetched as 32 byte ranges, 4 connections at a time with resume and backoff
   (the server answers 429 to more), staged temporarily under `$RUN_ROOT/rp_stage/<month>/`,
   checked against Content-Length, concatenated through a FIFO into
   `extract/extract_style_players.py --min-elo 2500 --mover-min-elo 2500 --cap-per-player 3000`
   -> `data/positions/rp_raw/<month>/`, and the staged copy is deleted. Download is the
   bottleneck: about 3–4 MB/s in total from one site (HTTPS and the official torrents alike), so
   about 14 h of wall time for the six months.
2. Select: `../env/venv/bin/python rebuttal/replication/rp_select.py` -> `data/positions/rp_query/`,
   `data/positions/rp_manifest.json` (rules in the script docstring).
3. Accounts: `../env/venv/bin/python rebuttal/replication/rp_accounts.py` (login node; API) ->
   `data/rebuttal/lichess_users_rp_<date>.json`, `data/movehead_cache/<split>_masks/`.
4. Featurize: `../env/venv/bin/python rebuttal/replication/rp_lists.py feat` (writes `data/rp_lists/<split>_feat.txt`) then
   `sbatch $F --array=0-<ceil(lines/16)-1> rebuttal/cluster/feat_array.sbatch data/rp_lists/<split>_feat.txt`
   -> `data/movehead_cache/rp_query/`; then `rebuttal/replication/rp_checksums.py` -> `_sha256.json`.
5. Stockfish: `rp_lists.py sf` then `sbatch $F --array=0-<ceil(lines/16)-1> rebuttal/cluster/sf_array.sbatch data/rp_lists/<split>_sf.txt`
   (depth 14, 10 s cap, 1 thread, 192 MB hash) -> `data/sf_out/rp/`; join:
   `../env/venv/bin/python annotate/join_sf_sidecars.py --src data/sf_out/<split> --out <split>_sidecar_v8`.
6. Score: `sbatch $F --job-name=rp_score --array=0-5 rebuttal/cluster/cpu.sbatch rebuttal/replication/rp_runs.txt`
   (`train_rb.py MODE=eval`, no training) -> `runs/rp_{W,N}_s{0,1,2}/eval_base_3k_rp_query_rp_sidecar_v8.npz`.
7. Analyze: `../env/venv/bin/python rebuttal/replication/rp_analyze.py` ->
   `data/camera/analysis/replication.json` (pulled to the laptop; in git at
   `pipeline/data/camera/analysis/replication.json`). The per-row file the script can also write
   (`../camera/perrow/rp_rows.parquet`) was never produced for the release; the paper's numbers come
   from `replication.json`.

CPU-hours (sacct, both splits together, 2026-12-08/09): extraction 88, selection 1, Maia-3
featurization 137, checksums 1, Stockfish tasks 11, Stockfish 3,926, scoring 30, drivers 3, analysis
<1 -- about 4,200 CPU-hours, almost all Stockfish. Wall time was set by the download (about 18 h,
including an outage).


**Splits and driver.** Every step after extraction takes `RP_SPLIT`: `rp_query` = all six months
(the only split the paper cites; `numbers.json` section `replication`) and `rp_early` = July +
September (`RP_MONTHS=2026-07,2026-09`; an early read written to `replication_early.json` with
`"partial": true`). Selection thresholds scale with the number of months (50 decisions and at most
125 rows per player per month, as in the main window). Steps 2–7 for a split are chained by `rebuttal/replication/rp_driver.sh`, run as a preemptible,
requeued 1-CPU cluster job so that a login-node or network outage cannot stop it:
`sbatch $F --job-name=rp_driver_<split> rebuttal/replication/rp_driver.sbatch <split> <months csv>`.
The driver submits each stage as `<stage>_<split>` and waits for it; on requeue it skips stages
whose outputs exist and waits for (never resubmits) stage jobs still queued or running.
Per-split names: `data/positions/<split>/`, `<split>_manifest.json`, `data/movehead_cache/<split>_masks/`,
`data/movehead_cache/<split>/`, `<split>_sidecar_v8`, `data/sf_tasks/<split>/`, `data/sf_out/<split>/`,
runs `<split>_{W,N}_s{0,1,2}` (`rp_runs.txt` / `rp_runs_early.txt`).

**Outputs (six-month run, 2026-12-09):** 8,305,350 selected moves from 7,388 accounts (1,662
shards); strict filter excluded 1,572 accounts (1,013 bot, 111 TOS, 455 closed, 2 missing),
leaving 4,833,185 moves. `rp_query/_sha256.json` sha256 prefix `d36bc3d8f1d7cf7b`;
`replication.json` sha256 prefix `cf9c4c3c20643c06`. `numbers.json` section `replication`
strips account names; `make_numbers.py` refuses a partial (non-six-month) file there.

**Outputs:** `replication.json` (in git, `pipeline/data/camera/analysis/`; also
`replication_early.json`), `rp_query/_sha256.json`, masks + API snapshot. The Stockfish sidecars
are in the release bucket as `pipeline/data/movehead_cache/rp_query_sidecar_v8.tar` and
`rp_early_sidecar_v8.tar`. There is no per-row replication table (`perrow/rp_rows.parquet` was
never produced).

**Regenerate the paper numbers:** `.venv/bin/python camera/make_numbers.py replication`,
`camera/make_tables.py` (writes `cam_replication.tex`), copy `numbers.tex` to `paper/aaai/`.

**Checks:** `rp_select.py` asserts all six months finished (`_DONE`); `rp_analyze.py` asserts the
three seeds and both models scored identical rows and identical Maia-3 references; Maia-3
featurization is deterministic (shard checksums); Stockfish single-thread search is deterministic
for a fixed task file (same positions in the same order).

## Run log
- 2026-12-08 23:4x  extraction submitted; plain HTTPS ~1 MB/s per connection, 429 on parallel ranges.
- 2026-12-09 00:19  4-connection resumable ranges per month, two months at a time; sizes pinned.
- 2026-12-09 ~02:30-10:45  login-node drivers lost in a network outage; extraction jobs survived.
- 2026-12-09 10:51  drivers moved into requeued cluster jobs (rp_driver.sbatch).
- 2026-12-09 early read (Jun, Aug, Sep, Nov; `replication_early.json`, partial) completed.
- 2026-12-09 18:33  six-month chain completed; aggregates pulled; `make_numbers.py replication`,
  `make_tables.py` -> `cam_replication.tex`.

