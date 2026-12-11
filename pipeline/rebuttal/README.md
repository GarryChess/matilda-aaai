# AAAI-27 rebuttal experiments (branch `rebuttal-aaai27`)

Everything new for the rebuttal lives here; the paper's pipeline on `main` is untouched
and still reproduces the submitted numbers. Local outputs go to `data/rebuttal/` and
`data/movehead_cache/exclusion_masks_v2/` (both gitignored).

On the cluster everything is under `$RUN_ROOT/`: `code/` (this
`pipeline/` subset; `code/data/` holds the mirror pull), `env/` (venv, Stockfish builds),
`runs/<run>/` (log.jsonl, checkpoints, per-row eval dumps), `logs/`.

| step | script | output |
|---|---|---|
| E0a re-query all accounts (raw API fields) | `requery_accounts.py` | `data/rebuttal/lichess_users_<date>.json`, `requery_summary_<date>.json` |
| E0b strict masks (BOT/TOS/closed/missing) | `build_masks_v2.py <users json>` | `data/movehead_cache/exclusion_masks_v2/` (+ `_meta.json` sha1) |
| data to the cluster | `cluster/fetch_needed.py <manifest>` | public mirror → `code/data/` (size-verified) |
| E1 / E3-MLP / E5 training | `train_rb.py` via `cluster/cpu.sbatch <runs_*.txt>` | `runs/<run>/` |
| E6 wave-7 Stockfish | `cluster/build_tasks_all.py`, `cluster/sf_array.sbatch` (`cluster/sf_file_worker.py`) | `code/data/sf_out/wave7/<split>/` |
| SF build check | `cluster/sf_validate.py` | July sidecars = Stockfish **17.1** (exact match) |
| numbers | `analyze_runs.py <runs dir>` (local) | per-band gains, player-bootstrap CIs, seed spread, titled subset |
| Maia-3 re-featurization (hi3k_*, lostyle_*) | `featurize_fix.py` via `cluster/feat_array.sbatch <list>` | `<split>_m3fix/` (strict-kept rows; index-aligned) |
| wave-7 merge / hi3k wave 8 | `cluster/join_v7.sbatch`; `cluster/hi3k_fix.sbatch sf_sidecar_v8` | `sf_sidecar_v7`, `sf_sidecar_v8` (+ `_hi3k_ready`) |
| final model + no-engine control (E1') | `train_rb.py` via `cluster/cpu.sbatch cluster/runs_e1w.txt` | `runs/e1w_{W,N}_s{0,1,2}/` |
| re-scores (submitted, parent, preservation) | `cluster/runs_e0e.txt`, `runs_e0p.txt`, `runs_e9.txt` (`MODE=eval`) | per-row `eval_*.npz` |
| 2500-2800 engine pair (E6) | `cluster/runs_e6p.txt` | `runs/e6p_{A,B}_s*/` |
| closed-form baselines (E2/E3) | `baselines_rb.py` via `cluster/runs_e3b.txt` | `runs/e3b_v8/` |
| Maia-3 fine-tune (E3-6) | `maia_ft/cache.sbatch`, `maia_ft/gpu.sbatch` | `runs/maia_ft_s0/` |
| Allie (E4, E4b) | `allie/build_rows.py` -> `fetch_games.py` -> `match_rows.py` -> `gpu.sbatch` / `search_gpu.sbatch` | `runs/allie/`, `runs/allie_search/` |
| engine-behaviour check (E0g) | `behav_check.py` via `cluster/runs_e0g.txt` | `runs/e0g_behav/summary.json` |
| opponent filter (E0c) | `opp_filter.py fetch|score` | opponent status per matched row |
| mechanism / clock (E7, E8) | `analyze_mech.py` | 2x2 cells, renormalized test, clock bands |
| Lc0 node-budget frontier | `lc0/build_inputs.py` -> `lc0/run.sbatch` -> `lc0/chain.sbatch` (`runs_lc0f*.txt`) | `sf_sidecar_lc0_n*`, `runs/lc0f*` |
| style vectors, club vectors, k-shot (camera) | spot manifests `spot/cam_w{1,2,3}/manifest.jsonl` (`MODE=style`, `MODE=posthoc`) | `runs/cam_style_s*`, `runs/cam_ph_*` |
| camera-ready numbers | `camera/collect_perrow.py` (cluster) -> `camera/make_numbers.py` / `make_tables.py` / `make_figures.py` (local) | `data/camera/numbers.{json,tex}` |
| search allocation, depth-aware model | `camera/search_alloc_*.py`, `searchalloc/` | see `../release/reproduce/` |

Full camera-ready reproduction, in order: `../release/REPRODUCE.md`.

`train_rb.py` reproduces the July `base_hi` checkpoint's eval exactly (+0.333 / +0.486 %
at 2500–2600 / 2600–2700 on style_query under the July masks). Run from `pipeline/` with
`.venv/bin/python` locally; on the cluster with `../env/venv/bin/python` from `code/`.
