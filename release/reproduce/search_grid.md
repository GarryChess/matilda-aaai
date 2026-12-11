# Search grid: depth x top-k x time  (run prefix: sg_)

**Paper:** supplement, search-allocation / search-depth section (accuracy vs measured compute of
every search setting, and the best frontier); `numbers.json` section `search_grid`
(macros `\NSearchGrid...`). Not in the main text unless the authors move it there.

**Question:** at equal measured compute, which way of spending search is best for predicting human
moves: shallower search of all candidates, deeper search of the prior's top few, or a fixed time
budget?

**Inputs**
- Held-out positions:
  - 2800+ bands: the search-allocation probe's test players (rows of
    `data/camera/analysis/sa56_depth_rows_s0.parquet`), held out from the probe fit and from the
    depth-aware fine-tune.
  - 2500-2800: strict-clean blitz rows of `style_query` from players outside the probe; held out in
    time (their earlier games are in training), not by player.
  - Blitz only; stratified over Elo band x ply bin with population weights.
- `data/sa56/tasks/*/*.parquet` and `data/sa56/scale_tasks/eval/style_query/*.parquet` (FEN + the 16
  Maia-3 candidate slots), the movehead cache (`cand_logit` -> each slot's Maia-3 rank),
  `pipeline/data/camera/benchmark/rows.parquet` (copied to `data/sg/benchmark_rows.parquet`).
- Checkpoints: the final model `$RUN_ROOT/runs/e1w_W_s{0,1,2}/base_3k.pt`; the depth-aware model
  `data/sa56/runs/s{0,1,2}/depth_model.pt` (or `DEPTH_CKPT` for the full-scale one). In the release
  bucket these are `runs/e1w_W_s<s>/base_3k.pt`, `pipeline/data/sa56/runs/s<s>/depth_model.pt` and
  `runs/sa56_scale_s<s>/depth_model.pt`.
- Stockfish 17.1 at `$RUN_ROOT/env/sf/17-1/usr/games/stockfish`.

**Steps** (from `$RUN_ROOT/code`; site flags from `SLURM_ACCOUNT`, `PARTITION`, `PREEMPT_COMMENT`)
1. `python rebuttal/searchgrid/sg_select.py` -> `data/sg/positions.parquet`, `data/sg/tasks/chunk_*.parquet`
   (10,000 positions, 2800+ bands), then `python rebuttal/searchgrid/sg_select_b2.py` (adds the
   2500-2800 band, 500 positions per ply bin). Each a single 4-CPU job, minutes.
2. `bash rebuttal/searchgrid/sg_chain.sh` submits, with Slurm dependencies:
   - `sg_search.sbatch` as an array (one 1-CPU task per 25-position chunk): every setting
     actually searched from a fresh hash (`ucinewgame`), Threads 1, Hash 192 MB, `searchmoves` =
     the prior's top-k, `multipv` = k; wall-clock of each search recorded. Settings: depth
     {6, 10, 14, 21} x top-k {1, 2, 4, 8, 16} (caps 10 s for depth <= 14, 30 s for depth 21), and
     time {0.05, 0.2, 0.5, 2.0} s with all 16 candidates. About 70 CPU-seconds per position.
   - `sg_score.sbatch`, array 0-5: final model seeds 0-2 and depth-aware model seeds 0-2 score
     every position under every setting's live evidence (unsearched candidates get the "not
     searched" encoding; depth-aware model: depth settings only).
   - `sg_analyze.py`: tables, CIs and frontiers.
   If the 2500-2800 batch is added after the first array was submitted, submit a second
   `sg_search.sbatch` array over its chunk range and make the scoring job depend on both.
3. Copy `data/camera/analysis/search_grid.json` into `pipeline/data/camera/analysis/` and run
   `.venv/bin/python camera/make_numbers.py search_grid` from `pipeline/`.

**Outputs**
- `data/sg/out/chunk_*.parquet` (per position x setting: candidate scores, seconds, depth reached,
  nodes); `data/sg/scores/{final,depth}_s{0,1,2}.parquet` (per position x setting: NLL, top-1,
  played-move probability, probabilities of the 16 candidate slots); `data/sg/rows_final.parquet`
  (per-row table for later figures).
- `data/camera/analysis/search_grid.json`: per model and setting, NLL, top-1, measured seconds,
  gain vs no search and vs depth 14 / 16 candidates (95% player bootstrap, 2,000 reps, seed 23), the
  frontier (lower convex envelope of seconds vs NLL; mixing the two settings at a segment's ends
  reaches any point on it), dominated settings, and the same per Elo band and ply bin.

**Checks**
- Every output chunk is written atomically (`.part` then rename); a requeued task skips finished
  chunks. Stockfish single-thread search with a fresh hash is deterministic, so a rerun reproduces
  the candidate scores exactly; measured seconds vary with the node's load.
- The production setting `d14_k16` reproduces the main pipeline's depth-14 protocol (caps,
  `searchmoves`, `multipv`), so its NLL should match the stored-annotation NLL of the same rows
  up to search timing caps.

**Compute:** about 270 CPU-hours for the searches (14,000 positions x 28 searches), a few
CPU-hours for scoring and analysis.
