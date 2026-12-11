# Depth ladder, deep tier, depth-aware re-ranker and end-to-end search allocation  (run prefix: `sa56_`)

**Paper:** the supplement's search-allocation section (depth ladder and end-to-end allocation),
and the main text only if the authors promote it. Numbers come from the small JSONs listed under
Outputs; their `numbers.json` section is `search_depth` (macros `\NSearchDepth...`), added by the
main session's `make_numbers.py` once the results are final.

**Inputs:**
- Final model checkpoints `$RUN_ROOT/runs/e1w_W_s{0,1,2}/base_3k.pt` (results archive
  `$ARCHIVE_ROOT/results_20261205.tar`, checksum in its `.sha256`).
- Featurized shards `$RUN_ROOT/code/data/movehead_cache/<split>/*.npz` and strict masks
  `exclusion_masks_v2/` (derived-data archive `$ARCHIVE_ROOT/derived_data_20261205.tar`).
- Depth-14 evidence `sf_sidecar_v8` (production). Depth-21 dual-receipt outputs and task files of
  the July waves 1, 2, 3a and 3b (`data/sf_out/wave*`, `data/sf_tasks/wave*`), plus the rebuttal
  wave-7 task files, extracted from `$ARCHIVE_ROOT/annotation_20261205.tar`.
- Stockfish 17.1. On the cluster this is the Debian package `stockfish_17-1_amd64.deb`, unpacked to
  `$RUN_ROOT/env/sf/17-1/usr/games/stockfish`. The official macOS release binary
  (`stockfish-macos-m1-apple-silicon.tar`, GitHub release `sf_17.1`, fetched 2026-12-08) was used
  only for the 68,794-row pilot at d6/d10.
- The probe's player split and pre-search features: `data/camera/analysis/search_policy_rows_s0.parquet`.

**Steps (exact commands, in order; from `$RUN_ROOT/code` unless noted):**
1. Multi-depth sample. Every July dual-receipt row (d14 and d21) passing the strict filter: 68,794
   rows, 26,016 on the training side and 42,778 on the evaluation side.
   `python rebuttal/searchalloc/build_depth_tasks.py`
2. d6/d10 on the sample, about 1 CPU-hour:
   `bash rebuttal/searchalloc/run_local_depths.sh`
3. Deep-tier timing. 300 eval positions (150 with ply ≤ 30) at d21/24/26/28, cap 900 s, 60 one-CPU
   tasks, about 30 CPU-hours: `python rebuttal/searchalloc/mk_deep.py`, then
   `mp hpc spot submit --manifest $RUN_ROOT/spot/sa56_deeptime.jsonl --run $RUN_ROOT/spot/runs/sa56_deeptime --spot-only --driver --every 300`
4. Depth-aware fine-tune on the sample, 3 seeds, 16 CPUs each, about 1.5 h each.
   Manifest `$RUN_ROOT/spot/sa56_ft_sample.jsonl`, run `sa56_ft_sample`; each task runs
   `SEED=s OUT_DIR=data/sa56/runs/s<s> INIT=$RUN_ROOT/runs/e1w_W_s<s>/base_3k.pt python rebuttal/searchalloc/depth_ft.py`
5. Full-scale annotation tasks. Every strict-clean eval row (style_query, hi2800_query; 1,285,514)
   plus every 4th strict-clean training row (466,960), in 500-row chunks:
   `WAVES=wave1,wave2,wave3a_eval,wave3b_support,wave7/style_query PREFIX=chunk python rebuttal/searchalloc/build_scale_tasks.py`
   `PREFIX=chunk python rebuttal/searchalloc/sa56_spot_manifest.py <stockfish> > $RUN_ROOT/spot/sa56_depths.jsonl`
   `mp hpc spot submit --manifest $RUN_ROOT/spot/sa56_depths.jsonl --run $RUN_ROOT/spot/runs/sa56_depths --spot-only --driver --every 300`
   This is 3,507 one-CPU d21 tasks (about 12k CPU-hours) and 88 d6+d10 tasks (about 50 CPU-hours).
6. Deep tier d28 (600 s cap) on a stratified subsample: 40k eval rows (half ply ≤ 30, equal shares
   of 2500–2800, 2800–3000 and 3000+) and 20k training rows. 1,202 one-CPU tasks, about 3.3k CPU-hours:
   `python rebuttal/searchalloc/build_deep_tasks.py <stockfish> $RUN_ROOT/spot/sa56_deep28.jsonl`, then
   `mp hpc spot submit --manifest $RUN_ROOT/spot/sa56_deep28.jsonl --run $RUN_ROOT/spot/runs/sa56_deep28 --spot-only --driver --every 300`
7. Join the depth outputs into sidecars: `python rebuttal/searchalloc/join_scale.py 6 10 21 28`
8. Full-scale depth-aware model, 3 seeds. Each step is resumable; state is saved at least every 5 minutes:
   `SEED=s STEP=fit TIERS=d6,d10,d14,d21 OUT_DIR=$RUN_ROOT/runs/sa56_scale_s<s> python rebuttal/searchalloc/depth_scale.py`,
   then the same command with `STEP=eval`. The deep tier is analysed on its subsample with
   `TIERS=d6,d10,d14,d21,d28`.
9. End-to-end allocation with measured compute. Held-out players only; 3,000 positions per seed;
   every tier is actually searched and timed. 32 CPUs per seed:
   `SEED=s N_LIVE=3000 PROCS=32 SF=<stockfish> python rebuttal/searchalloc/e2e_live.py`
   (manifest `$RUN_ROOT/spot/sa56_e2e.jsonl`, run `sa56_e2e`).
10. Re-join d21 once every chunk has landed (`python rebuttal/searchalloc/join_scale.py 21`), then evaluate each arm
   (`STEP=eval ARM=<arm>`, one 8-CPU task per seed and arm; 34 tasks, about 5 min each).
11. Summaries (fine ply bins, clock buckets, seen/novel x early ply, ply x Elo grid):
   `OUT_JSON=data/camera/analysis/sa56_depth_sample_summary.json python rebuttal/searchalloc/summarize.py`,
   `SCALE=1 RUNS=$RUN_ROOT/runs/sa56_scale OUT_JSON=data/camera/analysis/sa56_depth_scale_summary.json python rebuttal/searchalloc/summarize.py`,
   `SCALE=1 RUNS=$RUN_ROOT/runs/sa56_deep OUT_JSON=data/camera/analysis/sa56_depth_deep_summary.json python rebuttal/searchalloc/summarize.py`.

The spot runner's run folder holds a few files per task, so always pass `--run` an absolute path
on scratch; a home directory's file-count quota is too small for runs of thousands of tasks.

**Outputs:**
- `data/camera/analysis/sa56_depth_rows_s{0,1,2}.parquet`: sample test rows, per-arm NLL of the
  final and the depth-aware model.
- `sa56_depth_sample_summary.json`
- `$RUN_ROOT/runs/sa56_scale_s*/eval_<arm>.npz`: full-scale per-row NLL.
- `sa56_e2e_s{s}.json` and `sa56_e2e_rows_s{s}.parquet`
- Deep-tier timing: `data/sa56/deep_time/t_*.json`

Only the small JSON summaries are copied to the laptop bundle (`pipeline/data/camera/analysis/`).

**In the release bucket:** paths written `$RUN_ROOT/runs/<run>/...` here have the bucket key
`runs/<run>/...`. The sample depth-aware models are at
`pipeline/data/sa56/runs/s<s>/depth_model.pt`, and the full-scale ones at
`runs/sa56_scale_s<s>/depth_model.pt` and `runs/sa56_deep_s<s>/depth_model.pt`. The row tables
`sa56_depth_rows_s*.parquet`, `sa56_e2e_rows_s*.parquet` and
`sa56_depth_{sample,scale,deep}_summary_rows.parquet` are under
`pipeline/data/camera/analysis/`. The full-scale `eval_<arm>.npz` dumps are not released.

**Regenerate the paper numbers:** `make_numbers.py search_depth sa56_e2e`, then `make_tables.py`. The
allocation figure is redrawn with `make_figures.py` once the authors decide where it goes.

**Checks:**
- `depth_ft.py` asserts that the zero-initialized depth-aware model reproduces the final model's
  per-row NLL on d14 evidence (atol 1e-4) before fine-tuning.
- Seeds 0–2 control initialization, shuffle and arm draws.
- Stockfish is run single-threaded with a fixed hash, so a repeat search from the same hash state is
  identical. Results depend on hash history: the production worker processes a task file in order,
  and the July outputs interleaved d21 dual searches. Re-annotating d14 from a fresh order therefore
  differs slightly (in a 300-row check, 65% the same best candidate). This is why every tier in
  this study comes from one consistent protocol, and d14 is the production annotation the model was
  trained on.
- CIs are a player bootstrap (2,000 resamples, seed 23).
