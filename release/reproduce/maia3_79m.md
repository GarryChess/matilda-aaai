# Maia-3 79M as the frozen prior  (run prefix: `m79_`)

**Paper:** supplement subsection "A stronger frozen prior: Maia-3 79M" (`paper/shared/appendix_m79.tex`,
`\label{app:m79}`, Table `tab:m79` = generated `paper/aaai/tables/cam_m79.tex`); not in the main text.
`numbers.json` section `m79` -> macros `\NMSevenNine...` (e.g. `\NMSevenNineEngineMarginalTwoEightZeroZeroGain`).
Question: does a stronger frozen prior (Maia-3 79M instead of 23M) absorb the engine gain?

**Inputs:**
- Maia-3 79M weights: Hugging Face `UofTCSSLab/Maia3-79M`, snapshot
  `a107d6ceb7b298cb04ae1da4edffe2939858b894`, file `maia3-79m.pt`,
  SHA-256 `3fc6181d5db789b45a15305732148757ae74efa3e0028e81ba335b462dac45c2` (fetched 2026-12-08 into
  `$RUN_ROOT/env/hf_maia`; loaded through `maia3` pinned at `CSSLab/maia3@1e13597`).
- Positions: `code/data/positions/{style_support_tc, style_query_tc, base_extra, hi2800_support,
  hi2800_query, hi3k_support, hi3k_query, loelo_train}` (the same shards the 23M caches were built from).
- Strict masks: `code/data/movehead_cache/exclusion_masks_v2/` (`_meta.json` sha1 `2631b0279ffe`).
- 23M reference caches and the v8 Stockfish sidecar (`sf_sidecar_v8`) for candidate-set reuse.
- Stockfish 17.1 (`env/sf/17-1/usr/games/stockfish`), depth 14, one thread, 192 MB hash.

**Steps (exact commands, in order; all on the cluster, from `$RUN_ROOT/code`):**
Common sbatch flags: `--account=$SLURM_ACCOUNT -p $PARTITION --requeue
--comment="$PREEMPT_COMMENT"`.
1. Timing pilot: `sbatch <flags> rebuttal/m79/m79_time.sbatch` -> 79M 0.162 s/row vs 23M 0.101 s/row on one
   Xeon 8592+ core (150 rows each); 79M hidden width 1024 (23M: 512).
2. Work list: `python rebuttal/m79/build_feat_list.py > ../m79_featlist.txt` (4,332 lines: one per shard;
   the 11 monthly `loelo_train` shards in 16 row blocks each).
3. Featurize: `sbatch <flags> --array=0-270%200 rebuttal/m79/feat_m79.sbatch ../m79_featlist.txt`
   (16 shards per element, one per CPU; ~14.3M kept rows x 0.16 s = ~2,300 CPU-hours).
   Output `data/movehead_cache/<split>_m79/<split>__<stem>.npz` (same basenames as 23M).
4. Pipeline driver, chained automatically: `sbatch <flags> --dependency=afterany:<featjob>
   rebuttal/m79/m79_pipeline.sbatch post_feat`. It
   - merges the `loelo_train` blocks (`merge_parts_m79.py`) and resubmits any missing shard;
   - builds Stockfish tasks (`build_tasks_m79.py`): rows whose 79M top-16 set equals the
     v8-annotated 23M set reuse v8; every other strict-clean row is re-searched at depth 14 over the
     79M candidates (18,026 task files; `data/sf_tasks/m79/<split>/task_*.parquet`, overlap stats in
     `overlap_<split>.json`);
   - runs the depth-14 array (`rebuttal/cluster/sf_array.sbatch`, 16 tasks per element) and resubmits
     missing tasks (230 were retried), then starts the sidecar join (stage `post_sf`).
   In the original run the driver's single-process join hit its 6 h limit partway through
   `style_support`; the join was then rerun as an array (step 5), which is the recommended path.
5. Sidecar join as an array (resumable: loadable sidecars are skipped, writes are atomic):
   `sbatch <flags> --array=0-23 rebuttal/m79/join_m79.sbatch <splits> 24`
   (`join_m79.py` -> `data/movehead_cache/sf_sidecar_m79/`, same basenames as the caches).
6. `sbatch <flags> --dependency=afterany:<join array> rebuttal/m79/finalize_m79.sbatch` (or run its
   checks by hand)
   (reads the sbatch flags from `M79_ACCOUNT`, `M79_PARTITION`, `M79_COMMENT` =
   `$SLURM_ACCOUNT`, `$PARTITION`, `$PREEMPT_COMMENT`): checks every sidecar loads with the cache's
   row count (rejoins at most twice), builds the run root (`setup_root.sh` -> `$RUN_ROOT/m79root`,
   where `data/movehead_cache/<split>` points at the 79M caches) and runs the prior check
   (`prior_check_m79.py` -> `../m79_prior_check.txt`). Note: its glob must exclude
   `sf_sidecar_m79/` (fixed); the first version counted the sidecars as caches and looped.
7. Parent: `python rebuttal/m79/make_parent_m79.py $RUN_ROOT/runs/m79_P2/base_h8_tc79.pt` (seconds;
   any node). The 79M parent is the 23M recipe's engine-free parent `base_h8_tc` with the hidden-state
   input layer `he.0` re-initialized (512 -> 1024 inputs, seed 0); every other module carries over
   because the two priors share the 4,352-move vocabulary. A from-scratch engine-free parent
   trained with the current trainer collapses for *both* priors (context-token norm grows without
   bound, held-out gain stays 0.00%; `rebuttal/m79/debug4_m79.py`), so it is not used; the
   `m79_P` line in the runs file documents that attempt and is not submitted.
8. Training (`rebuttal/m79/train_m79.sbatch`, runs file `rebuttal/m79/runs_m79.txt`, 32 CPUs, 128 GB):
   `sbatch <flags> --array=1-6 rebuttal/m79/train_m79.sbatch` -> `m79_W_s{0,1,2}` / `m79_N_s{0,1,2}`:
   the full camera-ready chain (`base_hi` 4 epochs on the full pool -> `base_3k` 3 epochs) warm-started
   from the parent above with engine columns zero-initialized, with / without engine features
   (~5.5 h per run, 6 runs in parallel). `train_m79.py` runs `rebuttal/train_rb.py` unchanged except
   for the hidden width and the parent loader. (`POOL=hi2800` gives the reduced variant: `base_hi`
   on the 2800+ pool only.)
   Diagnostics kept for the record: `debug_m79.py`, `debug2_m79.py`, `debug3_m79.py` (warm-start
   engine-learning test: 23M vs 79M), `debug4_m79.py` (from-scratch collapse test), `scan_m79.py`
   (cache validity scan: no invalid targets).

**Outputs:** `$RUN_ROOT/runs/m79_{W,N}_s{0,1,2}/` (`base_hi.pt`, `base_3k.pt`, per-row dumps
`eval_base_3k_<split>_sf_sidecar_m79.npz` for style_query, hi2800_query, hi3k_query). Collected on the
cluster with `ONLY="m79.*" python camera/collect_perrow.py $RUN_ROOT/runs <out>` into
`pipeline/data/camera/perrow/m79_s{0,1,2}.parquet` and `m79_noengine_s{0,1,2}.parquet` (1,343,236 rows
each; registered in `perrow/models.json`; `nll_m3` = the 79M prior). The prior check is
`pipeline/data/camera/analysis/m79_prior_check.json`. Collapsed first attempt (from-scratch parent)
archived under `$RUN_ROOT/runs/m79_collapsed/`.

In the release bucket the checkpoints are `runs/m79_{W,N}_s{0,1,2}/{base_hi,base_3k}.pt` and the
parent `runs/m79_P2/base_h8_tc79.pt` (bucket key = the cluster path without `$RUN_ROOT/`); the
79M sidecar is `pipeline/data/movehead_cache/sf_sidecar_m79.tar`, and the prior check
`pipeline/data/camera/analysis/m79_prior_check.json`. The `eval_*.npz` dumps are not released.

**Regenerate the paper numbers (laptop, paper build only):** `.venv/bin/python camera/make_numbers.py m79`
(updates only the `m79` section; 50 s), `.venv/bin/python camera/make_tables.py` (writes `cam_m79.tex`),
copy `pipeline/data/camera/numbers.tex` to `paper/aaai/numbers.tex`, `bash build.sh "camera_ready supplement"`.

**Checks:**
- Featurization reuses the 23M featurizer's per-row code; outputs are atomic and skipped when present.
- Prior check: 79M must match or beat 23M (NLL and top-1) on the same strict-clean evaluation rows.
- Sidecar reuse only where the two candidate sets are identical and v8 annotated the row; everything
  else is a fresh depth-14 search. Single-thread Stockfish at fixed depth is deterministic.
- Training: the with-engine run must show the usual engine gain at epoch 1 (`m79_W_s0`: +1.24% on the
  2500-4000 guard eval, +3.08% at 2800+); a flat epoch 1 means a collapsed parent.
  `seeded()` asserts identical rows across seeds; `sec_m79` compares models only on rows
  both priors scored (inner join on split, shard, row).
