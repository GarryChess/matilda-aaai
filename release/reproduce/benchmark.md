# Strict-clean benchmark: accounts, masks, corrected Maia-3 inputs, engine features, row table  (run prefixes: `e0*`, `mr-m3fix`, `mr-sf7`, `mr-sf8`)

**Paper:**
- **Main text:** Data and Account Audit (Table 1, tranches).
- **Supplement:** Account audit (Table `tab:audit`, the behaviour check, the 3000+ account list), Reproduction.
- **`numbers.json` sections:** `audit` (re-query counts, masks, per-split exclusions, behaviour check), plus the row universe every other section uses.

**Inputs:**
- **July caches:** the July per-split Maia-3 caches `pipeline/data/movehead_cache/<split>/*.npz`, the positions parquets `pipeline/data/positions/<split>/*.parquet`, and the July account cache `data/movehead_cache/lichess_titles.json`.
- **Lichess users API:** for the re-query (re-query date 2026-10-25).
- **Stockfish 17.1:** the official binary. `sf_validate.py` confirms that the July annotations are an exact match for 17.1.
- **the cluster layout:** everything lives under `$RUN_ROOT/`: `code/` (the `pipeline/` subset), `env/` (venv, Stockfish), `runs/`, `logs/`.

**Steps (in order):**
1. **Re-query every account.** Run on the laptop or the cluster login node, since it needs network access; it is resumable.
   ```
   .venv/bin/python rebuttal/requery_accounts.py
   ```
   It writes `data/rebuttal/lichess_users_2026-10-25.json`, with the raw API fields kept verbatim. A closed account returns only `{id, disabled}`, which is why the July filter missed them.
2. **Build the strict masks.**
   ```
   .venv/bin/python rebuttal/build_masks_v2.py data/rebuttal/lichess_users_2026-10-25.json
   ```
   This excludes BOT, TOS-flagged, closed/disabled and missing accounts. It writes `data/movehead_cache/exclusion_masks_v2/<stem>.npy` and `_meta.json` (sha1 of the excluded-name list). The trainer logs this mask's sha1 in every run's `log.jsonl` (`mask_sha1`, `2631b0279ffe` for the camera-ready runs).
3. **Re-featurize the splits whose July Maia-3 cache was wrong** (`hi3k_*`, `lostyle_*`). This runs on the cluster as a preemptible array, one `featurize_fix.py` per CPU:
   ```
   sbatch --array=0-N rebuttal/cluster/feat_array.sbatch m3fix_list.txt
   ```
   Each line of `m3fix_list.txt` (kept in the cluster scratch root) is `<positions parquet> <out npz> <mask npy>`. The outputs go to `<split>_m3fix/`. Only rows the strict mask keeps are run; excluded rows get zero placeholders, so row indices stay aligned.
4. **Stockfish annotation for clean rows the July run never scored.** This is wave 7, depth 14, on the top-16 candidates, with the same worker and schema as July.
   - Build the tasks:
     ```
     python rebuttal/cluster/build_tasks_all.py --out data/sf_tasks/wave7
     ```
   - Run them, one Stockfish per CPU, with a task list of `task.parquet out.parquet` pairs:
     ```
     sbatch --array=0-N rebuttal/cluster/sf_array.sbatch <tasklist>
     ```
     The task lists used are `sf7_tasklist.txt`, `sf7b/c/d_tasklist.txt` and `sf7_running.txt` in the scratch root. Alternatively, generate a spot-runner manifest with `python rebuttal/cluster/sf_spot_manifest.py data/sf_tasks/wave7 data/sf_out/wave7 <stockfish> > sf_wave7.jsonl`.
   - Merge the July and wave-7 annotations:
     ```
     sbatch rebuttal/cluster/join_v7.sbatch
     ```
     This writes `sf_sidecar_v7`.
   - Check the engine build against July:
     ```
     python rebuttal/cluster/sf_validate.py <july_out.parquet> <new_out.parquet>
     ```
5. **Engine features for the re-featurized hi3k candidates** (wave 8). Submit after step 3:
   ```
   sbatch --dependency=afterok:<feat job> rebuttal/cluster/hi3k_fix.sbatch sf_sidecar_v8
   ```
   This builds tasks with `--npz-suffix _m3fix --all` for hi3k, runs `sf_array.sbatch`, then joins into `sf_sidecar_v8` and touches `sf_sidecar_v8/_hi3k_ready`. `sf_sidecar_v8` is the July and wave-7 sidecar plus the hi3k re-annotation, and it is the engine-feature set the final model trains and is scored on.
6. **Build the per-row attribute table.** This runs on the laptop: pure data joins, no model compute.
   - Cluster columns (v8 engine columns, opponents):
     ```
     python camera/cluster_row_extras.py $RUN_ROOT/camera/row_extras.parquet
     ```
     Run it from `code/` on the cluster, then pull the result.
   - The table itself:
     ```
     WORKERS=14 .venv/bin/python camera/build_rows.py
     ```
     It writes `data/camera/benchmark/rows.parquet`, keyed by (split, shard, row): one row per npz row, before any mask, carrying `keep_v2`, `keep_july`, Elo, time control, clock, ply/phase, move classes, Maia-3 rank, engine columns, seen-key, game overlap, title and opponent status.

**Outputs:**
- `exclusion_masks_v2/`
- `<split>_m3fix/`
- `sf_sidecar_v7/`, `sf_sidecar_v8/`
- `data/camera/benchmark/rows.parquet`. Its sha1 is recorded in `numbers.json` under `_provenance.rows_sha1`.
  The copy in the release bucket is redacted, so its sha1 is `41bf22e8c290` rather than the
  `d013066d3e65` recorded for the unredacted file. Only the player/opponent and `game_id` cells of
  the rows of the two withheld minor accounts differ (`DATA_AVAILABILITY.md`).

All are archived in `$ARCHIVE_ROOT/matilda-rebuttal/derived_data_20261205.tar` and `annotation_20261205.tar` (see `numbers_pipeline.md`).

**Regenerate the paper numbers:**
```
.venv/bin/python camera/make_numbers.py audit
```
Then copy `numbers.tex` into the paper and rebuild (see `numbers_pipeline.md`).

**Checks:**
- **`build_rows.py`:** every join is a hard assert. Positions and npz must agree on length, Elo, ply and target, and the v2 masks must be a subset of the July masks.
- **`sf_validate.py`:** requires exact centipawn agreement before the first dual-depth row.
- **`featurize_fix.py` outputs:** checked against Maia-3 recomputed from the inputs (`rebuttal/maia_ft/check_align.py`).
- **Search determinism:** Stockfish search is single-threaded and deterministic per task file (rows are processed in file order). The dual-depth search is time-capped, so rows after it can differ by machine.
