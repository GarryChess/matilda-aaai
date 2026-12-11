# Baselines: closed-form fusions, Maia-3 fine-tune, Allie  (run prefixes: `e3b_`, `maia_ft_`, `allie*`)

**Paper:**
- **Main text:** Table 3.
- **Supplement:** Baselines appendix (exact definitions of each fusion, the fine-tune settings, the Allie protocol).
- **`numbers.json` section:** `baselines` (including the recovered-share numbers), plus Allie rows inside `baselines`.

**Inputs:**
- The strict-clean benchmark and `sf_sidecar_v8` (`benchmark.md`).
- Maia-3 23M weights (the official release).
- Allie `medium/best.pt` (the authors' release).
- Full games fetched from the Lichess games-export API.

**Steps:**
1. **Closed-form re-rankings of the frozen Maia-3 prior** (`rebuttal/baselines_rb.py`). Each is fit by L-BFGS on strict-clean support rows and scored on the same query rows as Matilda. Run `runs_e3b.txt` with `rebuttal/cluster/cpu.sbatch` (`training.md`); the paper uses the line `e3b_v8 SCRIPT=rebuttal/baselines_rb.py SIDECAR=sf_sidecar_v8 HI3K_SUFFIX=_m3fix`.
   - **Forms:** temperature (global, per band, contextual, top-1 boost), engine-only, the $\pi_{\mathrm{KL}}$ form (Jacob et al. 2022, "piKL"), conditional logit, and engine-bet.
   - **Output:** per-row dumps `runs/e3b_v8/base_<split>_sf_sidecar_v8.npz`.
2. **Maia-3 23M fine-tuned on strict-clean 2800+ data** (`rebuttal/maia_ft/`).
   - Build the cache, check alignment and run a CPU smoke test:
     ```
     sbatch --job-name=mft-cache rebuttal/maia_ft/cache.sbatch
     ```
     This runs `build_cache.py`, then `check_align.py` (exits 1 if recomputed Maia-3 logits differ from the cached ones), then a smoke test.
   - Train on a preemptible GPU:
     ```
     sbatch --job-name=mft-s0 --gres=gpu:a100:1 rebuttal/maia_ft/gpu.sbatch maia_ft_s0 SEED=0
     ```
     Settings: `train_ft.py` with LR 2e-5, WD 0.01, batch 512, 3 epochs, 300 warmup steps, grad clip 1.0, recorded in `runs/maia_ft_s0/log.jsonl`. One seed.
3. **Allie, policy and adaptive search** (`rebuttal/allie/`). The order is fixed:
   1. Pick rows and attach candidate game ids:
      ```
      sbatch --job-name=allie-rows rebuttal/allie/cpu.sbatch rebuttal/allie/build_rows.py
      ```
   2. Fetch the full games with clocks:
      ```
      python rebuttal/allie/fetch_games.py
      ```
      Run it on the login node, which has network access. Also run `fetch_hi3k.py` for the hi3k game ids.
   3. Map rows to (game, ply): `python rebuttal/allie/match_rows.py`.
   4. Score the policy only:
      ```
      sbatch --job-name=allie-score --gres=gpu:a100:1 rebuttal/allie/gpu.sbatch
      ```
      This runs `score_allie.py`, then `summarize.py`.
   5. Adaptive search:
      ```
      sbatch --job-name=allie-search --gres=gpu:a100:1 rebuttal/allie/search_gpu.sbatch
      ```
      This runs `search_rows.py` (a stratified, blitz-only sample, seed 23), then `search_allie.py` (Allie's own `AdaptiveMCTS`, deterministic), then a 200-row repeat and `search_summary.py`.

**Outputs:**
- `runs/e3b_v8/`
- `runs/maia_ft_s0/eval_ft_<split>.npz` (the fine-tuned checkpoint is not redistributed because it contains Maia-3 weights; its per-row results are released as `perrow/maia3ft.parquet`)
- `runs/allie/allie_rows.parquet`, `runs/allie_search/search_rows.parquet`

The perrow collector (`numbers_pipeline.md`) turns these into the `bl_*`, `maia3ft`, `allie_policy` and `allie_search` models.
Of the run outputs, only `runs/e3b_v8/params_sf_sidecar_v8.pt` (the fitted closed-form parameters) is in the release bucket; the per-row results of all four are released as `pipeline/data/camera/perrow/{bl_*,maia3ft,allie_policy,allie_search}.parquet`.

**Regenerate the paper numbers:**
```
make_numbers.py baselines
make_tables.py
```
`make_tables.py` writes `cam_baselines.tex`.

**Checks:**
- Baseline dumps join Matilda's dumps on (split, shard, row) on identical rows.
- `check_align.py` confirms the fine-tune's Maia-3 inputs match the cached logits.
- The Allie search runs a 200-row repeat to confirm it is deterministic.
