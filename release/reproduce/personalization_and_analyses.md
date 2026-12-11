# Personalization figures, account table and robustness analyses

**Paper:**
- **Main text:** Style Embeddings (Figures 2–3), Limitations (3000+ concentration).
- **Supplement:**
  - personalization (case-study table and figure, k-shot, rating probe)
  - account audit (behaviour table, the 3000+ account table `tab:top3k`)
  - robustness (chronology, opponent filter, seen positions, game overlap)
  - engine-signal depth (dual depth)
  - search-allocation probe, earlier version
- **`numbers.json` sections:** `style` (probe, famous players, club, k-shot), `analysis` (`chrono_split`, `behavior_check`, `coverage_v8`, `dual_depth_s*`, `search_policy_s*`), `audit`, `control.top3k_concentration`, `breakdowns`.

**Steps:**
1. **Rating probe and spectrum of the style vectors** (laptop, seconds):
   ```
   .venv/bin/python camera/probe_style.py
   ```
   - **Inputs:** `data/camera/ckpt/style_s{0,1,2}.pt`, `posthoc_full_s{0,1,2}.pt`, `data/camera/analysis/style_support_counts.json` (per-player support counts: not in the git repository, download it from the release bucket into `pipeline/data/camera/analysis/`), and the player manifests.
   - **Method:** a ridge probe (L2-normalized vectors, 5-fold CV, shuffled-target control, seed 23).
   - **Output:** `data/camera/analysis/style_probe.json`.
2. **Personalization figures** (laptop):
   ```
   .venv/bin/python camera/make_style_figures.py
   ```
   It writes `cam_identity_vs_elo.png`, `cam_style_space.png` (PCA, seed 0) and `cam_famous.png` to `paper/shared/figures/`.
3. **3000+ account table:**
   ```
   .venv/bin/python camera/make_player_table.py
   ```
   - **Profile snapshot:** `data/camera/analysis/top3k_profiles.json`, from Lichess `/api/users`, fetched 2026-12-08. This file is private and not released, because it holds the account profile dump. To regenerate the table, re-query the accounts from Lichess `/api/users` into a fresh snapshot; the minors stay withheld.
   - **Stated names:** only names the account holder states on their own profile, plus Carlsen's public use of `DrNykterstein`. Informal identifications live in the script's `INFORMAL` dict, with the public basis for each.
   - **Minors:** accounts listed in `data/camera/analysis/top3k_withhold.json` show "minor\*". Their names have been removed from the snapshot. The withhold list is also private; in the released row tables these accounts appear as `withheld_1` and `withheld_2` (`DATA_AVAILABILITY.md`).
   - **Output:** `paper/shared/tables/cam_top3k_players.tex`. The script asserts that the account and row totals match `numbers.json`.
4. **Engine-behaviour check:** the `e0g_behav` line in `rebuttal/cluster/runs_e0g.txt`:
   ```
   SCRIPT=rebuttal/behav_check.py MASK_DIR=none
   ```
   Output: `runs/e0g_behav/summary.json`, pulled as `data/camera/analysis/behavior_check.json`.
5. **Opponent filter:**
   - `python rebuttal/opp_filter.py fetch`, on the login node (it needs the network).
   - The opponent column used by the paper is built into the row table by `camera/cluster_row_extras.py` (`benchmark.md`).
6. **Per-player and top-1 views:** `python rebuttal/per_player.py <dump.npz> ...`. The camera-ready numbers are recomputed from the per-row dumps inside `make_numbers.py` (`main.players_improving`, top-1 columns).
7. **Mechanism and clock:** `rebuttal/analyze_mech.py`, the rebuttal version. The camera-ready figures recompute the same cells from the per-row dumps in `make_numbers.py` (`mechanism`) and `make_figures.py`.
8. **Dual depth** (depth 14 vs 21 features on the same rows), one run per seed of the final model, from `pipeline/`:
   ```
   BASE_CKPT=<e1w_W_s<s>/base_3k.pt> EVAL_SIDE_ONLY=1 MASK_DIR=data/movehead_cache/exclusion_masks_v2 OUT_JSON=data/camera/analysis/dual_depth_s<s>.json .venv/bin/python eval/eval_dual_depth.py
   ```
9. **Search-allocation probe, earlier version.** The `search_alloc` section supersedes it (`search_alloc.md`).
   - Dump the rows:
     ```
     BASE_CKPT=... MASK_DIR=data/movehead_cache/exclusion_masks_v2 OUT_PARQUET=data/camera/analysis/search_policy_rows_s<s>.parquet .venv/bin/python eval/search_policy_dump.py
     ```
   - Fit:
     ```
     ROWS=<that parquet> OUT_JSON=data/camera/analysis/search_policy_s<s>.json .venv/bin/python eval/search_policy_fit.py
     ```
10. **Chronology** (players seen vs unseen in training) and **v8 coverage.** These JSONs, `data/camera/analysis/chrono_split.json` and `coverage_v8.json`, were computed on the cluster from the per-row dumps `runs/e1w_{W,N}_s*/eval_base_3k_hi3k_query_sf_sidecar_v8.npz`. Regenerate on the cluster from `code/`:
   `../env/venv/bin/python rebuttal/chrono_split.py ../runs/e1w_{W,N}_s{0,1,2}/eval_base_3k_hi3k_query_sf_sidecar_v8.npz > chrono_split.json` and
   `../env/venv/bin/python rebuttal/coverage_v8.py > coverage_v8.json`, then copy both to `data/camera/analysis/` and run `make_numbers.py analysis`.

**Regenerate the paper numbers:**
```
make_numbers.py style analysis audit control breakdowns
make_tables.py
make_figures.py
```
**Checks:**
- `make_player_table.py` asserts its totals against `numbers.json`.
- `make_figures.py` asserts every plotted point against `numbers.json`.
- The probe is deterministic (seed 23).
