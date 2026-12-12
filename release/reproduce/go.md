# Go: the history-aware human prior  (KataGo; runs on one Apple-silicon Mac)

**Paper:**
- **Main text:** Beyond Chess: Go, and Figure 4 (search marginal by population).
- **Supplement:** the Go appendix (port, populations, results table `go_bands`, the mechanism split `go_decomp`, KataGo's human-imitating search, personalization, game-disjoint check, move history, reproduction).
- **`numbers.json` section:** `go`. It reads `go_pipeline/data/rerank{,_pro,_pro_pre}_hist/eval/{metrics,decomp,robustness_disjoint,human_blend,summary}.json`.

**Inputs:**
- **KataGo:** v1.16.5. The human network is `data/humanv0.bin.gz` (b18c384nbt-humanv0); the search network is `data/net_b10.txt.gz` (g170 b10c128).
- **KGS amateur records:** `u-go.net`, 2005–2015 (`data/positions/kgs20*`).
- **Professional records:** GoGoD, through kifubara.app.
  - Licensing: GoGoD is a licensed collection, so the game records are not redistributed. Fetch them with `go_pipeline/extract/fetch_pro.py` (kifubara.app API).
  - The release ships game IDs, metadata, per-decision features and per-row results; see `../DATA_AVAILABILITY.md`.
- **Prior configuration:** `go_pipeline/featurize/human_feat_hist.cfg`, with the rank profile `rank_<d>d`, `ignorePreRootHistory=false`, 1 symmetry and `nnRandomize=false`.

**Quick check (no engine, minutes):** `bash go_pipeline/reproduce.sh verify` downloads the released per-move results, summaries and checkpoints (checked against `SHA256SUMS`), recomputes `metrics.json` for every cache and seed from the per-move results, asserts it matches the released copy, and rebuilds `go_bands.tex`, `go_decomp.tex` and the Go figure. `retrain` re-trains the KGS seeds from the released caches (professional caches are not released); `scratch` runs the two scripts below.

**Steps** (from `go_pipeline/`; every stage skips existing outputs):
1. **Professionals, both eras:**
   ```
   bash run_hist.sh        # or ERAS=_hist / ERAS=_pre_hist for one era
   ```
   - **Pipeline stages:** featurize → `annotate/hist_reuse.py plan|annotate|merge --tag <era>` → `train/build_rerank_cache.py --dataset pro --suffix <era>` → seeds 0–2 of `train/train_rerank.py --twin A`, then `--twin B`, then `train/train_style.py` → `eval/eval_rerank.py` and `eval/compute_metrics.py` → `eval/robustness_disjoint.py` → the KataGo human-blend baseline (`eval/human_blend_baseline.py --cache <cache>`, 2,400 visits) → `eval/hist_summary.py --cache data/rerank_pro<era> --old data/rerank_pro<old>`.
   - **Search reuse:** each candidate's search result depends only on the position and that candidate, so existing search results are reused. Only candidates new to the history-aware prior's top 16 are searched. Run `hist_reuse.py check` to re-search a sample and confirm the reuse.
2. **KGS amateurs, 5–6 dan and 7 dan+:**
   ```
   caffeinate -i bash run_kgs_hist.sh
   ```
   - **Search reuse (`annotate/kgs_hist_reuse.py plan|merge`):** an old search is reused only where the new top-24 set equals the old allowed-move set. This is because each KGS search is one 100-visit search restricted to the prior's top 24.
   - **New searches:** the remaining positions are searched with the same network, visit count and search settings as `run_part0.sh` (`PROCS` workers).
   - **The rest:** caches, seeds 0–2, evaluation, then `eval/hist_summary.py --band claim|mid --out ...`.
   - **Cost:** about 2 h 46 min on the Mac, of which annotation is about 2 h 12 min.
3. **Paper tables and figures:**
   ```
   python tools/make_paper_tables.py --hist
   python figures/make_combined.py --hist
   ```
   Equivalently, set `GO_HIST=1`. They write `paper/shared/tables/go_bands.tex`, `go_decomp.tex` and `paper/shared/figures/go_*.png`.

**Outputs:** `go_pipeline/data/{feat,annotate,rerank}{_pro,_pro_pre,}_hist/`, `go_pipeline/figures/{hist,pro_hist,pro_pre_hist}/`.

**Regenerate the paper numbers:**
```
cd pipeline && .venv/bin/python camera/make_numbers.py go
```
`sec_go` asserts that the professional `_hist` caches exist, and adds seed means, identity and blend-gap values under `derived`.

**Checks:**
- The new KGS cache has the same rows as the old one: identical game ids, plies, targets, ranks, players, bands and time controls, in the same order.
- Re-searching 551 positions with their old sets reproduced the old annotation: score-lead correlation 0.9997, 88% top-move agreement.
- KataGo search is nondeterministic across runs (symmetry sampling), so numbers rebuilt from scratch match the cached ones to about two decimals.
