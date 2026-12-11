# Reproducing the camera-ready (AAAI-27) and arXiv versions of Matilda

## Cluster placeholders
The heavy steps ran on a Slurm cluster with preemptible CPU nodes. Commands below use placeholders
for the site-specific parts; set them for your own cluster:
- `$RUN_ROOT`: working directory holding `code/` (the `pipeline/` tree), `env/` (Python venv and
  engine builds), `runs/`, `logs/`.
- `$ARCHIVE_ROOT`: long-term storage holding the archived tarballs.
- `$SLURM_ACCOUNT`, `$PARTITION`: your Slurm account and a CPU partition (preemptible is fine:
  every job is resumable and requeues itself).
- `$PREEMPT_COMMENT`: whatever `--comment` your site requires for preemptible jobs (omit if none).
`pipeline/rebuttal/cluster/` holds the cluster job scripts, which read the placeholders above.


Every number in the camera-ready paper, the technical supplement and the arXiv version is a
macro generated from one file, `pipeline/data/camera/numbers.json`. This index says which
document reproduces which part of that file. Each `reproduce/*.md` gives exact commands in order.

The July submission pipeline (`pipeline/REPRODUCE.md`, `pipeline/RESULTS.md`) still reproduces
the submitted version. It is superseded for the camera-ready by the documents below.

## Hardware and software
- **Chess:** the cluster, preemptible CPU nodes (Slurm, `$PARTITION`). Jobs are resumable and
  requeued on preemption, through the manip-pipeline spot runner or the `sbatch` scripts in
  `pipeline/rebuttal/cluster/`.
  - **GPU work:** Allie and the Maia-3 fine-tune used one A100 each.
  - **Laptop:** paper builds and `make_*` scripts only.
  - **Software:** Stockfish 17.1, Lc0 0.31.2 (in the `lc0.sif` image), Python 3.12 / PyTorch.
- **Go:** one Apple-silicon Mac, KataGo v1.16.5.
- **Data:** what is and is not redistributed is in `DATA_AVAILABILITY.md`. GoGoD records are
  licensed, and the ~290 GB feature caches are rebuilt by script.

## Files that come from the release bucket
The git repository ships `numbers.json`/`numbers.tex`, the aggregate analysis JSONs, the
benchmark index metadata and the style checkpoints. Per-row and per-player files are in the
release bucket (https://matilda-aaai27-release.s3.amazonaws.com/index.html) and go under the
same paths in `pipeline/data/camera/`. One of them is `analysis/style_support_counts.json`
(per-player support counts), which `camera/probe_style.py` and `camera/make_style_figures.py`
read. Others are `benchmark/rows.parquet` and the per-row `perrow/` results.

## Order
1. `reproduce/benchmark.md`: account re-query, strict masks, corrected Maia-3 inputs, engine
   features, `rows.parquet`.
2. `reproduce/training.md`: every trained or re-scored chess model (3 seeds).
3. `reproduce/baselines.md`: closed-form fusions, Maia-3 fine-tune, Allie.
4. `reproduce/personalization_and_analyses.md`: probe, figures, account table, robustness
   analyses.
5. `reproduce/go.md`: Go on the history-aware prior.
6. Camera-ready additions, each documented by the run that produced it:
   - `reproduce/search_alloc.md`: search-allocation probe (full benchmark, top-k candidates,
     Lc0 budgets, learned policies).
   - `reproduce/depth_aware.md`: depth ladder, deep tier, depth-aware re-ranker, live
     end-to-end allocation.
   - `reproduce/replication.md`: replication on games played after the benchmark window.
   - `reproduce/otb.md`: over-the-board elite games, including the FIDE-to-Lichess rating
     conversion.
   - `reproduce/maia3_79m.md`: Maia-3 79M as the frozen prior.
7. `reproduce/numbers_pipeline.md`: collect per-row results, then `make_numbers.py` /
   `make_tables.py` / figures, then build the PDFs; also the archives and how to restore them.

## Where each number comes from

| `numbers.json` section | Document | Paper location |
|---|---|---|
| `audit` | benchmark.md, personalization_and_analyses.md | Table 1; supp. account audit (Table `tab:audit`, behaviour check) |
| `main` | training.md | Table 2; abstract; titled and opponent-clean results; players improving |
| `control` | training.md | Sec. 5.1 full-scale no-engine control; Limitations (3000+ concentration) |
| `baselines` | baselines.md | Table 3; supp. baselines appendix |
| `engines` | training.md | Table 4; zero-shot engine swap |
| `mechanism` | training.md, personalization_and_analyses.md | engine-split and clock figures; mechanism paragraph |
| `loelo` | training.md | preservation below 2500 |
| `breakdowns` | personalization_and_analyses.md | supp. game phase, prior rank, move classes, seen positions, game overlap, matched protocol |
| `analysis` | personalization_and_analyses.md | supp. chronology, behaviour, coverage, dual depth, earlier search probe |
| `frontier` | training.md | supp. Lc0 node-budget table |
| `style` | training.md, personalization_and_analyses.md | Style Embeddings; Figs. 2–3; supp. personalization, k-shot, case studies |
| `go` | go.md | Beyond Chess: Go; Fig. 4; supp. Go appendix |
| `search_alloc` | search_alloc.md | supp. search-allocation probe |
| (pending sections) | depth_aware.md, replication.md, otb.md, maia3_79m.md | added if and where the results enter the paper |

## Gaps (cannot be fully reproduced from the repository alone)
- The exact command lines for the dual-depth and earlier search-policy runs on the final
  model are reconstructed from the scripts' environment variables
  (`personalization_and_analyses.md`), not copied from a launch log.

Closed on 2026-12-09:
- `chrono_split.json` and `coverage_v8.json` now come from `pipeline/rebuttal/chrono_split.py` and
  `pipeline/rebuttal/coverage_v8.py`. The coverage script reproduces the earlier file exactly. The
  chronology script defines "seen" as players whose id belongs to the tranches used in base
  training (verified against the training shards: 22 of 47 players); the earlier ad-hoc figure
  (24) is not reproducible and was replaced, and the paper's averages now use Matilda's three
  seeds only (the earlier number also averaged in one no-engine run).
- The spot-runner manifests for the personalization runs are copied to
  `pipeline/rebuttal/cluster/spot_manifests/cam_w{1,2,3}.manifest.jsonl`, and the runs themselves
  are archived as `$ARCHIVE_ROOT/matilda-rebuttal/cam_personalization_runs_20261209.tar`.
