# Search-allocation probe  (run prefix: `sa14_`)

**Paper:** technical supplement, subsection "Search-allocation probe" (appendix_audits.tex), figure
`cam_search_alloc.png`. Numbers come from `numbers.json` section `search_alloc`, cited as
`\NSearchAlloc...` macros.

**What it tests:** whether the place to search (which positions, which of the prior's candidates,
how many Lc0 nodes) can be predicted before searching, compared with random mixing of fixed
settings. The engine costs are measured, not assumed.

**Inputs (the cluster scratch, `$RUN_ROOT`, sha1 prefix):**
- Final model, 3 seeds: `runs/e1w_W_s{0,1,2}/base_3k.pt` (`1f7a165287a1`, `de207a50602e`, `bf17abfc5868`).
- Maia-3 caches: `code/data/movehead_cache/{style_query,hi2800_query}/*.npz`.
- Engine features: `code/data/movehead_cache/sf_sidecar_v8/`.
- Strict masks: `code/data/movehead_cache/exclusion_masks_v2/`.
- Benchmark rows: `camera/benchmark/rows.parquet` (`d013066d3e65`; built by `pipeline/camera/build_rows.py`).
- Lc0 node-budget per-row scores: `camera/perrow/lc0fC_n{100,800,3200}_s*.parquet` and `camera/perrow/twinA_s*.parquet` (collected by `camera/collect_perrow.py`; listed in `perrow/models.json`).
- Engines:
  - Stockfish 17.1: `env/sf/17-1/usr/games/stockfish` (`f02b2d13ad57`).
  - Lc0 0.31.2 container: `lc0/lc0.sif` (`00dc48c90dea`), with network `t1-256x10-distilled-swa-2432500` baked in at `/nets/net.pb.gz` (source: https://storage.lczero.org/files/networks-contrib/).
- Positions (FEN): `code/data/positions/hi2800_query/*.parquet`.

**Code** (`pipeline/`; each script's docstring names its inputs, outputs and this paper item):
- `rebuttal/train_rb.py`: `TOPK_ENGINE=k` keeps engine features only for the prior's top-k candidates. The engine's own order is renumbered among the k; 0 (the default) leaves the features as annotated. On the cluster the copy is `code/camera/train_rb_sa.py`, so the shared file is untouched.
- `camera/search_alloc_pass.py`: scores every evaluation row under no search and the top-k settings for all 3 seeds. It also computes KL(p_k ‖ p_none) and the pre-search features.
- `eval/alloc_cost_prep.py`, `eval/alloc_cost_task.py`, `eval/alloc_cost_collect.py`: measured search costs.
- `camera/search_alloc_fit.py`: the allocation policies (ridge, boosted trees, post-search ceiling, oracles).
- `camera/make_numbers.py` (`sec_search_alloc`) and `camera/make_search_alloc_figure.py`: paper numbers and figure.

**Steps (exact commands, in order; all on the cluster except the paper build):**
1. Score `style_query`: 1,053,841 rows, 50 shard slices, about 13 CPU-hours, about 10 min wall time.
   Run list: `rebuttal/cluster/runs_sa14.txt` (lines `sa14_sq_00` … `sa14_sq_49`).
   ```
   cd $RUN_ROOT/code
   cp rebuttal/train_rb.py camera/train_rb_sa.py      # the TOPK_ENGINE version
   sbatch --job-name=mr-sa14 --cpus-per-task=16 --mem=64G --time=06:00:00 --array=0-49 \
          rebuttal/cluster/cpu.sbatch rebuttal/cluster/runs_sa14.txt
   ```
   Output: `runs/sa14_sq_XX/rows.parquet`. All 50 concatenated: sha1 `a4bcd73ed7c2`.
2. Score `hi2800_query`: 274,476 rows. In this run it was done in one pass on the laptop, whose `sf_sidecar` equals `sf_sidecar_v8` on every `hi2800_query` row. The result is `camera/analysis/search_alloc_rows.parquet` (`5fae2dfc0bc5`). To rerun it on the cluster:
   ```
   env OUT_DIR=../runs/sa14_hi SPLITS=hi2800_query SIDECAR=sf_sidecar_v8 \
       SA_CKPT=../runs/e1w_W_s{}/base_3k.pt SA_OUT=../camera/analysis/search_alloc_rows.parquet \
       ../env/venv/bin/python camera/search_alloc_pass.py      # inside an sbatch, 16 CPUs, ~10 min
   ```
3. Measure costs. This is a chain of a prep job, a 110-element timing array (about 30 CPU-hours) and the fit. The commands as run:
   ```
   P=$(sbatch --parsable --job-name=mr-sa14-prep --cpus-per-task=2 --mem=16G --time=01:00:00 \
        --wrap="cd $PWD && ../env/venv/bin/python eval/alloc_cost_prep.py ../camera ../runs/sa14_cost/jobs.json")
   C=$(sbatch --parsable --dependency=afterok:$P --array=0-109 rebuttal/cluster/sa14_cost.sbatch)
   F=$(sbatch --parsable --dependency=afterok:$C rebuttal/cluster/sa14_fit.sbatch)
   ```
   Elements 0–49 time Stockfish on 1,000 positions; elements 50–109 time Lc0 on 300 positions. Every setting of a position runs on the same core, each in a fresh engine process. The Lc0 elements pin `OPENBLAS_CORETYPE` (SkylakeX or Haswell) as the production Lc0 runs did, because auto-detection inside the container picks a generic kernel. `jobs.json` sha1 is `a2a8bf421c33`.
4. Fit: `rebuttal/cluster/sa14_fit.sbatch` (job 26068004), 32 CPUs, 16 min wall time, about 8.5 CPU-hours. It runs `eval/alloc_cost_collect.py`, which writes `camera/analysis/search_alloc_cost.json` and `search_alloc_lc0_cost.json`, then `camera/search_alloc_fit.py`, which writes `camera/analysis/search_alloc.json`. A smoke variant (`SA_SMOKE=1`: 10% of players, one seed) ran first as job 26068016.

**Compute:** about 50 CPU-hours on the cluster `$PARTITION` in total (41 for scoring and timing, 8.5 for the fit), plus about 15 CPU-minutes on the laptop for the `hi2800_query` pass.

**Outputs pulled to the laptop:** only the small JSONs, into `pipeline/data/camera/analysis/`:
- `search_alloc.json`
- `search_alloc_cost.json`
- `search_alloc_lc0_cost.json`

The combined row table is in the release bucket at `pipeline/data/camera/analysis/search_alloc_rows.parquet`. The per-run tables (`runs/sa14_sq_*/rows.parquet`) are not in the bucket.

**Regenerate the paper numbers (laptop):**
```
cd pipeline
.venv/bin/python camera/make_numbers.py search_alloc && cp data/camera/numbers.tex ../paper/aaai/
.venv/bin/python camera/make_search_alloc_figure.py
cd ../paper/aaai && bash build.sh supplement && bash build.sh camera_ready && bash ../arxiv/build_arxiv_zip.sh
```

**Checks:**
- `search_alloc_fit.py` asserts that the 16-candidate scores reproduce the main table's per-row NLL (`perrow/matilda_s*`) on more than 99.9% of rows within 1e-3, for every seed. The `hi2800_query` and `style_query` checks were also run separately and matched exactly. It also asserts the row keys are unique and that every row joins to `rows.parquet`.
- The fit sbatch refuses to run unless all 50 Stockfish and 60 Lc0 timing chunks exist.
- Search noise: Stockfish 17.1 runs single-threaded at depth 14 under a 10 s cap. Two fresh-process runs of the 16-candidate search gave identical moves and scores on 100% of the 1,000 positions, so search noise contributes nothing to the oracle gap.
- Seeds:
  - Player split: `RandomState(q)`, q = 0, 1, 2.
  - Model seeds: 0, 1, 2.
  - Bootstrap: 2,000 resamples, seed 23.
  - Boosted trees: `random_state=0`.
  - Position samples: `RandomState(0)`.
- Absolute timings depend on the hardware: the cluster `$PARTITION` nodes are mixed, and the hosts are recorded per chunk. The paper uses only cost ratios, which are paired per position on one core.
