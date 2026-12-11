# From per-row results to every number, table and figure in the paper

**Paper:** all of it. Every result in the camera-ready, the supplement and the arXiv version is a LaTeX macro (`\N...`) generated from `pipeline/data/camera/numbers.json`. Tables and figures are generated from the same file.

**Inputs:** the camera bundle `pipeline/data/camera/`:

| Path | Contents |
|---|---|
| `benchmark/rows.parquet` | row attributes (`benchmark.md`) |
| `perrow/<model>.parquet` and `perrow/models.json` | per-row NLL and top-1 for every scored model, with each model's source dumps and sha1 |
| `ckpt/` | style and club vectors |
| `analysis/*.json` | small cluster-side analyses |

**Steps:**
1. **Collect the per-row dumps** on the cluster, next to `runs/`:
   ```
   cd $RUN_ROOT/code
   ../env/venv/bin/python camera/collect_perrow.py $RUN_ROOT/runs $RUN_ROOT/camera/perrow
   ```
   - `ONLY='<regex>'` refreshes only the matching models and merges `models.json`.
   - The model registry is the dict `R` in the script: final model, no-engine control, base stages, Lc0 zero-shot, attention/MLP, engine pairs, the 2500–2800 pair, style, preservation, club/k-shot (`ph_*`), parent, submitted, Maia-3 fine-tune, closed-form baselines (`bl_*`), Lc0 frontier, and Allie.
   - Pull `camera/perrow/` to `pipeline/data/camera/perrow/`. The released copy is in the release bucket under `pipeline/data/camera/perrow/`; run directories `$RUN_ROOT/runs/<run>/` have the bucket key `runs/<run>/`, though only checkpoints are released there, not the per-row dumps.
2. **Compute the numbers** (laptop, from `pipeline/`):
   ```
   .venv/bin/python camera/make_numbers.py              # all sections
   .venv/bin/python camera/make_numbers.py go style     # only these sections; the rest of numbers.json is kept
   ```
   - **Sections:** `audit`, `main`, `control`, `baselines`, `engines`, `mechanism`, `loelo`, `breakdowns`, `analysis`, `go`, `frontier`, `search_alloc`, `style`.
   - **Conventions** (module docstring; copied into `numbers.json["_provenance"]` with the sha1 of `rows.parquet` and the model count):
     - gain = 100·(NLL_ref − NLL)/NLL_ref on matched rows
     - strict-clean `keep_v2` rows
     - blitz = tc_base + 40·tc_inc < 480
     - per-row NLL averaged over 3 seeds
     - 95% player bootstrap, 2,000 resamples, seed 23
   - **Outputs:** `data/camera/numbers.json` and `numbers.tex`, with one macro per value and digits spelled out in macro names.
3. **Tables:**
   ```
   .venv/bin/python camera/make_tables.py
   ```
   It writes `paper/shared/tables/cam_*.tex` from `numbers.json` only.
4. **Figures:**
   ```
   .venv/bin/python camera/make_figures.py
   .venv/bin/python camera/make_style_figures.py
   ```
   - `make_figures.py` recomputes each plotted point from the per-row files and asserts it equals `numbers.json`; `--all-tc` turns the asserts off.
   - Search-allocation figure: `camera/make_search_alloc_figure.py` (`search_alloc.md`).
5. **Copy the macros and build:**
   ```
   cp data/camera/numbers.tex ../paper/aaai/numbers.tex
   cd ../paper/aaai && bash build.sh camera_ready && bash build.sh supplement
   ```
   - `bash build.sh` with no argument also builds the anonymous version and its code archive.
   - `bash build.sh camera-package` flattens the camera-ready into one `.tex` plus `.bib` and checks that it builds on its own.
   - **arXiv:** `bash paper/arxiv/build_arxiv_zip.sh` stages body, appendices, `numbers.tex`, style files and the `.bbl`, keeps only the figures and tables the paper uses, compiles, and copies the result to `paper/arxiv/main.pdf`.

**Archives** (`$ARCHIVE_ROOT`, each tar has a `.list` and a `.sha256`):
- `$ARCHIVE_ROOT/matilda-rebuttal/`:
  - `results_20261205.tar`: runs, logs, per-row dumps, analyses
  - `derived_data_20261205.tar`: re-featurized splits, engine sidecars, strict masks, checkpoints
  - `annotation_20261205.tar`: Stockfish task and output files
  - `tools_20261205.tar`: Lc0 image, Maia-3 fine-tune cache, code snapshot
- `$ARCHIVE_ROOT/matilda-movehead-cache/`: the July feature caches, one `<folder>.tar` per split folder, each with `.tar.sha256` and a per-file `.files.sha256`.

**Restore:**
```
cd $RUN_ROOT
(cd $ARCHIVE_ROOT/matilda-rebuttal && sha256sum -c derived_data_20261205.tar.sha256)
tar -xf $ARCHIVE_ROOT/matilda-rebuttal/derived_data_20261205.tar                 # entries are relative to the scratch root (code/data/...)
tar -xf $ARCHIVE_ROOT/matilda-movehead-cache/<folder>.tar -C code/data/movehead_cache
```

**Checks:**
- **Alignment:** every per-row file must match the benchmark rows on (split, shard, row), or `make_numbers.py` stops.
- **Rebuttal cross-check:** the bundle reproduced every number quoted in the rebuttal before any new section was added.
- **Build checks:** every build is checked for zero undefined macros or references, zero overfull lines in the camera-ready, and zero "??" in the PDF text.
