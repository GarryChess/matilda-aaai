# Matilda: Engine-Agnostic Search with Human Policy Guidance (AAAI-27)

[![arXiv](https://img.shields.io/badge/arXiv-2606.25176-b31b1b.svg)](https://arxiv.org/abs/2606.25176)

## [paper](https://arxiv.org/abs/2606.25176) / [UCI engine](https://github.com/GarryChess/matilda-uci) / [play it](https://www.garrychess.ai/matilda) / [data & checkpoints](https://matilda-aaai27-release.s3.amazonaws.com/index.html)

This repository holds everything public behind the AAAI-27 paper: the code that
produces every number, the LaTeX sources and built PDFs of the camera-ready, the
technical supplement and the arXiv version, the aggregate results, and the
camera-ready checkpoints.

Search engines play superhuman chess but model humans poorly; human-move models
such as Maia-3 capture rating-conditioned play but run out of examples at the top
of the rating pyramid. Matilda joins the two without giving up either. A frozen
human policy (Maia-3) proposes the up-to-16 moves a human would actually consider,
any search engine scores *only those candidates*, and a small set-transformer
re-ranker blends that evidence back into the human distribution. Its residual
head starts at zero, so before training the model is exactly the human prior.
An optional 32-d style vector conditions it on an individual player.

On temporally held-out Lichess blitz decisions from accounts in good standing,
Matilda lowers NLL relative to Maia-3 by 1.68% at 2500–2800 Elo, 4.29% at 2800+
and 8.81% at 3000+, and it leaves Maia-3 unchanged below 2500. A full-scale
control without engine features recovers only about a fifth of these gains. The
engine is pluggable: Stockfish and Lc0 both work, including a zero-shot engine
swap. Ported to Go (KataGo as the prior and the search), the same architecture
finds that search evidence helps professionals but not amateurs.

To play against it or build on it, use the UCI engine
[matilda-uci](https://github.com/GarryChess/matilda-uci) (`pip install matilda-uci`).
It plugs into any chess GUI, and you can also play it online at
[garrychess.ai/matilda](https://www.garrychess.ai/matilda).

## Reproducing the paper

Every number in the camera-ready, the supplement and the arXiv version is a LaTeX
macro generated from one file, [`pipeline/data/camera/numbers.json`](pipeline/data/camera/numbers.json)
(→ `numbers.tex`). Start at [`release/REPRODUCE.md`](release/REPRODUCE.md). It says
which document under [`release/reproduce/`](release/reproduce/) regenerates each
section of that file, and in what order. [`release/EXPERIMENTS.md`](release/EXPERIMENTS.md)
summarizes the experiments and their conventions, and
[`release/DATA_AVAILABILITY.md`](release/DATA_AVAILABILITY.md) lists what is and is
not redistributed, with the reason for each.

The heavy steps ran on a Slurm cluster with preemptible CPU nodes. Site-specific
parts are placeholders (`$RUN_ROOT`, `$ARCHIVE_ROOT`, `$SLURM_ACCOUNT`, `$PARTITION`,
`$PREEMPT_COMMENT`; see `release/REPRODUCE.md`). Job scripts use `##SBATCH`
(disabled) lines for account, partition and comment, so pass those on the `sbatch`
command line. Python scripts that defaulted to a cluster path read `RUN_ROOT` from
the environment.

Quick paths:

- **Rebuild the PDFs** (pdfLaTeX): `bash paper/aaai/build.sh` gives `camera_ready.pdf` and
  `supplement.pdf`; `bash paper/arxiv/build_arxiv_zip.sh` gives the arXiv `main.pdf` and source zip.
- **Regenerate tables, figures and macros from the shipped aggregates:** see
  `release/reproduce/numbers_pipeline.md` (`pipeline/camera/make_numbers.py`,
  `make_tables.py`, `make_figures.py`). Some steps read per-row files
  (`benchmark/rows.parquet`, per-row eval dumps) that are too large for git. They are in
  the release bucket.
- **Use the checkpoints:** `pipeline/data/camera/ckpt/` (git LFS; run `git lfs pull`) holds the
  camera-ready style checkpoints for the three seeds: `style_s{0,1,2}.pt` holds the jointly
  trained 2500+ player-style vectors, and `posthoc_full_s{0,1,2}.pt` the post-hoc 1000–2500
  (club) vectors. Players are indexed by number, not by name. The re-ranker used by the engine
  (`base_3k.pt`) ships with [matilda-uci](https://github.com/GarryChess/matilda-uci). Every
  other checkpoint, the benchmark index, the engine sidecars and the per-row results are in the
  [release bucket](https://matilda-aaai27-release.s3.amazonaws.com/index.html), with two
  exceptions: the attention-variant checkpoints `e1_W_s{0,1,2}` are no longer available (their
  per-row results `perrow/e1attn_s*` are released), and the Maia-3 fine-tune `runs/maia_ft_s0` is
  not redistributed because it contains Maia-3 weights (its per-row results
  `perrow/maia3ft.parquet` are released). Bucket keys mirror the repository layout:
  - checkpoints under `runs/<run>/` (the docs' `$RUN_ROOT/runs/<run>/`);
  - engine annotations as one tar per sidecar, `pipeline/data/movehead_cache/<name>.tar`;
    extract each in place in `pipeline/data/movehead_cache/`;
  - per-row and analysis files under `pipeline/data/camera/` (`benchmark/`, `perrow/`,
    `analysis/`);
  - Go under `go_pipeline/data/`.

  `SHA256SUMS` at the bucket root lists every released file with its SHA-256; check a download
  with `shasum -a 256 -c SHA256SUMS`. Files that hold per-player or per-row data are in the
  bucket and not in git. One example is
  `pipeline/data/camera/analysis/style_support_counts.json`, which the style probe and the
  style figures need. What is not released, and why, is in `release/DATA_AVAILABILITY.md`.

Environment: Python 3.12. To install, run `bash pipeline/setup_venv.sh`, which uses
`pipeline/requirements.txt` and pins Maia-3 to the exact revision used for featurization.
The other tools are Stockfish 17.1, Lc0 0.31.2 and, for Go, KataGo v1.16.5.

## Repository layout

```
pipeline/                 chess pipeline
  extract/ annotate/      Lichess dumps -> decision tranches; Stockfish / Lc0 annotation
  train/ eval/ lib/       models, evaluation, shared Maia-3 wrapper and move vocabulary
  rebuttal/               camera-ready experiments (baselines, Allie, Maia-3 fine-tune, Lc0
                          frontier, Maia-3 79M, search allocation, search grid, replication);
                          rebuttal/cluster/ holds the Slurm job scripts and run lists
  camera/                 per-row collection -> numbers.json / tables / figures
  famous/ otb/            famous-player and over-the-board analyses (code only)
  tools/ figures/         verification and plotting helpers
  data/camera/            numbers.json + numbers.tex, aggregate analysis JSONs,
                          benchmark index metadata, checkpoints (LFS)
go_pipeline/              Go port (KataGo prior + search); data/*/eval/ holds the aggregate metrics
release/                  REPRODUCE.md, EXPERIMENTS.md, DATA_AVAILABILITY.md, reproduce/*.md
paper/
  aaai/                   camera_ready.tex, supplement.tex, body.tex, numbers.tex, AAAI style, built PDFs
  arxiv/                  main.tex (camera-ready + supplement as appendices), build script, main.pdf
  shared/                 appendices, references.bib, figures/, tables/
tools/scrub_check.py      fails if private identifiers or non-redistributable files are in the tree
```

`pipeline/REPRODUCE.md`, `pipeline/RESULTS.md` and `pipeline/PIPELINE.md` describe the
July submission pipeline and are kept for reference; its data mirror is offline. The camera-ready
results are reproduced from the `release/` documents and the public release bucket.

## What is not here

The release leaves out the featurized training caches (~290 GB, rebuilt by script),
per-move and per-row data, and Lichess account snapshots. It also leaves out the GoGoD
professional Go records and the chessgames.com collections behind the famous-player
appendix, because both are licensed and cannot be redistributed. Only aggregate
results derived from them are published. Details are in `release/DATA_AVAILABILITY.md`.

## Citation

```bibtex
@inproceedings{carlson2027matilda,
  title         = {Matilda: Engine-Agnostic Search with Human Policy Guidance},
  author        = {Carlson, Jason},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year          = {2027},
  eprint        = {2606.25176},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2606.25176},
}
```

## License

GPL-3.0 (see [LICENSE](LICENSE)), matching
[matilda-uci](https://github.com/GarryChess/matilda-uci). Third-party models (Maia-3,
Lc0 networks, KataGo networks) and engines are not redistributed here and keep their own
licenses. Lichess game data is CC0.
