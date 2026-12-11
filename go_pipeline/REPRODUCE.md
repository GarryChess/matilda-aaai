# Reproducing the Go result

> **Camera-ready note.** This file describes the July submission pipeline. The camera-ready Go
> results use the history-aware KataGo prior: run `bash reproduce.sh verify` (downloads from the
> public release bucket, https://matilda-aaai27-release.s3.amazonaws.com/index.html) and see
> `../release/reproduce/go.md`. The July Google Cloud mirror is no longer public. Professional
> (GoGoD) game records are licensed and not redistributed; fetch them with `extract/fetch_pro.py`.

Claims being verified: re-ranking a frozen human-move predictor with search
evidence predicts strong human Go play better than the predictor alone — and the
gain appears specifically for professionals (pre-AI and AI-era alike), not
for amateurs. The era contrast, run as a control, is null.

Everything runs on one Apple Silicon machine. Cached data lives in Google Cloud
so you can check the numbers without re-running the slow engine steps.

## Setup

- Use the repo Python env: `../pipeline/.venv`.
- Cached data: the public release bucket,
  https://matilda-aaai27-release.s3.amazonaws.com/index.html (files keep their repository paths;
  `SHA256SUMS` lists them). No account needed.
- KataGo v1.16.5 on your PATH — **only** needed for the "from scratch" run.
- Run every command below from the `go_pipeline/` directory.

## Three ways to reproduce, fastest first

One script does all three. Add `kgs`, `pro`, or `all` (default) to limit scope,
e.g. `bash reproduce.sh verify pro`.

### 1. Verify the results — ~10 min, no engine

Pulls the trained models and cached features, then recomputes every table and figure.

```
bash reproduce.sh verify
```

Expected numbers (the "engine marginal" is the model with search minus the
identical model without it — see below):

| Group | prior top-1 | with-search vs prior | engine marginal | 95% CI |
|---|---|---|---|---|
| KGS amateur 5–6 dan | 52.3% | +2.66% | −0.12% | [−0.26, +0.01] |
| KGS amateur 7 dan+ | 53.5% | +2.61% | +0.04% | [−0.11, +0.17] |
| Professionals, 2025 (AI era) | 55.5% | +1.87% | +2.22% | [1.56, 2.91] |
| Professionals, 2014–15 (pre-AI) | 52.1% | +2.56% | +1.82% | [1.17, 2.45] |

The marginal is ~0 for amateurs and clearly positive for professionals of both
eras; the protocol-matched era contrast is null. The professional/amateur split
is the headline. (The pre-AI row falsified the original expectation that the
marginal would track engine exposure — it tracks professional skill.)

Outputs land in `data/rerank/eval/metrics.json` and `data/rerank_pro{,_pre}/eval/metrics.json`
(numbers, plus `decomp.json` mechanism slices for the pro caches) and
`figures/`, `figures/pro/` (plots). Verify also regenerates the paper-facing
tables (`paper/shared/tables/go_*.tex`) and figures (`figures/go_marginal` +
the `go_*` appendix copies in `paper/shared/figures/`);
`pipeline/tools/verify_paper_numbers.py` then checks every Go number quoted
in the paper against these artifacts 1-1.

### 2. Re-train, then verify — ~40 min, Apple GPU

Uses the same cached features but **re-trains** the models instead of loading
them. Numbers reproduce to about two decimals (GPU math is not bit-exact).

```
bash reproduce.sh retrain
```

### 3. From scratch — several hours, needs KataGo

Downloads the raw games and runs the whole pipeline, including the engine
(feature extraction + per-candidate search).

```
bash reproduce.sh scratch pro     # professional pipeline, BOTH eras, self-contained
```

The per-candidate engine annotation dominates the runtime (roughly 10 minutes
per 3-game task per worker, ~130 tasks per era; raise `PROCS` to parallelize).

For the amateur (KGS) bands from scratch, run the three steps in order:
`extract/fetch_kgs.py` → `run_part0.sh` → `run_experiments.sh` (adds several
hours of engine time).

## What the pieces are

- **Human prior** — KataGo's human-imitation network `b18c384nbt-humanv0`, frozen.
  Conditioned on player rank (amateurs) or era (`proyear`, pros); it predicts the
  move a human of that skill/era would play. (refs: `katagohumansl`, `goprior`)
- **Search oracle** — KataGo's `g170 b10c128` network run as a search over each
  position's candidate moves; supplies the engine-evidence features.
  (refs: `katagonetworks`, `goprior`)
- **Re-ranker** — a small 0.5M-parameter network that adjusts the prior's move
  probabilities using the search features. Untrained, it reproduces the prior
  exactly, so any improvement comes from training.
- **Engine marginal** — two models trained on identical data with the same seed,
  differing only in whether they see the search features. Their difference
  isolates what the search contributes. (refs: `mcilroyyoung2020maia` — the chess
  method this ports.)

## Data

- **Amateur (KGS):** u-go.net game records, 2005–2015, even 19×19 ranked games,
  no handicap. (ref: `ugokgs`; provenance and pre-AlphaGo cutoff, `masteringgo`)
- **Professional:** official tournament games from kifubara.app (GoGoD records) —
  5,000 played in 2025 (AI era) and 5,000 played in 2014–2015 (pre-AI). The two
  batches are ~10 years apart, cleanly either side of the 2016 AlphaGo watershed.
  (refs: `gogod`, `kifubara`)
- Training decisions per group: ~40k for each professional era, 206k (7 dan+)
  and 249k (5–6 dan) for the amateur bands; evaluation 13–20k per group.

## Cached artifacts

July layout, no longer public; the camera-ready files are listed in the release bucket's index.

| Folder | Contents | Skips |
|---|---|---|
| `models/` | the two KataGo networks | — |
| `featurized/` | prior features per decision | the feature-extraction engine step |
| `annotation/` | search features per candidate | the search step |
| `checkpoints/` | trained re-ranker models | training |
| `raw/` | downloaded professional game files | the download |

## Notes on exactness

- Feature extraction is exact run-to-run. Search annotation varies slightly (the
  engine samples a board symmetry each call), so from-scratch numbers match the
  cached ones to about two decimals, not exactly.
- Confidence intervals use a player-clustered bootstrap: 2000 resamples, fixed
  seed 23. (ref: `agarwal2021deep`)
- The amateur bands used a lighter search than the professional bands, so the
  clean, same-settings comparison is **pre-AI vs AI-era professionals**.
- **Overlap check:** a game can contribute one player's moves to training and the
  opponent's to evaluation. `verify` also re-scores only the evaluation games
  never seen in training (`eval/robustness_disjoint.py`): the professional
  results hold there (+2.03% [1.19, 2.88] AI-era; +1.70% [0.93, 2.46] pre-AI)
  and the amateur results stay ~0.
  The headline comparison is additionally immune by design: both models share
  identical training data, so their difference cancels any such overlap.
