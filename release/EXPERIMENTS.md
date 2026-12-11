# Matilda (AAAI-27 camera-ready): experiments and how the numbers are produced

Every number in the camera-ready paper and the technical supplement comes from one file,
`pipeline/data/camera/numbers.json`. The paper never contains a typed result: it cites LaTeX
macros generated from that file (`numbers.tex`, e.g. `\NMainBlitzTwoEightZeroZeroGain`).

## 1. One benchmark, one set of conventions

These conventions are fixed once, in the docstring of `camera/make_numbers.py`. They are also
copied into `numbers.json` under `_provenance`.

- **Rows.** Held-out decisions from the strict-clean benchmark (`benchmark/rows.parquet`;
  splits `style_query` and `hi2800_query`). Strict-clean means the move is by an account that
  is not BOT, TOS-flagged, closed or missing as of the Lichess re-query on 2026-10-25. The file
  has one row per decision, keyed by (split, shard, row). It carries every attribute the
  analyses slice on:
  - Elo band, player, clock, ply/phase;
  - move class, prior rank, engine agreement;
  - seen-in-training, game overlap, titled, opponent status.
- **Time control.** Blitz is the primary convention: tc_base + 40·tc_inc < 480 s.
- **Gain.** 100 · (NLL_ref − NLL_model) / NLL_ref on matched rows. The reference is Maia-3
  unless a table names another.
- **Seeds.** Every trained result uses 3 seeds (0, 1, 2). Per-row NLL is averaged over the
  seeds, and one gain is reported from that average. The per-seed gains are kept as the
  spread.
- **Confidence intervals.** 95% player bootstrap: players are resampled with replacement,
  2,000 times, with seed 23.

## 2. The experiments

### Chess: main result (Table 2)

The final model is the residual re-ranker over Maia-3's top 16 candidates. Each candidate gets
5 Stockfish 17.1 features, and the model is trained with the full recipe.

| Population (blitz) | Gain |
|---|---|
| 2500–2800 | ~+1.7% |
| 2800+ | ~+4.3% (610 players) |
| 3000+ | ~+8.8% (16 players) |
| Below 2500 (1000–2500 preservation run) | +0.11%, every band positive |

### Chess: is it search, or just more training?

- **Full-scale control without engine features.** Same recipe and the same 3 seeds, with the
  engine block zeroed. It recovers about a fifth of the gain (+0.8% at 2800+).
- **Baselines on the same engine scores**:
  - temperature scaling, global and per band (about 0);
  - conditional-logit fusion;
  - piKL-form (KL-regularized) fusion;
  - Maia-3 fine-tuned on elite data;
  - Allie, policy only and with search.
- **Architecture.** Attention vs MLP on the same recipe. The credit goes to the residual
  interface, not to attention.

### Chess: is it engine-agnostic? (Table 4)

- **Zero-shot swap.** The Stockfish-trained model is given Lc0 features without retraining. It
  keeps most of its gain.
- **Pairs retrained per engine.** Stockfish and Lc0 models are retrained with and without the
  engine, 3 seeds each. Their marginals are statistically tied at 2800+.
- **Lc0 node budget.** Lc0 is run at 100, 800, 3,200 and 12,800 nodes. Stockfish's 3000+ lead
  shrinks and loses significance at 3,200 nodes.

### Chess: what does search add? (mechanism)

- **2×2 split:** whether the player played the engine's top move × whether the prior's top
  choice is refuted. This shows the gain is partly an agreement bet.
- **Engine's move removed.** With the engine's move taken out and the distribution
  renormalized, the model still gains about +2.2%.
- **Clock.** The engine's contribution grows with time on the clock.
- **Supplement breakdowns:**
  - game phase;
  - prior-rank conditioning;
  - move classes;
  - search allocation (74% of the gain at half the compute);
  - dual search depth.

### Chess: robustness and data audits (supplement)

- **Account audit.**
  - The closed-account finding, with exclusion counts per split.
  - An engine-behaviour check: closed accounts look engine-like, titled accounts do not.
- **Players.**
  - 93% of 2800+ players improve.
  - Titled players alone gain about +4.1%.
  - Restricting to games against clean opponents changes nothing.
- **Leakage checks:**
  - positions seen in training;
  - game overlap, quoted at 2800+;
  - chronology: players seen vs unseen in training (unseen gain more);
  - the earlier 3000+ window, scored with the corrected prior;
  - the protocol matched to Maia-3.
- **Stage comparison.** Stage 1 vs stage 2 vs the submitted checkpoint.

### Chess: personalization

Style vectors (32-d) are trained with Matilda frozen, 3 seeds.

- **Identity gain.** Personal vs generic vector on the same rows.
- **Club players (1000–2500).** Vectors fitted after training: +0.18% overall.
- **k-shot.** A vector fitted on a player's first k decisions. Started from zero it breaks even
  near k = 340. Started from the rating band's average vector it never costs, and gains +0.14%
  at k = 500.
- **Rating leakage.** A ridge probe predicts rating from the vectors with R² ≈ 0.08 (elite)
  and ≈ 0.01 (club).
- **Case studies.** Famous players.

### Go (port of the same architecture; supplement)

- **Prior.** KataGo's human network with the game's move history. The submitted version left
  the history out; adding it improves the prior by 11–14% NLL.
- **Search evidence.** Per-candidate KataGo b10 search.
- **Populations.** KGS amateurs (5–6 dan, 7 dan+) and professionals (2014–15 and 2025). Each
  population has with-search and without-search pairs, 3 seeds each.
- **Search marginal.** About +1.5% for professionals in both eras, so the era contrast is
  null. About 0 for amateurs (three-seed means +0.15% and +0.04%).
- **KataGo's own human-imitating search**. The re-ranker beats it by 3.0–3.5%.
- **Also reported:** the mechanism split, game-disjoint checks, and identity.

## 3. How the numbers are kept right

1. **One bundle.** `pipeline/data/camera/` holds:
   - `benchmark/rows.parquet`, the row attributes;
   - `perrow/*.parquet`, per-row NLL and top-1 for all 140 scored models;
   - `perrow/models.json`, each model's source run and checksum;
   - `ckpt/`, the final checkpoints;
   - `analysis/`, small JSONs computed on the cluster.

   All analysis runs from this bundle on a laptop. No number is computed elsewhere and copied
   in.
2. **One script per output type.**
   - `make_numbers.py` writes `numbers.json` and `numbers.tex`.
   - `make_tables.py` writes every `cam_*` table from `numbers.json` only.
   - `make_figures.py` redraws the figures from the per-row files and asserts every plotted
     point equals `numbers.json`.
3. **Alignment checks.** Each per-row file must match the benchmark rows exactly: the same
   (split, shard, row) keys in the same order. The scripts assert this before computing
   anything.
4. **The paper cites macros, not digits.**
   - The body and appendices use about 210 `\N…` macros.
   - An undefined macro breaks the build, which is checked for zero undefined, zero overfull
     and zero "??" on every rebuild.
   - The only typed numbers left are configuration constants, third-party published figures,
     and the submitted version's numbers, quoted as such.
5. **Rebuttal cross-check.** The bundle reproduced the numbers quoted in the rebuttal before
   any new analysis was added.
6. **Provenance.** `numbers.json` records:
   - the SHA-1 of the benchmark rows;
   - the number of models;
   - the conventions.

   Go numbers are read from the Go pipeline's own eval JSONs: the `*_hist` caches, which
   `go_pipeline/eval` can recompute.
7. **Compute and archives.**
   - Training and scoring ran on the a Slurm cluster. Jobs were preemptible and resumable,
     with checkpoints every 5 minutes or less.
   - Superseded intermediate data is in four checksummed tarballs (71 GB) under `$ARCHIVE_ROOT`. Each
     has a manifest and restore instructions.
   - What ships publicly, and what does not, is listed in `DATA_AVAILABILITY.md`.

## 4. Regenerating

From `pipeline/`:

```
.venv/bin/python camera/make_numbers.py          # all sections (or name sections: go style ...)
.venv/bin/python camera/make_tables.py
.venv/bin/python camera/make_figures.py
cp data/camera/numbers.tex ../paper/aaai/
cd ../paper/aaai && bash build.sh camera_ready && bash build.sh supplement
```
