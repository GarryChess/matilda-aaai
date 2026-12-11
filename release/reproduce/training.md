# Training and scoring every model  (run prefixes: `e1w_`, `e1_`, `e3_mlp_`, `twin_`, `e6p_`, `e9*`, `e0e_`, `lc0f*`, `cam_style_`, `cam_ph_*`)

**Paper:**
- **Main text:** Tables 2 (main bands), 3 (baselines and the attention/MLP rows), 4 (engine family), Sections 5.1–5.3, Style Embeddings, and Figures 2–3.
- **Supplement:** Models referenced, the stage comparison, Lc0 node budgets, preservation below 2500, personalization, and k-shot.
- **`numbers.json` sections:** `main`, `control`, `engines`, `mechanism`, `loelo`, `frontier`, `style`.

**Inputs:**
- The strict-clean benchmark, masks and engine features (`benchmark.md`).
- The July engine-free parent `data/movehead_cache/checkpoints/base/base_h8_tc.pt` (shipped in this repository; SHA-256 `1a2c8f8c…9766d80`). It was trained in July with `train/train_base_tc.py`. Warm-start from this file: an engine-free parent trained from scratch with `rebuttal/train_rb.py` collapses (its outputs stop depending on the candidate tokens), see `maia3_79m.md`.
- July Lc0 800-node features `sf_sidecar_lc0`.

Everything runs on the cluster from `$RUN_ROOT/code`.

**One trainer, five modes** (`rebuttal/train_rb.py`; the full documentation of every environment variable is in its docstring):

| `MODE` | What it does |
|---|---|
| `chain` | `base_hi` then `base_3k` (the paper's two-stage recipe); with `WARM=`, both stages start from the engine-free parent with zero-initialized engine columns |
| `twin` | the engine on/off pair on one rating band (`TWIN_LO`/`TWIN_HI`, `REQUIRE_SF`) |
| `style` | 32-d player-style vectors on the frozen model (`INIT`) |
| `posthoc` | new players' vectors only (`SUPPORT`, `QUERY`, `K`, `PROTO_CKPT`, `STYLE_CKPT`, `MANIFEST`) |
| `eval` | score a checkpoint (`INIT`, `TAG`, `EVAL_SETS`, `EVAL_SIDECARS`) and write per-row dumps |

- **Shared knobs:** `SEED` (0–2), `NO_ENGINE=1`, `NOATTN=1`, `SIDECAR`, `HI3K_SUFFIX=_m3fix`, `MASK_DIR` (default the strict v2 masks).
- **Each run directory** gets `log.jsonl` (with the full config, mask sha1 and code sha1), checkpoints, and per-row `eval_*.npz` dumps keyed by (split, shard, row).
- **Runs are resumable**, with resume state saved every few minutes and on SIGTERM.

**Launching:** a manifest line is `<run name> <ENV=...>`, one array element per line:
```
sbatch --job-name=<name> --array=0-<n-1> rebuttal/cluster/cpu.sbatch rebuttal/cluster/<runs file>
```
- **`cpu.sbatch` resources:** 32 CPUs, 96 GB, preemptible with requeue.
- **Account:** `cpu.sbatch` carries the project account used at the time (`$SLURM_ACCOUNT`). Substitute your own.
- **Skipping:** a run whose `log.jsonl` contains `"done": true` is skipped.
- **Camera-ready personalization:** launched instead with the manip-pipeline spot runner from the JSONL manifests listed below.

**Steps:**
1. **Final model and no-engine control** (3 seeds each): `runs_e1w.txt` (`e1w_W_s{0,1,2}` and `e1w_N_s{0,1,2}`).
   - Settings: `MODE=chain WARM=data/movehead_cache/checkpoints/base/base_h8_tc.pt SIDECAR=sf_sidecar_v8 HI3K_SUFFIX=_m3fix`, with `NO_ENGINE=1` for the control.
   - Checkpoints: `runs/e1w_W_s*/base_hi.pt` and `base_3k.pt` (the final model).
   - `runs_e1wg.txt` is a GPU copy of the same runs, kept only as a race copy. The paper uses the `e1w_*` CPU runs.
2. **Attention vs MLP on the earlier recipe** (July engine features):
   - `runs_e1.txt` holds `e1_W_s*` and `e3_mlp_s0`.
   - `runs_e3m.txt` holds `e3_mlp_s1`/`s2` (`NOATTN=1`).
   - The re-scores that add engine-move log-probabilities are in `runs_e9.txt`.
3. **Engine family, Table 4** (3 seeds each): `runs_twins.txt`.
   - `twin_A_s*`: no engine.
   - `twin_B_s*`: Stockfish.
   - `twin_C_s*`: Lc0, `SIDECAR=sf_sidecar_lc0`.
   - B and C are also scored with the other engine's features (zero-shot swap), via `EVAL_SIDECARS`.
   - Zero-shot swap of the final model: `e1w_W_s*` with `EVAL_SIDECARS=sf_sidecar_v8,sf_sidecar_lc0`.
4. **The 2500–2800 engine pair:** `runs_e6p.txt` (`e6p_{A,B}_s*`, with `TWIN_LO=2500 TWIN_HI=2800 REQUIRE_SF=sf_sidecar_v7 SIDECAR=sf_sidecar_v7`).
5. **Submitted checkpoints and the parent re-scored on strict rows** (no training): `runs_e0e.txt` and `runs_e0p.txt` (`MODE=eval`, `EXPAND=1 NO_ENGINE=1` for the parent).
6. **Preservation below 2500:** `runs_e9.txt`, the `e9w_W_s*` lines (`MODE=eval EVAL_SETS=loelo_eval`). `e9_matilda` reproduces the submitted +0.02% as a pipeline check.
7. **Lc0 node-budget frontier** (no retraining; the Table-4 models are scored at new node budgets).
   - Build the inputs:
     ```
     STRICT_ONLY=1 CHUNK=50 OUT=data/lc0_frontier/in_strict50 .venv/bin/python rebuttal/lc0/build_inputs.py
     ```
   - Annotate at 800, 100 and 3,200 nodes in the `lc0.sif` container (built with `rebuttal/lc0/build.sbatch` from `rebuttal/lc0/lc0.def`):
     ```
     sbatch --export=ALL,OPENBLAS_CORETYPE=SkylakeX --cpus-per-task=14 rebuttal/lc0/run.sbatch 800,100,3200 blas 14 work/in_strict50 work/cpu
     ```
     `OPENBLAS_CORETYPE=SkylakeX` reproduced the July Lc0 output bit for bit on 159 of 160 check rows.
   - Join, score and summarize:
     ```
     sbatch rebuttal/lc0/chain.sbatch
     ```
     This joins each budget into `sf_sidecar_lc0_n<budget>` (`join_frontier.py`), runs the evaluations in `rebuttal/lc0/runs_lc0f.txt` (`lc0f_{B,C}_s*`), and writes `frontier_table.py` output.
   - The 3000+ sub-frontier (100 to 12,800 nodes on the 1,569 strict 3000+ rows) is `runs_lc0f3k.txt`.
   - `runs_lc0f1/8/x/3kx.txt` are diagnostic variants that the paper does not use.
8. **Style vectors on the final model:** spot-runner manifest `$RUN_ROOT/spot/cam_w1/manifest.jsonl`, 3 tasks (32 CPUs, 96 GB):
   ```
   MODE=style SEED=s INIT=runs/e1w_W_s<s>/base_3k.pt SIDECAR=sf_sidecar_v8 OUT_DIR=runs/cam_style_s<s> python rebuttal/train_rb.py
   ```
9. **Club vectors and k-shot.**
   - Manifest `spot/cam_w2/manifest.jsonl`, 15 tasks (16 CPUs, 64 GB):
     - Full fit: `MODE=posthoc SEED=s INIT=runs/e1w_W_s<s>/base_3k.pt STYLE_CKPT=runs/cam_style_s<s>/style.pt SIDECAR=sf_sidecar_v8 MANIFEST=lostyle_manifest.json SUPPORT=lostyle_support_m3fix QUERY=lostyle_query_m3fix K=0` (run `cam_ph_full_s<s>`).
     - Zero-initialized k-shot: the same with `SUPPORT=QUERY=lostyle_heldout_m3fix K∈{10,50,100,500}` (runs `cam_ph_k<K>_s<s>`).
   - Manifest `spot/cam_w3/manifest.jsonl`, 12 tasks: prototype-initialized k-shot, the same as the zero-initialized k-shot plus `PROTO_CKPT=runs/cam_ph_full_s<s>/spe_new.pt` (runs `cam_ph_proto_k<K>_s<s>`; the k=0 point is `eval_posthoc_init.npz`).
   - Submit with:
     ```
     uv run mp hpc spot --netid <id> submit --manifest <manifest.jsonl> --run <name> --spot-only --driver --every 300
     ```
     Run it from the manip-pipeline repo.

**Outputs:** `runs/<run>/` on the cluster. The released checkpoints have the bucket key `runs/<run>/...` (`SHA256SUMS` lists them); the attention-variant runs `e1_W_s*` are not among them (no longer available; per-row results `perrow/e1attn_s*` are released). Small copies of the style and club checkpoints were pulled to `pipeline/data/camera/ckpt/style_s{s}.pt` and `posthoc_full_s{s}.pt`. All runs are archived in `$ARCHIVE_ROOT/matilda-rebuttal/results_20261205.tar`; the personalization runs postdate that tarball and are still on scratch.

**Regenerate the paper numbers:** collect the per-row dumps (`numbers_pipeline.md`, `collect_perrow.py`), then run `make_numbers.py main control engines mechanism loelo frontier style`.

**Checks:**
- `train_rb.py` reproduces the July `base_hi` evaluation exactly under the July masks (+0.333 / +0.486% at 2500–2600 / 2600–2700).
- In `posthoc` mode, the frozen rows are restored after every step, because AdamW's decoupled weight decay would otherwise shrink them.
- Every run records `mask_sha1` and `code_sha1`.
- Pipeline smoke test: `runs_smoke.txt` (`SMOKE=3`).
