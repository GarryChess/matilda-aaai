"""Inject a `description` block into every dataset manifest: what the data is,
its lineage (what produced it, from what), which experiments consume it, and
how it relates to the other datasets. Idempotent — re-running refreshes the
descriptions and touches nothing else.

  .venv/bin/python tools/annotate_manifests.py
"""
from __future__ import annotations
import json
from pathlib import Path

D = {
# ---- selection/split manifests (data/positions) ----
"data/positions/style_players_tc.json": (
    "Player manifest of the 2500+ pool: pid, mean rating, and train/heldout split for every "
    "selected player. LINEAGE: extract/extract_style_players.py over 12 months (2025-06..2026-05, "
    "both players >=2500) -> extract/select_style_players_tc.py (>=600 decisions, holdout seed 7, "
    "cap 1500/player) -> splits style_support_tc/style_query_tc/style_heldout_tc + base_extra. "
    "EXPERIMENTS: Base + style-token training; T1 main bands; every eval keyed by pid starts here. "
    "RELATION: root of the pid space -- hi2800/hi3k/lostyle manifests chain their pids after it."),
"data/positions/hi2800_manifest.json": (
    "GM tranche manifest (mover >=2800, cap 3000/player/mo): rows per split, per-player support "
    "counts, pid extensions. LINEAGE: extract_style_players.py --mover-min-elo 2800 -> "
    "process_hi2800.py (dedupe vs ALL existing eval splits; temporal 85/15; pids chain from "
    "style_players_tc). EXPERIMENTS: Base training (support), T1 GM bands (query), wave-3a/3b "
    "SF annotation targets, style-token GM identity. RELATION: extends the 2500+ pool upward; "
    "hi3k chains after it."),
"data/positions/hi3k_manifest.json": (
    "Elite tranche manifest (mover >=3000, cap 6000/player/mo, 24 months): the 532-player top of "
    "the pyramid. LINEAGE: extract_style_players.py --mover-min-elo 3000 -> process_hi3k.py "
    "(dedupe incl. hi2800; pids chain style->hi2800->hi3k). EXPERIMENTS: Elite (base_3k) "
    "warm-start training + its eval (T7); wave-5 SF annotation. RELATION: deepest rating tranche; "
    "replay mix during Elite training comes from the pool + GM tranche."),
"data/positions/lostyle_manifest.json": (
    "Club-range style manifest (mover 1000-2500): pid, median Elo, band, split, rows for 4,038 "
    "train + heldout players. LINEAGE: extract_style_players.py --player-hash-mod 500 (stable "
    "crc32 username sampling for full per-player depth) -> select_lostyle_players.py (SALTED 10% "
    "holdout hash -- see REPRODUCE §2; pids chain after hi3k). EXPERIMENTS: identity-vs-Elo curve "
    "(T5) via post-hoc embedding fits on frozen Base+style-space; k-shot new-player curve (T5b) "
    "on its heldout. RELATION: extends personalization below the 2500+ pool; no SF annotation by design."),
# ---- SF/engine annotation task manifests (data/sf_tasks) ----
"data/sf_tasks/wave1/manifest.json": (
    "Cloud Run annotation tasks, wave 1: first pass over all 2800+ rows of the main pool "
    "(style_support/query/heldout + early base_extra shards) at SF depth 14/10s, multipv=16, "
    "searchmoves=Maia-3 top-16; every 12th row dual-annotated at d21/30s (the depth receipt, "
    "analyzed in eval/eval_dual_depth.py -> tab:dualdepth). LINEAGE: annotate/build_sf_tasks.py "
    "over featurized npz + row-identical parquets. EXPERIMENTS: SF features for Base + the ±SF "
    "twins (T6). RELATION: wave2 covers shards featurized after this wave (exclude-manifest chain)."),
"data/sf_tasks/wave2/manifest.json": (
    "Wave 2: completion pass -- 2800+ rows of main-pool shards featurized AFTER wave 1 "
    "(built with --exclude-manifest wave1). Same engine settings as wave 1. Together waves 1+2 = "
    "all 853,573 2800+ rows of the main pool = the twin-gate subset. EXPERIMENTS: Base, twins (T6)."),
"data/sf_tasks/wave3a_eval/manifest.json": (
    "Wave 3a: GM EVAL annotation -- hi2800_query + hi2800_heldout (1,321,210 rows). Same engine "
    "settings. EXPERIMENTS: T1 GM-band eval with SF features at eval time; ran before 3b so eval "
    "was SF-complete first. RELATION: support-side counterpart is wave 3b."),
"data/sf_tasks/wave3b_support/manifest.json": (
    "Wave 3b: GM SUPPORT annotation -- hi2800_support (4,545,358 rows), closing the train/eval "
    "SF asymmetry. EXPERIMENTS: the Base retrain that moved GM bands +8.2/21.4/25.6 -> "
    "+9.2/23.8/28.6 (the SF-coverage ablation, T4; pre-3b checkpoints preserved as *_pre3b)."),
"data/sf_tasks/wave4_rapid/manifest.json": (
    "Wave 4: all 2500+ RAPID rows of the main pool (992,337; --rapid-only, no dual). Rapid is "
    "out of Maia-3's domain; these features power the rapid capability-extension column "
    "(tab:blitzonly). EXPERIMENTS: Base training (rapid x4 oversample)."),
"data/sf_tasks/wave5_hi3k/manifest.json": (
    "Wave 5: full elite tranche (hi3k support+query+heldout, 2,570,291 rows >=2800 across 516 "
    "shards). EXPERIMENTS: Elite (base_3k) training + T7 eval. RELATION: last Stockfish wave; "
    "completes 10.28M annotated rows."),
"data/sf_tasks/wave6_lc0/manifest.json": (
    "Wave 6: ENGINE-FAMILY robustness -- the exact twin-gate subset (853,573 2800+ main-pool "
    "rows, = waves 1+2 coverage) re-annotated with Lc0 (MCTS + policy net; fixed 800 nodes, "
    "pinned net; annotate/Dockerfile.lc0_annotate) instead of Stockfish. EXPERIMENTS: third "
    "seed-paired twin -> tab:engines (does Dimension 1 depend on how the engine thinks?). "
    "RELATION: outputs go to data/engine_lc0/ and join into sf_sidecar_lc0 -- NEVER into "
    "sf_sidecar (keeps SF features pristine)."),
}

for path, desc in D.items():
    p = Path(path)
    if not p.exists():
        print(f"SKIP (missing): {path}")
        continue
    m = json.load(open(p))
    m = {"description": desc, **{k: v for k, v in m.items() if k != "description"}}
    json.dump(m, open(p, "w"), indent=1)
    print(f"annotated: {path}")

print("\nNOTE: data/positions/loelo_{train,eval}_manifest.txt are plain shard lists "
      "(featurizer --manifest inputs), not JSON; their description lives in "
      "data_samples/ and REPRODUCE §1.")
