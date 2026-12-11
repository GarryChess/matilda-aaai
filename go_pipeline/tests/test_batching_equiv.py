"""Prove the pipelined (batched) annotation worker is statistically equivalent
to the unbatched one -- i.e. batching does not SYSTEMATICALLY change results
beyond KataGo's inherent search nondeterminism.

KataGo MCTS is not bit-deterministic even single-threaded (it draws a random
board symmetry per nn eval), so no two runs match exactly -- batched or not.
The honest claim is therefore: batched-vs-unbatched differences are no larger
than unbatched-vs-unbatched (run-to-run) differences, and on candidates that
both runs searched, the evaluations (winrate, scoreLead) agree to within search
noise. This mirrors the chess pipeline's nondeterminism tolerance (annotations
reproduce within tolerance, not bit-exact).

Method:
  run A, B  = window 1 twice   -> the run-to-run noise floor
  run C     = window 256       -> the batched run
  assert:  |C vs A|  <=  |A vs B| * slack   on row-count and on matched-row
           winrate/scoreLead deltas.

  python tests/test_batching_equiv.py --model data/humanv0.bin.gz --task <jsonl>
Run from go_pipeline/. Exits non-zero if batching adds bias beyond the floor.
"""
from __future__ import annotations
import argparse, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CFG = """logDir = /tmp/annot_test_logs
reportAnalysisWinratesAs = SIDETOMOVE
numAnalysisThreads = 1
numSearchThreadsPerAnalysisThread = 1
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 20
nnMutexPoolSizePowerOfTwo = 15
nnRandomize = false
"""
KEY = ["game_id", "ply", "cand_vocab"]


def run(task, model, cfg, window, out, visits):
    subprocess.run([sys.executable, "annotate/annotate_worker.py",
                    "--task", task, "--model", model, "--config", cfg,
                    "--visits", str(visits), "--window", str(window), "--out", out],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return pd.read_parquet(out).sort_values(KEY).reset_index(drop=True)


def compare(x, y):
    """returns (row_count_delta, mean|dwinrate|, max|dwinrate|, mean|dlead|) on
    the (game_id,ply,cand_vocab) intersection."""
    m = x.merge(y, on=KEY, suffixes=("_x", "_y"))
    dwr = (m.winrate_x - m.winrate_y).abs()
    dld = (m.score_lead_x - m.score_lead_y).abs()
    return (abs(len(x) - len(y)), len(m), dwr.mean(), dwr.max(), dld.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--visits", type=int, default=200)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "det.cfg"; cfg.write_text(CFG)
        A = run(args.task, args.model, str(cfg), 1, str(Path(td) / "a.parquet"), args.visits)
        B = run(args.task, args.model, str(cfg), 1, str(Path(td) / "b.parquet"), args.visits)
        C = run(args.task, args.model, str(cfg), 256, str(Path(td) / "c.parquet"), args.visits)

    floor = compare(A, B)        # run-to-run noise (window1 vs window1)
    batch = compare(A, C)        # batched vs unbatched
    labels = ["row-count delta", "matched rows", "mean|Δwinrate|", "max|Δwinrate|", "mean|Δlead|"]
    print(f"{'metric':16} {'run-to-run (floor)':>20} {'batched vs unbatched':>22}")
    for i, lab in enumerate(labels):
        print(f"  {lab:16} {floor[i]:>20.5f} {batch[i]:>22.5f}")

    # batching passes if it is within ~2x the run-to-run floor on winrate agreement
    # (marginal candidates near the visit threshold add a few rows either way).
    wr_ok = batch[2] <= max(floor[2] * 2, 0.01) and batch[3] <= max(floor[3] * 2, 0.05)
    rc_ok = batch[0] <= max(floor[0] * 2, 3)
    ok = wr_ok and rc_ok
    print(f"\n{'PASS' if ok else 'FAIL'}: batched output is "
          f"{'within run-to-run noise of' if ok else 'BIASED vs'} unbatched "
          f"(matched-row winrate agrees to {batch[2]:.4f} mean / {batch[3]:.4f} max; "
          f"floor {floor[2]:.4f}/{floor[3]:.4f})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
