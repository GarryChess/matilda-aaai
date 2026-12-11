"""Rating-input handling probe (appendix): does Maia-3 clip high Elos, and
how does its output respond above 2600?

Package-level fact (maia3/models.py::interpolate_elo): ratings are clamped to
[0, 5000] and embedded by CONTINUOUS linear interpolation between two learned
endpoint embeddings -- no binning at inference. Our pipeline feeds exact
integer ratings, so 3000+ rows are conditioned on their true ratings.

This probe measures the learned response: for fixed positions, sweep
elo_self=elo_oppo over a grid and report the total-variation distance of the
move distribution from the 2600 reference, plus the top move and its
probability. Deterministic (fixed FENs, fixed grid, eval mode).

  .venv/bin/python eval/probe_elo_response.py

Writes data/movehead_cache/elo_response_probe.json.
"""
from __future__ import annotations
import json, sys

sys.path.insert(0, "lib")
import chess

from maia3_wrapper import Maia3Wrapper

FENS = {
    "opening": "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P1B2/2P1PN2/PP1N1PPP/R2QKB1R w KQkq - 0 7",
    "middlegame": "r2q1rk1/1b2bppp/p2ppn2/1p6/3BP3/1BN2Q2/PPP2PPP/R4RK1 w - - 4 14",
    "endgame": "8/5pk1/6p1/3R3p/4PK1P/6P1/5r2/8 w - - 3 41",
}
ELOS = [2400, 2600, 2800, 3000, 3200]
REF = 2600


def tv(a, b):
    return 0.5 * sum(abs(a.get(m, 0.0) - b.get(m, 0.0)) for m in set(a) | set(b))


w = Maia3Wrapper()
out = {"_provenance": {
    "package_fact": "maia3 interpolate_elo: clamp(elos, 0, 5000) then continuous "
                    "linear interpolation between two learned endpoint embeddings; "
                    "no inference-time binning",
    "grid": ELOS, "reference": REF}}
for name, fen in FENS.items():
    board = chess.Board(fen)
    dists = {e: w.infer(board, elo_self=e, elo_oppo=e, board_history=[]).move_probs
             for e in ELOS}
    ref = dists[REF]
    out[name] = {"fen": fen, "by_elo": {}}
    for e in ELOS:
        d = dists[e]
        top = max(d, key=d.get)
        out[name]["by_elo"][str(e)] = {"top": top, "p_top": round(max(d.values()), 3),
                                       "tv_vs_2600": round(tv(d, ref), 4)}
    print(name, json.dumps(out[name]["by_elo"]))
json.dump(out, open("data/movehead_cache/elo_response_probe.json", "w"), indent=1)
print("ELO RESPONSE PROBE DONE", flush=True)
