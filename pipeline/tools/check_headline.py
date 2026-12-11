"""Archive-level verification: assert every headline number in the paper
against the result artifacts shipped in this archive. Needs only the
Python standard library. Run from the archive root:

  python3 tools/check_headline.py

Full re-evaluation (recomputing these artifacts from the featurized
caches) requires the data release described in REPRODUCE.md.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAIL = 0


def j(path):
    return json.load(open(os.path.join(ROOT, path)))


def check(name, got, want, nd=2):
    global FAIL
    ok = round(got, nd) == want
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}: artifact {round(got, nd)} vs paper {want}")


be = j("data/movehead_cache/band_eval_elite.json")
check("chess +21.9% NLL at 3000+ (Table 2)", be["3000-4000"]["base_vs_m3_pct"], 21.91)
check("chess +11.9% at 2900-3000", be["2900-3000"]["base_vs_m3_pct"], 11.95)
check("chess +4.3% at 2800-2900", be["2800-2900"]["base_vs_m3_pct"], 4.26)
check("abstract blitz NLL 18.5%", be["3000-4000_blitz"]["base_vs_m3_pct"], 18.47)
check("abstract top-1 60.1% (Maia-3, blitz 3000+)", 100 * be["3000-4000_blitz"]["top1_m3"], 60.1, 1)
check("abstract top-1 66.1% (Matilda, blitz 3000+)", 100 * be["3000-4000_blitz"]["top1_base"], 66.1, 1)

et = j("data/movehead_cache/engine_twins.json")
check("engine marginal +9.6 at 3000+ (Stockfish, Table 4)", et["3000-4000"]["sf_marginal"], 9.6, 1)
check("engine marginal +6.6 at 3000+ (Lc0, Table 4)", et["3000-4000"]["lc0_marginal"], 6.6, 1)

ed = j("data/movehead_cache/engine_decomp.json")["2800-4000"]["cp>=100"]
check("decomposition +41% on refuted-agreement rows", ed["agree_refuted"]["marginal_pct"], 41.32)

ci = j("data/movehead_cache/cis_elite.json")
check("identity +0.41% overall", ci["main"]["2500-4000"]["identity"]["point"], 0.41)

for era, want, want_ci in (("rerank_pro", 2.22, [1.56, 2.91]), ("rerank_pro_pre", 1.82, [1.17, 2.45])):
    m = j(f"go_pipeline/data/{era}/eval/metrics.json")["engine_marginal"]["pro"]
    check(f"Go search marginal ({era})", m["marginal"], want)
    lo, hi = (round(x, 2) for x in m["marginal_ci"])
    ok = [lo, hi] == want_ci
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  Go CI ({era}): [{lo}, {hi}] vs {want_ci}")
for band, want in (("mid", -0.12), ("claim", 0.04)):
    m = j("go_pipeline/data/rerank/eval/metrics.json")["engine_marginal"][band]
    check(f"Go amateur marginal ~0 ({band})", m["marginal"], want)

print("\nRESULT:", "ALL PASS" if not FAIL else f"{FAIL} FAILURES")
sys.exit(1 if FAIL else 0)
