"""Agreement of chunk outputs (a re-run) with an existing sidecar (default: July sf_sidecar_lc0).
Per row: same scored set, identical cp vector, identical rank vector, same top-ranked move;
per scored candidate: |dcp| quantiles. Restrict to strict rows with STRICT=1.

  python rebuttal/lc0/compare.py OUT_CHUNK_DIR [IN_DIR] [sidecar]
"""
import glob, os, sys
import numpy as np, pandas as pd

SRC = sys.argv[1]; IN = sys.argv[2] if len(sys.argv) > 2 else None
SC = sys.argv[3] if len(sys.argv) > 3 else "sf_sidecar_lc0"
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{SRC}/chunk_*.parquet"))], ignore_index=True)
if IN and os.environ.get("STRICT") == "1":
    s = pd.concat([pd.read_parquet(f, columns=["src", "row", "strict"]) for f in sorted(glob.glob(f"{IN}/chunk_*.parquet"))])
    d = d.merge(s, on=["src", "row"]); d = d[d.strict]
cp_n = np.stack(d.cp.values); rk_n = np.stack(d.sf_rank.values)
cp_o = np.empty_like(cp_n); rk_o = np.empty_like(rk_n); val = np.empty(len(d), bool)
for src, g in d.groupby("src"):
    sd, stem = src.split("//")
    z = np.load(f"data/movehead_cache/{SC}/{sd}__{stem}.npz")
    cp_o[g.index] = z["sf_cp"][g.row.values]; rk_o[g.index] = z["sf_rank"][g.row.values]; val[g.index] = z["sf_valid"][g.row.values] == 1
cp_n, rk_n, cp_o, rk_o = cp_n[val], rk_n[val], cp_o[val], rk_o[val]
sn, so = cp_n > -32001, cp_o > -32001
both = sn & so
dcp = np.abs(cp_n - cp_o)[both]
top = lambda rk: np.argmax(rk == 1, 1)
print(f"rows {val.sum()} (of {len(d)} re-run, {(~val).sum()} not in {SC})")
print(f"same scored set {np.mean((sn == so).all(1)):.4f} | identical cp vector {np.mean(((cp_n == cp_o) | ~both).all(1) & (sn == so).all(1)):.4f}"
      f" | identical ranks {np.mean((rk_n == rk_o).all(1)):.4f} | same rank-1 move {np.mean(top(rk_n) == top(rk_o)):.4f}")
print(f"|dcp| per scored cand: exact {np.mean(dcp == 0):.4f}, median {np.median(dcp):.0f}, p90 {np.quantile(dcp, .9):.0f}, "
      f"p99 {np.quantile(dcp, .99):.0f}, mean {dcp.mean():.1f}")
if "sec" in d:
    print(f"s/pos/proc mean {d.sec.mean():.3f}, depth mean {d.depth_reached.mean():.2f}")
