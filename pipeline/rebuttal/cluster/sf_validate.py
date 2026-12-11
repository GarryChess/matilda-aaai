"""Compare a re-annotation of an existing task file against the July output.
Exact cp agreement on rows before the first dual-depth row (the dual search is
time-capped, so hash state after it is machine-dependent); rank/cp agreement after.

  python rebuttal/cluster/sf_validate.py <july_out.parquet> <new_out.parquet>
"""
import sys
import numpy as np, pandas as pd

a = pd.read_parquet(sys.argv[1]); b = pd.read_parquet(sys.argv[2])
a = a.iloc[:len(b)]
assert (a.row.values == b.row.values).all()
first_dual = next((i for i, d in enumerate(a.depth_reached_dual.values) if d), len(a))
cpa, cpb = np.stack(a.cp.values), np.stack(b.cp.values)
rka, rkb = np.stack(a.sf_rank.values), np.stack(b.sf_rank.values)
ok = (cpa > -32001) & (cpb > -32001)
pre = slice(0, first_dual)
print(f"rows {len(b)}; first dual row {first_dual}")
print(f"exact cp rows before first dual: {(cpa[pre] == cpb[pre]).all(1).mean():.3f}")
print(f"exact cp rows overall:           {(cpa == cpb).all(1).mean():.3f}")
print(f"same SF-best move:               {((rka == 1) == (rkb == 1)).all(1).mean():.3f}")
print(f"median |cp diff| (scored):       {np.median(np.abs(cpa[ok] - cpb[ok])):.1f}")
print(f"cp corr (|cp|<1000):             {np.corrcoef(cpa[ok & (abs(cpa) < 1000)], cpb[ok & (abs(cpa) < 1000)])[0, 1]:.4f}")
