"""Famous-players appendix: depth-21 Stockfish 17.1 task files for the champions' LATER-half fast
decisions (offset 0), for the "Matilda + depth 21 + style" row (the depth-aware model, scored on the
later half where the personal vectors are evaluated). Same candidates and search as the depth-14 tasks
(the prior's top 16 via root_moves, multipv 16); run with DEPTH=21 TIMEOUT_S=30 (the depth-21
protocol of the depth-aware track), then joined by annotate/join_sf_sidecars.py
--src "data/sf_out/fm_d21/*" --out fm_sidecar_d21.

  python famous/fm_d21_tasks.py        (from code/ on the cluster) -> $RUN_ROOT/famous/lists/sf_d21.txt
"""
import glob, os
from pathlib import Path

import pandas as pd

R = Path(os.environ["RUN_ROOT"]); D = "fm_fast_0"
lines = []
for t in sorted(glob.glob(f"data/sf_tasks/fm/{D}/task_*.parquet")):
    x = pd.read_parquet(t)
    keep = []
    for (src, rows) in x.groupby("src").row:
        stem = src.split("//")[1]
        half = pd.read_parquet(f"data/positions/{D}/{stem}.parquet", columns=["half"]).half.values
        keep.append(x[(x.src == src) & (half[x.row.clip(upper=len(half) - 1)] == "late")])
    y = pd.concat(keep)
    if len(y):
        out = Path(f"data/sf_tasks/fm_d21/{D}/{Path(t).name}"); out.parent.mkdir(parents=True, exist_ok=True)
        y.to_parquet(out, index=False)
        lines.append(f"{out} data/sf_out/fm_d21/{D}/{Path(t).name}")
(R / "famous" / "lists" / "sf_d21.txt").write_text("\n".join(lines) + "\n")
print(len(lines), "tasks,", sum(len(pd.read_parquet(l.split()[0])) for l in lines), "late-half fast decisions")
