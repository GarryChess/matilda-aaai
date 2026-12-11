"""Famous-players appendix: job lists for the champions' decision rows (data/positions/fm_<type>_<off>),
following otb/otb_tasks.py exactly (paper: arXiv appendix "Ten champions"; numbers.json `famous`).

  feat   -> famous/lists/feat.txt   Maia-3 23M featurization, rebuttal/featurize_fix.py via
                                     rebuttal/cluster/feat_array.sbatch ("parquet out.npz none")
  feat79 -> famous/lists/feat79.txt Maia-3 79M featurization, rebuttal/m79/featurize_m79.py
                                     (outputs data/movehead_cache/m79_<dir>/...)
  masks  -> data/movehead_cache/fm_masks/<dir>__<stem>.npy (played move in the model vocabulary)
  tasks  -> data/sf_tasks/fm/<dir>/task_NNNNN.parquet + famous/lists/sf.txt for famous/fm_sf.sbatch
            (Stockfish 17.1 depth 14 / 10 s on the 16 candidates; joined into fm_sidecar_v8 by
            annotate/join_sf_sidecars.py --src "data/sf_out/fm/*" --out fm_sidecar_v8)

  python famous/fm_tasks.py feat|feat79|masks|tasks       (from code/ on the cluster)
"""
from __future__ import annotations

import glob, os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, "lib")
mode = sys.argv[1]
CODE = Path(".")
LISTS = Path(os.environ["RUN_ROOT"]) / "famous" / "lists"; LISTS.mkdir(parents=True, exist_ok=True)
DIRS = sorted(p.name for p in (CODE / "data/positions").glob("fm_*_*") if p.is_dir())
ROWS_PER_TASK = 500

if mode in ("feat", "feat79"):
    pre = "" if mode == "feat" else "m79_"
    with open(LISTS / f"{mode}.txt", "w") as fh:
        for d in DIRS:
            for pq in sorted((CODE / "data/positions" / d).glob("positions_*.parquet")):
                fh.write(f"data/positions/{d}/{pq.name} data/movehead_cache/{pre}{d}/{pre}{d}__{pq.stem}.npz none\n")
    print(open(LISTS / f"{mode}.txt").read().count("\n"), "featurization shards")
elif mode == "masks":
    md = CODE / "data/movehead_cache/fm_masks"; md.mkdir(parents=True, exist_ok=True)
    n = k = 0
    for d in DIRS:
        for npz in sorted(glob.glob(str(CODE / f"data/movehead_cache/{d}/*.npz"))):
            t = np.load(npz)["target"]
            np.save(md / (Path(npz).stem + ".npy"), t >= 0); n += len(t); k += int((t >= 0).sum())
    print(f"masks: {k}/{n} rows kept")
elif mode == "tasks":
    from build_sf_tasks import cands_for
    lines = []
    for d in DIRS:
        od = CODE / "data/sf_tasks/fm" / d; od.mkdir(parents=True, exist_ok=True)
        buf, part = [], 0
        for npz in sorted(glob.glob(str(CODE / f"data/movehead_cache/{d}/*.npz"))):
            stem = npz.split("__")[-1].replace(".npz", "")
            z = np.load(npz)
            fen = pd.read_parquet(CODE / f"data/positions/{d}/{stem}.parquet", columns=["fen"]).fen.values
            assert len(fen) == len(z["target"]), npz
            for i in range(len(fen)):
                if z["target"][i] < 0:
                    continue
                buf.append({"src": f"{d}//{stem}", "row": i, "fen": fen[i],
                            "cands": cands_for(i, z["cand_idx"], z["cand_valid"], fen[i].split()[1] == "w"), "dual": False})
                if len(buf) == ROWS_PER_TASK:
                    pd.DataFrame(buf).to_parquet(od / f"task_{part:05d}.parquet", index=False); buf, part = [], part + 1
        if buf:
            pd.DataFrame(buf).to_parquet(od / f"task_{part:05d}.parquet", index=False); part += 1
        lines += [f"data/sf_tasks/fm/{d}/task_{k:05d}.parquet data/sf_out/fm/{d}/task_{k:05d}.parquet" for k in range(part)]
    (LISTS / "sf.txt").write_text("\n".join(lines) + "\n")
    print(len(lines), "annotation tasks")
