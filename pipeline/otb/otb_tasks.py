"""Over-the-board (OTB) test, step 5: job lists for Maia-3 featurization and depth-14 Stockfish
annotation of the OTB decision rows (paper: supplement "Over-the-board games"; numbers.json `otb`).

  feat  -> otb/lists/feat.txt: "parquet out.npz none" per shard, for rebuttal/cluster/feat_array.sbatch
           (rebuttal/featurize_fix.py, Maia-3 23M; no mask = every row)
  masks -> data/movehead_cache/otb_masks/<dir>__<stem>.npy: keep rows whose played move is in the
           model vocabulary (target >= 0), for train_rb.py MASK_DIR
  tasks -> data/sf_tasks/otb/<dir>/task_NNNNN.parquet (src='<dir>//<stem>', row, fen, cands[16], dual)
           in the format of rebuttal/cluster/build_tasks_all.py, and otb/lists/sf.txt
           ("task.parquet out.parquet" per line) for rebuttal/cluster/sf_array.sbatch
           (DEPTH=14 TIMEOUT_S=10 NO_DUAL=1: the camera-ready v8 engine features)
Dirs: data/positions/otb_<class>_<offset> -> data/movehead_cache/otb_<class>_<offset>/<dir>__<stem>.npz.
Outputs of the annotation are joined by annotate/join_sf_sidecars.py --src "data/sf_out/otb/*"
--out otb_sidecar_v8.

  python otb/otb_tasks.py feat|masks <code_root>
  python otb/otb_tasks.py tasks <code_root> [dir]    one dir (array element) or all; writes <dir>/_DONE
  python otb/otb_tasks.py list <code_root>           otb/lists/sf.txt from the finished task dirs
"""
from __future__ import annotations

import glob, os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, "lib")

mode = sys.argv[1]
CODE = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
LISTS = Path(os.environ.get("RUN_ROOT", ".") + "/otb/lists"); LISTS.mkdir(parents=True, exist_ok=True)
DIRS = sorted(p.name for p in (CODE / "data/positions").glob("otb_*_*") if p.is_dir())
ROWS_PER_TASK = 500

if mode == "feat":
    with open(LISTS / "feat.txt", "w") as fh:
        for d in DIRS:
            for pq in sorted((CODE / "data/positions" / d).glob("positions_*.parquet")):
                fh.write(f"data/positions/{d}/{pq.name} data/movehead_cache/{d}/{d}__{pq.stem}.npz none\n")
    print(open(LISTS / "feat.txt").read().count("\n"), "featurization shards")
elif mode == "masks":
    md = CODE / "data/movehead_cache/otb_masks"; md.mkdir(parents=True, exist_ok=True)
    n = k = 0
    for d in DIRS:
        for npz in sorted(glob.glob(str(CODE / f"data/movehead_cache/{d}/*.npz"))):
            t = np.load(npz)["target"]
            np.save(md / (Path(npz).stem + ".npy"), t >= 0); n += len(t); k += int((t >= 0).sum())
    print(f"masks: {k}/{n} rows kept")
elif mode == "list":
    lines = []
    for d in DIRS:
        od = CODE / "data/sf_tasks/otb" / d
        assert (od / "_DONE").exists(), f"tasks for {d} not finished"
        lines += [f"data/sf_tasks/otb/{d}/{t.name} data/sf_out/otb/{d}/{t.name}" for t in sorted(od.glob("task_*.parquet"))]
    (LISTS / "sf.txt").write_text("\n".join(lines) + "\n")
    print(len(lines), "annotation tasks")
elif mode == "tasks":
    from build_sf_tasks import cands_for
    lines = []
    for d in ([sys.argv[3]] if len(sys.argv) > 3 else DIRS):
        od = CODE / "data/sf_tasks/otb" / d; od.mkdir(parents=True, exist_ok=True)
        if (od / "_DONE").exists():
            continue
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
        (od / "_DONE").write_text(f"{part}\n")
        print(d, part, "tasks", flush=True)
