"""Famous-players appendix, Matilda on the Maia-3 79M prior: engine inputs for the champions' decisions
on 79M's own top-16 candidates, following rebuttal/m79/build_tasks_m79.py and join_m79.py exactly
(the protocol the m79_W runs were trained and evaluated with).

  tasks -> data/sf_tasks/fm79/<dir>/task_NNNNN.parquet + famous/lists/sf79.txt for famous/fm_sf.sbatch
           (Stockfish 17.1 depth 14 / 10 s, searchmoves over the 16 79M candidates, multipv 16).
           A decision whose 79M top-16 set equals the 23M set that fm_sidecar_v8 annotated reuses that
           annotation (same search over the same moves); every other decision is searched afresh.
           Overlap counts -> famous/fm79_overlap.json.
  masks -> data/movehead_cache/fm_masks79/m79_<dir>__<stem>.npy (played move in the vocabulary)
  join  -> data/movehead_cache/fm_sidecar_m79/m79_<dir>__<stem>.npz (v8 sidecar format, 79M slot order)

Only the offset-0 fast and classical decisions (the table's rows) are covered.
  python famous/fm79_tasks.py tasks|masks|join        (from code/ on the cluster)
"""
from __future__ import annotations

import glob, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, "lib")
mode = sys.argv[1]
R = Path(os.environ["RUN_ROOT"])
LISTS = R / "famous" / "lists"; LISTS.mkdir(parents=True, exist_ok=True)
DIRS = ["fm_fast_0", "fm_classical_0"]
ROWS_PER_TASK = 500
C = "data/movehead_cache"


def shards(d):
    for f79 in sorted(glob.glob(f"{C}/m79_{d}/*.npz")):
        stem = f79.split("__")[-1][:-4]
        yield f79, f"{C}/{d}/{d}__{stem}.npz", f"{C}/fm_sidecar_v8/{d}__{stem}.npz", stem


def sets(z79, z23):
    s79 = np.where(z79["cand_valid"] > 0, z79["cand_idx"], -1)
    s23 = np.where(z23["cand_valid"] > 0, z23["cand_idx"], -1)
    return s79, s23, (np.sort(s79, 1) == np.sort(s23, 1)).all(1)


if mode == "tasks":
    from build_sf_tasks import cands_for
    lines, summ = [], {}
    for d in DIRS:
        od = Path("data/sf_tasks/fm79") / d; od.mkdir(parents=True, exist_ok=True)
        buf, part = [], 0
        st = dict(rows=0, reused=0, task_rows=0, cand_overlap=0, cands=0)
        for f79, f23, sc, stem in shards(d):
            z79, z23 = np.load(f79), np.load(f23)
            assert (z79["target"] == z23["target"]).all(), f79
            keep = z79["target"] >= 0
            v8 = np.load(sc)["sf_valid"].astype(bool) if os.path.exists(sc) else np.zeros(len(keep), bool)
            s79, s23, same = sets(z79, z23)
            same &= v8
            st["rows"] += int(keep.sum()); st["reused"] += int((keep & same).sum())
            for i in np.nonzero(keep)[0]:  # per-candidate overlap, reported only
                a = set(s79[i][s79[i] >= 0].tolist()); st["cands"] += len(a)
                st["cand_overlap"] += len(a & set(s23[i][s23[i] >= 0].tolist())) if v8[i] else 0
            task = keep & ~same
            if not task.any():
                continue
            fen = pd.read_parquet(f"data/positions/{d}/{stem}.parquet", columns=["fen"]).fen.values
            assert len(fen) == len(keep), f79
            for i in np.nonzero(task)[0]:
                buf.append({"src": f"m79_{d}//{stem}", "row": int(i), "fen": fen[i],
                            "cands": cands_for(i, z79["cand_idx"], z79["cand_valid"], fen[i].split()[1] == "w"), "dual": False})
                st["task_rows"] += 1
                if len(buf) == ROWS_PER_TASK:
                    pd.DataFrame(buf).to_parquet(od / f"task_{part:05d}.parquet", index=False); buf, part = [], part + 1
        if buf:
            pd.DataFrame(buf).to_parquet(od / f"task_{part:05d}.parquet", index=False); part += 1
        lines += [f"data/sf_tasks/fm79/{d}/task_{k:05d}.parquet data/sf_out/fm79/{d}/task_{k:05d}.parquet" for k in range(part)]
        st["share_identical_sets"] = round(st["reused"] / max(st["rows"], 1), 4)
        st["share_candidates_annotated_23m"] = round(st["cand_overlap"] / max(st["cands"], 1), 4)
        st["task_files"] = part
        summ[d] = st
        print(d, json.dumps(st), flush=True)
    (LISTS / "sf79.txt").write_text("\n".join(lines) + "\n")
    json.dump(summ, open(R / "famous" / "fm79_overlap.json", "w"), indent=1)
    print(len(lines), "annotation tasks")
elif mode == "masks":
    md = Path(f"{C}/fm_masks79"); md.mkdir(parents=True, exist_ok=True)
    n = k = 0
    for d in DIRS:
        for f79, *_ in shards(d):
            t = np.load(f79)["target"]
            np.save(md / (Path(f79).stem + ".npy"), t >= 0); n += len(t); k += int((t >= 0).sum())
    print(f"masks: {k}/{n} rows kept")
elif mode == "join":
    out = Path(f"{C}/fm_sidecar_m79"); out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for d in DIRS:
        outs = [t.replace("/sf_tasks/", "/sf_out/") for t in sorted(glob.glob(f"data/sf_tasks/fm79/{d}/task_*.parquet"))]
        missing = [o for o in outs if not os.path.exists(o)]
        assert not missing, f"{d}: {len(missing)} task outputs missing"
        new = {}
        if outs:
            df = pd.concat([pd.read_parquet(o, columns=["src", "row", "cp", "sf_rank", "depth_reached"]) for o in outs])
            new = {s.split("//")[1]: g for s, g in df.groupby("src", sort=False)}
        r = dict(shards=0, reused=0, new=0, rows=0)
        for f79, f23, sc, stem in shards(d):
            z79, z23 = np.load(f79), np.load(f23); n = len(z79["target"])
            cp = np.full((n, 16), -32001, np.int32); rk = np.zeros((n, 16), np.int8)
            dep = np.zeros(n, np.int16); val = np.zeros(n, np.int8)
            if os.path.exists(sc):
                v = np.load(sc)
                s79, s23, same = sets(z79, z23)
                same &= v["sf_valid"].astype(bool)
                for i in np.nonzero(same)[0]:
                    pos = {int(m): j for j, m in enumerate(s23[i]) if m >= 0}
                    for j, m in enumerate(s79[i]):
                        if m >= 0:
                            cp[i, j] = v["sf_cp"][i, pos[int(m)]]; rk[i, j] = v["sf_rank"][i, pos[int(m)]]
                    dep[i] = v["sf_depth"][i]; val[i] = 1
                r["reused"] += int(same.sum())
            if stem in new:
                g = new[stem]; rows = g.row.values
                assert not val[rows].any(), f"{f79}: task row also reused"
                cp[rows] = np.stack(g.cp.values).astype(np.int32); rk[rows] = np.stack(g.sf_rank.values).astype(np.int8)
                dep[rows] = g.depth_reached.values.astype(np.int16); val[rows] = 1
                r["new"] += len(g)
            keep = z79["target"] >= 0
            assert val[keep].all(), f"{f79}: {int((~val[keep].astype(bool)).sum())} decisions without annotation"
            base = Path(f79).name
            np.savez_compressed(out / f"{base}.part.npz", sf_cp=cp, sf_rank=rk, sf_depth=dep, sf_valid=val)
            os.replace(out / f"{base}.part.npz", out / base)
            r["shards"] += 1; r["rows"] += int(keep.sum())
        rep[d] = r
        print(d, r, flush=True)
    json.dump(rep, open(R / "famous" / "fm79_join.json", "w"), indent=1)
