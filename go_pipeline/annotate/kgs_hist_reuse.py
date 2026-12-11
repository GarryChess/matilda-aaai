"""Rebuild the KGS (claim = 7d+, mid = 5-6d) search annotation for the
HISTORY-AWARE human prior (data/feat_hist/<band>_<split>_p0), reusing the old
search wherever it is still the search the new protocol would run.

Why reuse is only per POSITION here (unlike annotate/hist_reuse.py for pros):
the KGS annotation (annotate_worker.py) is ONE 100-visit search per position
whose root is restricted to the human prior's top-24 (allowMoves, untilDepth 1);
visits, visit_share, search_order and lead_loss are all set-dependent, and an
added/removed allowed move can change where the 100 visits go. The search's own
policy is the b10 net's, so the human prior enters ONLY through the allowed set:
a position whose new top-24 SET equals the old task's allowMoves set would get
the identical query, and its old result is reused verbatim. Every other position
is re-searched with the new top-24 (same net, visits, per-search config).

  plan   python annotate/kgs_hist_reuse.py plan
         -> data/annotate_hist/tasks/<band>/task_NNNN.jsonl (changed-set positions only)
            + data/annotate_hist/tasks_manifest.json (+ reuse counts)
  (annotate with annotate/annotate_worker.py --task-dir ... --out-dir data/annotate_hist/out/<band>)
  merge  python annotate/kgs_hist_reuse.py merge
         -> data/annotate_hist/annotation_<band>.parquet (old rows for reused positions
            + new rows; `reused` column) + merge_info.json
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, ".")
from annotate.make_tasks import load_full, vocab_to_gtp

K = 24
BANDS = ("claim", "mid")
SPLITS = ("eval", "train")
OLD = Path("data/annotate"); NEW = Path("data/annotate_hist"); FEAT = "data/feat_hist"
FULL_GLOB = "data/positions/kgs20*"


def new_topk(band):
    """(game_id, ply) -> top-24 GTP list, exactly as make_tasks.candidate_sets_from_feat."""
    out = {}
    for split in SPLITS:
        for f in sorted(glob.glob(f"{FEAT}/{band}_{split}_p0/positions_*.npz")):
            d = np.load(f, allow_pickle=False)
            topk = np.argsort(-d["policy"].astype(np.float32), 1)[:, :K]
            for g, p, row in zip(d["game_id"], d["ply"], topk):
                out[(str(g), int(p))] = [vocab_to_gtp(int(i)) for i in row]
    return out


def old_sets(band):
    """(game_id, ply) -> frozenset(allowMoves) actually searched in the old run."""
    out = {}
    for t in sorted(glob.glob(f"{OLD}/tasks/{band}/task_*.jsonl")):
        for line in open(t):
            if line.strip():
                g = json.loads(line)
                for p in g["positions"]:
                    out[(str(g["game_id"]), int(p["ply"]))] = frozenset(p["candidates"])
    return out


def cmd_plan(args):
    import glob as _g
    full = [d for d in _g.glob(FULL_GLOB)]
    moves, komi = load_full(full)
    man = {"bands": {}, "k": K, "games_per_task": args.games_per_task, "visits": 100}
    for band in BANDS:
        new, old = new_topk(band), old_sets(band)
        same = {k for k, c in new.items() if old.get(k) == frozenset(c)}
        ov = np.array([len(frozenset(c) & old.get(k, frozenset())) for k, c in new.items()])
        todo = {k: c for k, c in new.items() if k not in same}
        by_game = {}
        for (g, p), c in todo.items():
            by_game.setdefault(g, []).append((p, c))
        games = [g for g in sorted(by_game) if g in moves]
        td = NEW / "tasks" / band; td.mkdir(parents=True, exist_ok=True)
        if _g.glob(f"{td}/task_*.jsonl"):
            raise SystemExit(f"tasks already exist in {td}; delete to re-plan")
        nt = 0
        for i in range(0, len(games), args.games_per_task):
            with open(td / f"task_{nt:04d}.jsonl", "w") as fh:
                for g in games[i:i + args.games_per_task]:
                    pos = [{"ply": p, "candidates": c} for p, c in sorted(by_game[g])]
                    fh.write(json.dumps({"game_id": g, "komi": komi[g], "moves": moves[g], "positions": pos}) + "\n")
            nt += 1
        st = {"positions_new_feat": len(new), "positions_old_tasks": len(old),
              "positions_not_in_old": len(set(new) - set(old)),
              "positions_reused_same_set": len(same), "positions_to_search": len(todo),
              "frac_to_search": round(len(todo) / max(len(new), 1), 4),
              "top24_overlap_mean": round(float(ov.mean()), 3),
              "top24_overlap_p5_p50": [float(np.percentile(ov, 5)), float(np.percentile(ov, 50))],
              "n_games": len(games), "n_tasks": nt}
        man["bands"][band] = st
        print(band, json.dumps(st), flush=True)
    NEW.mkdir(parents=True, exist_ok=True)
    json.dump(man, open(NEW / "tasks_manifest.json", "w"), indent=1)


def cmd_merge(args):
    man = json.load(open(NEW / "tasks_manifest.json"))
    info = {}
    for band in BANDS:
        nt = man["bands"][band]["n_tasks"]
        shards = sorted(glob.glob(f"{NEW}/out/{band}/task_*.parquet"))
        if len(shards) != nt:
            raise SystemExit(f"{band}: {len(shards)}/{nt} shards present; finish annotation first")
        fresh = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
        fresh["game_id"] = fresh.game_id.astype(str); fresh["reused"] = False
        new, old = new_topk(band), old_sets(band)
        same = {k for k, c in new.items() if old.get(k) == frozenset(c)}
        oa = pd.read_parquet(OLD / f"annotation_{band}.parquet"); oa["game_id"] = oa.game_id.astype(str)
        keep = pd.MultiIndex.from_frame(oa[["game_id", "ply"]].astype({"ply": int})).isin(list(same))
        oa = oa[keep].copy(); oa["reused"] = True
        fk = set(zip(fresh.game_id, fresh.ply.astype(int)))
        assert not (fk & same), "a reused position was also re-searched"
        df = pd.concat([oa, fresh[oa.columns]], ignore_index=True)
        # every annotated candidate must be in the NEW top-24 of its position
        cand_ok = np.array([vocab_to_gtp(int(c)) in set(new[(g, int(p))])
                            for g, p, c in zip(df.game_id, df.ply, df.cand_vocab)])
        dst = NEW / f"annotation_{band}.parquet"; df.to_parquet(dst, index=False)
        npos = df.groupby(["game_id", "ply"]).ngroups
        info[band] = {"rows": len(df), "positions": int(npos), "positions_feat": len(new),
                      "positions_reused": int(oa.groupby(["game_id", "ply"]).ngroups),
                      "positions_searched": int(fresh.groupby(["game_id", "ply"]).ngroups),
                      "cands_per_position": round(len(df) / npos, 3),
                      "frac_cands_scored": round(len(df) / (npos * K), 4),
                      "all_cands_in_new_top24": bool(cand_ok.all())}
        print(band, json.dumps(info[band]), f"-> {dst}", flush=True)
    json.dump(info, open(NEW / "merge_info.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "merge"])
    ap.add_argument("--games-per-task", type=int, default=40)
    args = ap.parse_args()
    {"plan": cmd_plan, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
