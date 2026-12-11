"""Rebuild the per-candidate search annotation for a NEW prior (the history-aware
human prior, data/feat_pro{,_pre}_hist) by reusing every (position, candidate)
search result that already exists in the old annotation and searching only the
candidates the new prior's top-16 adds.

Why reuse is valid: the professional annotation is per-candidate (annotate_worker_pc:
one forced-root query per candidate, allowMoves=[c], fixed visit budget). A
candidate's RAW search result (winrate, scoreLead, visits) depends only on the
position and that candidate, not on which other candidates were searched. Only the
RELATIVE features depend on the candidate set:
  lead_loss      = best scoreLead in the set - own scoreLead
  search_order   = rank by scoreLead (desc) within the set
  visit_share    = visits / sum(visits over the set)
  is_search_top1 = search_order == 0
so `merge` recomputes those over the new top-16 from reused + new raw values
(same formulas as annotate_worker_pc.rows_from_positions).

Subcommands (run from go_pipeline/):
  plan     python annotate/hist_reuse.py plan --tag _hist
           -> counts (positions, pairs, reusable, to-search) + task files with only
              the missing candidates: data/annotate_pro<tag>/tasks/pro/task_NNNN.jsonl
  annotate python annotate/hist_reuse.py annotate --tag _hist
           -> data/annotate_pro<tag>/out/pro/task_NNNN.parquet with RAW per-candidate
              values (game_id, ply, cand_vocab, winrate, score_lead, visits).
              Resumable (existing shard skipped); a KataGo crash/wedge restarts the
              engine and retries the task (up to --retries times).
  merge    python annotate/hist_reuse.py merge --tag _hist
           -> data/annotate_pro<tag>/annotation_pro.parquet, same schema as the
              original annotation (+ `visits`, `reused` columns), exactly the new
              top-16 per position.
<tag> is _hist (2025) or _pre_hist (2014-15); the old annotation is
data/annotate_pro<old>/annotation_pro.parquet with <old> = tag minus "_hist".
"""
from __future__ import annotations
import argparse, glob, json, queue, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, ".")
from annotate.make_tasks import load_full, vocab_to_gtp
from annotate.annotate_worker import Engine, gtp_to_vocab
from annotate.annotate_worker_pc import build_queries_pc

K = 16
SEARCH_CFG = """logDir = data/annotate_pro_logs
reportAnalysisWinratesAs = SIDETOMOVE
numAnalysisThreads = 6
numSearchThreadsPerAnalysisThread = 2
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 19
nnMutexPoolSizePowerOfTwo = 15
nnRandomize = false
"""   # verbatim run_pro.sh /tmp/search_pro.cfg (the config the original annotation used)


def paths(tag):
    old = tag.replace("_hist", "")
    return dict(feat=f"data/feat_pro{tag}", old_ann=f"data/annotate_pro{old}/annotation_pro.parquet",
                ann_root=Path(f"data/annotate_pro{tag}"), raw=f"data/positions_pro{old}/raw")


def topk_from_feat(feat_dir, k=K):
    """(game_id, ply) -> top-k vocab list, exactly as make_tasks.candidate_sets_from_feat."""
    out = {}
    for split in ("pro_train", "pro_eval"):
        for f in sorted(glob.glob(f"{feat_dir}/{split}/positions_*.npz")):
            d = np.load(f, allow_pickle=False)
            topk = np.argsort(-d["policy"].astype(np.float32), 1)[:, :k]
            for gid, ply, row in zip(d["game_id"], d["ply"], topk):
                out[(str(gid), int(ply))] = [int(i) for i in row]
    return out


def load_old(path):
    a = pd.read_parquet(path)
    a["game_id"] = a["game_id"].astype(str)
    return a


def cmd_plan(args):
    P = paths(args.tag)
    new = topk_from_feat(P["feat"])
    old = load_old(P["old_ann"])
    have = set(zip(old.game_id, old.ply.astype(int), old.cand_vocab.astype(int)))
    old_pos = set(zip(old.game_id, old.ply.astype(int)))
    old_top = {}
    for (g, p, c) in zip(old.game_id, old.ply.astype(int), old.cand_vocab.astype(int)):
        old_top.setdefault((g, p), set()).add(c)
    missing = {}
    n_pairs = n_reuse = 0
    overlap = []
    for key, cands in new.items():
        n_pairs += len(cands)
        miss = [c for c in cands if (key[0], key[1], c) not in have]
        n_reuse += len(cands) - len(miss)
        overlap.append(len(set(cands) & old_top.get(key, set())))
        if miss:
            missing[key] = miss
    n_miss = sum(len(v) for v in missing.values())
    ov = np.asarray(overlap)
    stats = {"tag": args.tag, "positions_new_feat": len(new), "positions_old_ann": len(old_pos),
             "positions_new_not_in_old": len(set(new) - old_pos),
             "pairs_total": n_pairs, "pairs_reused": n_reuse, "pairs_to_search": n_miss,
             "frac_to_search": round(n_miss / max(n_pairs, 1), 4),
             "positions_needing_search": len(missing),
             "top16_overlap_mean": round(float(ov.mean()), 3),
             "top16_overlap_hist": {int(k): int(v) for k, v in zip(*np.unique(ov, return_counts=True))}}
    print(json.dumps(stats, indent=1))
    if args.dry:
        return
    moves, komi = load_full([P["raw"]])
    root = P["ann_root"]; td = root / "tasks" / "pro"; td.mkdir(parents=True, exist_ok=True)
    if glob.glob(f"{td}/task_*.jsonl"):
        print(f"tasks already exist in {td}; not rewriting (delete to re-plan)"); return
    by_game = {}
    for (g, p), miss in missing.items():
        by_game.setdefault(g, []).append((p, miss))
    games = sorted(g for g in by_game if g in moves)
    nt = 0
    for i in range(0, len(games), args.games_per_task):
        with open(td / f"task_{nt:04d}.jsonl", "w") as fh:
            for g in games[i:i + args.games_per_task]:
                pos = [{"ply": p, "candidates": [vocab_to_gtp(c) for c in miss]} for p, miss in sorted(by_game[g])]
                fh.write(json.dumps({"game_id": g, "komi": komi[g], "moves": moves[g], "positions": pos}) + "\n")
        nt += 1
    stats.update(n_tasks=nt, games_per_task=args.games_per_task, k=K)
    json.dump(stats, open(root / "tasks_manifest.json", "w"), indent=1)
    print(f"wrote {nt} tasks -> {td}")


def run_task_raw(games, eng, cand_visits, window):
    all_q = []
    for g in games:
        qs, _ = build_queries_pc(g, cand_visits)
        all_q.extend(qs)
    meta = {qid: key for qid, key, _ in all_q}
    rows = []; total = len(all_q); done = i = inflight = 0
    while done < total:
        while inflight < window and i < total:
            eng.submit(all_q[i][2]); inflight += 1; i += 1
        try:
            o = eng.read_one(timeout=600)
        except queue.Empty:
            raise RuntimeError(f"no response for 600s ({done}/{total})")
        if o is None:
            raise RuntimeError(f"KataGo exited ({done}/{total})")
        if o.get("id") in meta:
            if "error" in o:
                print(f"  engine error {o}", file=sys.stderr)
            elif o.get("moveInfos"):
                gid, ply, c = meta[o["id"]]; mi = o["moveInfos"][0]
                rows.append({"game_id": gid, "ply": ply, "cand_vocab": gtp_to_vocab(c),
                             "winrate": mi["winrate"], "score_lead": mi["scoreLead"], "visits": mi["visits"]})
        inflight -= 1; done += 1
    return rows, total


def cmd_annotate(args):
    P = paths(args.tag); root = P["ann_root"]
    cfg = root / "search_pro.cfg"; cfg.write_text(SEARCH_CFG)
    outd = root / "out" / "pro"; outd.mkdir(parents=True, exist_ok=True)
    tasks = sorted(glob.glob(f"{root}/tasks/pro/task_*.jsonl"))
    todo = [t for t in tasks if not (outd / (Path(t).stem + ".parquet")).exists()]
    print(f"[{args.tag}] {len(tasks)} tasks, {len(todo)} to run", flush=True)
    eng = None; since = 0; t0 = time.time(); nq = 0
    for t in todo:
        op = outd / (Path(t).stem + ".parquet")
        games = [json.loads(l) for l in open(t) if l.strip()]
        for attempt in range(args.retries + 1):
            if eng is None:
                eng = Engine(args.model, str(cfg)); since = 0
            try:
                rows, n = run_task_raw(games, eng, args.cand_visits, args.window)
                break
            except RuntimeError as e:
                print(f"  {Path(t).name}: {e}; restarting engine (attempt {attempt + 1})", file=sys.stderr, flush=True)
                try:
                    eng.p.kill()
                except Exception:
                    pass
                eng = None
        else:
            raise SystemExit(f"{t} failed {args.retries + 1} times")
        if len(rows) != n:
            print(f"  WARNING {Path(t).name}: {n - len(rows)} of {n} queries returned no moveInfo", file=sys.stderr)
        tmp = op.with_suffix(".part.parquet"); pd.DataFrame(rows).to_parquet(tmp, index=False); tmp.rename(op)
        nq += n; since += 1
        el = time.time() - t0
        print(f"  {op.name}: {len(rows):,} cands  [{nq:,} q, {nq / el:.1f} q/s, {el / 60:.1f} min]", flush=True)
        if args.recycle_every and since >= args.recycle_every:
            eng.close(); eng = None
    if eng is not None:
        eng.close()


def relative_rows(gid, ply, items):
    """items: [(cand_vocab, winrate, lead, visits, reused)] in new-prior order -> feature rows
    (formulas identical to annotate_worker_pc.rows_from_positions)."""
    best = max(it[2] for it in items)
    order = sorted(range(len(items)), key=lambda i: -items[i][2])
    rank_of = {i: r for r, i in enumerate(order)}
    tot = sum(it[3] for it in items) or 1
    return [{"game_id": gid, "ply": ply, "cand_vocab": c, "winrate": wr, "score_lead": ld,
             "lead_loss": best - ld, "search_order": rank_of[i], "visit_share": v / tot,
             "is_search_top1": int(rank_of[i] == 0), "visits": v, "reused": ru}
            for i, (c, wr, ld, v, ru) in enumerate(items)]


def cmd_merge(args):
    P = paths(args.tag); root = P["ann_root"]
    man = json.load(open(root / "tasks_manifest.json"))
    shards = sorted(glob.glob(f"{root}/out/pro/task_*.parquet"))
    if len(shards) != man["n_tasks"]:
        raise SystemExit(f"{len(shards)}/{man['n_tasks']} shards present; finish `annotate` first")
    new_raw = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    new_raw["game_id"] = new_raw["game_id"].astype(str)
    V = int(new_raw.visits.mode().iloc[0])
    old = load_old(P["old_ann"])
    # old annotation stores visit_share, not raw visits: every candidate got the same
    # fixed budget up to a rare +-1, so the modal share in a position corresponds to
    # V visits (V = the modal raw count observed in the new run, same budget/config).
    med = old.groupby(["game_id", "ply"]).visit_share.transform("median")
    old["visits"] = np.rint(old.visit_share * V / med).astype(int)
    raw = {}
    for g, p, c, wr, ld, v in zip(old.game_id, old.ply.astype(int), old.cand_vocab.astype(int),
                                  old.winrate, old.score_lead, old.visits):
        raw[(g, p, c)] = (wr, ld, int(v), True)
    for g, p, c, wr, ld, v in zip(new_raw.game_id, new_raw.ply.astype(int), new_raw.cand_vocab.astype(int),
                                  new_raw.winrate, new_raw.score_lead, new_raw.visits):
        raw[(g, p, c)] = (wr, ld, int(v), False)
    new = topk_from_feat(P["feat"])
    rows = []; nmiss = 0
    for (g, p), cands in new.items():
        items = [(c, *raw[(g, p, c)]) for c in cands if (g, p, c) in raw]
        nmiss += len(cands) - len(items)
        if items:
            rows.extend(relative_rows(g, p, items))
    df = pd.DataFrame(rows)
    dst = root / "annotation_pro.parquet"
    df.to_parquet(dst, index=False)
    info = {"rows": len(df), "positions": int(df.groupby(["game_id", "ply"]).ngroups), "V_mode": V,
            "frac_reused": round(float(df.reused.mean()), 4), "pairs_without_result": nmiss,
            "old_visits_reconstruction_maxdev": float(np.abs(old.visit_share * V / med - old.visits).max())}
    json.dump(info, open(root / "merge_info.json", "w"), indent=1)
    print(json.dumps(info, indent=1)); print(f"-> {dst}")


def cmd_check(args):
    """Reuse validity: re-search a random sample of OLD (position, candidate) pairs with
    the same config and compare to the stored raw values (differences = the engine's
    per-query symmetry sampling noise, the same noise any fresh annotation has)."""
    P = paths(args.tag); root = P["ann_root"]
    old = load_old(P["old_ann"])
    pos = old[["game_id", "ply"]].drop_duplicates().sample(args.n_check, random_state=23)
    sub = old.merge(pos, on=["game_id", "ply"])
    moves, komi = load_full([P["raw"]])
    games = []
    for g, gg in sub.groupby("game_id"):
        games.append({"game_id": g, "komi": komi[g], "moves": moves[g],
                      "positions": [{"ply": int(p), "candidates": [vocab_to_gtp(int(c)) for c in x.cand_vocab]}
                                    for p, x in gg.groupby("ply")]})
    cfg = root / "search_pro.cfg"; cfg.write_text(SEARCH_CFG)
    eng = Engine(args.model, str(cfg))
    rows, n = run_task_raw(games, eng, args.cand_visits, args.window); eng.close()
    fr = pd.DataFrame(rows); fr["game_id"] = fr.game_id.astype(str)
    m = sub.merge(fr, on=["game_id", "ply", "cand_vocab"], suffixes=("_old", "_new"))
    # set-relative order agreement within position (old stored search_order vs fresh)
    m["order_new"] = m.groupby(["game_id", "ply"]).score_lead_new.rank(ascending=False, method="first") - 1
    top_agree = m[m.search_order == 0].order_new.eq(0).mean()
    info = {"n_pairs": int(len(m)), "n_positions": int(args.n_check),
            "winrate_mean_abs_diff": R4(np.abs(m.winrate_old - m.winrate_new).mean()),
            "score_lead_mean_abs_diff": R4(np.abs(m.score_lead_old - m.score_lead_new).mean()),
            "score_lead_median_abs_diff": R4(np.abs(m.score_lead_old - m.score_lead_new).median()),
            "score_lead_corr": R4(np.corrcoef(m.score_lead_old, m.score_lead_new)[0, 1]),
            "search_top1_agreement": R4(top_agree)}
    json.dump(info, open(root / "reuse_check.json", "w"), indent=1); print(json.dumps(info, indent=1))


def R4(x):
    return round(float(x), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "annotate", "merge", "check"])
    ap.add_argument("--n-check", type=int, default=100, help="check: positions to re-search")
    ap.add_argument("--tag", required=True, help="_hist or _pre_hist")
    ap.add_argument("--dry", action="store_true", help="plan: print counts only")
    ap.add_argument("--games-per-task", type=int, default=3)
    ap.add_argument("--model", default="data/net_b10.txt.gz")
    ap.add_argument("--cand-visits", type=int, default=150)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--recycle-every", type=int, default=2)
    ap.add_argument("--retries", type=int, default=5)
    args = ap.parse_args()
    {"plan": cmd_plan, "annotate": cmd_annotate, "merge": cmd_merge, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
