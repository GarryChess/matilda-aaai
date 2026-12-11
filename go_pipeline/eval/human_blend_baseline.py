"""KataGo human-blend baseline (coupled search + human SL prior) on the SAME
professional eval decisions as the paper's re-ranker (data/rerank_pro{,_pre}).

The coupled system is KataGo's documented "human-like play with search" setup
(configs/gtp_human9d_search_example.cfg, KataGo v1.16.5): the main search net
(here the paper's own search oracle, g170 b10c128 = data/net_b10.txt.gz) runs
MCTS while the human SL net (data/humanv0.bin.gz) is blended in via
  humanSLRootExploreProbWeightless 0.8, humanSLCpuctExploration 0.5,
  humanSLCpuctPermanent 2.0, humanSLChosenMoveProp 1.0,
  humanSLChosenMovePiklLambda 0.08
with humanSLProfile set per decision to the profile the paper's frozen prior was
actually featurized with (featurize_human.py -> profile_for_rank(mover rank),
i.e. rank_<d>d; verified to reproduce the stored prior policy to ~1e-4).

Two variants (--variant): `matched` feeds the human net exactly the paper prior's
input (ignorePreRootHistory = true, 1 root symmetry), so hb_prior reproduces
perrow nll_prior and the only difference is the coupled search; `katago_default`
is the example config verbatim (move history ON, 2 root symmetries).

Per decision we read, from ONE analysis query:
  hb_prior   : humanPolicy (the raw human SL policy; sanity anchor == paper prior)
  hb_visits  : root child visit counts (normalized)
  hb_psv     : root playSelectionValue (KataGo's chosen-move weights after the
               humanSL/pikl blend, before temperature) -- the distribution the
               human-imitating bot samples its move from
  hb_psv_T   : hb_psv with the config's move temperature schedule applied
               (chosenMoveTemperatureEarly 0.70 -> chosenMoveTemperature 0.25,
               halflife 30, OnlyBelowProb 1.0)
Search distributions are zero off the searched moves, so each is smoothed as
  p = (1 - EPS) * q + EPS * uniform(legal moves),   EPS = 0.01 (headline)
with an EPS sweep reported alongside. Legal moves = humanPolicy >= 0, plus pass.

Rows: the paper's perrow.parquet rows (all, or a fixed player-stratified sample
via --frac; seed 23). All methods are compared on exactly the rows scored.
CIs: compute_metrics.py's player-clustered bootstrap (2000 reps, seed 23).

  python eval/human_blend_baseline.py --cache data/rerank_pro_pre --variant matched
  python eval/human_blend_baseline.py --cache data/rerank_pro --variant katago_default --frac 0.25
  python eval/human_blend_baseline.py --cache data/rerank_pro --variant matched --stage score
Run from go_pipeline/. Resumable: raw engine outputs are appended to
<cache>/eval/human_blend_raw_<variant>.jsonl and already-done rows are skipped.
"""
from __future__ import annotations
import argparse, glob, json, math, os, queue, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "featurize"); sys.path.insert(0, "eval"); sys.path.insert(0, ".")
from featurize.featurize_human import load_full_moves, rc_to_gtp, gtp_to_vocab, profile_for_rank, PASS_IDX
from compute_metrics import clusters, rel_nll_ci, top1_ci, REPS, SEED

EPS = 0.01
EPS_SWEEP = [1e-3, 1e-2, 5e-2]
T_EARLY, T_LATE, T_HALFLIFE = 0.70, 0.25, 30.0   # gtp_human9d_search_example.cfg

CFG = """logDir = {logdir}
reportAnalysisWinratesAs = SIDETOMOVE
numAnalysisThreads = {threads}
numSearchThreadsPerAnalysisThread = 1
nnMaxBatchSize = {batch}
nnCacheSizePowerOfTwo = 21
nnMutexPoolSizePowerOfTwo = 16
nnRandomize = false
# --- human-imitation-with-search block from gtp_human9d_search_example.cfg (profile overridden per query) ---
humanSLProfile = rank_9d
humanSLChosenMoveProp = 1.0
humanSLChosenMoveIgnorePass = true
humanSLChosenMovePiklLambda = 0.08
humanSLRootExploreProbWeightless = 0.8
humanSLRootExploreProbWeightful = 0.0
humanSLPlaExploreProbWeightless = 0.0
humanSLPlaExploreProbWeightful = 0.0
humanSLOppExploreProbWeightless = 0.0
humanSLOppExploreProbWeightful = 0.0
humanSLCpuctExploration = 0.50
humanSLCpuctPermanent = 2.0
rootNumSymmetriesToSample = {nsym}
useLcbForSelection = false
winLossUtilityFactor = 1.0
staticScoreUtilityFactor = 0.5
dynamicScoreUtilityFactor = 0.5
useUncertainty = false
subtreeValueBiasFactor = 0.0
useNoisePruning = false
ignorePreRootHistory = {ignhist}
analysisIgnorePreRootHistory = {ignhist}
"""

# matched: the human net sees EXACTLY the paper prior's input (no pre-root move
#   history, symmetry 0) so hb_prior reproduces perrow nll_prior; the only change
#   vs the paper prior is the coupled search.
# katago_default: verbatim gtp_human9d_search_example.cfg (history ON, 2 root
#   symmetries) -- what KataGo's documented human-imitation config actually does.
#   NOTE the paper's prior was featurized without move history, so here the human
#   net itself is a different (history-aware) predictor; hb_prior is reported.
VARIANTS = {"matched": dict(nsym=1, ignhist="true"),
            "katago_default": dict(nsym=2, ignhist="false")}


class Engine:
    """Pipelined analysis client with a stdout drainer thread (see annotate_worker.Engine)."""
    def __init__(self, cfg, model, human_model):
        self.p = subprocess.Popen(["katago", "analysis", "-config", cfg, "-model", model,
                                   "-human-model", human_model],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, bufsize=1, text=True)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        for line in self.p.stdout:
            try:
                self.q.put(json.loads(line))
            except Exception:
                pass
        self.q.put(None)

    def submit(self, q):
        self.p.stdin.write(json.dumps(q) + "\n"); self.p.stdin.flush()

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def raw_dir_for(cache):
    tag = Path(cache).name.replace("rerank_pro", "")        # '' or '_pre'
    return f"data/positions_pro{tag}/raw"


def sample_rows(df, frac, seed):
    """Fixed player-stratified sample: each player contributes round(frac*n_p) (>=1) rows."""
    if frac >= 1.0:
        return df.copy()
    rng = np.random.default_rng(seed)
    keep = []
    for pid, g in df.groupby("pid", sort=True):
        k = max(1, int(round(frac * len(g))))
        keep.extend(rng.choice(g.index.values, size=k, replace=False).tolist())
    return df.loc[sorted(keep)].copy()


def run_engine(rows, cache, args):
    out_path = Path(f"{cache}/eval/human_blend_raw_{args.variant}.jsonl")
    done = set()
    if out_path.exists():
        for l in open(out_path):
            try:
                done.add(json.loads(l)["key"])
            except Exception:
                pass
    todo = rows[[f"{g}__{p}" not in done for g, p in zip(rows.game_id, rows.ply)]]
    print(f"[engine] {len(rows):,} rows requested, {len(done):,} already done, {len(todo):,} to run", flush=True)
    if not len(todo):
        return
    moves, komi = load_full_moves([raw_dir_for(cache)], needed=set(todo.game_id))
    cfg = Path(args.scratch) / f"human_blend_{args.variant}.cfg"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(CFG.format(logdir=Path(args.scratch) / "klogs", threads=args.threads, batch=args.batch,
                              **VARIANTS[args.variant]))
    eng = Engine(str(cfg), args.main_model, args.human_model)
    qs = []
    for r in todo.itertuples():
        seq = moves[r.game_id]
        gm = [[("B" if c == "b" else "W"), rc_to_gtp(m)] for c, m in seq[:r.ply]]
        assert len(seq) > r.ply
        prof = profile_for_rank(int(r.rank))
        qs.append({"id": f"{r.game_id}__{r.ply}", "moves": gm, "rules": "japanese",
                   "komi": float(komi[r.game_id]), "boardXSize": 19, "boardYSize": 19,
                   "analyzeTurns": [r.ply], "maxVisits": args.visits, "includePolicy": True,
                   "overrideSettings": {"humanSLProfile": prof}})
    t0 = time.time(); i = 0; inflight = 0; n = 0
    with open(out_path, "a") as fo:
        while n < len(qs):
            while inflight < args.window and i < len(qs):
                eng.submit(qs[i]); i += 1; inflight += 1
            o = eng.q.get(timeout=900)
            if o is None:
                raise RuntimeError("KataGo exited")
            inflight -= 1; n += 1
            if "error" in o or "moveInfos" not in o:
                print(f"  engine error: {o}", file=sys.stderr); continue
            hp = o["humanPolicy"]
            rec = {"key": o["id"], "human_policy": [round(x, 7) for x in hp],
                   "mi": [[gtp_to_vocab(m["move"]), m["visits"], m["playSelectionValue"], m["humanPrior"]]
                          for m in o["moveInfos"]],
                   "root_visits": o["rootInfo"]["visits"]}
            fo.write(json.dumps(rec) + "\n")
            if n % 200 == 0:
                fo.flush(); el = time.time() - t0
                print(f"  {n:,}/{len(qs):,}  {n / el:.2f} pos/s  eta {(len(qs) - n) / (n / el) / 3600:.2f} h", flush=True)
    eng.close()
    print(f"[engine] done {n:,} in {(time.time() - t0) / 60:.1f} min", flush=True)


def temperature(ply):
    """KataGo chosenMoveTemperature schedule (halflife in turns scaled to 19x19 = 1)."""
    return T_LATE + (T_EARLY - T_LATE) * 0.5 ** (ply / T_HALFLIFE)


def score_rows(rows, cache, variant):
    raw = {}
    for l in open(f"{cache}/eval/human_blend_raw_{variant}.jsonl"):
        o = json.loads(l); raw[o["key"]] = o
    keys = [f"{g}__{p}" for g, p in zip(rows.game_id, rows.ply)]
    have = np.array([k in raw for k in keys])
    if not have.all():
        print(f"[score] WARNING {(~have).sum()} rows missing engine output; dropped", flush=True)
    rows = rows[have].reset_index(drop=True); keys = [k for k, h in zip(keys, have) if h]
    N = len(rows); tg = rows.target.values.astype(int)
    out = {f"{h}_{e}": np.zeros(N) for h in ("hb_visits", "hb_psv", "hb_psv_T") for e in EPS_SWEEP}
    out.update({"nll_hb_prior": np.zeros(N), "top1_hb_prior": np.zeros(N, np.int8),
                "top1_hb_visits": np.zeros(N, np.int8), "top1_hb_psv": np.zeros(N, np.int8),
                "played_searched": np.zeros(N, bool), "n_searched": np.zeros(N, int),
                "root_visits": np.zeros(N, int), "child_visits": np.zeros(N, int)})
    for i, k in enumerate(keys):
        o = raw[k]
        hp = np.asarray(o["human_policy"], np.float64)
        legal = hp >= 0; legal[PASS_IDX] = True
        hp = np.where(legal, np.clip(hp, 0, None), 0.0); hp /= hp.sum()
        out["nll_hb_prior"][i] = -math.log(max(hp[tg[i]], 1e-12))
        out["top1_hb_prior"][i] = int(np.argmax(hp) == tg[i])
        mi = np.asarray(o["mi"], np.float64).reshape(-1, 4)
        vis = np.zeros(362); psv = np.zeros(362)
        idx = mi[:, 0].astype(int); vis[idx] = mi[:, 1]; psv[idx] = np.clip(mi[:, 2], 0, None)
        T = temperature(int(rows.ply.iloc[i]))
        psvT = np.where(psv > 0, (psv / psv.max()) ** (1.0 / T), 0.0) if psv.max() > 0 else psv
        nl = legal.sum()
        for name, q in (("hb_visits", vis), ("hb_psv", psv), ("hb_psv_T", psvT)):
            q = q / q.sum()
            for e in EPS_SWEEP:
                p = (1 - e) * q + e * legal / nl
                out[f"{name}_{e}"][i] = -math.log(p[tg[i]])
        # top-1: argmax over searched moves (ties broken by KataGo's moveInfos order)
        out["top1_hb_visits"][i] = int(idx[int(np.argmax(mi[:, 1]))] == tg[i])
        out["top1_hb_psv"][i] = int(idx[int(np.argmax(mi[:, 2]))] == tg[i])
        out["played_searched"][i] = bool(vis[tg[i]] > 0)
        out["n_searched"][i] = int((mi[:, 1] > 0).sum())
        out["root_visits"][i] = int(o["root_visits"]); out["child_visits"][i] = int(mi[:, 1].sum())
    sc = rows.copy()
    for e in EPS_SWEEP:
        for h in ("hb_visits", "hb_psv", "hb_psv_T"):
            sc[f"nll_{h}" + ("" if e == EPS else f"_eps{e:g}")] = out[f"{h}_{e}"]
    for c in ("nll_hb_prior", "top1_hb_prior", "top1_hb_visits", "top1_hb_psv", "played_searched",
              "n_searched", "root_visits", "child_visits"):
        sc[c] = out[c]
    sc["top1_hb_psv_T"] = sc["top1_hb_psv"]           # temperature does not change the mode
    return sc


def top1_diff_ci(df, a, b, rng):
    """Player-clustered bootstrap of top1(a) - top1(b) in percentage points (same resampling as compute_metrics)."""
    cl = clusters(df)
    g = pd.DataFrame({"cl": cl, "a": df[f"top1_{a}"].values, "b": df[f"top1_{b}"].values, "n": 1}) \
        .groupby("cl").agg(a=("a", "sum"), b=("b", "sum"), n=("n", "sum"))
    A, B, Nn = g.a.values, g.b.values, g.n.values
    point = 100 * (A.sum() - B.sum()) / Nn.sum()
    idx = rng.integers(0, len(g), size=(REPS, len(g)))
    boots = 100 * (A[idx].sum(1) - B[idx].sum(1)) / Nn[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(pp=round(float(point), 3), ci95=[round(float(lo), 3), round(float(hi), 3)])


HEADS = {"prior": "paper prior (perrow nll_prior)", "hb_prior": "humanSL policy from the blend run (anchor)",
         "noeng": "Matilda no-search twin (A)", "eng": "Matilda with-search (B)",
         "hb_visits": "KataGo human-blend, root visit distribution",
         "hb_psv": "KataGo human-blend, root playSelectionValue (chosen-move distribution, T=1)",
         "hb_psv_T": "KataGo human-blend, playSelectionValue with config temperature schedule"}


def summarize(sc, cache, args, n_total, runtime):
    R = lambda x: round(float(x), 4)
    res = {"variant": args.variant, "cache": cache, "n_rows": int(len(sc)), "n_rows_full_eval": int(n_total),
           "n_players": int(sc.pid.nunique()), "sample_frac": args.frac, "sample_seed": args.seed,
           "visits_per_position": args.visits, "eps_uniform_legal": EPS,
           "main_model": args.main_model, "human_model": args.human_model,
           "katago_command": f"katago analysis -config <cfg> -model {args.main_model} -human-model {args.human_model}",
           "katago_config": CFG.format(logdir="<scratch>", threads=args.threads, batch=args.batch,
                                       **VARIANTS[args.variant]),
           "query": {"maxVisits": args.visits, "rules": "japanese", "komi": "from game record",
                     "overrideSettings": {"humanSLProfile": "per-row profile_rule"}},
           "profile_rule": "humanSLProfile = rank_<clip(rank-30,1,9)>d per mover (featurize_human.profile_for_rank)",
           "bootstrap": {"reps": REPS, "seed": SEED, "cluster": "player"},
           "engine_runtime_min": runtime, "heads": {}}
    for h, desc in HEADS.items():
        res["heads"][h] = {"desc": desc, "nll": R(sc[f"nll_{h}"].mean()),
                           "top1": R(sc[f"top1_{h}"].mean())}
    for h in ("hb_visits", "hb_psv", "hb_psv_T"):
        res["heads"][h]["nll_eps_sweep"] = {f"{e:g}": R(sc[f"nll_{h}" + ("" if e == EPS else f"_eps{e:g}")].mean())
                                            for e in EPS_SWEEP}
    d = sc.nll_hb_prior - sc.nll_prior
    res["anchor_check"] = {"mean_abs_nll_diff": float(np.abs(d).mean()), "max_abs_nll_diff": float(np.abs(d).max()),
                           "frac_rows_absdiff_gt_1e-2": float((np.abs(d) > 1e-2).mean()),
                           "top1_agree": float((sc.top1_hb_prior == sc.top1_prior).mean())}
    res["search_coverage"] = {"frac_played_move_searched": R(sc.played_searched.mean()),
                              "mean_moves_searched": R(sc.n_searched.mean()),
                              "mean_child_visits": R(sc.child_visits.mean()),
                              "mean_root_weightful_visits": R(sc.root_visits.mean())}
    # differences: rel % NLL reduction of `col` vs `ref` (positive = col better) + top1 pp
    pairs = [("hb_prior", "prior"), ("prior", "hb_visits"), ("prior", "hb_psv"), ("prior", "hb_psv_T"),
             ("prior", "eng"), ("prior", "noeng"),
             ("hb_visits", "eng"), ("hb_psv", "eng"), ("hb_psv_T", "eng"),
             ("hb_visits", "noeng"), ("hb_psv", "noeng"),
             # within-run search gain over the human net that the blend itself used
             ("hb_prior", "hb_visits"), ("hb_prior", "hb_psv"), ("hb_prior", "eng")]
    res["diffs"] = {}
    for ref, col in pairs:
        rel = rel_nll_ci(sc, ref, col, np.random.default_rng(SEED))
        t1 = top1_diff_ci(sc, col, ref, np.random.default_rng(SEED))
        res["diffs"][f"{col}_vs_{ref}"] = {"nll_reduction_pct": rel["pct"], "nll_reduction_ci95": rel["ci95"],
                                          "top1_diff_pp": t1["pp"], "top1_diff_ci95": t1["ci95"],
                                          "n_clusters": rel["n_clusters"]}
    res["top1_ci"] = {h: top1_ci(sc, h, np.random.default_rng(SEED)) for h in HEADS}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="data/rerank_pro or data/rerank_pro_pre")
    ap.add_argument("--frac", type=float, default=1.0, help="player-stratified sample fraction of perrow rows")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--visits", type=int, default=2400, help="= paper annotation budget: 16 candidates x 150 visits")
    ap.add_argument("--main-model", default="data/net_b10.txt.gz")
    ap.add_argument("--human-model", default="data/humanv0.bin.gz")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--window", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N sampled rows only")
    ap.add_argument("--variant", choices=list(VARIANTS), default="matched")
    ap.add_argument("--stage", choices=["all", "run", "score"], default="all")
    ap.add_argument("--scratch", default=os.environ.get("HB_SCRATCH", "data/human_blend_tmp"))
    args = ap.parse_args()

    perrow = pd.read_parquet(f"{args.cache}/eval/perrow.parquet")
    rows = sample_rows(perrow, args.frac, args.seed)
    if args.limit:
        rows = rows.iloc[:args.limit]
    runtime = None
    if args.stage in ("all", "run"):
        t0 = time.time(); run_engine(rows, args.cache, args); runtime = round((time.time() - t0) / 60, 1)
    if args.stage in ("all", "score"):
        sc = score_rows(rows, args.cache, args.variant)
        sc.to_parquet(f"{args.cache}/eval/human_blend_perrow_{args.variant}.parquet", index=False)
        res = summarize(sc, args.cache, args, len(perrow), runtime)
        jp = Path(f"{args.cache}/eval/human_blend.json")
        allres = json.load(open(jp)) if jp.exists() else {}
        if runtime is None and args.variant in allres:       # score-only rerun keeps the recorded runtime
            res["engine_runtime_min"] = allres[args.variant].get("engine_runtime_min")
        allres[args.variant] = res
        json.dump(allres, open(jp, "w"), indent=2)
        print(json.dumps({k: res[k] for k in ("n_rows", "n_players", "anchor_check", "search_coverage")}, indent=1))
        for h, v in res["heads"].items():
            print(f"  {h:10s} nll={v['nll']:.4f} top1={v['top1']:.4f}")
        for k, v in res["diffs"].items():
            print(f"  {k:22s} nll {v['nll_reduction_pct']:+.2f}% {v['nll_reduction_ci95']}  top1 {v['top1_diff_pp']:+.2f}pp {v['top1_diff_ci95']}")


if __name__ == "__main__":
    main()
