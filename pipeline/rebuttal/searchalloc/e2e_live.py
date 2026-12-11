"""sa56 item 6: end-to-end search allocation with MEASURED compute.

Held-out positions only: the probe's test players (search_policy_fit.py split), split again 50/50
by player (RandomState(1)):
  A  policy-fit players: a ridge regressor per arm predicts the depth-aware model's NLL gain over
     no search from strictly pre-search features (search_policy_fit.featurize), fitted on the
     stored-annotation NLLs of sa56_depth_rows_s{SEED}.parquet.
  B  measured players: N_LIVE positions drawn with RandomState(SEED). For each position and each
     arm (d6, d10, d14 with the production 10 s cap, d21 with the 30 s cap) Stockfish 17.1 is
     actually run from a fresh hash (ucinewgame), single thread, on the 16 Maia-3 candidates;
     the wall-clock of every search is recorded and its scores become that position's evidence.
     The depth-aware model then scores each position under each arm's LIVE evidence.

Allocation: for lambda in a sweep, each B position takes the arm maximizing predicted gain minus
lambda x (the arm's mean measured seconds on A-side timing = the fixed per-arm cost the policy
knows before searching); the realized cost is the measured wall-clock of the search actually
chosen, and the realized NLL is the model's NLL under that live evidence. Fixed allocations
(all-none, all-d6, all-d10, all-d14, all-d21) and their random mixtures (the chord) are evaluated
on the same positions with the same measurements, so policy and baselines are compared at
matched measured compute. CIs: player bootstrap (2,000 reps, seed 23).

  SEED=0 N_LIVE=3000 PROCS=16 .venv/bin/python rebuttal/searchalloc/e2e_live.py   (from pipeline/)
  -> data/camera/analysis/sa56_e2e_rows_s{SEED}.parquet, sa56_e2e_s{SEED}.json
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import json, os, sys, time
from multiprocessing import Pool

import numpy as np, pandas as pd

SEED = int(os.environ.get("SEED", "0"))
N_LIVE = int(os.environ.get("N_LIVE", "3000"))
PROCS = int(os.environ.get("PROCS", "16"))
SF = os.environ.get("SF", "data/sa56/bin/stockfish-17.1-apple-silicon")
LIMITS = {"d6": (6, 10.0), "d10": (10, 10.0), "d14": (14, 10.0), "d21": (21, 30.0)}
ARMS = ["none", "d6", "d10", "d14", "d21"]
MISS = -32001
A = "data/camera/analysis"
LIVE = f"data/sa56/live_s{SEED}.parquet"


def search_one(args):
    """All four depths for one position, each from a fresh hash; returns cps and seconds."""
    import chess, chess.engine
    fen, cands = args
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 192})
    board = chess.Board(fen)
    moves = [chess.Move.from_uci(u) for u in cands if u and board.is_legal(chess.Move.from_uci(u))]
    out = {}
    for arm, (depth, cap) in LIMITS.items():
        eng.protocol.send_line("ucinewgame")  # fresh hash per search: no reuse across arms
        eng.ping() if hasattr(eng, "ping") else None
        t = time.perf_counter()
        infos = eng.analyse(board, chess.engine.Limit(depth=depth, time=cap), root_moves=moves, multipv=len(moves))
        sec = time.perf_counter() - t
        infos = infos if isinstance(infos, list) else [infos]
        cp = {}
        for info in infos:
            pv = info.get("pv")
            if pv:
                cp[pv[0].uci()] = int(max(-32000, min(32000, info["score"].pov(board.turn).score(mate_score=32000))))
        out[arm] = ([cp.get(u, MISS) for u in cands], sec)
    eng.quit()
    return out


def main():
    sys.path.insert(0, "eval")
    rows = pd.read_parquet(f"{A}/sa56_depth_rows_s{SEED}.parquet")
    feats = pd.read_parquet(f"{A}/search_policy_rows_s0.parquet")
    feats["base"] = feats.src_dir + "__" + feats.shard + ".npz"
    rows = rows.merge(feats.drop(columns=["pid", "elo"]), on=["base", "row"], how="inner")
    pids = np.sort(rows.pid.unique())
    perm = np.random.RandomState(1).permutation(len(pids))
    a_p = set(pids[perm[: len(pids) // 2]])
    ra, rb = rows[rows.pid.isin(a_p)].reset_index(drop=True), rows[~rows.pid.isin(a_p)].reset_index(drop=True)
    rb = rb.sample(min(N_LIVE, len(rb)), random_state=SEED).reset_index(drop=True)

    # ---- live search on B (cached: one file per seed)
    if not os.path.exists(LIVE):
        tasks = pd.read_parquet("data/sa56/rows.parquet", columns=["src", "row"])
        src_of = {}
        import glob
        for f in glob.glob("data/sa56/tasks/*/*.parquet"):
            t = pd.read_parquet(f, columns=["src", "row", "fen", "cands"])
            for s_, r_, fe, ca in zip(t.src, t.row, t.fen, t.cands):
                src_of[(s_.replace("//", "__") + ".npz", int(r_))] = (fe, list(ca))
        jobs = [src_of[(b, int(r))] for b, r in zip(rb.base, rb.row)]
        t0 = time.time()
        with Pool(PROCS) as p:
            res = p.map(search_one, jobs, chunksize=4)
        live = pd.DataFrame({"base": rb.base, "row": rb.row})
        for arm in LIMITS:
            live[f"cp_{arm}"] = [np.asarray(r[arm][0], np.int32) for r in res]
            live[f"sec_{arm}"] = [r[arm][1] for r in res]
        live.to_parquet(LIVE, index=False)
        print(f"live search {len(live)} positions in {(time.time()-t0)/60:.1f} min", flush=True)
    live = pd.read_parquet(LIVE)
    rb = rb.merge(live, on=["base", "row"])

    # ---- depth-aware model NLL under the live evidence
    os.environ.update(SEED=str(SEED), OUT_DIR=f"data/sa56/runs/s{SEED}", LIVE_SCORE="1")
    sys.path.insert(0, "rebuttal/searchalloc")
    import depth_score  # noqa: E402
    for arm in ARMS:
        rb[f"live_nll_{arm}"] = depth_score.score(rb, arm, f"data/sa56/runs/s{SEED}/depth_model.pt")

    # ---- policy from A (stored-annotation NLLs of the same depth-aware model)
    from search_policy_fit import featurize, ridge_fit
    Xa, Xb = featurize(ra), featurize(rb)
    W = {a: ridge_fit(Xa, ra["nll_depth_none"].values - ra[f"nll_depth_{a}"].values) for a in ARMS[1:]}
    pred = np.stack([np.zeros(len(rb))] + [Xb @ W[a] for a in ARMS[1:]], 1)
    sec = np.stack([np.zeros(len(rb))] + [rb[f"sec_{a}"].values for a in ARMS[1:]], 1)
    cost_known = sec.mean(0)  # per-arm mean seconds (known before searching)
    nll = np.stack([rb[f"live_nll_{a}"].values for a in ARMS], 1)
    fixed = [(float(sec[:, k].mean()), float(nll[:, k].mean())) for k in range(len(ARMS))]
    pts = []
    for lam in np.concatenate([[0.0], np.logspace(-5, 0, 60)]):
        pick = np.argmax(pred - lam * cost_known[None], 1)
        i = np.arange(len(rb))
        pts.append({"lambda": float(lam), "sec": float(sec[i, pick].mean()), "nll": float(nll[i, pick].mean()),
                    "share": {a: round(float((pick == k).mean()), 4) for k, a in enumerate(ARMS)}})

    def chord(c):  # lower envelope of mixtures of fixed arms at mean cost c
        best = np.inf
        for j in range(len(fixed)):
            for k in range(len(fixed)):
                (c0, n0), (c1, n1) = fixed[j], fixed[k]
                if c0 <= c <= c1 and c1 > c0:
                    best = min(best, n0 + (n1 - n0) * (c - c0) / (c1 - c0))
                elif abs(c - c0) < 1e-12:
                    best = min(best, n0)
        return best
    for p in pts:
        p["chord_nll"] = chord(p["sec"])
    # headline: the policy point at (about) half the all-d14 measured cost
    target = 0.5 * fixed[ARMS.index("d14")][0]
    h = min(pts, key=lambda p: abs(p["sec"] - target))
    lam = h["lambda"]; pick = np.argmax(pred - lam * cost_known[None], 1); i = np.arange(len(rb))
    pol_nll = nll[i, pick]; pol_sec = sec[i, pick]
    # matched-compute chord, per row: random mixture realized as expectation over the two bracketing arms
    rng = np.random.RandomState(23); up = rb.pid.values; P = np.unique(up)
    d14 = ARMS.index("d14"); none = 0
    w = pol_sec.mean() / fixed[d14][0]  # mixture weight on d14 at matched mean cost
    mix_nll = (1 - w) * nll[:, none] + w * nll[:, d14]
    diff = []
    for _ in range(2000):
        bs = rng.choice(P, len(P)); ix = np.concatenate([np.nonzero(up == p_)[0] for p_ in bs])
        diff.append(100 * (mix_nll[ix].mean() - pol_nll[ix].mean()) / mix_nll[ix].mean())
    out = {"seed": SEED, "n_live": int(len(rb)), "n_players_B": int(len(P)), "n_policy_fit_rows": int(len(ra)),
           "fixed": {a: {"sec": round(fixed[k][0], 4), "nll": round(fixed[k][1], 4)} for k, a in enumerate(ARMS)},
           "headline": {"target_sec": round(target, 4), "policy_sec": round(float(pol_sec.mean()), 4),
                        "policy_nll": round(float(pol_nll.mean()), 4), "mix_none_d14_nll": round(float(mix_nll.mean()), 4),
                        "policy_vs_mix_pct": round(float(100 * (mix_nll.mean() - pol_nll.mean()) / mix_nll.mean()), 3),
                        "ci95": [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)],
                        "share": h["share"],
                        "captured_pct_of_d14_gain": round(float(100 * (fixed[0][1] - pol_nll.mean()) / (fixed[0][1] - fixed[d14][1])), 1)},
           "frontier": pts,
           "measured_sec_per_arm": {a: {"mean": round(float(sec[:, k].mean()), 4), "median": round(float(np.median(sec[:, k])), 4),
                                        "p90": round(float(np.percentile(sec[:, k], 90)), 4)} for k, a in enumerate(ARMS)},
           "hardware": "Apple Silicon, 1 thread per engine, Hash 192 MB, Stockfish 17.1 release binary"}
    # stronger baseline: the lower envelope of ALL fixed tiers (random mixtures of the two tiers
    # bracketing the policy's measured cost), per row as the expectation of that mixture
    order = np.argsort([f[0] for f in fixed])
    cs = np.array([fixed[k][0] for k in order]); c = float(pol_sec.mean())
    j = int(np.clip(np.searchsorted(cs, c) - 1, 0, len(cs) - 2))
    k0, k1 = order[j], order[j + 1]; wk = (c - cs[j]) / (cs[j + 1] - cs[j])
    env_nll = (1 - wk) * nll[:, k0] + wk * nll[:, k1]
    diff2 = []
    rng2 = np.random.RandomState(23)
    for _ in range(2000):
        bs = rng2.choice(P, len(P)); ix = np.concatenate([np.nonzero(up == p_)[0] for p_ in bs])
        diff2.append(100 * (env_nll[ix].mean() - pol_nll[ix].mean()) / env_nll[ix].mean())
    out["headline"]["envelope_arms"] = [ARMS[k0], ARMS[k1]]
    out["headline"]["envelope_weight_on_deeper"] = round(float(wk), 3)
    out["headline"]["envelope_nll"] = round(float(env_nll.mean()), 4)
    out["headline"]["policy_vs_envelope_pct"] = round(float(100 * (env_nll.mean() - pol_nll.mean()) / env_nll.mean()), 3)
    out["headline"]["policy_vs_envelope_ci95"] = [round(float(np.percentile(diff2, 2.5)), 3), round(float(np.percentile(diff2, 97.5)), 3)]
    # each fixed tier vs d14 (paired rows, player bootstrap)
    out["fixed_vs_d14"] = {}
    for k, a in enumerate(ARMS):
        dd = []
        rng3 = np.random.RandomState(23)
        for _ in range(1000):
            bs = rng3.choice(P, len(P)); ix = np.concatenate([np.nonzero(up == p_)[0] for p_ in bs])
            dd.append(100 * (nll[ix, d14].mean() - nll[ix, k].mean()) / nll[ix, d14].mean())
        out["fixed_vs_d14"][a] = {"pct": round(float(100 * (nll[:, d14].mean() - nll[:, k].mean()) / nll[:, d14].mean()), 3),
                                  "ci95": [round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3)]}
    rb["policy_pick"] = [ARMS[k] for k in pick]
    rb[["base", "row", "pid", "elo", "policy_pick"] + [f"sec_{a}" for a in ARMS[1:]] + [f"live_nll_{a}" for a in ARMS]].to_parquet(
        f"{A}/sa56_e2e_rows_s{SEED}.parquet", index=False)
    json.dump(out, open(f"{A}/sa56_e2e_s{SEED}.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("fixed", "headline", "measured_sec_per_arm")}, indent=1))


if __name__ == "__main__":
    main()
