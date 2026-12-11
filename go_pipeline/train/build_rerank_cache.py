"""Assemble the re-ranker train/eval cache by joining the frozen human prior
(featurize npz) + search oracle (annotation parquet) + player identity & time
control (select parquet). Dataset-parameterized:

  --dataset kgs  (default): claim/mid bands, rank-conditioned prior, KGS players
  --dataset pro           : single pro band, proyear-conditioned prior, pro players

For each decision we store the prior policy (362), ownership (361), value summary
(6, standardized by TRAIN stats), the played-move target + prior log-prob, the
mover's player id, and the top-k candidate block (cand vocab, cand log-prob, the
6 raw engine features + a `scored` gate). Deterministic; resumable per shard.

  python train/build_rerank_cache.py --dataset pro
Outputs <cache>/<band>_<split>/shard_XXXX.npz + <cache>/manifest.json
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd

sys.path.insert(0, "lib")
from rerank_model import K, VOCAB

ENG_COLS = ["winrate", "score_lead", "lead_loss", "search_order", "visit_share", "is_search_top1"]


def config(dataset, suffix=""):
    if dataset == "kgs":
        return dict(
            feat=f"data/feat{suffix}", out=f"data/rerank{suffix}",   # suffix e.g. _hist
            tranches={"claim_train_p0": ("claim", "train", 0), "claim_eval_p0": ("claim", "eval", 0),
                      "mid_train_p0": ("mid", "train", 1), "mid_eval_p0": ("mid", "eval", 1)},
            sel_path=lambda tr: f"data/positions/select_ann/{tr}",
            ann=lambda band: f"data/annotate{suffix}/annotation_{band}.parquet",
            player_key="mover", bands=[[0, "claim"], [1, "mid"]])
    return dict(  # pro (suffix e.g. _pre for the pre-AlphaGo-era contrast)
        feat=f"data/feat_pro{suffix}", out=f"data/rerank_pro{suffix}",
        tranches={"pro_train": ("pro", "train", 2), "pro_eval": ("pro", "eval", 2)},
        sel_path=lambda tr: f"data/positions_pro{suffix}/select/{tr}",
        ann=lambda band: f"data/annotate_pro{suffix}/annotation_{band}.parquet",
        player_key="mover_pid", bands=[[2, "pro"]])


def parse_byoyomi(ot):
    try:
        m = re.search(r"x\s*(\d+)", str(ot)); return float(m.group(1)) if m else 0.0
    except Exception:
        return 0.0


def sel_lookup(tranche, cfg):
    fs = sorted(glob.glob(f"{cfg['sel_path'](tranche)}/*.parquet"))
    pk = cfg["player_key"]
    df = pd.concat([pd.read_parquet(f, columns=["game_id", "ply", pk, "tm", "ot"]) for f in fs], ignore_index=True)
    df = df.rename(columns={pk: "pkey"})
    df["byo"] = df["ot"].map(parse_byoyomi)
    df["tm"] = pd.to_numeric(df["tm"], errors="coerce").fillna(0.0)
    df["game_id"] = df["game_id"].astype(str)
    return df.drop_duplicates(["game_id", "ply"]).set_index(["game_id", "ply"])


def topk_candidates(policy):
    idx = np.argpartition(-policy, K, axis=1)[:, :K]
    rows = np.arange(policy.shape[0])[:, None]
    order = np.argsort(-policy[rows, idx], axis=1)
    cand = idx[rows, order].astype(np.int16)
    p = policy[rows, cand].astype(np.float32)
    return cand, np.log(np.clip(p, 1e-12, None)).astype(np.float32)


def train_value_stats(cfg):
    s = np.zeros(6); ss = np.zeros(6); n = 0
    for tr, (b, sp, _) in cfg["tranches"].items():
        if sp != "train":
            continue
        for f in sorted(glob.glob(f"{cfg['feat']}/{tr}/positions_*.npz")):
            v = np.load(f)["value"].astype(np.float64)
            s += v.sum(0); ss += (v * v).sum(0); n += len(v)
    mean = s / n
    return mean.astype(np.float32), np.sqrt(np.clip(ss / n - mean ** 2, 1e-8, None)).astype(np.float32), n


def build_pid_map(cfg):
    keys = set()
    for tr, (b, sp, _) in cfg["tranches"].items():
        if sp != "train":
            continue
        for f in sorted(glob.glob(f"{cfg['sel_path'](tr)}/*.parquet")):
            keys.update(pd.read_parquet(f, columns=[cfg["player_key"]])[cfg["player_key"]].dropna().astype(str).unique())
    return {m: i + 1 for i, m in enumerate(sorted(keys))}


def assemble_shard(feat_npz, band, ann_idx, sel, pid_map, vmean, vstd, out_path):
    if os.path.exists(out_path):
        return None
    z = np.load(feat_npz)
    policy = z["policy"].astype(np.float32); N = len(policy)
    cand, cand_logp = topk_candidates(policy)
    gid = z["game_id"].astype(str); ply = z["ply"].astype(np.int64)

    long = pd.DataFrame({"game_id": np.repeat(gid, K), "ply": np.repeat(ply, K),
                         "cand_vocab": cand.reshape(-1).astype(np.int64)})
    merged = long.merge(ann_idx, on=["game_id", "ply", "cand_vocab"], how="left")
    scored = merged["winrate"].notna().to_numpy().reshape(N, K).astype(np.int8)
    eng = np.stack([merged[c].fillna(0.0).to_numpy().reshape(N, K) for c in ENG_COLS], -1).astype(np.float32)

    sub = sel.reindex(pd.MultiIndex.from_arrays([gid, ply]))
    pid = np.array([pid_map.get(str(k), 0) for k in sub["pkey"].to_numpy()], np.int32)
    tm = np.nan_to_num(sub["tm"].to_numpy().astype(np.float32)); byo = np.nan_to_num(sub["byo"].to_numpy().astype(np.float32))
    tcf = np.stack([np.log1p(tm) / 7.0, np.log1p(byo) / 5.0], -1).astype(np.float32)
    value = ((z["value"].astype(np.float32) - vmean) / vstd).astype(np.float32)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, policy=policy.astype(np.float16), ownership=z["ownership"].astype(np.float16),
        value=value, target=z["target"].astype(np.int16), rank=z["rank"].astype(np.int8), ply=ply.astype(np.int16),
        target_logp=z["target_logp"].astype(np.float32), pid=pid, cand_vocab=cand, cand_logp=cand_logp,
        eng=eng, scored=scored, tcf=tcf, game_id=z["game_id"], band=np.full(N, band, np.int8))
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kgs", "pro"], default="kgs")
    ap.add_argument("--suffix", default="", help="dir suffix: pro e.g. _pre (pre-AlphaGo contrast); kgs/pro _hist (history-aware prior)")
    args = ap.parse_args()
    cfg = config(args.dataset, args.suffix)
    os.makedirs(cfg["out"], exist_ok=True)
    print(f"[{args.dataset}] computing train value stats + player map ...", flush=True)
    vmean, vstd, ntrain = train_value_stats(cfg)
    pid_map = build_pid_map(cfg)
    print(f"  train decisions={ntrain:,} players={len(pid_map):,}", flush=True)

    ann_cache = {}
    for _, name in cfg["bands"]:
        a = pd.read_parquet(cfg["ann"](name)); a["game_id"] = a["game_id"].astype(str); ann_cache[name] = a
    total = 0
    for tr, (band, split, bint) in cfg["tranches"].items():
        sel = sel_lookup(tr, cfg)
        shards = sorted(glob.glob(f"{cfg['feat']}/{tr}/positions_*.npz"))
        print(f"[{tr}] {len(shards)} shards, band={band} split={split}", flush=True)
        for i, f in enumerate(shards):
            op = f"{cfg['out']}/{band}_{split}/shard_{i:04d}.npz"
            n = assemble_shard(f, bint, ann_cache[band], sel, pid_map, vmean, vstd, op)
            if n is not None:
                total += n; print(f"  {os.path.basename(op)}: {n:,} decisions", flush=True)
    json.dump({"value_mean": vmean.tolist(), "value_std": vstd.tolist(), "n_players": len(pid_map),
               "n_train_decisions": int(ntrain), "k": K, "vocab": VOCAB, "eng_cols": ENG_COLS,
               "dataset": args.dataset, "bands": cfg["bands"], "pid_map": pid_map},
              open(f"{cfg['out']}/manifest.json", "w"))
    print(f"cache built: {total:,} new decisions -> {cfg['out']}", flush=True)


if __name__ == "__main__":
    main()
