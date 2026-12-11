"""Score every eval decision under all heads and dump ONE wide per-row parquet
(a superset of metrics, so any table/plot can be derived later without rescoring):

  heads: prior (human prior), noeng (twin A), eng (twin B / Matilda base),
         generic (personalized model, generic id), personal (personalized, real id)
  per head, per row: nll, prob_played, top1_correct, rank_of_played
  plus: game_id, ply, rank, band, pid, seen_player, target, prior engine context
        (played_is_cand, played_scored, played_search_top1, search_covered)

  python eval/eval_rerank.py
Writes data/rerank/eval/perrow.parquet + _provenance.json
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, "lib")
from rerank_model import TXGO, tensors, to, load_cache, dev, K

BUF = 40


def per_row(lp, tg):
    """(nll, prob_played, top1_correct, rank_of_played) for a log-prob batch."""
    ltg = lp.gather(1, tg[:, None]).squeeze(1)
    nll = -ltg
    top1 = (lp.argmax(1) == tg)
    rank = (lp > ltg[:, None]).sum(1) + 1
    return nll.cpu().numpy(), torch.exp(ltg).cpu().numpy(), top1.cpu().numpy(), rank.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/rerank")
    args = ap.parse_args()
    CACHE = args.cache; CKPT = f"{CACHE}/checkpoints"; OUT = f"{CACHE}/eval"
    man = json.load(open(f"{CACHE}/manifest.json"))
    n_players = man["n_players"]
    bname = {b[0]: b[1] for b in man["bands"]}
    os.makedirs(OUT, exist_ok=True)
    eval_files = sum([sorted(glob.glob(f"{CACHE}/{b[1]}_eval/*.npz")) for b in man["bands"]], [])

    def load(name):
        m = TXGO(n_players=n_players).to(dev)
        m.load_state_dict(torch.load(f"{CKPT}/{name}.pt", map_location=dev)); m.eval()
        return m
    m_noeng, m_eng, m_mat = load("base_A"), load("base_B"), load("matilda")

    recs = []
    with torch.no_grad():
        for i in range(0, len(eval_files), BUF):
            d = load_cache(eval_files[i:i + BUF])
            Te = tensors(d, use_engine=True)          # engine features on
            Ta = tensors(d, use_engine=False)         # engine features zeroed (twin A input)
            pid = torch.as_tensor(np.asarray(d["pid"], np.int64)).clamp_min(0)
            gid = d["game_id"].astype(str); ply = np.asarray(d["ply"]); rank = np.asarray(d["rank"])
            band = np.asarray(d["band"]); pid_np = np.asarray(d["pid"]); tgt = np.asarray(d["target"])
            cand = np.asarray(d["cand_vocab"]); scored = np.asarray(d["scored"]); eng = np.asarray(d["eng"])
            n = len(tgt)
            for j in range(0, n, 2048):
                sl = slice(j, j + 2048)
                be, ba = to(Te, sl), to(Ta, sl)
                pj = pid[sl].to(dev); tg = be["tg"]
                heads = {
                    "prior":   torch.log_softmax(be["blog"], -1),
                    "noeng":   m_noeng(ba["blog"], ba["own"], ba["val6"], ba["cib"], ba["tok"], ba["val"], ba["tcf"], pid=None, style=False),
                    "eng":     m_eng(be["blog"], be["own"], be["val6"], be["cib"], be["tok"], be["val"], be["tcf"], pid=None, style=False),
                    "generic": m_mat(be["blog"], be["own"], be["val6"], be["cib"], be["tok"], be["val"], be["tcf"], pid=torch.zeros_like(pj), style=True),
                    "personal": m_mat(be["blog"], be["own"], be["val6"], be["cib"], be["tok"], be["val"], be["tcf"], pid=pj, style=True),
                }
                cols = {}
                for hn, lp in heads.items():
                    nll, pp, t1, rk = per_row(lp, tg)
                    cols[f"nll_{hn}"] = nll; cols[f"prob_{hn}"] = pp
                    cols[f"top1_{hn}"] = t1.astype(np.int8); cols[f"rank_{hn}"] = rk.astype(np.int16)
                # prior engine context for the PLAYED move
                cj = cand[sl]; sj = scored[sl]; ej = eng[sl]; tj = tgt[sl]
                is_cand = (cj == tj[:, None])
                played_is_cand = is_cand.any(1)
                pos = is_cand.argmax(1)
                r = np.arange(len(tj))
                played_scored = (sj[r, pos] == 1) & played_is_cand
                played_search_top1 = (ej[r, pos, 5] == 1) & played_scored
                search_covered = sj.any(1)
                recs.append(pd.DataFrame({
                    "game_id": gid[sl], "ply": ply[sl].astype(np.int32), "rank": rank[sl].astype(np.int8),
                    "band": np.array([bname[int(b)] for b in band[sl]]), "pid": pid_np[sl].astype(np.int32),
                    "seen_player": (pid_np[sl] > 0), "target": tj.astype(np.int16),
                    "played_is_cand": played_is_cand, "played_scored": played_scored,
                    "played_search_top1": played_search_top1, "search_covered": search_covered,
                    **cols}))
            print(f"  scored shards {i}-{i + BUF} ({sum(len(x) for x in recs):,} rows)", flush=True)

    df = pd.concat(recs, ignore_index=True)
    df.to_parquet(f"{OUT}/perrow.parquet", index=False)
    prov = {"n_rows": len(df), "n_players": n_players, "heads": ["prior", "noeng", "eng", "generic", "personal"],
            "checkpoints": {n: f"{CKPT}/{n}.pt" for n in ("base_A", "base_B", "matilda")},
            "k": K, "prior_selfcheck_maxabs": float(np.abs(df["nll_prior"] + np.log(df["prob_prior"].clip(1e-12))).max())}
    json.dump(prov, open(f"{OUT}/perrow_provenance.json", "w"), indent=2)
    print(f"EVAL DONE -> {OUT}/perrow.parquet  ({len(df):,} rows, {len(df.columns)} cols)", flush=True)


if __name__ == "__main__":
    main()
