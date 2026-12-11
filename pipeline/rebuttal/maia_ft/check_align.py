"""Mandatory alignment check before the fine-tune: recompute frozen Maia-3 logits from the
cache planes for N random cached rows (stratified over the train and query splits) and compare with the npz
`maia_logits` (fp16) of the same (shard,row). Also checks the cached legal mask against
maia3.dataset.get_legal_moves_mask on the parquet FEN, and the target index. Exits 1 if
max |diff| over legal moves exceeds TOL.

  N=300 python rebuttal/maia_ft/check_align.py
"""
import glob, json, os, sys

import numpy as np, torch

sys.path.insert(0, os.path.dirname(__file__))
from m3 import load_maia, logp
from build_cache import CACHE, PDIR

N = int(os.environ.get("N", "300"))
TOL = float(os.environ.get("TOL", "0.05"))


def main():
    import chess, pandas as pd
    from maia3.dataset import get_legal_moves_mask
    from maia3.utils import get_all_possible_moves, mirror_move
    m2i = {m: i for i, m in enumerate(get_all_possible_moves())}
    torch.set_grad_enabled(False)
    model = load_maia("cpu")
    rng = np.random.default_rng(0)
    splits = sorted({f.split("/")[-2] for f in glob.glob(f"{CACHE}/*/*.npz")} - {"weights", "checks"})
    picks = []
    for s in splits:  # stratified: N // len(splits) rows per split, <= 10 per shard
        got = 0
        for f in rng.permutation(sorted(glob.glob(f"{CACHE}/{s}/*.npz"))):
            c = np.load(f)
            k = min(10, len(c["row"]), N // len(splits) - got)
            for j in rng.choice(len(c["row"]), k, replace=False):
                picks.append((f, int(j)))
            got += k
            if got >= N // len(splits):
                break
    per = {}
    for f, j in picks:
        split, base = f.split("/")[-2], os.path.basename(f)
        r_ = per.setdefault(split, {"n": 0, "max_abs_legal": 0.0, "max_abs_all": 0.0, "legal_mismatch": 0,
                                    "tgt_mismatch": 0, "argmax_mismatch": 0, "nll_cached": 0.0, "nll_recomputed": 0.0})
        c = np.load(f)
        r = int(c["row"][j])
        z = np.load(f"data/movehead_cache/{split}/{base}")
        T = lambda k: torch.from_numpy(np.asarray(c[k][j:j + 1]))
        lp, lg = logp(model, T("planes"), T("es"), T("eo"), T("legal"))
        ref = torch.from_numpy(z["maia_logits"][r].astype(np.float32))
        lm = torch.from_numpy(z["legal_mask"][r].astype(bool))
        d = (lg[0] - ref).abs()
        t = int(c["tgt"][j])
        r_["n"] += 1
        r_["max_abs_legal"] = round(max(r_["max_abs_legal"], float(d[lm].max())), 4)
        r_["max_abs_all"] = round(max(r_["max_abs_all"], float(d.max())), 4)
        r_["argmax_mismatch"] += int(lg[0].masked_fill(~lm, -1e9).argmax() != ref.masked_fill(~lm, -1e9).argmax())
        r_["nll_cached"] += float(-torch.log_softmax(ref.masked_fill(~lm, float("-inf")), -1)[t])
        r_["nll_recomputed"] += float(-lp[0, t])
        row = pd.read_parquet(f"data/positions/{PDIR.get(split, split)}/{base.split('__')[1][:-4]}.parquet",
                              columns=["fen", "target_move"]).iloc[r]
        b = chess.Board(row.fen)
        r_["legal_mismatch"] += int(not torch.equal(get_legal_moves_mask(b, m2i), lm))
        u = row.target_move if b.turn == chess.WHITE else mirror_move(row.target_move)
        r_["tgt_mismatch"] += int(m2i.get(u, -1) != t)
    for r_ in per.values():
        r_["nll_cached"] = round(r_["nll_cached"] / r_["n"], 4); r_["nll_recomputed"] = round(r_["nll_recomputed"] / r_["n"], 4)
        r_["pass"] = r_["max_abs_legal"] <= TOL and r_["legal_mismatch"] == 0 and r_["tgt_mismatch"] == 0
    res = {"n": len(picks), "tol": TOL, "per_split": per, "max_abs_legal": max(r_["max_abs_legal"] for r_ in per.values())}
    res["pass"] = all(r_["pass"] for r_ in per.values())
    print(json.dumps(res), flush=True)
    os.makedirs(f"{CACHE}/checks", exist_ok=True)
    json.dump(res, open(f"{CACHE}/checks/align.json", "w"), indent=1)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
