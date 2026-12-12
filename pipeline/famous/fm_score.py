"""Famous-players appendix: score one frozen camera-ready checkpoint on every champion decision and
write the PRIVATE per-decision log (cluster scratch only, never released; the table uses aggregates).

For each decision (keyed by player = champion, game_key, ply) the log records, for this model/seed:
  prior (Maia-3 23M, from the featurized cache): the 16 candidates (vocab index and UCI), their
    full-softmax probabilities, the played move's probability, rank in the full distribution,
    entropy, prior top-1 hit;
  model: per-candidate residual nudge (the zero-initialized head's delta), final probabilities of the
    16 candidates after the full-vocabulary softmax, NLL and top-1 of the played move,
    KL(model || Maia-3) over all legal moves, change in the played move's probability;
  set-transformer attention: every layer x head, 17x17 including the context token (float16 blob;
    offset-0 rows only), and the last layer's head-mean attention from the context token to each
    candidate;
  engine (Stockfish 17.1 depth 14, fm_sidecar_v8): the 5 normalized features per candidate as the
    model sees them (scored flag, evaluation, loss vs best, engine rank, engine-top flag), the raw
    centipawns and ranks, depth reached; nodes and time per search are joined later from the raw
    search outputs (famous/fm_assemble.py).
The forward pass is TXTC.forward unrolled layer by layer so attention weights can be read; the
script asserts it reproduces the model's own output (max |dlogp| < 1e-4) on the first batch.

Inputs : data/movehead_cache/fm_<type>_<off>/*.npz (Maia-3 23M features), fm_sidecar_v8, fm_masks,
         data/positions/fm_<type>_<off>/*.parquet (keys), checkpoint INIT.
Output : $RUN_ROOT/famous/log/<RUN>/<dir>/part_NNNN.parquet (one per loader group) + DONE.
Env    : RUN (e.g. fm_W_s0), INIT (checkpoint), SEED, NO_ENGINE=1 for the no-engine model.

  OUT_DIR=<tmp> MODE=eval SIDECAR=fm_sidecar_v8 MASK_DIR=data/movehead_cache/fm_masks RUN=fm_W_s0 \
      INIT=../runs/e1w_W_s0/base_3k.pt SEED=0 ../env/venv/bin/python famous/fm_score.py   (from code/)
"""
from __future__ import annotations

import glob, os, sys
from pathlib import Path

import numpy as np, pandas as pd, torch

sys.path.insert(0, "rebuttal"); sys.path.insert(0, "train"); sys.path.insert(0, "lib")
os.environ.setdefault("OUT_DIR", "/tmp/fm_score_unused")
import train_rb as rb  # noqa: E402  (reads MODE/SIDECAR/MASK_DIR/NO_ENGINE from the environment)
from move_vocab import _build_vocab, mirror_uci  # noqa: E402

RUN = os.environ["RUN"]
OUTD = Path(os.environ["RUN_ROOT"]) / "famous" / "log" / RUN; OUTD.mkdir(parents=True, exist_ok=True)
os.chmod(OUTD.parent, 0o700)
VOCAB = _build_vocab()
torch.set_grad_enabled(False)


def forward_internals(m, T, ix):
    ml = T["ml"][ix].float(); lm = T["lm"][ix].float(); hb = T["hid"][ix].float(); ib = T["imp"][ix].float()
    cib, tok, vb, tcf = T["ci"][ix], T["tok"][ix], T["val"][ix], T["tcf"][ix]
    hb = hb / (hb.norm(dim=1, keepdim=True) + 1e-6)
    ct = m.ct(torch.cat([m.le(ml), m.ae(ib), m.he(hb), tcf], -1)).unsqueeze(1)
    cand = m.tp(torch.cat([tok, m.me(cib) * vb.unsqueeze(-1)], -1))
    pad = torch.cat([torch.zeros(len(ml), 1), (vb == 0).float()], 1).bool()
    x = torch.cat([ct, cand], 1)
    attn = []
    for layer in m.enc.layers:
        w = layer.self_attn(x, x, x, key_padding_mask=pad, need_weights=True, average_attn_weights=False)[1]
        attn.append(w)
        x = layer(x, src_key_padding_mask=pad)
    if m.enc.norm is not None:
        x = m.enc.norm(x)
    delta = m.dl(x[:, 1:]).squeeze(-1) * vb
    resid = torch.zeros_like(ml); resid.scatter_add_(1, cib, delta)
    lmask = torch.clamp(torch.log(lm), min=-1e9)
    lpm = torch.log_softmax(ml + resid + lmask, -1)
    lp3 = torch.log_softmax(ml + lmask, -1)
    return lpm, lp3, delta, torch.stack(attn, 1)  # attn: (B, L, heads, 17, 17)


DIRS = None  # cache dirs to score; None = every fm_* dir (famous/fm79_score.py sets the m79_fm_* dirs)


def main():
    m = rb.make_model(); rb.load_init(m, os.environ["INIT"]); m.eval()
    L = rb.Loader()
    dirs = DIRS or sorted(Path(p).name for p in glob.glob("data/movehead_cache/fm_*_*") if "masks" not in p and "sidecar" not in p)
    checked = False
    for d in dirs:
        out_p = OUTD / d  # one part file per loader group: <dir>/part_NNNN.parquet; DONE marks completion
        if (out_p / "DONE").exists():
            continue
        out_p.mkdir(exist_ok=True)
        fs = rb.files(d)
        keys = {i: pd.read_parquet(f"data/positions/{d[4:] if d.startswith('m79_') else d}/{Path(f).stem.split('__')[-1]}.parquet",
                                   columns=["champion", "game_key", "ply", "fen", "target_move"]) for i, f in enumerate(fs)}
        for gi, D in L.groups(fs, rb.SIDECAR, with_index=True):
            part = out_p / f"part_{gi:04d}.parquet"
            if part.exists():
                continue
            rec = []
            T = rb.to_gpu(D, not rb.NO_ENGINE)
            N = len(T["tg"])
            for i in range(0, N, 1024):
                ix = slice(i, min(N, i + 1024))
                lpm, lp3, delta, att = forward_internals(m, T, ix)
                if not checked:
                    ref, _, _ = rb.fwd(m, T, ix)
                    gap = (ref - lpm).abs().max().item()
                    assert gap < 1e-4, f"unrolled forward differs from the model: {gap}"
                    print(f"forward check ok (max |dlogp| {gap:.2e})", flush=True); checked = True
                tg = T["tg"][ix]; ci = T["ci"][ix]; vb = T["val"][ix]
                p3, pm = lp3.exp(), lpm.exp()
                ent3 = -(p3 * torch.where(p3 > 0, lp3, torch.zeros_like(lp3))).sum(1)
                kl = (pm * torch.where(pm > 0, lpm - lp3, torch.zeros_like(lpm))).sum(1)
                lp3t, lpmt = lp3.gather(1, tg[:, None])[:, 0], lpm.gather(1, tg[:, None])[:, 0]
                rank3 = (lp3 > lp3t[:, None]).sum(1) + 1
                ctx = att[:, -1, :, 0, 1:].mean(1)  # last layer, head mean, context -> candidates
                tok = T["tok"][ix]
                for j in range(len(tg)):
                    k = i + j
                    sh, row = int(D["shard"][k]), int(D["row"][k])
                    meta = keys[sh].iloc[row]
                    white = meta.fen.split()[1] == "w"
                    cidx = ci[j].numpy(); valid = vb[j].numpy() > 0
                    uci = [(VOCAB[c] if white else mirror_uci(VOCAB[c])) if valid[n] else "" for n, c in enumerate(cidx)]
                    rec.append({
                        "player": meta.champion, "game_key": meta.game_key, "ply": int(meta.ply), "dir": d,
                        "played": meta.target_move, "cand_idx": cidx.astype(np.int16), "cand_uci": uci,
                        "prior_p": p3[j, ci[j]].numpy().astype(np.float32), "prior_played_p": float(lp3t[j].exp()),
                        "prior_played_rank": int(rank3[j]), "prior_entropy": float(ent3[j]),
                        "prior_top1": bool(lp3[j].argmax() == tg[j]),
                        "nudge": delta[j].numpy().astype(np.float32), "model_p": pm[j, ci[j]].numpy().astype(np.float32),
                        "nll_prior": float(-lp3t[j]), "nll_model": float(-lpmt[j]), "model_top1": bool(lpm[j].argmax() == tg[j]),
                        "kl_model_prior": float(kl[j]), "d_played_p": float(lpmt[j].exp() - lp3t[j].exp()),
                        "ctx_attn": ctx[j].numpy().astype(np.float16),
                        "attn_f16": att[j].numpy().astype(np.float16).tobytes() if d.endswith("_0") else b"",
                        "engine_feat": tok[j, :, 4:9].numpy().astype(np.float16).reshape(-1),  # 16 x 5, row-major
                        "sf_cp": D["sf_cp"][k].astype(np.int32), "sf_rank": D["sf_rank"][k].astype(np.int8),
                        "sf_valid": int(D["sf_valid"][k]), "cand_valid": valid})
            pd.DataFrame(rec).to_parquet(str(part) + ".tmp", index=False)
            os.replace(str(part) + ".tmp", part)
            print(f"{RUN} {d} group {gi}: {len(rec)} decisions", flush=True)
        (out_p / "DONE").touch()


if __name__ == "__main__":
    main()
