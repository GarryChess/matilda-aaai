"""Paper-prose number conformance: every hand-typed headline number in the
shared body (paper/aaai/body.tex, used by both variants) must (a) literally
appear in the tex and (b) match its source artifact within print rounding.
Generated tables are covered by their generators; this guards the PROSE.

Exception: numbers derived from re-FITTED embeddings (the post-hoc
identity-vs-Elo ladder, the k-shot curve, and the club post-hoc R² probe)
are training outputs, not deterministic scoring; after a cascade refit they
verify within a refit tolerance (±0.25pp for identity gains, ±0.02 for R²;
printed as PASS~) and exactly against the released fitted artifacts.

RETRAINED=1 (REPRODUCE Part 2): the canonical chain was retrained, so every
model-derived number carries MPS training variability (~3 decimals of NLL,
amplified on small slices). Checks then verify against the paper within a
retrain tolerance -- ±0.5pp for model-derived gains, ±2.5pp for small-n case
studies (famous players, per-move-class slices, probes; printed PASS≈) --
while data-derived checks stay exact and a structural block enforces the
paper's qualitative claims (monotone 2800+ gradient, 3000+ within ±2pp,
positive identity). Exact conformance is the released-checkpoint mode.

  .venv/bin/python tools/verify_paper_numbers.py     # exits 1 on any failure
  RETRAINED=1 .venv/bin/python tools/verify_paper_numbers.py   # after Part 2
"""
from __future__ import annotations
import json, math, os, re as _re, sys

RETRAINED = os.environ.get("RETRAINED") == "1"
RETRAIN_TOL, RETRAIN_TOL_CASE = 0.5, 2.5  # pp; see docstring

MC = "data/movehead_cache/"
BODY = open("../paper/aaai/body.tex").read().replace("\n", " ")
APPX = " ".join(open(f"../paper/shared/appendix_{a}.tex").read().replace("\n", " ")
                for a in ("quali", "audits", "training", "go", "checkpoints"))
FAIL = 0
if RETRAINED:
    print("RETRAINED mode: retrain tolerances on model-derived checks (PASS≈); "
          "data-derived checks exact; structural invariants enforced")


def j(p):
    return json.load(open(MC + p))


REFIT_TOL = 0.25  # pp; see the tolerance note in REPRODUCE.md


def check(name, quoted_tex, artifact_value, quoted_value, tol=0.005, where=None,
          refit=False, strict=False, case=False):
    """quoted_tex must appear in the body (or appendices if where='appx');
    quoted_value must equal artifact_value after rounding. refit=True marks
    numbers derived from re-FITTED embeddings (gradient training, ~3-decimal
    MPS reproducibility, not deterministic scoring): exact against the
    released fitted artifacts, ±REFIT_TOL pp after a cascade refit (PASS~).
    Under RETRAINED=1, non-strict checks additionally allow the retrain
    tolerance (case=True: small-n case study, the wider band; PASS≈);
    strict=True marks data-derived numbers that no retrain may move."""
    global FAIL
    in_tex = quoted_tex in (APPX if where == "appx" else BODY)
    d = abs(artifact_value - quoted_value)
    ok_val = d <= tol + 1e-9
    soft_tol = REFIT_TOL if refit is True else float(refit or 0)
    if RETRAINED and not strict:
        soft_tol = max(soft_tol, RETRAIN_TOL_CASE if case else RETRAIN_TOL)
    soft = not ok_val and d <= soft_tol + 1e-9
    ok = in_tex and (ok_val or soft)
    FAIL += 0 if ok else 1
    tag = "PASS≈" if ok and soft and RETRAINED else "PASS~" if ok and soft else "PASS " if ok else "FAIL "
    note = ("  (retrain tolerance vs released-checkpoint numbers)" if soft and RETRAINED
            else "  (refit tolerance; exact with the released fitted artifacts)" if soft else "")
    print(f"{tag} {name}  tex={'yes' if in_tex else 'MISSING'} "
          f"artifact={artifact_value:+.3f} quoted={quoted_value:+.3f}" + note)


be = j("band_eval_elite.json")
ci = j("cis_elite.json")
ph = j("checkpoints/base_hi/posthoc_lostyle_3k.json")
ks = {k: j(f"checkpoints/base_hi/posthoc_lostyle_3k_k{k}.json") for k in (10, 50, 100, 500)}
et = j("engine_twins.json")
pr = j("disentangle_probe_elite.json")
sk = j("band_eval_seenkey_elite.json")
rb = j("robustness_slices_elite.json")
lo = j("loelo_eval_bands_elite.json")
fp = j("famous_players_elite.json")["players"]

# --- main bands (abstract + contributions quote 1-decimal, section quotes 2) ---
check("band 2500-2600", "$+0.46\\%$ at", be["2500-2600"]["base_vs_m3_pct"], 0.46)
check("band 2800-2900", "$+4.3\\%$", round(be["2800-2900"]["base_vs_m3_pct"], 1), 4.3)
check("band 2900-3000", "$+11.9\\%$", round(be["2900-3000"]["base_vs_m3_pct"], 1), 11.9)
check("band 3000+", "$+21.9\\%$", round(be["3000-4000"]["base_vs_m3_pct"], 1), 21.9)
check("overall identity", "$+0.41\\%$", round(ci["main"]["2500-4000"]["identity"]["point"], 2), 0.41)
check("GM identity range lo", "$+1.1$--$1.5\\%$", round(be["3000-4000"]["identity_pct"], 1), 1.1)
check("GM identity range hi", "$+1.1$--$1.5\\%$", round(be["2900-3000"]["identity_pct"], 1), 1.5)
check("blitz 3000+", "$+18.5\\%$", round(be["3000-4000_blitz"]["base_vs_m3_pct"], 1), 18.5)
check("abstract 3000+ blitz identity", "a further $1.8\\%$ and", round(be["3000-4000_blitz"]["identity_pct"], 1), 1.8)
check("abstract blitz top1 m3", "from $60.1\\%$ to $66.1\\%$", round(100 * be["3000-4000_blitz"]["top1_m3"], 1), 60.1)
check("abstract blitz top1 base", "from $60.1\\%$ to $66.1\\%$", round(100 * be["3000-4000_blitz"]["top1_base"], 1), 66.1)
check("abstract style top1 pp", "$+0.2$ percentage points (pp) respectively", round(100 * (be["3000-4000_blitz"]["top1_personal"] - be["3000-4000_blitz"]["top1_base"]), 1), 0.2)

if RETRAINED:
    # Structural invariants a faithful retrain must reproduce regardless of
    # seed noise: the paper's qualitative claims, checked hard.
    grad = [be[b]["base_vs_m3_pct"] for b in
            ("2500-2600", "2800-2900", "2900-3000", "3000-4000")]
    mono = all(a < b for a, b in zip(grad, grad[1:]))
    top_ok = abs(grad[-1] - 21.9) <= 2.0
    id_ok = ci["main"]["2500-4000"]["identity"]["point"] > 0
    for nm, ok in [("retrain structure: monotone 2800+ gradient "
                    + "/".join(f"{g:+.1f}" for g in grad), mono),
                   ("retrain structure: 3000+ gain within ±2pp of +21.9", top_ok),
                   ("retrain structure: overall identity positive", id_ok)]:
        FAIL += 0 if ok else 1
        print(("PASS " if ok else "FAIL ") + nm)

# --- k-shot (Figure 4 prose; refit-derived) ---
check("k=10", "$k{=}10$ ($-0.79\\%$)", round(ks[10]["identity_overall"], 2), -0.79, where="appx", refit=True)
check("k=100", "$+0.29\\%$ at $k{=}100$", round(ks[100]["identity_overall"], 2), 0.29, where="appx", refit=True)
check("k=500", "$+0.94\\%$ at $k{=}500$", round(ks[500]["identity_overall"], 2), 0.94, where="appx", refit=True)
if ks[50]["identity_overall"] < 0 < ks[100]["identity_overall"]:
    print("PASS  break-even near k=60 (sign change between k=50 and k=100)")
elif ks[10]["identity_overall"] < 0 < ks[100]["identity_overall"]:
    print("PASS~ break-even in (10,100) (k=50 sign flipped under refit; "
          "the released fitted artifacts place it in (50,100))")
else:
    FAIL += 1
    print("FAIL  break-even: no sign change between k=10 and k=100")

# --- prototype-init k-shot (Maia4All-mechanism ablation; refit-derived) ---
try:
    pk10 = j("checkpoints/base_hi/posthoc_lostyle_3k_proto_k10.json")
    pprobe = j("disentangle_probe_proto.json")
    check("proto k=0", "$+0.81\\%$ with no fitting", round(pk10["init_only"]["identity_overall"], 2), 0.81, where="appx", refit=True)
    check("proto k=10", "$+0.83\\%$ at $k{=}10$", round(pk10["identity_overall"], 2), 0.83, where="appx", refit=True)
    check("proto probe R2", "rises to $0.48$", round(pprobe["club_posthoc"]["r2"], 2), 0.48, where="appx", refit=0.05)
except FileNotFoundError:
    print("SKIP  prototype-init checks (proto artifacts not built; cascade step 3b/3c)")

# --- identity-vs-Elo (Figure 3 prose; refit-derived) ---
check("idElo 2250-2500", "$+0.28\\%$ at $2250$--$2500$", round(ph["identity_2250-2500"], 2), 0.28, refit=True)
check("idElo 1000-1250", "$+1.39\\%$ at $1000$--$1250$", round(ph["identity_1000-1250"], 2), 1.39, refit=True)
check("idElo overall", "$+1.10\\%$ [$1.05,1.15$]", round(ci["lostyle"]["1000-2500"]["identity"]["point"], 2), 1.10, refit=True)

# --- engine marginals ---
check("twinA overall", "gains only $+0.5\\%$ over Maia-3", round(et["2800-4000"]["twinA_vs_m3"], 1), 0.5)
check("twinA bands", "($+0.54$/$+0.39$/$+0.48$", round(et["2800-2900"]["twinA_vs_m3"], 2), 0.54)
check("sf 2800-2900", "$+2.3\\%$ relative", round(et["2800-2900"]["sf_marginal"], 1), 2.3)
check("sf 3000+", "$+9.6$ vs $+6.6$", round(et["3000-4000"]["sf_marginal"], 1), 9.6)
check("sf-with-engine abs 3000+", "$+10.1\\%$ over Maia-3 at $3000+$", round(et["3000-4000"]["sf_vs_m3"], 1), 10.1)
check("lc0 3000+", "$+9.6$ vs $+6.6$", round(et["3000-4000"]["lc0_marginal"], 1), 6.6)

# --- probes, robustness ---
check("probe club", "$R^2{=}0.12$", round(pr["club_posthoc"]["r2"], 2), 0.12, refit=0.02)
check("probe token", "$R^2{=}0.16$", round(pr["token_2500plus"]["r2"], 2), 0.16)
check("probe token shuffled", "scores $R^2{\\approx}{-}0.01$ on randomly permuted ratings", round(pr["token_2500plus"]["shuffled_control"], 2), -0.01, tol=0.01)
check("probe club shuffled", "scores $R^2{\\approx}{-}0.01$ on randomly permuted ratings", round(pr["club_posthoc"]["shuffled_control"], 2), -0.01, tol=0.01, refit=0.02)
check("unseen-key 3000+", "$+20.9\\%$ at $3000+$", round(sk["3000-4000_unseen"]["base_vs_m3_pct"], 1), 20.9)
check("seenkey share overall", "$10.8\\%$ of benchmark eval rows", round(100 * sk["2500-4000_seen"]["n"] / sk["2500-4000_all"]["n"], 1), 10.8, strict=True)
check("seenkey share 3000+", "$23\\%$ at $3000+$", float(round(100 * sk["3000-4000_seen"]["n"] / sk["3000-4000_all"]["n"])), 23, strict=True)
check("appx unseen 2800-2900", "$+4.3\\%$ / $+11.6\\%$ / $+20.9\\%$ at", round(sk["2800-2900_unseen"]["base_vs_m3_pct"], 1), 4.3, where="appx")
check("appx unseen 2900-3000", "$+4.3\\%$ / $+11.6\\%$ / $+20.9\\%$ at", round(sk["2900-3000_unseen"]["base_vs_m3_pct"], 1), 11.6, where="appx")
check("sibling-free 3000+", "$+24.0\\%$ [$17.8,30.8$]", round(rb["3000-4000"]["sibling_free"], 1), 24.0)
check("reference 3000+", "$+24.2\\%$ [$19.8,28.5$]", round(rb["3000-4000"]["reference"], 1), 24.2)
# audit-slice CI endpoints + population (Robustness prose quotes this script's
# own player-bootstrap; the abstract quotes compute_cis.py's independent one)
_rc = rb["3000-4000"]
for _nm, _q, _v, _w in [
    ("sibling ci lo", "[$17.8,30.8$]", _rc["sibling_free_ci"]["ci95"][0], 17.8),
    ("sibling ci hi", "[$17.8,30.8$]", _rc["sibling_free_ci"]["ci95"][1], 30.8),
    ("reference ci lo", "[$19.8,28.5$]", _rc["reference_ci"]["ci95"][0], 19.8),
    ("reference ci hi", "[$19.8,28.5$]", _rc["reference_ci"]["ci95"][1], 28.5),
    ("all-rows ci lo", "[$17.7,26.1$]", _rc["all_ci"]["ci95"][0], 17.7),
    ("all-rows ci hi", "[$17.7,26.1$]", _rc["all_ci"]["ci95"][1], 26.1),
]:
    check(_nm, _q, _v, _w)
check("sibling players 43", "over $43$ players", _rc["sibling_free_ci"]["n_players"], 43, strict=True)
_aud = open("eval/audit_siblings.py").read()
check("protocol ply 10", "ply $\\geq$$10$", float(_re.search(r"df\.ply\.values >= (\d+)", _aud).group(1)), 10, strict=True)
check("protocol clock 30", "mover clock $\\geq$$30$s", float(_re.search(r"df\.clk_self\.values >= (\d+)", _aud).group(1)), 30, strict=True)
check("iqm 2900-3000", "(interquartile mean $+7.0\\%$ vs $+11.9\\%$)", round(ci["main"]["2900-3000"]["base_vs_m3"]["iqm_per_player"], 1), 7.0)
check("loelo overall", "$+0.02\\%$ overall", round(lo["1000-2500"]["base_vs_m3_pct"], 2), 0.02)
check("maia3 top1 club", "top-$1$ is $57.1\\%$", round(100 * lo["1000-2500"]["top1_m3"], 1), 57.1, strict=True, where="appx")
check("anchor top1 m3 3000+", "from $61.1\\%$", round(100 * be["3000-4000"]["top1_m3"], 1), 61.1)
check("anchor top1 personal 3000+", "to $68.4\\%$", round(100 * be["3000-4000"]["top1_personal"], 1), 68.4)



# --- supplement cross-reference letters (\suppref{label}{letter} in the body
# must match the section order of supplement.tex; the arXiv build must input
# the appendices in the same order so its live \ref letters agree) ---
_sup = open("../paper/aaai/supplement.tex").read()
_order = _re.findall(r"appendix_(\w+)\}", _sup)
_arx = open("../paper/arxiv/main.tex").read()
_arx_order = _re.findall(r"appendix_(\w+)\}", _arx)
if _order != _arx_order:
    FAIL += 1
    print(f"FAIL  supplement/arXiv appendix order differs: {_order} vs {_arx_order}")
_letters = {}
for _i, _name in enumerate(_order):
    _lbl = _re.search(r"\\label\{(app:\w+)\}", open(f"../paper/shared/appendix_{_name}.tex").read())
    if _lbl:
        _letters[_lbl.group(1)] = chr(ord("A") + _i)
_bad = 0
for _lbl, _lt in _re.findall(r"\\suppref\{(app:\w+)\}\{(\w)\}", BODY):
    if _letters.get(_lbl) != _lt:
        _bad += 1
        print(f"FAIL  \\suppref{{{_lbl}}}{{{_lt}}}: supplement order says {_letters.get(_lbl)}")
FAIL += _bad
print(f"{'PASS ' if not _bad else 'FAIL '} supplement cross-refs ({len(_re.findall(chr(92)+chr(92)+'suppref', BODY))} \\suppref sites checked against section order)")


# --- dataset / population sizes (tex counts vs manifests, checkpoints, artifacts;
# integer-exact -> strict; NLL-derived per-player shares -> tolerance classes) ---
try:
    ds = j("dataset_stats.json")
    pl, acc, ep = ds["players"], ds["accounts"], ds["elite_players"]
    check("data style distinct", "$6{,}998$", pl["style_distinct"], 6998, strict=True, where="appx")
    check("data style ckpt rows", "$6{,}998$", pl["style_trained_rows"], 6998, strict=True, where="appx")
    check("data club fitted", "$3{,}922$ club players", pl["club_fitted"], 3922, strict=True)
    check("data pool players", "The pool is $6{,}237$ players", pl["pool_train"], 6237, strict=True)
    check("data GM tranche", "$1{,}458$-player GM tranche", pl["gm_tranche"], 1458, strict=True)
    check("data club manifest", "$4{,}038{+}462$ (club", pl["club_manifest"], 4500, strict=True, where="appx")
    # caption held-out player breakouts (train/fit + held out)
    check("data pool heldout", "$6{,}237{+}692$ (pool", pl["pool_heldout"], 692, strict=True, where="appx")
    check("data GM heldout", "$1{,}458{+}87$ (GM)", pl["gm_heldout"], 87, strict=True, where="appx")
    check("data club support", "$4{,}038{+}462$ (club", pl["club_support"], 4038, strict=True, where="appx")
    check("data club heldout", "the $462$ held out are the k-shot", pl["club_heldout"], 462, strict=True, where="appx")
    # style-embedding PCA spectrum: the appendix's two-component variance shares
    # (auto-gen table tab:pcaspectrum carries the full top-10; these guard the prose)
    _ps = pl["pca_spectrum"]
    check("pca club top2", "$31.1\\%$ for the club", round(sum(_ps["club_posthoc"]["explained_pct"][:2]), 1), 31.1, where="appx", refit=1.0)
    check("pca token top2", "$26.7\\%$ for the", round(sum(_ps["pool_2500plus"]["explained_pct"][:2]), 1), 26.7, where="appx", refit=1.0)
    check("data style params 0.2M", "($0.2$M parameters)", round(pl["style_trainable_params"] / 1e6, 1), 0.2, strict=True)
    check("data benchmark 1.56M", "$1.56$M held-out decisions", round(ds["benchmark"]["decisions"] / 1e6, 2), 1.56, strict=True)
    check("data elite players", "$105$ verified-human elite players", ep["n"], 105, strict=True)
    check("data elite improve", "$91\\%$ of those players individually improve", float(round(ep["improve_pct"])), 91)
    check("data hi3k accounts", "$154$ accounts", ds["hi3k_human_accounts"], 154, strict=True, where="appx")
    check("data accounts union", "($2{,}892$", acc["union"], 2892, strict=True)
    check("data BOT accounts", "$1{,}127$ carry", acc["bot"], 1127, strict=True, where="appx")
    check("data TOS accounts", "$1{,}777$ are TOS-flagged", acc["tos"], 1777, strict=True, where="appx")
    check("data exclusion pct", "$21.5\\%$ of raw rows", ds["exclusion"]["pct"], 21.5, strict=True)
    bb = ds["bot_band_ranges"]
    check("data band 2800 lo", "$12$--$42\\%$ of unfiltered", float(round(bb["2800-2900"]["min"])), 12, strict=True)
    check("data band 2800 hi", "$12$--$42\\%$ of unfiltered", float(round(bb["2800-2900"]["max"])), 42, strict=True)
    check("data band 2900 lo", "$59$--$77\\%$", float(round(bb["2900-3000"]["min"])), 59, strict=True)
    check("data band 2900 hi", "$59$--$77\\%$", float(round(bb["2900-3000"]["max"])), 77, strict=True)
    check("data band 3000 lo", "$76$--$98\\%$", float(round(bb["3000-4200"]["min"])), 76, strict=True)
    check("data band 3000 hi", "$76$--$98\\%$", float(round(bb["3000-4200"]["max"])), 98, strict=True)
    if ds.get("annotated_rows"):
        check("data annotated 10.2M", "$10.2$M search annotated", round(ds["annotated_rows"] / 1e6, 1), 10.2, strict=True)
    check("data dual human", "$89{,}692$", ds["dual_receipt"]["human"], 89692, strict=True)
    if ds["dual_receipt"].get("raw"):
        check("data dual raw 181k", "$181$k-row sample", float(round(ds["dual_receipt"]["raw"] / 1e3)), 181, strict=True)
    # tranche table (tab:tranches) row counts, cell by cell; _rh = round-half-up
    # to the printed precision (plain round() is banker's: round(1.65,1)==1.6)
    _rh = lambda v, d: math.floor(v * 10**d + 0.5) / 10**d
    tr = ds["tranche_rows"]
    for name, key, cell, vals in [
        ("style",      "style (2500+ pool)", "$6.9$M/$1.2$M/$0.9$M",    [("train", 1, 6.9), ("eval", 1, 1.2), ("heldout", 1, 0.9)]),
        ("base_extra", "base_extra",         "$4.9$M/--/--",            [("train", 1, 4.9)]),
        ("hi2800",     "hi2800 (GM)",        "$4.5$M/$0.8$M/$0.5$M",    [("train", 1, 4.5), ("eval", 1, 0.8), ("heldout", 1, 0.5)]),
        ("hi3k",       "hi3k (3000+)",       "$2.0$M/$0.35$M/$0.24$M",  [("train", 1, 2.0), ("eval", 2, 0.35), ("heldout", 2, 0.24)]),
        ("lostyle",    "lostyle (club)",     "$4.9$M/$0.86$M/$0.71$M",  [("train", 1, 4.9), ("eval", 2, 0.86), ("heldout", 2, 0.71)]),
        ("loelo",      "loelo (anon)",       "$1.7$M/$0.43$M/--",       [("train", 1, 1.7), ("eval", 2, 0.43)]),
    ]:
        for split, dec, want in vals:
            check(f"tranche {name} {split}", cell, _rh(tr[key][split] / 1e6, dec), want, strict=True)
    # tranche minimum-history filters: caption numbers vs the extraction-code constants
    _sel = open("extract/select_style_players_tc.py").read()
    check("tranche pool min600", "$\\geq600$ decisions", float(_re.search(r'min-decisions", type=int, default=(\d+)', _sel).group(1)), 600, strict=True, where="appx")
    _lo1 = open("extract/select_lostyle_players.py").read()
    check("tranche club min300", "$\\geq300$ for club", float(_re.search(r"MIN_ROWS = (\d+)", _lo1).group(1)), 300, strict=True, where="appx")
    _vf = open("tools/verify_filters.py").read()
    _rp = _re.search(r'"style_support_tc": \((\d+), (\d+)\)', _vf)
    check("data rapid share pool", "Rapid is $\\approx$$6\\%$ of the $2500+$ pool", float(round(100 * int(_rp.group(2)) / int(_rp.group(1)))), 6, strict=True)
    check("tranche club hash500", "$1$-in-$500$", float(_re.search(r"crc32\(p\.encode\(\)\) % (\d+) != 0", _vf).group(1)), 500, strict=True, where="appx")
    check("tranche pool cap1500", "$1{,}500$-row total", float(_re.search(r'"--cap", type=int, default=(\d+)', _sel).group(1)), 1500, strict=True, where="appx")
    _pm = open("PIPELINE.md").read()
    check("tranche GM cap3000", "$3{,}000$ and $6{,}000$ rows/player/month", float(_re.search(r"hi2800_raw --mover-min-elo 2800 --cap-per-player (\d+)", _pm).group(1)), 3000, strict=True, where="appx")
    check("tranche 3k cap6000", "$3{,}000$ and $6{,}000$ rows/player/month", float(_re.search(r"hi3k_raw --mover-min-elo 3000 --cap-per-player (\d+)", _pm).group(1)), 6000, strict=True, where="appx")
    _h1 = float(_re.search(r"len\(d\) < (\d+)", open("extract/process_hi2800.py").read()).group(1))
    _h2 = float(_re.search(r"len\(d\) < (\d+)", open("extract/process_hi3k.py").read()).group(1))
    check("tranche hi min100 (GM)", "$\\geq100$ for GM and $3000+$", _h1, 100, strict=True, where="appx")
    check("tranche hi min100 (3000+)", "$\\geq100$ for GM and $3000+$", _h2, 100, strict=True, where="appx")
    check("data loelo 432k", "$432$k-row", float(round(lo["1000-2500"]["n"] / 1e3)), 432, strict=True)
    sa = j("sibling_audit.json")
    check("data sibling 3510", "$3{,}510$ rows", sa["sibling_free"]["3000-4000"]["n"], 3510, strict=True, where="appx")
except FileNotFoundError as e:
    print(f"SKIP  dataset-size checks (missing artifact: {e.filename}); run tools/dataset_stats.py")


# ---------------- appendix prose ----------------
bd = j("breakdowns_elite.json")["conditions"]
def g(c, m="base"):
    return bd[c]["all"][m]["pct"]
check("appx ply<10 base", "$+0.24\\%$ in the first ten plies", round(g("ply_0-10"), 2), 0.24, where="appx")
check("appx ply<10 id", "$+1.35\\%$ at ply${<}10$", round(g("ply_0-10", "identity"), 2), 1.35, where="appx")
check("appx rank1", "adds little ($+0.7\\%$", round(g("rank_1"), 1), 0.7, where="appx")
check("appx outside", "gain $+3.0\\%$", round(g("rank_outside"), 1), 3.0, where="appx")
check("appx knight", "knight threats $+5.7\\%$", round(g("class_knight_threat"), 1), 5.7, where="appx")
check("appx check", "checks $+4.1\\%$", round(g("class_check"), 1), 4.1, where="appx")
check("appx mate", "neutral on checkmates ($+0.2\\%$", round(g("class_mate"), 1), 0.2, where="appx", case=True)
check("appx engine-split+", "gains $+34.5\\%$", round(g("sf_scored_engine_move"), 1), 34.5, where="appx", case=True)
check("appx engine-split-", "$-3.8\\%$ worse", round(g("sf_scored_non_engine"), 1), -3.8, where="appx", case=True)
check("appx non-eng id", "$+0.74\\%$ on non-engine moves", round(g("sf_scored_non_engine", "identity"), 2), 0.74, where="appx")
pp = j("breakdowns_elite.json")["per_player"]
check("appx per-player base", "$62.7\\%$ of players improve under", round(pp["base_improved_pct"], 1), 62.7, where="appx", case=True)
check("appx per-player id", "$61.5\\%$ improve further", round(pp["identity_improved_pct"], 1), 61.5, where="appx", case=True)
check("appx clk<10", "$+4.1\\%$ under $10$s", round(g("clock_lt10s"), 1), 4.1, where="appx")
check("appx clk>60", "$+2.6\\%$ over $60$s", round(g("clock_gt60s"), 1), 2.6, where="appx")
check("appx entropy q1", "$+3.1\\%$ most-confident quartile", round(g("entropy_q1_confident"), 1), 3.1, where="appx")
fp2 = j("famous_players_elite.json")["players"]
carl = fp2["DrNykterstein"]
check("appx Carlsen matilda", "gains $+6.2\\%$", round(carl["elite"]["vs_m3_pct"], 1), 6.2, where="appx", case=True)
check("appx Carlsen personal", "reaches $+9.6\\%$", round(carl["personal"]["vs_m3_pct"], 1), 9.6, where="appx", case=True)
check("appx sibling 2800-2900", "gives $+3.8\\%$ at", round(rb["2800-2900"]["sibling_free"], 1), 3.8, where="appx")
check("appx reference 2900-3000", "$+14.4\\%$ at", round(rb["2900-3000"]["reference"], 1), 14.4, where="appx")
# --- supplement e8 absolute table: recompute every cell from the artifacts
# (same row-weighted aggregation as make_paper_tables._agg) and diff against
# the generated tex, so a stale tables/e8.tex fails verification.
def _e8_agg(bands):
    n = sum(dd_[b]["n"] for dd_, b in bands)
    out = {}
    for meth, pk, tk in (("maia3", None, "top1_m3"),
                         ("model", "base_vs_m3_pct", "top1_base"),
                         ("style", "personal_vs_m3_pct", "top1_personal")):
        nll = top = 0.0
        for dd_, b in bands:
            p, t = pk, tk
            if meth == "style" and p is not None and p not in dd_[b]:
                p, t = "base_vs_m3_pct", "top1_base"
            nll += dd_[b]["n"] * dd_[b]["maia3_nll"] * (1 - (dd_[b][p] / 100 if p else 0))
            top += dd_[b]["n"] * dd_[b][t]
        out[meth] = (nll / n, top / n)
    return out
_E8 = {"1000+": _e8_agg([(lo, "1000-2500"), (be, "2500-4000")]),
       "2500+": _e8_agg([(be, "2500-4000")]),
       "2800+": _e8_agg([(be, "2800-2900"), (be, "2900-3000"), (be, "3000-4000")]),
       "3000+": _e8_agg([(be, "3000-4000")])}
_tex = open("../paper/shared/tables/e8.tex").read()
_rows = {"maia3": "Maia-3 & ", "model": "\\textsc{Matilda} & ", "style": "\\textsc{Matilda}$+$style & "}
_bad = 0
for _m, _pre in _rows.items():
    _line = next(l for l in _tex.splitlines() if l.startswith(_pre))
    _cells = [c.strip().rstrip(" \\") for c in _line[len(_pre):].split("&")]
    _want = [f"{v:.3f}" for r in ("1000+", "2500+", "2800+", "3000+") for v in _E8[r][_m]]
    for _i, (_got, _w) in enumerate(zip(_cells, _want)):
        if _got != _w:
            _bad += 1
            print(f"FAIL  e8 table {_m} cell {_i}: tex={_got} artifact={_w}")
FAIL += _bad
print(("PASS " if not _bad else "FAIL ") + "e8 absolute table (24 cells vs band_eval_elite + loelo artifacts)")

dd = j("dual_depth.json")["feature_agreement"]
check("appx dual rankcorr", "rank correlation $0.869$", dd["rank_corr"], 0.869, tol=0.0005, where="appx", strict=True)
check("appx dual best-agree", "same best candidate $67.8\\%$", dd["best_candidate_pct"], 67.8, tol=0.05, where="appx", strict=True)
try:
    sp = j("search_policy_demo.json"); sc = j("search_cost_receipt.json")
    check("probe chord-beat", "$1.8\\%$ lower NLL than the mixture chord",
          round(sp["headline_at_half_d14_budget"]["policy_vs_chord_pct"], 1), 1.8, where="appx")
    check("probe gain capture", "captures $82\\%$ of the",
          float(round(sp["gain_capture_at_half_cost"]["captured_pct"])), 82, where="appx")
    check("probe rows", "$56{,}531$ decisions", sp["n_test_rows"] + sp["n_train_rows"], 56531, where="appx", strict=True)
    spm = j("search_policy_rows_meta.json")
    check("probe players", "$931$ players", spm["n_players"], 931, where="appx", strict=True)
    check("probe cost ratio", "$15.25\\times$", sc["ratio_mean"], 15.25, where="appx", strict=True)
except FileNotFoundError:
    print("SKIP  search-policy probe checks (artifacts not built; run_all Part 1 stage)")
dm = j("dual_depth.json")["model"]
check("dual d21 2800-3000", "$+0.02$pp at $2800$--$3000$", round(dm["2800-3000"]["d21_minus_d14_pp"], 2), 0.02)
check("dual d21 3000+", "$+1.9$pp at $3000+$", round(dm["3000-4000"]["d21_minus_d14_pp"], 1), 1.9)
ep = j("elo_response_probe.json")
check("appx probe TV mid", "TV $0.39$", round(ep["middlegame"]["by_elo"]["3200"]["tv_vs_2600"], 2), 0.39, where="appx", strict=True)
check("appx probe collapse", "from $0.65$ to $0.27$", round(ep["middlegame"]["by_elo"]["3200"]["p_top"], 2), 0.27, where="appx", strict=True)
# wave-3b ablation: compare the pre-coverage checkpoint on the CLEAN rows
# (band_eval_pre3b_clean.json) against the clean Base numbers; the appendix
# paragraph quotes these. Skipped (loudly) until the clean re-eval exists.
import os as _os
pre_c = j("band_eval_pre3b_clean.json")
check("appx wave3b pre 3000+", "$+3.4/+10.7/+19.9\\%$", round(pre_c["3000-4000"]["base_vs_m3_pct"], 1), 19.9, where="appx", strict=True)
check("appx wave3b pre 2800-2900", "$+3.4/+10.7/+19.9\\%$", round(pre_c["2800-2900"]["base_vs_m3_pct"], 1), 3.4, where="appx", strict=True)
check("appx wave3b id", "($+0.16\\to+0.35\\%$)", round(pre_c["2800-2900"]["identity_pct"], 2), 0.16, where="appx", strict=True)
b3 = j("base_3k_eval.json")
check("appx guard 0.46", "($+0.33\\%\\to+0.46\\%$", round(be["2500-2600"]["base_vs_m3_pct"], 2), 0.46, where="appx")
_bh = j("band_eval_hi.json")
check("appx guard 0.33", "($+0.33\\%\\to+0.46\\%$", round(_bh["2500-2600"]["base_vs_m3_pct"], 2), 0.33, where="appx")
check("appx warmstart from 17.7", "climbed from $+17.7\\%$", round(ci["hi3k"]["3000-4000"]["base_hi_vs_m3"]["point"], 1), 17.7, where="appx")
check("appx warmstart to 23.0", "to $+23.0\\%$", round(ci["hi3k"]["3000-4000"]["base_3k_vs_m3"]["point"], 1), 23.0, where="appx")
check("appx warmstart rows 75k", "($75$k rows over the $154$", float(round(ci["hi3k"]["3000-4000"]["base_3k_vs_m3"]["n_rows"] / 1e3)), 75, where="appx", strict=True)
check("appx warmstart accounts", "($75$k rows over the $154$", ci["hi3k"]["3000-4000"]["base_3k_vs_m3"]["n_players"], 154, where="appx", strict=True)
prb, pre_prb = j("disentangle_probe_elite.json"), j("disentangle_probe.json")
check("appx R2 token trans", "$0.19\\to0.16$", round(prb["token_2500plus"]["r2"], 2), 0.16, where="appx")
check("appx R2 club trans", "$0.14\\to0.12$", round(prb["club_posthoc"]["r2"], 2), 0.12, where="appx", refit=0.02)
# coverage (recomputed from tags) + concentration (recomputed from dump)
import pandas as _pd, numpy as _np
tags = _pd.read_parquet("data/movehead_cache/move_tags.parquet", columns=["maia_rank"])
elo_ = _pd.read_parquet("data/movehead_cache/perplayer_main_elite.parquet", columns=["elo","pid"])
inb = (tags.maia_rank.values <= 16)
m28 = (elo_.elo.values >= 2500) & (elo_.elo.values < 2800)
m30 = elo_.elo.values >= 3000
check("appx coverage 2500-2800", "$99.87\\%$ at $2500$--$2800$", round(100*inb[m28].mean(), 2), 99.87, tol=0.005, where="appx", strict=True)
check("appx coverage 3000+", "$99.69\\%$ at $3000+$", round(100*inb[m30].mean(), 2), 99.69, tol=0.005, where="appx", strict=True)
gsz = elo_[m30].groupby("pid").size().sort_values(ascending=False)
check("appx conc 3000+ top10", "$39.1\\%$ of\n$3000+$ rows".replace("\n"," "), round(100*gsz.head(10).sum()/gsz.sum(), 1), 39.1, tol=0.05, where="appx", strict=True)

# ---------------- mechanism decomposition (body + quali appendix) ----------------
try:
    ed = j("engine_decomp.json")["2800-4000"]
    ed3 = j("engine_decomp.json")["3000-4000"]
    d100 = ed["cp>=100"]
    check("decomp agree-refuted 41", "largest ($+41\\%$) where the", float(round(d100["agree_refuted"]["marginal_pct"])), 41)
    check("appx decomp 41", "largest payoff, $+41\\%$,", float(round(d100["agree_refuted"]["marginal_pct"])), 41, where="appx")
    check("appx decomp deviate-refuted", "is negative ($-3.8\\%$)", round(d100["deviate_refuted"]["marginal_pct"], 1), -3.8, where="appx")
    _rh0 = lambda v: math.floor(100 * v + 0.5)
    check("appx decomp avoid 2800+", "($69\\%$ at $2800+$", float(_rh0(d100["avoid_rate_when_refuted"])), 69, where="appx")
    check("appx decomp avoid 3000+", "$83\\%$ at $3000+$", float(_rh0(ed3["cp>=100"]["avoid_rate_when_refuted"])), 83, where="appx")
    check("appx decomp avoid base", "versus a $35\\%$ baseline", float(_rh0(d100["avoid_rate_when_not"])), 35, where="appx")
except FileNotFoundError:
    FAIL += 1
    print("FAIL  mechanism-decomposition checks (run eval/eval_engine_decomp.py)")

# ---------------- Go generalization (body + Go appendix; artifacts live in
# ../go_pipeline -- run `bash ../go_pipeline/reproduce.sh verify` to build
# them; these checks are the 1-1 mirror of that script's outputs) ----------------
GO = "../go_pipeline/"


def gj(p):
    return json.load(open(GO + p))


try:
    gk = gj("data/rerank/eval/metrics.json")
    gp = gj("data/rerank_pro/eval/metrics.json")
    gdj_k = gj("data/rerank/eval/robustness_disjoint.json")
    gdj_p = gj("data/rerank_pro/eval/robustness_disjoint.json")
    gdec = gj("data/rerank_pro/eval/decomp.json")

    emk, emp = gk["engine_marginal"], gp["engine_marginal"]["pro"]
    check("go mid marginal", "$-0.12\\%$ at $5$--$6$ dan", round(emk["mid"]["marginal"], 2), -0.12)
    check("go claim marginal", "$+0.04\\%$ at $7$ dan$+$", round(emk["claim"]["marginal"], 2), 0.04)
    check("go pro marginal", "$+2.22\\%$ [$1.56,2.91$]", round(emp["marginal"], 2), 2.22)
    check("go pro ci lo", "$+2.22\\%$ [$1.56,2.91$]", round(emp["marginal_ci"][0], 2), 1.56)
    check("go pro ci hi", "$+2.22\\%$ [$1.56,2.91$]", round(emp["marginal_ci"][1], 2), 2.91)
    check("appx go pro marginal", "$+2.22\\%$ [$1.56,2.91$] in 2025", round(emp["marginal"], 2), 2.22, where="appx")

    # personalization (identity marginal = personal minus generic, same rows)
    bp, bk = gp["bands"]["pro"], gk["bands"]
    check("appx go pro identity", "($-0.12\\%$ identity", round(bp["personal_vs_prior_pct"] - bp["generic_vs_prior_pct"], 2), -0.12, where="appx")
    check("appx go claim identity", "($-0.04\\%$ at $7$ dan$+$", round(bk["claim"]["personal_vs_prior_pct"] - bk["claim"]["generic_vs_prior_pct"], 2), -0.04, where="appx")
    check("appx go mid identity", "$+0.04\\%$ at $5$--$6$ dan", round(bk["mid"]["personal_vs_prior_pct"] - bk["mid"]["generic_vs_prior_pct"], 2), 0.04, where="appx")

    # game-overlap audit
    dp, dc, dm = gdj_p["pro"]["game_disjoint"], gdj_k["claim"]["game_disjoint"], gdj_k["mid"]["game_disjoint"]
    check("appx go disjoint pro", "hold at $+2.03\\%$ [$1.19,2.88$] (2025)", round(dp["marginal"], 2), 2.03, where="appx")
    check("appx go disjoint pro ci lo", "[$1.19,2.88$]", round(dp["marginal_ci"][0], 2), 1.19, where="appx")
    check("appx go disjoint pro ci hi", "[$1.19,2.88$]", round(dp["marginal_ci"][1], 2), 2.88, where="appx")
    check("appx go disjoint claim", "($+0.19\\%$ [$-0.06,0.44$]", round(dc["marginal"], 2), 0.19, where="appx")
    check("appx go disjoint mid", "$+0.09\\%$ [$-0.11,0.28$]", round(dm["marginal"], 2), 0.09, where="appx")
    check("appx go disjoint pro n", "($8{,}940$ of $13{,}625$", dp["n"], 8940, strict=True, where="appx")
    check("appx go disjoint claim n", "$9{,}353$ of $20{,}130$", dc["n"], 9353, strict=True, where="appx")
    check("appx go disjoint mid n", "$8{,}768$ of $19{,}983$", dm["n"], 8768, strict=True, where="appx")
    check("appx go eval n claim", "$9{,}353$ of $20{,}130$", gdj_k["claim"]["all"]["n"], 20130, strict=True, where="appx")
    check("appx go eval n mid", "$8{,}768$ of $19{,}983$", gdj_k["mid"]["all"]["n"], 19983, strict=True, where="appx")

    # mechanism slices (avoid rates quoted in the Go appendix prose)
    g1 = gdec["lead_loss>=1.0"]
    check("appx go avoid refuted", "$63\\%$ of the time versus a $38\\%$", float(math.floor(100 * g1["avoid_rate_when_refuted"] + 0.5)), 63, where="appx")
    check("appx go avoid base", "$63\\%$ of the time versus a $38\\%$", float(math.floor(100 * g1["avoid_rate_when_not"] + 0.5)), 38, where="appx")

    # data & split sizes (recomputed from the selection artifacts, strict)
    import pandas as _gpd, glob as _gg
    _tr = sum(len(_gpd.read_parquet(f, columns=["ply"])) for f in _gg.glob(GO + "data/positions_pro/select/pro_train/*.parquet"))
    _ev = sum(len(_gpd.read_parquet(f, columns=["ply"])) for f in _gg.glob(GO + "data/positions_pro/select/pro_eval/*.parquet"))
    _pl = _gpd.concat([_gpd.read_parquet(f, columns=["mover_pid"]) for f in _gg.glob(GO + "data/positions_pro/select/pro_train/*.parquet")])["mover_pid"].nunique()
    check("appx go pro train n", "$40{,}142$ training and", _tr, 40142, strict=True, where="appx")
    check("appx go pro eval n", "$13{,}625$ evaluation decisions", _ev, 13625, strict=True, where="appx")
    check("appx go pro players", "keeps $120$ players (AI era) and $121$ (pre-AI)", _pl, 120, strict=True, where="appx")
    check("appx go meta games", "$5{,}000$ games played in 2025", len(_gpd.read_parquet(GO + "data/positions_pro/meta.parquet", columns=["id"])), 5000, strict=True, where="appx")

    # Go training-scale numbers (body Go subsection + REPRODUCE): counted from
    # the rerank cache shards, so a re-featurized cache that drifts fails here.
    import numpy as _gnp
    def _gn(path):
        return sum(len(_gnp.load(f)["ply"]) for f in _gg.glob(GO + path))
    check("go scale pro train", "$40$k (professional)", float(round(_gn("data/rerank_pro/pro_train/*.npz") / 1e3)), 40, strict=True)
    _prtr_s = _gn("data/rerank_pro_pre/pro_train/*.npz")
    if _prtr_s:
        check("go scale pre train", "$40$k (professional)", float(round(_prtr_s / 1e3)), 40, strict=True)
    _cl, _md = _gn("data/rerank/claim_train/*.npz"), _gn("data/rerank/mid_train/*.npz")
    check("go scale claim train", "$206$k--$249$k (amateur)", float(round(_cl / 1e3)), 206, strict=True)
    check("go scale mid train", "$206$k--$249$k (amateur)", float(round(_md / 1e3)), 249, strict=True)

    # KGS shared-search coverage (35--36% of the top-24 receive visits)
    _cov = []
    for _b in ("claim", "mid"):
        _a = _gpd.read_parquet(GO + f"data/annotate/annotation_{_b}.parquet", columns=["game_id", "ply"])
        _cov.append(100 * len(_a) / (24 * _a.groupby(["game_id", "ply"]).ngroups))
    check("appx go kgs coverage lo", "$35$--$36\\%$ of candidates", float(math.floor(min(_cov) + 0.5)), 35, strict=True, where="appx")
    check("appx go kgs coverage hi", "$35$--$36\\%$ of candidates", float(math.floor(max(_cov) + 0.5)), 36, strict=True, where="appx")

    # annotation-protocol constants vs the driver scripts
    _p1 = open(GO + "run_part1.sh").read()
    check("go kgs visits 100", "single $100$-visit search per position", float(_re.search(r'VISITS="\$\{VISITS:-(\d+)\}"', _p1).group(1)), 100, strict=True, where="appx")
    check("go kgs k 24", "top-$24$ candidates", float(_re.search(r'K="\$\{K:-(\d+)\}"', _p1).group(1)), 24, strict=True, where="appx")
    _pr = open(GO + "run_pro.sh").read()
    check("go pro visits 150", "searched separately at $150$", float(_re.search(r'CAND_VISITS="\$\{CAND_VISITS:-(\d+)\}"', _pr).group(1)), 150, strict=True, where="appx")
    check("go pro k 16", "top-$16$ candidates", float(_re.search(r'K="\$\{K:-(\d+)\}"', _pr).group(1)), 16, strict=True, where="appx")
    check("go proyear cap", "\\texttt{proyear} 2023", float(_re.search(r'MAX_PROYEAR="\$\{MAX_PROYEAR:-(\d+)\}"', _pr).group(1)), 2023, strict=True, where="appx")

    # pre-AI era: pending until the run lands; once its metrics exist the
    # body placeholder must be gone and the number checked like the others.
    import os as _gos
    if _gos.path.exists(GO + "data/rerank_pro_pre/eval/metrics.json"):
        if "final number pending" in BODY:
            FAIL += 1
            print("FAIL  pre-AI placeholder still in body.tex but rerank_pro_pre metrics exist")
        gprem = gj("data/rerank_pro_pre/eval/metrics.json")
        gpre = gprem["engine_marginal"]["pro"]
        check("go pre marginal", "$+1.82\\%$ [$1.17,2.45$]", round(gpre["marginal"], 2), 1.82)
        check("go pre ci lo", "$+1.82\\%$ [$1.17,2.45$]", round(gpre["marginal_ci"][0], 2), 1.17)
        check("go pre ci hi", "$+1.82\\%$ [$1.17,2.45$]", round(gpre["marginal_ci"][1], 2), 2.45)
        check("appx go era gap", "null: $+0.4$pp with overlapping intervals", round(emp["marginal"] - gpre["marginal"], 1), 0.4, where="appx")
        bpre = gprem["bands"]["pro"]
        check("appx go pre identity", "$+0.03\\%$ in 2014--15", round(bpre["personal_vs_prior_pct"] - bpre["generic_vs_prior_pct"], 2), 0.03, where="appx")
        dpre = gj("data/rerank_pro_pre/eval/robustness_disjoint.json")["pro"]["game_disjoint"]
        check("appx go pre disjoint", "$+1.70\\%$ [$0.93,2.46$]", round(dpre["marginal"], 2), 1.70, where="appx")
        check("appx go pre disjoint ci lo", "[$0.93,2.46$]", round(dpre["marginal_ci"][0], 2), 0.93, where="appx")
        check("appx go pre disjoint ci hi", "[$0.93,2.46$]", round(dpre["marginal_ci"][1], 2), 2.46, where="appx")
        check("appx go pre disjoint n", "$9{,}509$ of $13{,}158$", dpre["n"], 9509, strict=True, where="appx")
        gpdec = gj("data/rerank_pro_pre/eval/decomp.json")["lead_loss>=1.0"]
        check("appx go pre decomp agree-refuted", "($+28.6\\%$ on refuted-agreement rows", round(gpdec["agree_refuted"]["marginal_pct"], 1), 28.6, where="appx")
        if not (gpdec["deviate_refuted"]["marginal_pct"] < 0 and gpdec["deviate_clean"]["marginal_pct"] < 0):
            FAIL += 1
            print("FAIL  pre-AI decomp: deviation slices not negative (appendix claims they are)")
        _prpl = _gpd.concat([_gpd.read_parquet(f, columns=["mover_pid"]) for f in _gg.glob(GO + "data/positions_pro_pre/select/pro_train/*.parquet")])["mover_pid"].nunique()
        check("appx go pre players", "keeps $120$ players (AI era) and $121$ (pre-AI)", _prpl, 121, strict=True, where="appx")
        _prtr = sum(len(_gpd.read_parquet(f, columns=["ply"])) for f in _gg.glob(GO + "data/positions_pro_pre/select/pro_train/*.parquet"))
        _prev = sum(len(_gpd.read_parquet(f, columns=["ply"])) for f in _gg.glob(GO + "data/positions_pro_pre/select/pro_eval/*.parquet"))
        check("appx go pre train n", "$40{,}101$ and", _prtr, 40101, strict=True, where="appx")
        check("appx go pre eval n", "$13{,}158$ pre-AI", _prev, 13158, strict=True, where="appx")
    else:
        print("SKIP  pre-AI professional checks (rerank_pro_pre not evaluated yet)")
except FileNotFoundError as e:
    FAIL += 1
    print(f"FAIL  Go checks (missing artifact: {e.filename}); run `bash ../go_pipeline/reproduce.sh verify` first")

print("\nRESULT:", "ALL PASS" if not FAIL else f"{FAIL} FAILURES")
sys.exit(1 if FAIL else 0)
