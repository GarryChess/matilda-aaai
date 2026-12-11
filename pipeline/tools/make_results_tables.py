"""Render every v2 result JSON into RESULTS.md: clear markdown tables, each with
(a) the exact command that regenerates its source JSON, (b) the paper location
the numbers feed (search anchor), and (c) provenance. Missing result files are
listed as pending rather than failing, so this can run at any pipeline stage.

  .venv/bin/python tools/make_results_tables.py [--out RESULTS.md]
"""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path

MC = Path("data/movehead_cache")


def j(name):
    p = MC / name
    return json.load(open(p)) if p.exists() else None




def _check_anchors(lines):
    """Every backticked anchor phrase must literally appear in the tex sources
    (anchors rotted silently before this check; keep them searchable)."""
    import re
    tex = ""
    for f in ("../paper/aaai/body.tex", "../paper/shared/appendix_quali.tex",
              "../paper/shared/appendix_audits.tex", "../paper/shared/appendix_training.tex",
              "../paper/shared/appendix_checkpoints.tex"):
        try:
            tex += open(f).read()
        except FileNotFoundError:
            pass
    for ln in lines:
        if "paper anchor" not in str(ln):
            continue
        phrases = re.findall(r"`([^`]+)`", str(ln))
        if phrases and not any(ph in tex for ph in phrases):
            print(f"WARNING: stale paper anchor (no phrase found in tex): {ln}")

def table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="RESULTS.md")
    args = ap.parse_args()
    L = [f"# Matilda results — generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `make_results_tables.py`",
         "",
         "Regenerate everything: `bash run_all.sh` (idempotent — reuses data/checkpoints",
         "that exist; `FORCE_EVAL=1` re-runs evals only). Each table lists its source JSON and",
         "the command that rebuilds it. To check a number against the paper: search",
         "`paper/main.tex` for the anchor phrase given under each table; the paper number must",
         "match the JSON to the printed precision (MPS training reproduces to ~3 decimals).",
         ""]

    CIS = j("cis_elite.json") or j("cis.json") or {}

    def ci(which, band, name):
        c = CIS.get(which, {}).get(band, {}).get(name)
        return f" [{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}]" if c else ""


    d = j("dataset_stats.json")
    L += ["## T0 — Datasets: train/eval sizes and split fractions", ""]
    DEFS = [
        ["style (the 2500+ pool)", "both players ≥2500, rated Blitz+Rapid, 2025-06→2026-05, per-player monthly caps; the style/identity pool", "L1, L2, L3, L4 (replay), L5"],
        ["base_extra (the pool remainder)", "the 2500+ extraction remainder (rows not selected into the pool); training-only regularizer", "L1, L2, L3, L4 (replay)"],
        ["hi2800 (GM)", "mover ≥2800 (opponent ≥2500), cap 3000 rows/player, same 12-month window", "L3, L4 (replay), L5"],
        ["hi3k (3000+)", "mover ≥3000 (opponent ≥2500), extended 24-month window (elite scarcity)", "L4"],
        ["lostyle (club)", "mover 1000–2500 (both ≥1000), players hash-sampled crc32(name)%500==0; club personalization", "L6"],
        ["loelo (anon)", "1000–2500 anonymous decisions (no player identities); low-Elo preservation eval + training regularizer", "L3"],
    ]
    L += table(DEFS, ["tranche", "definition", "feeds training stage"])
    L += ["", "- splits within each tranche: temporal 85/15 per player into train/eval (on-disk names:",
          "  `support`/`query`), plus 10% of players fully held out; query/heldout rows are",
          "  evaluation-only by construction. For the club tranche the train-side split is a fit",
          "  split — it fits embeddings only, the model never trains on it. Exact filters in",
          "  PIPELINE §1–§2 (verify_filters F1–F12)", ""]
    # training lineage, verified against the trainers (train/train_*.py, fit_embeddings_posthoc.py)
    LIN = [
        ["L1", "`base_h8_tc`", "scratch", "style + base_extra support (no engine features)", "TC-conditioned engine-free parent"],
        ["L2", "`sf_smoke_twinA/B` (+`_lc0`)", "L1, zero-init column expansion", "2800+ rows of the L1 mix, ± engine features", "attribution gate (B−A = engine marginal); side branch, never deployed"],
        ["L3", "`base_hi` (Base)", "scratch — deliberately not from L1/L2", "style + base_extra + hi2800 support + loelo_train; engine features where annotated; rapid ×4", "general-mix intermediate"],
        ["L4", "`base_3k` (Matilda)", "warm-start from L3 (lr 1e-4)", "hi3k support + deterministic 10% replay of the L3 mix", "the deployed model"],
        ["L5", "`style_token_3k`", "frozen L4 + zero-init projection", "style + hi2800 support (embedding rows + projection only)", "per-player style vectors"],
        ["L6", "`posthoc_lostyle_3k` / k-shot / proto", "frozen L4 + frozen L5 projection", "lostyle fit split (full) or heldout first-k (new embedding rows only)", "club personalization / cold-start experiments"],
    ]
    L += table(LIN, ["stage", "checkpoint", "initialized from", "trained / fitted on", "role"])
    L += ["", "- the one lineage break is intentional: L3 restarts from scratch so the canonical model",
          "  never descends from the gate pair; L2 exists only to attribute the engine marginal",
          "- `*_pre3b` variants preserve the L3 recipe trained before wave-3b annotations (coverage ablation)", ""]
    if d:
        rows_ = []
        for name, r in d["tranche_rows"].items():
            if not r:
                continue
            f = lambda v: f"{v:,}" if v else "—"
            rows_.append([name, f(r.get("train")), f(r.get("eval")), f(r.get("heldout")),
                          f"{r['eval_pct_of_tranche']}%" if r.get("eval_pct_of_tranche") else "—"])
        L += table(rows_, ["tranche", "train rows", "eval rows", "heldout rows", "eval % of tranche"])
        pl, ep = d.get("players", {}), d.get("elite_players", {})
        L += ["", "| experiment population | value |", "| --- | --- |",
              f"| 2500+ pool players (train + heldout) | {pl.get('pool_train'):,} + {pl.get('pool_heldout'):,} |",
              f"| GM tranche players (overlap with pool) | {pl.get('gm_tranche'):,} ({pl.get('gm_pool_overlap'):,}) |",
              f"| style token: distinct trained players | {pl.get('style_distinct'):,} (= {pl.get('style_trained_rows'):,} ckpt rows) |",
              f"| style token trainable params | {pl.get('style_trainable_params'):,} |",
              f"| club players: manifest / fitted | {pl.get('club_manifest'):,} / {pl.get('club_fitted'):,} |",
              f"| 3000+ verified-human elite players | {ep.get('n')} ({ep.get('improve_pct')}% improve; median +{ep.get('median_gain_pct')}%) |",
              f"| hi3k verified-human accounts | {d.get('hi3k_human_accounts')} |",
              f"| benchmark decisions (2500+ / 3000+) | {d['benchmark']['decisions']:,} / {d['benchmark']['decisions_3000plus']:,} |",
              f"| SF-annotated rows | {d['annotated_rows']:,} |" if d.get("annotated_rows") else "| SF-annotated rows | (mirrored value; Part 1 recomputes) |",
              f"| bot / tos-flagged / union accounts | {d['accounts']['bot']:,} / {d['accounts']['tos']:,} / {d['accounts']['union']:,} |",
              f"| rows excluded by human masks | {d['exclusion']['rows_excluded']:,} / {d['exclusion']['rows_total']:,} ({d['exclusion']['pct']}%) |",
              "", "- source `dataset_stats.json` ← `python tools/dataset_stats.py` (idempotent, manifest-first;",
              "  row counts from parquet metadata, player counts from manifests + trained checkpoints —",
              "  integer-exact on any backend; only the NLL-derived per-player shares carry tolerance)",
              "- design splits: temporal 85/15 per player, 10% of players fully held out",
              "- paper anchor: tranche table + Data section (search `Data tranches` or `per-player monthly caps`)", ""]
    else:
        L += ["*(pending — `python tools/dataset_stats.py`)*", ""]


    d = j("band_eval_elite.json") or j("band_eval_hi.json")
    L += ["## T1 — Main per-Elo-band table (canonical)", ""]
    if d:
        rows = []
        for k in ["2500-2600", "2600-2700", "2700-2800", "2800-2900", "2900-3000", "3000-4000", "2500-4000"]:
            o = d[k]
            rows.append([k, f"{o['n']:,}", o["maia3_nll"],
                         f"+{o['base_vs_m3_pct']}%{ci('main', k, 'base_vs_m3')}",
                         f"+{o['personal_vs_m3_pct']}%{ci('main', k, 'personal_vs_m3')}",
                         f"+{o['identity_pct']}%{ci('main', k, 'identity')}",
                         o["top1_m3"], o["top1_personal"]])
        L += table(rows, ["Elo band", "n", "Maia-3 NLL", "base Δ", "personal Δ", "identity", "top1 M3", "top1 pers"])
        L += ["", "- source `data/movehead_cache/band_eval_hi.json` ← `python eval/eval_bands_hi.py`",
              "- eval set: style_query + hi2800_query (SF sidecars joined); Δ = NLL improvement vs Maia-3",
              "- brackets = 95% player-stratified bootstrap CIs (`python eval/compute_cis.py`,",
              "  2000 reps, players resampled with replacement, rng seed 23; rliable methodology)",
              "- paper anchor: the central results table (search `Engine Features Where the Prior`)",
              "- blitz/rapid splits are in the same JSON under `<band>_blitz` / `<band>_rapid`", ""]
    else:
        L += ["*(pending — run `python eval/eval_bands_hi.py`)*", ""]


    L += ["## T1b — Like-for-like time-class slices (Maia-3 is blitz-trained)", ""]
    if d:
        rows = []
        for k in ["2700-2800", "2800-2900", "2900-3000", "3000-4000", "2500-4000"]:
            b, r, a = d.get(f"{k}_blitz"), d.get(f"{k}_rapid"), d[k]
            if b and r:
                rows.append([k, f"{100*r['n']/a['n']:.1f}%", f"+{b['base_vs_m3_pct']}%",
                             f"+{b['identity_pct']}%", f"+{r['base_vs_m3_pct']}%"])
        L += table(rows, ["Elo band", "rapid share", "base Δ (blitz, like-for-like)",
                          "identity (blitz)", "base Δ (rapid, capability ext.)"])
        L += ["", "- same JSON as T1 (`<band>_blitz` / `<band>_rapid` keys); the abstract and any",
              "  \"improves Maia-3\" claim quote the blitz column (Maia-3 never trains on rapid)",
              "- paper anchor: like-for-like table (search `blitz-only` or `Like-for-like`)", ""]


    d = j("band_eval_seenkey_elite.json") or j("band_eval_hi_seenkey.json")
    L += ["## T2 — Memorization robustness: unseen-key slice", ""]
    if d:
        rows = []
        for band in ["2500-2800", "2800-2900", "2900-3000", "3000-4000", "2500-4000"]:
            u, s, a = d[f"{band}_unseen"], d[f"{band}_seen"], d[f"{band}_all"]
            rows.append([band, f"+{a['base_vs_m3_pct']}%", f"+{u['base_vs_m3_pct']}%", f"{u['n']:,}",
                         f"+{u['identity_pct']}%", f"+{s.get('base_vs_m3_pct','-')}%", f"{s['n']:,}"])
        L += table(rows, ["Elo band", "base Δ (all)", "base Δ (unseen)", "n unseen", "identity (unseen)", "base Δ (seen)", "n seen"])
        L += ["", "- source `band_eval_hi_seenkey.json` ← `python eval/eval_bands_hi_masked.py`",
              "  (masks from `python eval/audit_numbers.py` + the seen-key audit)",
              "- unseen = eval rows whose exact (player,fen,move) never occurs in any training split",
              "- paper anchor: memorization/leakage audit appendix (search `unseen-key`)", ""]
    else:
        L += ["*(pending — run audit_numbers.py then eval_bands_hi_masked.py)*", ""]

    d = j("loelo_eval_bands.json")
    de = j("loelo_eval_bands_elite.json") or {}
    L += ["## T3 — Low-Elo preservation (1000-2500, anonymous eval)", ""]
    if d:
        rows = [[k, f"{o['n']:,}", o["maia3_nll"], f"{o['base_vs_m3_pct']:+}%",
                 f"{de[k]['base_vs_m3_pct']:+}%" if k in de else "-",
                 o["top1_m3"], o["top1_base"]]
                for k, o in d.items()]
        L += table(rows, ["Elo band", "n", "Maia-3 NLL", "Base Δ", "Elite Δ", "top1 M3", "top1 base"])
        L += ["", "- sources `loelo_eval_bands{,_elite}.json` ← `python eval/eval_loelo.py [--ckpt .../base_3k.pt --out loelo_eval_bands_elite.json]`",
              "- no SF features below 2500 (sf_valid=0); claim = no collapse, not gains",
              "- paper anchor: low-Elo preservation (search `no low-Elo collapse`)", ""]
    else:
        L += ["*(pending — run `python eval/eval_loelo.py`)*", ""]

    cur, pre = j("band_eval_hi.json"), j("band_eval_hi_pre3b.json")
    L += ["## T4 — SF-coverage ablation (GM support annotated vs not)", ""]
    if cur and pre:
        rows = []
        for k in ["2800-2900", "2900-3000", "3000-4000", "2500-4000"]:
            rows.append([k, f"+{pre[k]['base_vs_m3_pct']}%", f"+{cur[k]['base_vs_m3_pct']}%",
                         f"+{pre[k]['identity_pct']}%", f"+{cur[k]['identity_pct']}%"])
        L += table(rows, ["Elo band", "base Δ (GM support w/o SF)", "base Δ (with SF, wave-3b)", "identity (w/o)", "identity (with)"])
        L += ["", "- sources: `band_eval_hi_pre3b.json` (2026-07-06 checkpoints, preserved as *_pre3b.pt)",
              "  vs `band_eval_hi.json` (post wave-3b retrain, identical recipe/seeds)",
              "- paper anchor: annotation-coverage ablation (search `wave 3b` or `Annotation-coverage ablation`)", ""]
    else:
        L += ["*(pending — needs both band_eval_hi.json and the preserved _pre3b variant)*", ""]

    d = j("checkpoints/base_hi/posthoc_lostyle_3k.json") or j("posthoc_lostyle.json")
    L += ["## T5 — Identity vs Elo (low-Elo style transfer, frozen style space)", ""]
    if d:
        rows = [[k.replace("identity_", ""), f"{v:+.3f}%{ci('lostyle', k.replace('identity_', ''), 'identity')}"]
                for k, v in d.items() if k.startswith("identity_")]
        L += table(rows, ["Elo band", "identity gain (post-hoc embeddings, frozen base+style space)"])
        L += ["", "- brackets = 95% player-stratified bootstrap CIs (compute_cis.py; canonical",
              "  point estimates for the paper come from cis.json — row-weighted, same protocol)",
              "- source `posthoc_lostyle.json` ← `python train/fit_embeddings_posthoc.py --support",
              "  lostyle_support --query lostyle_query --manifest lostyle_manifest.json --tag lostyle`",
              "- only new players' embedding rows train; base + style projection frozen from style_token_hi",
              "- paper anchor: identity-vs-Elo section (search `grows monotonically` or `identity gain grows`)", ""]
    else:
        L += ["*(pending — lostyle featurization, then the fit_embeddings_posthoc command above)*", ""]

    ks = {k: j(f"checkpoints/base_hi/posthoc_lostyle_3k_k{k}.json") or j(f"posthoc_lostyle_k{k}.json") for k in (10, 50, 100, 500)}
    L += ["## T5b — New-player learning curve (k-shot, heldout players never trained)", ""]
    proto = {k: j(f"checkpoints/base_hi/posthoc_lostyle_3k_proto_k{k}.json") for k in (10, 50, 100, 500)}
    has_proto = all(proto.values())
    if any(ks.values()):
        rows = []
        for k, d in ks.items():
            if d:
                row = [k, f"{d['identity_overall']:+.3f}%", f"{d['identity_1000-1250']:+}%",
                       f"{d['identity_2250-2500']:+}%", f"{d['n']:,}"]
                if has_proto:
                    row.insert(2, f"{proto[k]['identity_overall']:+.3f}%")
                rows.append(row)
        full = j("checkpoints/base_hi/posthoc_lostyle_3k.json") or j("posthoc_lostyle.json")
        pfull = j("checkpoints/base_hi/posthoc_lostyle_3k_proto.json")
        if full:
            row = ["full support (~1000s)", f"+{full['identity_overall']:.3f}%",
                   f"+{full['identity_1000-1250']}%", f"+{full['identity_2250-2500']}%", f"{full['n']:,}"]
            if has_proto:
                row.insert(2, f"{pfull['identity_overall']:+.3f}%" if pfull else "—")
            rows.append(row)
        hdr = ["k (fit moves/player)", "identity overall", "1000-1250", "2250-2500", "n eval"]
        if has_proto:
            hdr.insert(2, "overall, prototype init")
            p0 = proto[10].get("init_only", {}).get("identity_overall")
            if p0 is not None:
                rows.insert(0, ["0 (prototype alone)", "—", f"{p0:+.3f}%", "—", "—", f"{proto[10]['init_only']['n']:,}"])
        L += table(rows, hdr)
        L += ["", "- sources `posthoc_lostyle_k{10,50,100,500}.json` ← `python train/fit_embeddings_posthoc.py",
              "  --support lostyle_heldout --query lostyle_heldout --manifest lostyle_manifest.json --tag lostyle_kK --k K`",
              "- k=10 negative = naive fitting overfits below ~50 moves (a shrinkage prior would fix; reported as-is)",
              "- paper anchor: new-player learning curve figure (search `k-shot` or `learning curve`)", ""]
        if has_proto:
            L += ["- prototype init (Maia4All-style ability prototypes): new rows start at 250-Elo-band",
                  "  centroids of the support-fitted club embeddings (`--init prototype`); heldout players",
                  "  never contribute to centroids. See `disentangle_probe_proto.json` for what this",
                  "  init does to Elo-disentanglement.", ""]
    else:
        L += ["*(pending — k-shot sweep)*", ""]

    d = j("base_3k_eval.json")
    L += ["## T7 — base_3k: top-of-pyramid warm-start (hi3k_query, 532 players)", ""]
    if d:
        last = d[sorted(k for k in d if k != "ep0_base_hi_baseline")[-1]]
        b0, b3 = d["ep0_base_hi_baseline"]["hi3k"], last["hi3k"]
        g0, g3 = d["ep0_base_hi_baseline"]["guard"], last["guard"]
        rows = [[band, f"+{b0[band]}%{ci('hi3k', band, 'base_hi_vs_m3')}",
                 f"+{b3[band]}%{ci('hi3k', band, 'base_3k_vs_m3')}",
                 (CIS.get('hi3k', {}).get(band, {}).get('3k_marginal') or {}).get('point', '-')]
                for band in ("3000-3100", "3100-4000", "3000-4000")]
        rows.append(["guard 2500-2600 (no-forgetting)", f"+{g0['2500-2600']}%", f"+{g3['2500-2600']}%", "-"])
        L += table(rows, ["band (NLL Δ vs Maia-3)", "base_hi zero-shot", "base_3k final epoch", "3k marginal %"])
        L += ["", "- brackets/marginal = compute_cis.py (95% player-stratified bootstrap)",
              "- source `base_3k_eval.json` ← `python train/train_base_3k.py 3 1e-4` (per-epoch prints; ep0 = baseline)",
              "- warm-start from base_hi on hi3k_support + every-10th-shard replay; separate checkpoint `base_3k.pt`",
              "- paper anchor: Elite specialist section (search `Elite` or `warm-start`)", ""]
    else:
        L += ["*(pending — `python train/train_base_3k.py`)*", ""]

    d = j("sibling_audit.json")
    L += ["## T8 — Game-overlap audit + matched-protocol slice", ""]
    if d:
        rows = []
        for band in ("2800-2900", "2900-3000", "3000-4000"):
            r = [band]
            for tag in ("all_rows", "opponent_clean", "sibling_free", "reference_convention"):
                o = d[tag].get(band)
                r.append(f"+{o['base']}%" if o else "-")
            rows.append(r)
        L += table(rows, ["Elo band", "all rows", "opponent-clean", "overlap-free (15.5%)", "matched-protocol"])
        L += ["", f"- masks: {d['masks']}",
              "- source `sibling_audit.json` ← `python eval/audit_siblings.py` (game ids from the",
              "  row-identical gid re-extraction; band deltas from perplayer_main.parquet)",
              "- code/artifact names keep the historical `sibling` tag (audit_siblings.py,",
              "  sibling_audit.json, sibling_free; reference_convention) — prose says",
              "  game-overlap and matched-protocol",
              "- paper anchor: game-overlap/reference audit paragraphs (search `Game-overlap audit`)", ""]
    else:
        L += ["*(pending — `python eval/audit_siblings.py`)*", ""]

    d = j("engine_twins.json")
    L += ["## T6 — SF gate pair (seed-paired ±engine marginals)", ""]
    if d:
        bands = ["2800-2900", "2900-3000", "3000-4000"]
        sf = " / ".join(f"+{d[b]['sf_marginal']}" for b in bands)
        lc = " / ".join(f"+{d[b]['lc0_marginal']}" for b in bands)
        L += [f"Seed-paired marginals (B−A, identical seeds/data), human benchmark: {sf}% NLL",
              f"(Stockfish) and {lc}% (Lc0) at 2800-2900 / 2900-3000 / 3000+.",
              "Source `engine_twins.json` ← `python eval/eval_engine_twins.py`. Both runs",
              "share all exposure, so the difference is immune to train/eval contamination.",
              "Historical note: the 2026-07-05 annotation go/no-go gate read +5.1/+15.7/+21.3",
              "from the gate training logs — computed before the bot-account exclusion and",
              "kept only as the funding-decision record (PIPELINE ledger); every current",
              "number above is on verified-human rows.",
              "Code names keep the historical `twin` tag (sf_smoke_twin*, engine_twins.json).",
              "Paper anchor: the Stockfish-ablation section (search `Stockfish ablation`).", ""]
    else:
        L += ["*(pending — `python eval/eval_engine_twins.py`)*", ""]


    d = j("search_policy_demo.json")
    L += ["## T9 — Search-allocation probe (supplement)", ""]
    if d:
        h, g = d["headline_at_half_d14_budget"], d["gain_capture_at_half_cost"]
        fx = d["frontiers"].get("r_measured", d["frontiers"]["r_lo"])["fixed"]
        rows = [["no search", "0", f"{fx[0][1]:.4f}"], ["all d14/10s", "1.0", f"{fx[1][1]:.4f}"],
                ["all d21/30s", f"{fx[2][0]:.2f}", f"{fx[2][1]:.4f}"],
                ["learned policy @ half d14 budget", f"{h['cost']:.2f}", f"{h['policy_nll']:.4f}"]]
        L += table(rows, ["allocation", "compute (d14-equiv/position)", "NLL (held-out players)"])
        L += ["", f"- policy beats the mixture chord by {h['policy_vs_chord_pct']}% NLL "
                  f"[{h['policy_vs_chord_pct_ci95'][0]},{h['policy_vs_chord_pct_ci95'][1]}] at that budget "
                  f"(= {g['captured_pct']}% of the full-search gain at {g['chord_captured_pct']}% of the compute)",
              "- source `search_policy_demo.json` ← `python eval/search_policy_dump.py` then",
              "  `python eval/search_policy_fit.py`; cost ratio measured by `eval/measure_search_cost.py`",
              "- paper anchor: supplement probe (search `Search-allocation probe`)", ""]
    else:
        L += ["*(pending — needs sf_out waves: eval/search_policy_dump.py + _fit.py)*", ""]

    L += ["## Seeds & determinism (complete)", "",
          "| what | value | where |", "| --- | --- | --- |",
          "| style-pool player holdout | `np.random.RandomState(7)` | select_style_players_tc.py |",
          "| shard write shuffles | style 11 / hi2800 13 / hi3k 17 / lostyle 19 | the four split scripts |",
          "| all training loops (shard+batch order) | `np.random.RandomState(0)` | every train_*.py / fit_*.py |",
          "| lostyle player sampling | `crc32(name) % 500 == 0` (header stage) | extract_style_players.py |",
          "| lostyle 10% holdout | `crc32(name + \"\\x00holdout\") % 10 == 0` — salted (see V2_REPRODUCE §2) | select_lostyle_players.py |",
          "| temporal split | first 85% / last 15% per player, row-level, chronological file order | split scripts |",
          "| Maia-3 | model `23m`, top-16 candidates, fp16 | featurize_maia3_only.py |",
          "| Stockfish | depth 14 / 10s, multipv=16, searchmoves=candidates; dual-depth sample d21/30s | sf_annotate_worker.py env |",
          "| eval | deterministic (no sampling); bands closed-open [lo, hi) |  |",
          "| caveat | MPS training reproduces to ~3 decimals, not bit-for-bit |  |", ""]

    _check_anchors(L)
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
