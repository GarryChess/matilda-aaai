"""Regenerate the three CI-carrying result figures from cis.json + posthoc JSONs
(run from the v2 dir: `python figures/make_ci_figures.py`; outputs land here):

  identity_vs_elo.{png,svg}  — T5: identity gain vs Elo, both protocols, CI bands
  gm_bands.{png,svg}         — T1+T7: base/personal vs Maia-3 by band + base_3k
  kshot_curve.{png,svg}      — T5b: new-player learning curve
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import os
# Canonical model = Matilda; fall back to Base-era artifacts if absent.
def _j(*paths):
    for q in paths:
        if os.path.exists(q):
            return json.load(open(q))
    raise FileNotFoundError(paths)
CIS = _j("data/movehead_cache/cis_elite.json", "data/movehead_cache/cis.json")
BLUE, ORANGE, GRAY, GREEN = "#2B5D95", "#2E8B57", "#8A94A1", "#2E8B57"  # diagram-aligned; identity=green


def band_mid(k):
    lo, hi = k.split("-")
    return (int(lo) + min(int(hi), 3400)) / 2


def series(which, name, bands):
    xs, ys, los, his = [], [], [], []
    for b in bands:
        c = CIS[which].get(b, {}).get(name)
        if c:
            xs.append(band_mid(b)); ys.append(c["point"])
            los.append(c["ci95"][0]); his.append(c["ci95"][1])
    return map(np.array, (xs, ys, los, his))


# ---- 1. identity vs Elo
LO = ["1000-1250", "1250-1500", "1500-1750", "1750-2000", "2000-2250", "2250-2500"]
HI = ["2500-2600", "2600-2700", "2700-2800", "2800-2900", "2900-3000", "3000-4000"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x, y, lo, hi = series("lostyle", "identity", LO)
ax.fill_between(x, lo, hi, color=BLUE, alpha=0.18, lw=0)
ax.plot(x, y, "o-", color=BLUE, lw=1.8, ms=5, label="post-hoc embeddings, frozen GM style space (1000-2500)")
x2, y2, lo2, hi2 = series("main", "identity", HI)
ax.fill_between(x2, lo2, hi2, color=ORANGE, alpha=0.18, lw=0)
ax.plot(x2, y2, "s--", color=ORANGE, lw=1.4, ms=4.5,
        label="jointly-trained token, deep support (2500+; different protocol)")
ax.set_xlabel("Elo band midpoint"); ax.set_ylabel("identity gain, NLL (%)")
ax.set_title("Style personalization vs skill: strongest at low Elo under a matched protocol", fontsize=10)
ax.axhline(0, color="k", lw=0.6); ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/identity_vs_elo.{ext}", dpi=200)
plt.close()

# ---- 2. GM bands + base_3k
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), width_ratios=[3, 2])
xb, yb, lob, hib = series("main", "base_vs_m3", HI)
xp, yp, lop, hip = series("main", "personal_vs_m3", HI)
a1.errorbar(xb, yb, yerr=[yb - lob, hib - yb], fmt="o-", color=BLUE, lw=1.8, ms=4.5, capsize=2.5, label="base vs Maia-3")
a1.errorbar(xp, yp, yerr=[yp - lop, hip - yp], fmt="s--", color=ORANGE, lw=1.4, ms=4, capsize=2.5, label="+personal vs Maia-3")
a1.set_xlabel("Elo band midpoint"); a1.set_ylabel("relative NLL improvement (%)")
a1.set_title("Gains vs Maia-3 by band (95% player-bootstrap CIs)", fontsize=10)
a1.axhline(0, color="k", lw=0.6); a1.legend(fontsize=8, frameon=False)
H3 = ["3000-3100", "3100-4000"]
xh, yh, loh, hih = series("hi3k", "base_hi_vs_m3", H3)
xk, yk, lok, hik = series("hi3k", "base_3k_vs_m3", H3)
w = 28
a2.bar(xh - w/2, yh, w, yerr=[yh - loh, hih - yh], color=GRAY, capsize=2.5, label="base_hi (zero-shot)")
a2.bar(xk + w/2, yk, w, yerr=[yk - lok, hik - yk], color=GREEN, capsize=2.5, label="base_3k (warm-start)")
a2.set_xticks(xh); a2.set_xticklabels(H3, fontsize=8.5)
a2.set_title("3K specialist (hi3k_query)", fontsize=10)
a2.legend(fontsize=8, frameon=False)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/gm_bands.{ext}", dpi=200)
plt.close()

# ---- 3. k-shot curve
ks, names = [10, 50, 100, 500], {}
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for band, color, label in [("identity_overall", BLUE, "overall"),
                           ("identity_1000-1250", ORANGE, "1000-1250"),
                           ("identity_2250-2500", GRAY, "2250-2500")]:
    ys = [_j(f"data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k_k{k}.json", f"data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_k{k}.json")[band] for k in ks]
    full = _j("data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k.json", "data/movehead_cache/posthoc_lostyle.json")[band]
    ax.plot(ks + [3000], ys + [full], "o-", color=color, lw=1.6, ms=4.5, label=label)
# Maia4All-style prototype-init overlay (rendered when the proto sweep exists)
_pk = "data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k_proto_k{}.json"
_pf = "data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k_proto.json"
if all(os.path.exists(_pk.format(k)) for k in ks) and os.path.exists(_pf):
    pys = [_j(_pk.format(k))["identity_overall"] for k in ks]
    pfull = _j(_pf)["identity_overall"]
    ax.plot(ks + [3000], pys + [pfull], "s--", color=BLUE, lw=1.4, ms=4, alpha=0.7,
            label="overall, prototype init")
    p0 = _j(_pk.format(10)).get("init_only", {}).get("identity_overall")
    if p0 is not None:
        ax.axhline(p0, color=BLUE, lw=0.8, ls=":", alpha=0.55)
        ax.annotate(f"prototype alone (k=0): {p0:+.2f}%", (15, p0),
                    xytext=(0, 11), textcoords="offset points", fontsize=7.5,
                    color=BLUE, alpha=0.8, ha="left", va="bottom")
ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.6)
ax.set_xticks([10, 50, 100, 500, 3000]); ax.set_xticklabels(["10", "50", "100", "500", "full\n(~1000s)"], fontsize=8.5)
ax.set_xlabel("k = moves used to fit a new player's embedding")
ax.set_ylabel("identity gain, NLL (%)")
ax.set_title("New-player learning curve: personalization pays after ~2 games", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/kshot_curve.{ext}", dpi=200)
print("wrote identity_vs_elo, gm_bands, kshot_curve (.png/.svg)")
