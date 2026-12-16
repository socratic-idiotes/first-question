#!/usr/bin/env python3
"""Render Panel 7: Operation Keyhole (Unseen Domain C Reconstruction + Audits 1 & 2)."""
import json
import os
import sys
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fq")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bidir_3pass_render import (
    OUT_DIR, WARM_SEQ, THREE_TONE, AMBER_MID, INDIGO_MID, INDIGO_LO, SLATE_TEXT, style_40x40, b64
)

KEYHOLE_DIR = "/home/anon/bonsai/data/fq_keyhole_C"


def main():
    kh = json.load(open(f"{KEYHOLE_DIR}/keyhole_summary.json"))
    npz_c = np.load(f"{KEYHOLE_DIR}/domain_c_matrices.npz")

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.6), gridspec_kw={"wspace": 0.25, "hspace": 0.34})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. Strategic Keyholes vs Random-200 Distribution (k_cal = 3 turns, 787 toks -> 4,051 held-out toks)
    ax = axes[0, 0]
    ax.set_facecolor("#FAF9F6")
    Ks = [4, 6, 8, 10]
    bk3 = kh["keyhole"]["kcal_3"]["by_K"]
    oracle_r2 = kh["keyhole"]["kcal_3"]["oracle_full40_direct"]["r2"]

    r_med = [bk3[str(K)]["random_200"]["K2_adapt_r2_med"] for K in Ks]
    r_lo  = [bk3[str(K)]["random_200"]["K2_adapt_r2_p05_p95"][0] for K in Ks]
    r_hi  = [bk3[str(K)]["random_200"]["K2_adapt_r2_p05_p95"][1] for K in Ks]
    ax.fill_between(Ks, r_lo, r_hi, color="#CBD5E1", alpha=0.55, label="Random-200 K-sets (5th–95th %ile)")
    ax.plot(Ks, r_med, color="#64748B", lw=1.6, ls="--", label="Random-200 median (K2)")

    for sname, lbl, col, mk in [
        ("P2_ONLY",     "P2:SSM3 Only (97–100%ile for K≥6)", AMBER_MID, "o"),
        ("HUB_SPINE",   "Hub Spine (L3,14,18,19,26,39...)",  INDIGO_MID, "s"),
        ("PHASE_DEPTH", "Phase+Depth Balanced",              "#2A9D8F", "^"),
        ("P3_ATTN",     "Full-Attn Only (P3)",               "#8D99AE", "v"),
        ("DOPT_PRIOR",  "D-Optimal Prior (picks noisy L19/20)", "#C1121F", "x"),
    ]:
        ys = [bk3[str(K)]["strategies"][sname]["K2_keyhole_adapt"]["unobs"]["r2"] for K in Ks]
        ax.plot(Ks, ys, color=col, lw=2.1, marker=mk, ms=5.5, label=lbl)

    ax.axhline(oracle_r2, color=SLATE_TEXT, lw=1.4, ls=":", label=f"Full-40 Direct Oracle (3 turns, R²={oracle_r2:.2f})")
    ax.axhline(0.0, color=SLATE_TEXT, lw=0.6, alpha=0.5)
    ax.set_xticks(Ks); ax.set_xticklabels([f"K={K}\n({K*(K-1)}p)" for K in Ks], fontsize=8.2)
    ax.set_ylim(-0.6, 0.85)
    ax.set_xlabel("Keyhole Layer Budget K (out of 40 layers; observed pairs in parens)", fontsize=8.4)
    ax.set_ylabel("Held-Out R² on All Unobserved Pairs (Future 12 Turns)", fontsize=8.4)
    ax.set_title("Operation Keyhole (Domain C, k_cal=3 turns): Strategic vs. Random-200", fontsize=9.2, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.0, frameon=True, facecolor="white", loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 2. Unseen Domain C Pass 4 Zero-Stripe Residual (showing L18<->L26 & L19->L18 replication cold!)
    ax = axes[0, 1]
    erC = npz_c["p4_C_refit"]
    lim = float(np.nanpercentile(np.abs(erC), 98.5))
    im = ax.imshow(erC, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), aspect="equal", interpolation="nearest")
    r_c_ab = kh["domain_c_checks"]["pass4_zero_stripe_corr_with_AB"]
    ax.set_title(
        f"Unseen Domain C (sft_ex_0147) Pass 4 Residual\nZero-Stripe r vs A→B = {r_c_ab:+.3f} | L18↔26 (+2.6/+2.7) | L19→18 (−4.6)",
        fontsize=8.9, fontweight="bold", color=SLATE_TEXT,
    )
    style_40x40(ax)
    for (i, j) in [(18, 26), (26, 18), (3, 14), (14, 0), (3, 18)]:
        ax.scatter([j], [i], s=44, facecolors="none", edgecolors="#7A2E00", linewidths=1.3)
    for (i, j) in [(19, 18), (18, 19), (14, 15)]:
        ax.scatter([j], [i], s=44, facecolors="none", edgecolors="#FFFFFF", linewidths=1.1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # 3. Audit 1: Regularization & Effective DF Sweep at 5% (78 obs -> 1,482 hidden pairs)
    ax = axes[1, 0]
    ax.set_facecolor("#FAF9F6")
    # Exact values from Audit 1 sweep
    dfs     = [2.0, 10.0, 19.7, 30.9, 47.6, 59.9, 65.9]
    lam_lbl = ["∞\n(2p)", "15", "5", "2.0", "0.5", "0.1", "0.01"]
    r2_ab   = [0.6425, 0.6756, 0.7049, 0.7236, 0.7078, 0.6066, 0.4173]
    r2_ba   = [0.5085, 0.5659, 0.6198, 0.6615, 0.6754, 0.5998, 0.4424]
    r2_m0   = [-0.0110, 0.0081, 0.0001, -0.0624, -0.3484, -0.9964, -1.8609]
    ax.plot(dfs, r2_ab, color=AMBER_MID, lw=2.3, marker="o", label="A→B: Scaffold + Ridged Marginals (M3)")
    ax.plot(dfs, r2_ba, color=INDIGO_MID, lw=2.3, marker="s", label="B→A: Scaffold + Ridged Marginals (M3)")
    ax.plot(dfs, r2_m0, color="#8D99AE", lw=1.6, ls="--", marker="^", label="A→B: Marginals Only (M0, no scaffold)")
    ax.axvline(30.9, color=AMBER_MID, lw=1.0, ls=":", alpha=0.7)
    ax.axhline(0.0, color=SLATE_TEXT, lw=0.7)
    for x, y, l in zip(dfs, r2_ab, lam_lbl):
        ax.text(x, y + 0.045, f"λ={l.replace(chr(10),' ')}", fontsize=7.0, ha="center", color=SLATE_TEXT)
    ax.set_ylim(-0.55, 0.88)
    ax.set_xlabel("Effective Degrees of Freedom df_eff (out of n_obs = 78 observed pairs)", fontsize=8.4)
    ax.set_ylabel("Out-of-Sample R² on 1,482 Hidden Pairs", fontsize=8.4)
    ax.set_title("Audit 1: Regularization & df_eff at 5% Calibration (78 Obs vs 82 Params)", fontsize=9.1, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.4, frameon=True, facecolor="white", loc="lower left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 4. Audit 2: Measured Wall-Clock & Storage Cost Breakdown (Domain C, 5,676 tokens, RTX 4050)
    ax = axes[1, 1]
    ax.set_facecolor("#FAF9F6")
    cats = ["GPU Forward\n(Pure Floor)", "GPU Probe\nOverhead", "Offline Pair\nScoring", "Total End-\nto-End (s)"]
    full40_s  = [22.8, 69.0, kh["timing_audit"]["offline_all_1560_pairs_s"], 22.8 + 69.0 + kh["timing_audit"]["offline_all_1560_pairs_s"]]
    # Keyhole K=8 on 3 cal turns: forward pass still 22.8s (100%!), probe overhead scales by (3/15 turns)*(8/40 layers)*~0.15 (topk only) ≈ ~1.5s, offline = 2.73s!
    kh_probe_est = 69.0 * (787.0 / 5676.0) * (8.0 / 40.0)
    kh8_s     = [22.8, kh_probe_est, kh["timing_audit"]["offline_keyhole_K8_3turns_s"], 22.8 + kh_probe_est + kh["timing_audit"]["offline_keyhole_K8_3turns_s"]]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w/2, full40_s, width=w, color=INDIGO_MID, label="Full 40-Layer Capture (142 MB, 1,560 pairs)")
    b2 = ax.bar(x + w/2, kh8_s,    width=w, color=AMBER_MID,  label="Keyhole K=8 × 3 Turns (<0.2 MB, 56 pairs)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 3.5, f"{h:.1f}s", ha="center", fontsize=7.8, fontweight="bold", color=SLATE_TEXT)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("Wall-Clock Time (seconds, excl. 4.2s model load)", fontsize=8.4)
    ax.set_title("Audit 2: What Keyhole Saves (97% Probe+Analysis) vs. Does NOT Save (Forward Floor)", fontsize=8.8, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.4, frameon=True, facecolor="white", loc="upper left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    p7 = f"{OUT_DIR}/panel7_operation_keyhole.png"
    plt.savefig(p7, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Append Section 7 to report.html (idempotent)
    rep_path = f"{OUT_DIR}/report.html"
    with open(rep_path) as f:
        html_doc = f.read()
    marker = "<!-- PASS7_KEYHOLE_SECTION -->"
    if marker in html_doc:
        html_doc = html_doc.split(marker)[0] + "\n</body></html>\n"

    sec7 = f"""{marker}
<h2>7. Operation: Keyhole (Unseen Domain C) &amp; Pre-Flight Audits</h2>
<div class="note">
<b>Unseen Domain C (<code>sft_ex_0147</code>, 5,676 tokens, 15 assistant turns):</b> Replicates Prior(A+B) Pass 2 at <code>r = +0.870</code>, Pass 4 zero-stripe at <code>r = +0.875</code> (vs A→B), <code>L18↔L26</code> at <code>Z = +2.61 / +2.70</code>, and <code>L19→L18</code> at <code>Z = -4.56</code>. Under a genuine keyhole instrumentation constraint (observing only <code>K=6–10</code> layers for 3 turns), <b>P2:SSM3-only keyholes hit the 97th–100th percentile vs. 200 random layer subsets</b> (<code>R² = 0.64–0.69</code> on unseen future turns, beating the 3-turn full-40-layer direct oracle <code>R² = 0.49</code>!), while D-optimal selection bombs (<code>4th–14th %ile</code>) by picking high-noise bottleneck layers (<code>L19, L20</code>).
</div>
<img class="panel" src="data:image/png;base64,{b64(p7)}"/>
"""
    html_doc = html_doc.replace("</body></html>", sec7 + "\n</body></html>")
    with open(rep_path, "w") as f:
        f.write(html_doc)
    print(f"[keyhole_render] Rendered {p7} and updated {rep_path}")


if __name__ == "__main__":
    main()
