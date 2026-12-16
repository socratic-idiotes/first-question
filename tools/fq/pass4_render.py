#!/usr/bin/env python3
"""Render Panel 5 (Pass 4: Source/Target Fixed Effects alpha_i + beta_j) and append to report.html."""
import base64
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
    OUT_DIR, THREE_TONE, AMBER_MID, INDIGO_MID, INDIGO_LO, SLATE_TEXT, FA_TICKS, style_40x40, b64
)


def main():
    npz = np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz")
    with open(f"{OUT_DIR}/bidir_3pass_summary.json") as f:
        s = json.load(f)

    core_keys = ["AA_iq2", "AA_q4", "AB_iq2", "AB_q4", "BA_iq2", "BA_q4"]
    mask = ~np.eye(40, dtype=bool)

    def consensus_z(suffix):
        zs = []
        for k in core_keys:
            M = npz[f"{k}_{suffix}"]
            zs.append((M - np.nanmean(M[mask])) / max(np.nanstd(M[mask]), 1e-8))
        return np.nanmean(np.stack(zs, axis=0), axis=0)

    Z3  = consensus_z("r16_pass3_res")
    Z4d = consensus_z("r16_pass4_eps")
    Z4z = consensus_z("r16_pass4_refit")

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 11.4), gridspec_kw={"wspace": 0.25, "hspace": 0.30})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. Disjoint-Fit Pass 4 Consensus Z (fitted strictly on disjoint session!)
    lim1 = float(np.nanpercentile(np.abs(Z4d), 98.5))
    im0 = axes[0, 0].imshow(Z4d, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim1, vcenter=0.0, vmax=lim1), aspect="equal", interpolation="nearest")
    axes[0, 0].set_title(
        "Pass 4 (Disjoint-Session Frozen αᵢ + βⱼ)\nConsensus Descriptive Z across all 6 runs",
        fontsize=9.3, fontweight="bold", color=SLATE_TEXT,
    )
    style_40x40(axes[0, 0])
    for (i, j) in [(18, 26), (26, 18), (3, 14), (14, 0)]:
        axes[0, 0].scatter([j], [i], s=42, facecolors="none", edgecolors="#7A2E00", linewidths=1.3)
    for (i, j) in [(19, 18), (20, 18), (10, 18)]:
        axes[0, 0].scatter([j], [i], s=42, facecolors="none", edgecolors="#FFFFFF", linewidths=1.1)
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.03)

    # 2. Strict Zero-Stripe Pass 4 Consensus Z (stripeVar < 0.2% per run -> A->B vs B->A r = +0.799!)
    lim2 = float(np.nanpercentile(np.abs(Z4z), 98.5))
    im1 = axes[0, 1].imshow(Z4z, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim2, vcenter=0.0, vmax=lim2), aspect="equal", interpolation="nearest")
    r_ab_ba = s["pass4"]["replication"]["pass4_zero_stripe"]["AB_vs_BA"]["all_1560_r"]
    r_aa_ab = s["pass4"]["replication"]["pass4_zero_stripe"]["withinA_vs_AB"]["all_1560_r"]
    axes[0, 1].set_title(
        f"Pass 4 (Exact Zero-Stripe αᵢ + βⱼ, stripeVar < 0.2%)\nA→B vs B→A: r = {r_ab_ba:+.3f} | Within-A vs A→B: r = {r_aa_ab:+.3f}",
        fontsize=9.2, fontweight="bold", color=SLATE_TEXT,
    )
    style_40x40(axes[0, 1], ylabel="")
    for (i, j) in [(18, 26), (26, 18), (3, 14), (14, 3), (3, 18), (14, 0), (19, 15)]:
        axes[0, 1].scatter([j], [i], s=42, facecolors="none", edgecolors="#7A2E00", linewidths=1.3)
    for (i, j) in [(19, 18), (18, 19), (20, 18), (26, 27), (14, 15)]:
        axes[0, 1].scatter([j], [i], s=42, facecolors="none", edgecolors="#FFFFFF", linewidths=1.1)
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.03)

    # 3. Layer Fixed Effects Profile: Source alpha_i vs Target beta_i
    ax = axes[1, 0]
    ax.set_facecolor("#FAF9F6")
    layers = np.arange(40)
    alpha_m = np.array(s["pass4"]["alpha_mean_iq2"])
    beta_m  = np.array(s["pass4"]["beta_mean_iq2"])
    ax.plot(layers, alpha_m, color=AMBER_MID, lw=2.0, marker="o", ms=3.5, label="αᵢ (Source Predictiveness)")
    ax.plot(layers, beta_m,  color=INDIGO_MID, lw=2.0, marker="s", ms=3.5, label="βⱼ (Target Predictability)")
    ax.fill_between(layers, alpha_m, beta_m, where=(beta_m > alpha_m), color=INDIGO_LO, alpha=0.55, label="Sink (β > α)")
    ax.fill_between(layers, alpha_m, beta_m, where=(alpha_m > beta_m), color="#FFE4B5", alpha=0.55, label="Broadcaster (α > β)")
    ax.axhline(0.0, color=SLATE_TEXT, lw=0.7)
    for fa in FA_TICKS:
        ax.axvline(fa, color=SLATE_TEXT, lw=0.5, alpha=0.18, zorder=0)
    for l_lbl in (3, 14, 18, 19, 26, 29, 35, 39):
        yv = max(alpha_m[l_lbl], beta_m[l_lbl]) if beta_m[l_lbl] >= alpha_m[l_lbl] else min(alpha_m[l_lbl], beta_m[l_lbl])
        off = 0.08 if beta_m[l_lbl] >= alpha_m[l_lbl] else -0.11
        ax.text(l_lbl, yv + off, f"L{l_lbl}", fontsize=7.6, fontweight="bold", ha="center", color=SLATE_TEXT)
    ax.set_xlabel("Layer Index (vertical hairlines = Full-Attn)", fontsize=8.6)
    ax.set_ylabel("Standardized Fixed Effect (mean across IQ2 runs)", fontsize=8.6)
    ax.set_title("Decomposing the Bands: Source αᵢ vs. Target βⱼ", fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.6, frameon=True, facecolor="white", loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 4. Survival Scatter: Pass 3 Z vs Pass 4 Disjoint Z (highlighting survivors vs deflated band hits!)
    ax = axes[1, 1]
    ax.set_facecolor("#FAF9F6")
    x3 = Z3[mask]
    y4 = Z4d[mask]
    ax.scatter(x3, y4, s=9, alpha=0.35, color="#8D99AE", edgecolors="none")
    lim_sc = max(float(np.max(np.abs(x3))), float(np.max(np.abs(y4)))) + 0.3
    ax.plot([-lim_sc, lim_sc], [-lim_sc, lim_sc], color=SLATE_TEXT, lw=0.9, ls="--", alpha=0.5, label="y = x (no change)")
    ax.axhline(0, color=SLATE_TEXT, lw=0.6, alpha=0.4)
    ax.axvline(0, color=SLATE_TEXT, lw=0.6, alpha=0.4)

    ann = [
        (18, 26, "L18→26", AMBER_MID, (6, -12)),
        (26, 18, "L26→18", AMBER_MID, (6, 4)),
        (3, 14,  "L03→14", AMBER_MID, (-42, 6)),
        (14, 0,  "L14→00", AMBER_MID, (-44, 6)),
        (18, 39, "L18→39", "#9C4A1A", (5, -10)),
        (39, 18, "L39→18\n(band deflated)", "#6C757D", (-65, -24)),
        (35, 29, "L35→29\n(band deflated)", "#6C757D", (6, -18)),
        (19, 18, "L19→18\n(sharpened!)", INDIGO_MID, (6, -12)),
        (18, 19, "L18→19", INDIGO_MID, (-44, 6)),
        (2, 6,   "L02→06", INDIGO_MID, (-44, 8)),
    ]
    for i, j, lbl, col, ofs in ann:
        ax.scatter([Z3[i, j]], [Z4d[i, j]], s=42, color=col, edgecolors="white", linewidths=0.7, zorder=5)
        ax.annotate(lbl, (Z3[i, j], Z4d[i, j]), xytext=ofs, textcoords="offset points",
                    fontsize=7.6, fontweight="bold", color=col)

    ax.set_xlabel("Pass 3 Residual Z (Distance + Phase only)", fontsize=8.6)
    ax.set_ylabel("Pass 4 Residual Z (+ Disjoint αᵢ + βⱼ)", fontsize=8.6)
    ax.set_title("Survival Test: Who Survives Stripping αᵢ + βⱼ?", fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    p5 = f"{OUT_DIR}/panel5_pass4_layer_fe.png"
    plt.savefig(p5, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Append Section 5 to report.html (idempotent via marker)
    rep_path = f"{OUT_DIR}/report.html"
    with open(rep_path) as f:
        html_doc = f.read()
    marker = "<!-- PASS4_SECTION -->"
    if marker in html_doc:
        html_doc = html_doc.split(marker)[0] + "\n</body></html>\n"

    sc_rows = []
    for rec in s["pass4"]["survival_scorecard"]:
        sc_rows.append(
            f"<tr><td><b>L{rec['i']:02d} → L{rec['j']:02d}</b></td>"
            f"<td>{rec['p3_mean']:+.2f} ({rec['p3_min']:+.2f}..{rec['p3_max']:+.2f})</td>"
            f"<td>{rec['p4_mean']:+.2f} ({rec['p4_min']:+.2f}..{rec['p4_max']:+.2f})</td>"
            f"<td>{rec['p4m_mean']:+.2f} ({rec['p4m_min']:+.2f}..{rec['p4m_max']:+.2f})</td>"
            f"<td>{rec['p4b_mean']:+.2f} ({rec['p4b_min']:+.2f}..{rec['p4b_max']:+.2f})</td></tr>"
        )

    sec5 = f"""{marker}
<h2>5. Pass 4: Removing Source (αᵢ) and Target (βⱼ) Layer Bands</h2>
<div class="note">
<b>Controls applied:</b> <code>S_ij = f_dir(ΔL, phase) + αᵢ + βⱼ + ε_ij</code> fitted strictly on a disjoint session (plus adversarial checks: multiplicative stripe-intersection <code>+ γ·αᵢβⱼ</code>, direction-specific <code>αᵢ^dir + βⱼ^dir</code>, and exact zero-stripe projection <code>stripeVar &lt; 0.2%</code>). Residual Z-scores below are <b>descriptive outlier rankings</b>, not independent significance tests.
</div>
<img class="panel" src="data:image/png;base64,{b64(p5)}"/>

<h3>Survival Scorecard: Pass 3 → Pass 4 (Disjoint Add / Mult / Dir-FE)</h3>
<table>
<thead><tr><th>Pair</th><th>Pass 3 Z (min..max)</th><th>Pass 4 Add Z</th><th>Pass 4 Mult (+αᵢβⱼ) Z</th><th>Pass 4 Dir-FE Z</th></tr></thead>
<tbody>{"".join(sc_rows)}</tbody>
</table>
"""
    html_doc = html_doc.replace("</body></html>", sec5 + "\n</body></html>")
    with open(rep_path, "w") as f:
        f.write(html_doc)
    print(f"[pass4_render] Rendered {p5} and updated {rep_path}")


if __name__ == "__main__":
    main()
