#!/usr/bin/env python3
"""Render Panel 8: Causal Intervention L19 (Local Discontinuity) vs. L23 (Matched Control Full-Attn)."""
import json
import os
import sys
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fq")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bidir_3pass_render import OUT_DIR, AMBER_MID, AMBER_HI, INDIGO_MID, INDIGO_HI, INDIGO_LO, SLATE_TEXT, b64

INT_DIR = "/home/anon/bonsai/data/fq_l19_intervention"


def main():
    s1 = json.load(open(f"{INT_DIR}/stage1_probe_summary.json"))
    s2_path = f"{INT_DIR}/stage2_live_tasks_results.json"
    s2 = json.load(open(s2_path)) if os.path.exists(s2_path) else None

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.4), gridspec_kw={"wspace": 0.25, "hspace": 0.34})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. Matched-Offset Downstream Routing Wave (d = +1..+16) — THE TWO-TRACK SAWTOOTH!
    ax = axes[0, 0]
    ax.set_facecolor("#FAF9F6")
    ds = np.arange(1, 17)
    j19 = np.array(s1["arms"]["SHUF_L19"]["jacc_by_layer"])
    j23 = np.array(s1["arms"]["SHUF_L23"]["jacc_by_layer"])
    q19 = np.array(s1["arms"]["Q4_L19"]["jacc_by_layer"])
    q23 = np.array(s1["arms"]["Q4_L23"]["jacc_by_layer"])

    ax.plot(ds, [j19[19 + d] for d in ds], color=AMBER_MID, lw=2.4, marker="o", ms=5.5, label="SHUF_L19 (discontinuity, mean=0.732)")
    ax.plot(ds, [j23[23 + d] for d in ds], color=INDIGO_MID, lw=2.4, marker="s", ms=5.5, label="SHUF_L23 (control attn, mean=0.811)")
    ax.plot(ds, [q19[19 + d] for d in ds], color=AMBER_MID, lw=1.5, ls="--", marker="^", ms=4.5, alpha=0.8, label="Q4_L19 (mean=0.860)")
    ax.plot(ds, [q23[23 + d] for d in ds], color=INDIGO_MID, lw=1.5, ls="--", marker="v", ms=4.5, alpha=0.8, label="Q4_L23 (mean=0.904)")

    # Shade P2:SSM3 offsets (d = +3, +7, +11, +15) where Track A jumps OUT of L19's perturbation!
    for p2d in (3, 7, 11, 15):
        ax.axvline(p2d, color=AMBER_HI, alpha=0.35, lw=9, zorder=0)
    ax.annotate("L26 (P2)\ninsulated!", xy=(7, j19[26]), xytext=(7.5, 0.84),
                arrowprops=dict(arrowstyle="->", color=SLATE_TEXT, lw=0.9), fontsize=8.0, fontweight="bold", color=SLATE_TEXT)
    ax.annotate("L27 (P3)\ncrashes back!", xy=(8, j19[27]), xytext=(4.2, 0.635),
                arrowprops=dict(arrowstyle="->", color=SLATE_TEXT, lw=0.9), fontsize=8.0, fontweight="bold", color=SLATE_TEXT)

    ax.set_xticks(ds); ax.set_xticklabels([f"+{d}" for d in ds], fontsize=7.8)
    ax.set_ylim(0.62, 0.96)
    ax.set_xlabel("Matched Downstream Offset Δ = L − L_int (amber stripes = P2:SSM3 layers)", fontsize=8.4)
    ax.set_ylabel("Top-8 Routing Jaccard vs. Matched BASE_5509", fontsize=8.4)
    ax.set_title("Causal Wave: SHUF_L19 Hits P3/P0/P1 Hard (−0.080, p=0.0) While P2 Jumps Out!", fontsize=9.0, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.3, frameon=True, facecolor="white", loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 2. Teacher-Forced Output ΔNLL (bits) & Downstream Organs (shexp / hc_coh)
    ax = axes[0, 1]
    ax.set_facecolor("#FAF9F6")
    arm_order = ["SHUF_L19", "SHUF_L23", "Q4_L19", "Q4_L23"]
    dnlls = [s1["arms"][a]["dnll_bits_vs_base"]["mean"] for a in arm_order]
    lo_err = [s1["arms"][a]["dnll_bits_vs_base"]["mean"] - s1["arms"][a]["dnll_bits_vs_base"]["ci95"][0] for a in arm_order]
    hi_err = [s1["arms"][a]["dnll_bits_vs_base"]["ci95"][1] - s1["arms"][a]["dnll_bits_vs_base"]["mean"] for a in arm_order]
    cols = [AMBER_MID, INDIGO_MID, "#E9C46A", "#5C80BC"]
    xs = np.arange(len(arm_order))
    ax.bar(xs, dnlls, yerr=[lo_err, hi_err], capsize=5, color=cols, edgecolor=SLATE_TEXT, linewidth=0.5, width=0.52)
    ax.axhline(0.0, color=SLATE_TEXT, lw=0.9)
    for x, a, y in zip(xs, arm_order, dnlls):
        p2 = s1["arms"][a]["dnll_bits_vs_base"]["p2"]
        ax.text(x, (y + hi_err[x] + 0.006) if y >= 0 else (y - lo_err[x] - 0.014),
                f"{y:+.4f}b\n(p={p2:.3f})", ha="center", fontsize=7.8, fontweight="bold", color=SLATE_TEXT)
    ax.set_xticks(xs); ax.set_xticklabels(arm_order, fontsize=8.5)
    ax.set_ylim(-0.085, 0.115)
    ax.set_ylabel("Next-Token ΔNLL vs. BASE_5509 (bits; + = worse)", fontsize=8.4)
    ax.set_title("Teacher-Forced Output NLL (944 Prose Tokens, Turn-Clustered 95% CI)", fontsize=9.1, fontweight="bold", color=SLATE_TEXT)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 3. Downstream Cross-Layer Corridor Integrity (L18->L26 vs L22->L30 vs Post-16 Mean)
    ax = axes[1, 0]
    ax.set_facecolor("#FAF9F6")
    metrics_lbl = ["L18→L26\n(ΔS)", "L26→L18\n(ΔS)", "L22→L30\n(ΔS)", "Post-16 Mean\n(ΔS × 10)"]
    w = 0.34
    xm = np.arange(len(metrics_lbl))
    v19 = [
        s1["arms"]["SHUF_L19"]["key_corridors"]["L18->L26"]["delta"],
        s1["arms"]["SHUF_L19"]["key_corridors"]["L26->L18"]["delta"],
        s1["arms"]["SHUF_L19"]["key_corridors"]["L22->L30"]["delta"],
        s1["arms"]["SHUF_L19"]["mean_dS_downstream_16win"] * 10.0,
    ]
    v23 = [
        s1["arms"]["SHUF_L23"]["key_corridors"]["L18->L26"]["delta"],
        s1["arms"]["SHUF_L23"]["key_corridors"]["L26->L18"]["delta"],
        s1["arms"]["SHUF_L23"]["key_corridors"]["L22->L30"]["delta"],
        s1["arms"]["SHUF_L23"]["mean_dS_downstream_16win"] * 10.0,
    ]
    ax.bar(xm - w/2, v19, width=w, color=AMBER_MID, label="SHUF_L19")
    ax.bar(xm + w/2, v23, width=w, color=INDIGO_MID, label="SHUF_L23")
    ax.axhline(0.0, color=SLATE_TEXT, lw=0.8)
    ax.set_xticks(xm); ax.set_xticklabels(metrics_lbl, fontsize=8.2)
    ax.set_ylabel("Change in Frozen Pass 2 Predictability (ΔS)", fontsize=8.4)
    ax.set_title("Downstream Routing Predictability: L18↔L26 Survives SHUF_L19 Unscathed", fontsize=9.0, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.8, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 4. Stage 2 Live 10-Task Held-Out Accuracy (30 paired trials/arm, HC clamp OFF)
    ax = axes[1, 1]
    ax.set_facecolor("#FAF9F6")
    if s2 and "summaries" in s2 and len(s2["summaries"]) >= 5:
        s2_arms = ["BASE", "SHUF_L19", "SHUF_L23", "Q4_L19", "Q4_L23"]
        rates = [100.0 * s2["summaries"][a]["all"]["pass"] / s2["summaries"][a]["all"]["n"] for a in s2_arms]
        counts = [f"{s2['summaries'][a]['all']['pass']}/{s2['summaries'][a]['all']['n']}" for a in s2_arms]
        c5 = ["#64748B", AMBER_MID, INDIGO_MID, "#E9C46A", "#5C80BC"]
        x5 = np.arange(len(s2_arms))
        ax.bar(x5, rates, color=c5, edgecolor=SLATE_TEXT, linewidth=0.5, width=0.55)
        for x, r, cnt in zip(x5, rates, counts):
            ax.text(x, r + 1.8, f"{r:.1f}%\n({cnt})", ha="center", fontsize=8.0, fontweight="bold", color=SLATE_TEXT)
        ax.set_ylim(0, max(rates) + 14)
        ax.set_xticks(x5); ax.set_xticklabels(s2_arms, fontsize=8.4)
        ax.set_ylabel("Held-Out Task Pass Rate (% across 30 live trials)", fontsize=8.4)
        c19_23 = s2["comparisons"]["SHUF_L19_vs_SHUF_L23"]
        ax.set_title(
            f"Stage 2 Live 10-Task Accuracy (HC Clamp OFF)\nSHUF_L19 vs SHUF_L23: {c19_23['delta_pp']:+.1f} pp (p_mcn={c19_23['p_mcnemar']})",
            fontsize=8.9, fontweight="bold", color=SLATE_TEXT,
        )
    else:
        ax.text(0.5, 0.5, "Stage 2 pending...", ha="center", va="center", fontsize=11)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    p8 = f"{OUT_DIR}/panel8_l19_vs_l23_intervention.png"
    plt.savefig(p8, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    rep_path = f"{OUT_DIR}/report.html"
    with open(rep_path) as f:
        html_doc = f.read()
    marker = "<!-- PASS8_INTERVENTION_SECTION -->"
    if marker in html_doc:
        html_doc = html_doc.split(marker)[0] + "\n</body></html>\n"

    s2_note = ""
    if s2 and "comparisons" in s2:
        c1 = s2["comparisons"]["SHUF_L19_vs_BASE"]
        c2 = s2["comparisons"]["SHUF_L23_vs_BASE"]
        c3 = s2["comparisons"]["SHUF_L19_vs_SHUF_L23"]
        c4 = s2["comparisons"]["Q4_L19_vs_Q4_L23"]
        s2_note = (
            f"<br/><b>Stage 2 Live 10-Task Accuracy (30 paired trials/arm, HC clamp OFF):</b> "
            f"<code>SHUF_L19 vs BASE = {c1['delta_pp']:+.1f} pp</code> (p_mcn={c1['p_mcnemar']}), "
            f"<code>SHUF_L23 vs BASE = {c2['delta_pp']:+.1f} pp</code> (p_mcn={c2['p_mcnemar']}), "
            f"<code>SHUF_L19 vs SHUF_L23 = {c3['delta_pp']:+.1f} pp</code> (p_mcn={c3['p_mcnemar']}), "
            f"<code>Q4_L19 vs Q4_L23 = {c4['delta_pp']:+.1f} pp</code> (p_mcn={c4['p_mcnemar']})."
        )

    sec8 = f"""{marker}
<h2>8. Causal Intervention: L19 (Local Discontinuity) vs. L23 (Matched Control Full-Attn)</h2>
<div class="note">
<b>Stage 1 Teacher-Forced Causal Wave (matched-chunk <code>BASE_5509</code>, <code>upstream_min_jacc = 1.0000</code>):</b>
Scrambling <code>L19</code>'s router (<code>SHUF_L19</code>) disrupts matched <code>[+1..+16]</code> downstream routing significantly more than scrambling <code>L23</code> (<code>SHUF_L23</code>): <code>0.732 vs 0.811</code> Jaccard (<code>Δ = -0.0795, p = 0.0</code>), with a textbook <b>4-beat sawtooth</b> where <code>P2:SSM3</code> layers (<code>L22, L26</code>) jump out of the perturbation wave (+0.10 Jaccard, <code>L18→L26 ΔS = -0.0014</code>) while <code>P3/P0/P1</code> layers (<code>L20, L21, L23, L24, L25, L27</code>) absorb the full shock. Yet on prose next-token NLL, <code>SHUF_L19</code> is near-null (<code>+0.009b, p=0.73</code>) while <code>SHUF_L23</code> significantly worsens NLL (<code>+0.045b, p=0.029</code>).{s2_note}
</div>
<img class="panel" src="data:image/png;base64,{b64(p8)}"/>
"""
    html_doc = html_doc.replace("</body></html>", sec8 + "\n</body></html>")
    with open(rep_path, "w") as f:
        f.write(html_doc)
    print(f"[l19_vs_l23_render] Rendered {p8} and updated {rep_path}")


if __name__ == "__main__":
    main()
