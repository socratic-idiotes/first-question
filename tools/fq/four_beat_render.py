#!/usr/bin/env python3
"""First Question — Four-Beat Architecture Three-Tone Lens Renderer."""
import base64
import html
import json
import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fq")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT_DIR = "/home/anon/bonsai/data/fq_four_beat"

AMBER_HI   = "#FFD166"
AMBER_MID  = "#E59A2D"
AMBER_LO   = "#FFF3D6"
PAPER_ZERO = "#F7F5F0"
INDIGO_LO  = "#D5DFF2"
INDIGO_MID = "#274C9E"
INDIGO_HI  = "#0A1636"
CHALK_FOG  = "#E4E1DA"
SLATE_TEXT = "#1E2430"

THREE_TONE = LinearSegmentedColormap.from_list(
    "three_tone_fourbeat",
    [
        (0.00, INDIGO_HI),
        (0.25, INDIGO_MID),
        (0.45, INDIGO_LO),
        (0.50, PAPER_ZERO),
        (0.55, AMBER_LO),
        (0.75, AMBER_MID),
        (1.00, AMBER_HI),
    ],
)
THREE_TONE.set_bad(color=CHALK_FOG)

PHASE_LABELS = ["P0: SSM-1\n(post-attn)", "P1: SSM-2\n(mid)", "P2: SSM-3\n(pre-attn)", "P3: Full-Attn\n(+QSA)"]
PHASE_SHORT  = ["P0:SSM1", "P1:SSM2", "P2:SSM3", "P3:Attn"]


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def plot_panel1_moe_40x40(npz, s, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"wspace": 0.22})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. Raw incremental Delta_21 = P2 - P1
    d21 = npz["delta21_AA_iq2"]
    vmax0 = float(np.nanpercentile(np.abs(d21), 98))
    im0 = axes[0].imshow(d21, cmap="YlOrBr", vmin=0.0, vmax=vmax0, aspect="equal", interpolation="nearest")
    axes[0].set_title(f"Grammar-Incremental Δ₂₁ = P₂ − P₁\nWithin-A IQ2 (mean = {s['within_A_iq2']['mean_delta21']:+.3f})", fontsize=9.6, fontweight="bold", color=SLATE_TEXT)
    axes[0].set_xlabel("Target Layer j")
    axes[0].set_ylabel("Source Layer i (< j)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    # 2. Proximity-detrended Residual R (Within-A IQ2)
    R_aa = npz["R_AA_iq2"]
    lim = float(np.nanpercentile(np.abs(R_aa), 98))
    norm1 = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    im1 = axes[1].imshow(R_aa, cmap=THREE_TONE, norm=norm1, aspect="equal", interpolation="nearest")
    ci = s["within_A_iq2"]["rhythm_contrast_ge2_ci95"]
    axes[1].set_title(f"Detrended Residual R[i, j] (Within-A IQ2)\n4-beat contrast = {s['within_A_iq2']['rhythm_contrast_ge2']:+.4f} {ci}", fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
    axes[1].set_xlabel("Target Layer j")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    # 3. Cross-Domain Residual R (B -> A IQ2)
    R_ba = npz["R_BA_iq2"]
    lim2 = float(np.nanpercentile(np.abs(R_ba), 98))
    norm2 = TwoSlopeNorm(vmin=-lim2, vcenter=0.0, vmax=lim2)
    im2 = axes[2].imshow(R_ba, cmap=THREE_TONE, norm=norm2, aspect="equal", interpolation="nearest")
    ci2 = s["transfer_BA_iq2"]["rhythm_contrast_ge2_ci95"]
    axes[2].set_title(f"Zero-Shot Cross-Domain Residual R[i, j] (B → A)\n4-beat contrast = {s['transfer_BA_iq2']['rhythm_contrast_ge2']:+.4f} {ci2}", fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
    axes[2].set_xlabel("Target Layer j")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    # Subtle ticks at every 4th layer (full-attention boundaries 3, 7, ..., 39)
    fa_ticks = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    for ax in axes:
        ax.set_xticks(fa_ticks)
        ax.set_yticks(fa_ticks)
        ax.tick_params(labelsize=7.6)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_panel2_rhythm_phase_invariance(npz, s, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), gridspec_kw={"wspace": 0.28})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. Lag Profile dL = 1..20
    ax = axes[0]
    ax.set_facecolor("#FAF9F6")
    lags = np.arange(1, 21)
    for key, label, col, ls in [
        ("within_A_iq2",    "Within-A (IQ2)",      AMBER_MID, "-"),
        ("within_A_q4",     "Within-A (Q4)",       "#9C4A1A", "--"),
        ("transfer_BA_iq2", "Cross-Domain B→A",    INDIGO_MID, "-"),
        ("transfer_AB_iq2", "Cross-Domain A→B",    "#3D6B5E", ":"),
    ]:
        ys = [s[key]["lag_profile"][str(l)] for l in lags]
        ax.plot(lags, ys, label=label, color=col, ls=ls, lw=1.8, marker="o", markersize=3.5)
    for h in [4, 8, 12, 16, 20]:
        ax.axvline(h, color=AMBER_MID, alpha=0.28, lw=5, zorder=0)
    ax.axhline(0, color=SLATE_TEXT, lw=0.7)
    ax.set_xticks(lags)
    ax.tick_params(labelsize=7.6)
    ax.set_xlabel("Layer Lag ΔL = j − i (shaded = multiples of 4)")
    ax.set_ylabel("Mean Detrended Residual R")
    ax.set_title("Periodic Lag Profile (Proximity Detrended)", fontsize=9.8, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.8, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 2. 4x4 Phase Resonance Table (Within-A IQ2)
    ax = axes[1]
    p44 = np.array(s["within_A_iq2"]["phase_4x4"], dtype=np.float32)
    lo  = np.array(s["within_A_iq2"]["phase_4x4_ci_lo"], dtype=np.float32)
    hi  = np.array(s["within_A_iq2"]["phase_4x4_ci_hi"], dtype=np.float32)
    lim = float(np.max(np.abs(p44))) + 1e-6
    im = ax.imshow(p44, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), aspect="equal")
    for r in range(4):
        for c in range(4):
            sig = "*" if (lo[r, c] > 0 or hi[r, c] < 0) else ""
            txt_col = "white" if abs(p44[r, c]) > 0.62 * lim else SLATE_TEXT
            ax.text(c, r, f"{p44[r,c]:+.3f}{sig}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(PHASE_SHORT, fontsize=8)
    ax.set_yticklabels(PHASE_SHORT, fontsize=8)
    ax.set_xlabel("Target Phase (j mod 4)")
    ax.set_ylabel("Source Phase (i mod 4)")
    ax.set_title("4×4 Architectural Phase Resonance (* = 95% CI ≠ 0)", fontsize=9.5, fontweight="bold", color=SLATE_TEXT)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # 3. Residue of Invariance (Quantization & Domain)
    ax = axes[2]
    ax.set_facecolor("#FAF9F6")
    inv = s["invariance"]
    labels = [
        "Indiv. Top-8\nJaccard (IQ2↔Q4)",
        "Δ₂₁ Matrix r\n(IQ2↔Q4)",
        "Detrended R r\n(IQ2↔Q4)",
        "4×4 Phase r\n(IQ2↔Q4)",
        "Frozen IQ2→Q4\nR r",
        "Cross-Domain\nR r (AA↔BA)",
        "Cross-Domain\nR r (AA↔AB)",
    ]
    vals = [
        inv["individual_top8_jaccard_Ate"],
        inv["delta21_r_IQ2_vs_Q4_withinA"],
        inv["residual_R_r_IQ2_vs_Q4_withinA"],
        inv["phase4x4_r_IQ2_vs_Q4_withinA"],
        inv["frozen_IQ2_pred_on_Q4_R_r"],
        inv["cross_domain_R_r_AA_vs_BA"],
        inv["cross_domain_R_r_AA_vs_AB"],
    ]
    cols = ["#718096", AMBER_MID, AMBER_MID, "#9C4A1A", "#3D6B5E", INDIGO_MID, INDIGO_MID]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=cols, alpha=0.9, height=0.65)
    for y, v in zip(y_pos, vals):
        ax.text(v + 0.015, y, f"{v:.3f}", va="center", fontsize=8.2, fontweight="bold", color=SLATE_TEXT)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Agreement (Jaccard / Pearson r)")
    ax.set_title("The Residue of Invariance (Constituents vs. Relations)", fontsize=9.6, fontweight="bold", color=SLATE_TEXT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_panel3_whole_organ(npz, s, out_png):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), gridspec_kw={"wspace": 0.22, "hspace": 0.34, "height_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("#FAF9F6")
    fa_ticks = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

    mats = [
        (npz["R_AA_iq2"],    f"Routed MoE Residual R[i, j]\n4-beat = {s['within_A_iq2']['rhythm_contrast_ge2']:+.4f}", "MoE"),
        (npz["shexp_R_A"],   f"Shared-Expert Gate Residual R (Adj.)\n4-beat = {s['whole_organ']['shexp_A']['rhythm_contrast_ge2']:+.4f} (r vs MoE = {s['whole_organ']['alignment']['R_corr_MoE_vs_shexp_A']})", "Shexp"),
        (npz["hc_R_A"],      f"4-Stream HC Coherence Residual R (Adj.)\n4-beat = {s['whole_organ']['hc_A']['rhythm_contrast_ge2']:+.4f} (r vs MoE = {s['whole_organ']['alignment']['R_corr_MoE_vs_hc_A']})", "HC"),
    ]
    for col_i, (M, title, _) in enumerate(mats):
        ax = axes[0, col_i]
        lim = float(np.nanpercentile(np.abs(M), 98)) + 1e-6
        im = ax.imshow(M, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), aspect="equal", interpolation="nearest")
        ax.set_title(title, fontsize=9.2, fontweight="bold", color=SLATE_TEXT)
        ax.set_xticks(fa_ticks); ax.set_yticks(fa_ticks); ax.tick_params(labelsize=7.5)
        ax.set_xlabel("Target Layer j")
        if col_i == 0:
            ax.set_ylabel("Source Layer i")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Bottom row: 4x4 phase tables for each organ independently!
    p_tabs = [
        (np.array(s["within_A_iq2"]["phase_4x4"]), "MoE 4×4 Phase Residual"),
        (np.array(s["whole_organ"]["shexp_A"]["phase_4x4"]), "Shared-Expert 4×4 Phase Residual (Adj.)"),
        (np.array(s["whole_organ"]["hc_A"]["phase_4x4"]), "HC Coherence 4×4 Phase Residual (Adj.)"),
    ]
    for col_i, (pt, title) in enumerate(p_tabs):
        ax = axes[1, col_i]
        lim = float(np.max(np.abs(pt))) + 1e-6
        im = ax.imshow(pt, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), aspect="equal")
        for r in range(4):
            for c in range(4):
                tc = "white" if abs(pt[r, c]) > 0.62 * lim else SLATE_TEXT
                ax.text(c, r, f"{pt[r,c]:+.3f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(PHASE_SHORT, fontsize=7.8); ax.set_yticklabels(PHASE_SHORT, fontsize=7.8)
        ax.set_title(title, fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_panel4_convergence(npz, s, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"wspace": 0.25})
    fig.patch.set_facecolor("#FAF9F6")
    cv = s["convergence_vs_routine_iq2"]
    fa_ticks = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

    # Left: 40x40 Difference R_conv - R_rout
    D = npz["conv_diff_R_iq2"]
    lim = float(np.nanpercentile(np.abs(D), 98)) + 1e-6
    im0 = axes[0].imshow(D, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), aspect="equal", interpolation="nearest")
    axes[0].set_title(
        f"Convergent (Top-Q Bridge) minus Grammar-Matched Routine\n"
        f"Δrhythm = {cv['diff_rhythm_contrast']:+.4f} {cv['diff_rhythm_contrast_ci95']} (p={cv['p_two_sided_rhythm_diff']})",
        fontsize=9.3, fontweight="bold", color=SLATE_TEXT,
    )
    axes[0].set_xticks(fa_ticks); axes[0].set_yticks(fa_ticks); axes[0].tick_params(labelsize=7.8)
    axes[0].set_xlabel("Target Layer j"); axes[0].set_ylabel("Source Layer i")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    # Right: Phase-disaggregated 4x4 difference
    pd = np.array(cv["p44_diff"], dtype=np.float32)
    lo = np.array(cv["p44_diff_ci_lo"], dtype=np.float32)
    hi = np.array(cv["p44_diff_ci_hi"], dtype=np.float32)
    lim2 = float(np.max(np.abs(pd))) + 1e-6
    im1 = axes[1].imshow(pd, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim2, vcenter=0.0, vmax=lim2), aspect="equal")
    for r in range(4):
        for c in range(4):
            sig = "*" if (lo[r, c] > 0 or hi[r, c] < 0) else ""
            tc = "white" if abs(pd[r, c]) > 0.62 * lim2 else SLATE_TEXT
            axes[1].text(c, r, f"{pd[r,c]:+.4f}{sig}", ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc)
    axes[1].set_xticks(range(4)); axes[1].set_yticks(range(4))
    axes[1].set_xticklabels(PHASE_SHORT, fontsize=8.2); axes[1].set_yticklabels(PHASE_SHORT, fontsize=8.2)
    axes[1].set_xlabel("Target Phase"); axes[1].set_ylabel("Source Phase")
    axes[1].set_title("Phase-Disaggregated ΔR (Conv − Routine; * = 95% CI ≠ 0)", fontsize=9.4, fontweight="bold", color=SLATE_TEXT)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    npz = np.load(f"{OUT_DIR}/four_beat_matrices.npz")
    with open(f"{OUT_DIR}/four_beat_summary.json") as f:
        s = json.load(f)

    p1 = f"{OUT_DIR}/panel1_moe_40x40.png"
    p2 = f"{OUT_DIR}/panel2_rhythm_and_phase.png"
    p3 = f"{OUT_DIR}/panel3_whole_organ.png"
    p4 = f"{OUT_DIR}/panel4_convergence_vs_routine.png"

    plot_panel1_moe_40x40(npz, s, p1)
    plot_panel2_rhythm_phase_invariance(npz, s, p2)
    plot_panel3_whole_organ(npz, s, p3)
    plot_panel4_convergence(npz, s, p4)

    cv_iq = s["convergence_vs_routine_iq2"]
    cv_q4 = s["convergence_vs_routine_q4"]
    inv   = s["invariance"]

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>First Question — Four-Beat Architecture Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; background: #F4F2EC; color: #1E2430; margin: 0; padding: 24px; line-height: 1.5; }}
  .wrap {{ max-width: 1480px; margin: 0 auto; }}
  header {{ background: #141B2D; color: #F7F5F0; padding: 24px 28px; border-radius: 10px; margin-bottom: 22px; border-left: 6px solid #E59A2D; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.5rem; }}
  header p {{ margin: 4px 0; color: #C5CDD9; font-size: 0.9rem; }}
  .card {{ background: #FAF9F6; border: 1px solid #DFDDD6; border-radius: 10px; padding: 20px 24px; margin-bottom: 22px; box-shadow: 0 2px 6px rgba(0,0,0,0.04); }}
  h2 {{ margin: 0 0 8px 0; font-size: 1.15rem; color: #141B2D; border-bottom: 1px solid #E6E3DB; padding-bottom: 6px; }}
  .sub {{ color: #555D6B; font-size: 0.88rem; margin: 0 0 12px 0; }}
  img.panel {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #E3E0D8; margin: 8px 0 12px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 8px; }}
  th {{ text-align: left; background: #ECEAE3; padding: 8px 10px; border-bottom: 2px solid #D3CFC5; }}
  td {{ padding: 7px 10px; border-bottom: 1px solid #E8E5DD; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>First Question — The Four-Beat Architecture (40×40 Grammar-Conditioned Audit)</h1>
    <p>Pre-registered protocol: <code>four_beat_protocol.json</code> &nbsp;|&nbsp; Independent linguistic classes <code>G_ling</code> (zero L39 circularity) &nbsp;|&nbsp; Turn-clustered joint bootstrap (B=1000 across all 780 pairs)</p>
  </header>

  <section class="card">
    <h2>1. Dense 40×40 Grammar-Incremental Predictability &amp; Proximity-Detrended Residual</h2>
    <p class="sub">Nested predictors: P₀ (marginal, mean R@16 = {s['within_A_iq2']['mean_P0']:.3f}) → P₁ (independent G_ling, {s['within_A_iq2']['mean_P1']:.3f}; P₁_tok = {s['within_A_iq2']['mean_P1tok']:.3f}) → P₂ (G_ling + earlier-layer routing). Residual R strips smooth distance &amp; depth trend (zero mod-4 terms).</p>
    <img class="panel" src="data:image/png;base64,{b64(p1)}" alt="40x40 MoE Matrices"/>
  </section>

  <section class="card">
    <h2>2. Periodic Lag Profile, 4×4 Architectural Phase Resonance &amp; Residue of Invariance</h2>
    <p class="sub">Direct test of 4-layer harmonic ridges (ΔL = 4, 8, 12, 16, 20), full-attention phase P3 role, and constituent vs. relational invariance across IQ2_XS ↔ Q4_K_M and Sessions A ↔ B.</p>
    <img class="panel" src="data:image/png;base64,{b64(p2)}" alt="Rhythm, Phase, and Invariance"/>
    <table>
      <thead><tr><th>Condition</th><th>4-Beat Contrast (harm − off≥2)</th><th>95% Turn-Clustered CI</th><th>p (boot ≤ 0)</th></tr></thead>
      <tbody>
        <tr><td>Within-Session A (IQ2_XS)</td><td><b>{s['within_A_iq2']['rhythm_contrast_ge2']:+.5f}</b></td><td>{s['within_A_iq2']['rhythm_contrast_ge2_ci95']}</td><td>{s['within_A_iq2']['p_boot_ge2_gt0']}</td></tr>
        <tr><td>Within-Session A (Q4_K_M)</td><td><b>{s['within_A_q4']['rhythm_contrast_ge2']:+.5f}</b></td><td>{s['within_A_q4']['rhythm_contrast_ge2_ci95']}</td><td>{s['within_A_q4']['p_boot_ge2_gt0']}</td></tr>
        <tr><td>Cross-Domain A → B (IQ2_XS)</td><td><b>{s['transfer_AB_iq2']['rhythm_contrast_ge2']:+.5f}</b></td><td>{s['transfer_AB_iq2']['rhythm_contrast_ge2_ci95']}</td><td>{s['transfer_AB_iq2']['p_boot_ge2_gt0']}</td></tr>
        <tr><td>Cross-Domain B → A (IQ2_XS)</td><td><b>{s['transfer_BA_iq2']['rhythm_contrast_ge2']:+.5f}</b></td><td>{s['transfer_BA_iq2']['rhythm_contrast_ge2_ci95']}</td><td>{s['transfer_BA_iq2']['p_boot_ge2_gt0']}</td></tr>
        <tr><td>Cross-Domain B → A (Q4_K_M)</td><td><b>{s['transfer_BA_q4']['rhythm_contrast_ge2']:+.5f}</b></td><td>{s['transfer_BA_q4']['rhythm_contrast_ge2_ci95']}</td><td>{s['transfer_BA_q4']['p_boot_ge2_gt0']}</td></tr>
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>3. Whole-Instrument Comparison (Covariate-Adjusted Shared-Expert Gate &amp; 4-Stream HC Coherence)</h2>
    <p class="sub">Each organ kept strictly independent and residualized against speaker role, G_ling, token position, and span length before 40×40 correlation &amp; proximity detrending.</p>
    <img class="panel" src="data:image/png;base64,{b64(p3)}" alt="Whole-Organ Comparison"/>
  </section>

  <section class="card">
    <h2>4. Routine Generation vs. Selective Semantic Convergence (Frozen B→A Predictor, Propensity-Matched)</h2>
    <p class="sub">Two-sided test on Session A assistant turns (fixed speaker; top-quartile causal_sem_bridge_span vs grammar+position-matched routine). IQ2: Δmean_21 = {cv_iq['diff_mean_delta21']:+.5f} {cv_iq['diff_mean_delta21_ci95']}, Δrhythm = {cv_iq['diff_rhythm_contrast']:+.5f} {cv_iq['diff_rhythm_contrast_ci95']} (p={cv_iq['p_two_sided_rhythm_diff']}). Q4: Δmean_21 = {cv_q4['diff_mean_delta21']:+.5f} {cv_q4['diff_mean_delta21_ci95']}, Δrhythm = {cv_q4['diff_rhythm_contrast']:+.5f} {cv_q4['diff_rhythm_contrast_ci95']} (p={cv_q4['p_two_sided_rhythm_diff']}).</p>
    <img class="panel" src="data:image/png;base64,{b64(p4)}" alt="Convergence vs Routine"/>
  </section>
</div>
</body>
</html>
"""
    with open(f"{OUT_DIR}/report.html", "w") as f:
        f.write(html_doc)
    print(f"[four_beat_render] Done -> {OUT_DIR}/report.html")


if __name__ == "__main__":
    main()
