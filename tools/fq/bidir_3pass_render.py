#!/usr/bin/env python3
"""First Question — Bidirectional 3-Pass 40x40 Three-Tone Lens Renderer."""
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

OUT_DIR = "/home/anon/bonsai/data/fq_bidir_3pass"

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
    "three_tone_bidir",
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

WARM_SEQ = LinearSegmentedColormap.from_list(
    "warm_seq_bidir",
    [
        (0.00, "#FAF9F6"),
        (0.25, "#FDE4B2"),
        (0.55, "#E89B32"),
        (0.82, "#B34B16"),
        (1.00, "#4B160A"),
    ],
)
WARM_SEQ.set_bad(color=CHALK_FOG)

FA_TICKS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
PHASE_SHORT = ["P0:SSM1", "P1:SSM2", "P2:SSM3", "P3:Attn"]


def b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def style_40x40(ax, xlabel="Target Layer j", ylabel="Source Layer i"):
    ax.set_xticks(FA_TICKS)
    ax.set_yticks(FA_TICKS)
    ax.tick_params(labelsize=7.5)
    ax.plot([-0.5, 39.5], [-0.5, 39.5], color=SLATE_TEXT, lw=0.7, ls="--", alpha=0.45)
    ax.set_xlabel(xlabel, fontsize=8.5, color=SLATE_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=SLATE_TEXT)


def plot_panel1_three_passes(npz, s, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), gridspec_kw={"wspace": 0.22})
    fig.patch.set_facecolor("#FAF9F6")

    r_aa = s["runs"]["AA_iq2"]
    m1 = npz["AA_iq2_raw_r16"]
    m2 = npz["AA_iq2_cond_r16"]
    m3 = npz["AA_iq2_r16_pass3_res"]

    v1 = float(np.nanpercentile(m1, 98.5))
    im0 = axes[0].imshow(m1, cmap=WARM_SEQ, vmin=0.0, vmax=max(v1, 0.05), aspect="equal", interpolation="nearest")
    p1s = r_aa["pass1_raw_r16"]
    axes[0].set_title(
        f"Pass 1: Raw Predictability (norm. over P₀)\nFwd={p1s['mean_fwd']:.3f} | Bwd={p1s['mean_bwd']:.3f} | Δ={p1s['mean_diff_fwd_minus_bwd']:+.4f}",
        fontsize=9.2, fontweight="bold", color=SLATE_TEXT,
    )
    style_40x40(axes[0])
    axes[0].text(29, 5, "FWD (i→j)", fontsize=7.5, color=SLATE_TEXT, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.80, lw=0.4))
    axes[0].text(10, 34, "BWD (i→j)", fontsize=7.5, color=SLATE_TEXT, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.80, lw=0.4))
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    v2 = float(np.nanpercentile(m2, 98.5))
    im1 = axes[1].imshow(m2, cmap=WARM_SEQ, vmin=0.0, vmax=max(v2, 0.02), aspect="equal", interpolation="nearest")
    p2s = r_aa["pass2_cond_r16_full"]
    axes[1].set_title(
        f"Pass 2: Conditioned (beyond Tok+Gram)\nFwd={p2s['mean_fwd']:.4f} | Bwd={p2s['mean_bwd']:.4f} | Δ={p2s['mean_diff_fwd_minus_bwd']:+.4f}",
        fontsize=9.2, fontweight="bold", color=SLATE_TEXT,
    )
    style_40x40(axes[1], ylabel="")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    lim3 = float(np.nanpercentile(np.abs(m3), 98))
    norm3 = TwoSlopeNorm(vmin=-lim3, vcenter=0.0, vmax=lim3)
    im2 = axes[2].imshow(m3, cmap=THREE_TONE, norm=norm3, aspect="equal", interpolation="nearest")
    p3s = r_aa["pass3_r16_resid"]
    axes[2].set_title(
        f"Pass 3: Residual (beyond Dist + 4-Beat Phase)\nCross-fit R²: Fwd={p3s['r2_frozen_shape_fwd']:.2f}, Bwd={p3s['r2_frozen_shape_bwd']:.2f} | Amber=Strong, Indigo=Absent",
        fontsize=8.9, fontweight="bold", color=SLATE_TEXT,
    )
    style_40x40(axes[2], ylabel="")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_panel2_cross_session_quant(npz, s, out_png):
    fig, axes = plt.subplots(2, 4, figsize=(18.4, 8.8), gridspec_kw={"wspace": 0.22, "hspace": 0.28})
    fig.patch.set_facecolor("#FAF9F6")

    cols = [
        ("AA_iq2", "Within-A (IQ2_XS)"),
        ("AA_q4",  "Within-A (Q4_K_M)"),
        ("AB_iq2", "Cross-Session A→B (IQ2)"),
        ("BA_iq2", "Cross-Session B→A (IQ2)"),
    ]

    for c, (k, title) in enumerate(cols):
        m2 = npz[f"{k}_cond_r16"]
        m3 = npz[f"{k}_r16_pass3_res"]
        p2s = s["runs"][k]["pass2_cond_r16_full"]
        p3s = s["runs"][k]["pass3_r16_resid"]

        v2 = float(np.nanpercentile(m2, 98.5))
        im_top = axes[0, c].imshow(m2, cmap=WARM_SEQ, vmin=0.0, vmax=max(v2, 0.02), aspect="equal", interpolation="nearest")
        axes[0, c].set_title(
            f"Pass 2 Cond — {title}\nFwd={p2s['mean_fwd']:.4f}, Bwd={p2s['mean_bwd']:.4f}",
            fontsize=8.8, fontweight="bold", color=SLATE_TEXT,
        )
        style_40x40(axes[0, c], xlabel="", ylabel="Source i" if c == 0 else "")
        fig.colorbar(im_top, ax=axes[0, c], fraction=0.046, pad=0.03)

        lim3 = float(np.nanpercentile(np.abs(m3), 98))
        norm3 = TwoSlopeNorm(vmin=-lim3, vcenter=0.0, vmax=lim3)
        im_bot = axes[1, c].imshow(m3, cmap=THREE_TONE, norm=norm3, aspect="equal", interpolation="nearest")
        axes[1, c].set_title(
            f"Pass 3 Residual — {title}\nFrozen R²={p3s['r2_frozen_shape_fwd']:.2f}/{p3s['r2_frozen_shape_bwd']:.2f} | frz-vs-refit={p3s['frozen_vs_refit_r']:.3f}",
            fontsize=8.4, fontweight="bold", color=SLATE_TEXT,
        )
        style_40x40(axes[1, c], xlabel="Target j", ylabel="Source i" if c == 0 else "")
        fig.colorbar(im_bot, ax=axes[1, c], fraction=0.046, pad=0.03)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_panel3_asymmetry_and_baselines(npz, s, out_png):
    fig, axes = plt.subplots(2, 3, figsize=(17.4, 9.8), gridspec_kw={"wspace": 0.25, "hspace": 0.32})
    fig.patch.set_facecolor("#FAF9F6")

    def upper_asym(M):
        A = M - M.T
        out = np.full_like(A, np.nan)
        ii, jj = np.triu_indices(40, 1)
        out[ii, jj] = A[ii, jj]
        return out

    asym_specs = [
        (upper_asym(npz["AA_iq2_cond_r16"]), "Pass 2 Cond Asymmetry — Within-A (IQ2)\nAmber: Fwd(i→j)>Bwd(j→i) | Indigo: Bwd>Fwd"),
        (upper_asym(npz["AB_iq2_cond_r16"]), "Pass 2 Cond Asymmetry — Cross A→B (IQ2)\nZero-Shot Replication (r = " + f"{s['replication_r16']['pass2_cond']['withinA_vs_AB']['asym_780_r']:+.2f}" + ")"),
        (upper_asym(npz["BA_iq2_cond_r16"]), "Pass 2 Cond Asymmetry — Cross B→A (IQ2)\nZero-Shot Reverse (A→B vs B→A r = " + f"{s['replication_r16']['pass2_cond']['AB_vs_BA']['asym_780_r']:+.2f}" + ")"),
    ]
    for c, (A, title) in enumerate(asym_specs):
        lim = float(np.nanpercentile(np.abs(A), 98))
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        im = axes[0, c].imshow(A, cmap=THREE_TONE, norm=norm, aspect="equal", interpolation="nearest")
        axes[0, c].set_title(title, fontsize=8.8, fontweight="bold", color=SLATE_TEXT)
        style_40x40(axes[0, c], xlabel="Later Layer j (> i)", ylabel="Earlier Layer i" if c == 0 else "")
        # Draw early/mid/late zone dividers at L12 and L28
        for bd in (11.5, 27.5):
            axes[0, c].axhline(bd, color=SLATE_TEXT, lw=0.6, ls=":", alpha=0.5)
            axes[0, c].axvline(bd, color=SLATE_TEXT, lw=0.6, ls=":", alpha=0.5)
        fig.colorbar(im, ax=axes[0, c], fraction=0.046, pad=0.03)

    # Bottom-left: The Hourglass — Depth-Zone Forward vs Backward Asymmetry across all 3 regimes!
    ax = axes[1, 0]
    ax.set_facecolor("#FAF9F6")
    z_order = [
        ("early(0-11)->early(0-11)", "E→E\n(0-11)"),
        ("early(0-11)->mid(12-27)",  "E→M"),
        ("early(0-11)->late(28-39)", "E→L"),
        ("mid(12-27)->mid(12-27)",   "M→M\n(12-27)"),
        ("mid(12-27)->late(28-39)",  "M→L"),
        ("late(28-39)->late(28-39)", "L→L\n(28-39)"),
    ]
    xs = np.arange(len(z_order))
    w = 0.25
    for idx_k, (k, lbl, col) in enumerate([
        ("AA_iq2", "Within-A (IQ2)", AMBER_MID),
        ("AB_iq2", "Cross A→B (IQ2)", "#3D6B5E"),
        ("BA_iq2", "Cross B→A (IQ2)", INDIGO_MID),
    ]):
        # Plot % of pairs where Fwd > Bwd minus 50% (scale-invariant directional dominance!)
        vals = [(s["runs"][k]["pass2_cond_r16_full"]["zone_asym"][zk]["frac_fwd_gt_bwd"] - 0.5) * 100.0 for zk, _ in z_order]
        ax.bar(xs + (idx_k - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
    ax.axhline(0.0, color=SLATE_TEXT, lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([z[1] for z in z_order], fontsize=7.8)
    ax.set_ylabel("% Pairs Forward-Dominant (vs 50% Symmetry)", fontsize=8.3)
    ax.set_title("The Directional Hourglass: Branching → Equator → Funnel", fontsize=9.0, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.5, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Bottom-middle: Baseline uncertainty by layer (U0 vs Ugram vs Utg in bits)
    ax = axes[1, 1]
    ax.set_facecolor("#FAF9F6")
    layers = np.arange(40)
    u0 = npz["AA_iq2_U0"]
    ug = npz["AA_iq2_Ugram"]
    ut = npz["AA_iq2_Utg"]
    ax.plot(layers, u0, color=SLATE_TEXT, lw=1.7, label=f"P₀ Marginal ({u0.mean():.2f} bits)")
    ax.plot(layers, ug, color=AMBER_MID, lw=1.7, ls="--", label=f"P_gram Grammar ({ug.mean():.2f} bits)")
    ax.plot(layers, ut, color=INDIGO_MID, lw=2.0, label=f"P_tg Tok+Gram ({ut.mean():.2f} bits)")
    ax.fill_between(layers, ut, u0, color=AMBER_LO, alpha=0.55, label="Explained by Tok+Gram")
    for fa in FA_TICKS:
        ax.axvline(fa, color=INDIGO_LO, lw=0.8, zorder=0)
    ax.set_xlabel("Target Layer L (vertical lines = Full-Attn)", fontsize=8.4)
    ax.set_ylabel("Baseline Excess Cross-Entropy (bits)", fontsize=8.4)
    ax.set_title("Per-Layer Target Uncertainty (Within-A IQ2)", fontsize=9.0, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.4, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Bottom-right: 4x4 Architectural Phase Asymmetry (Fwd - Bwd, Pass 2 Conditioned, Within-A IQ2)
    ax = axes[1, 2]
    p44 = np.array(s["runs"]["AA_iq2"]["pass2_cond_r16_full"]["p44_diff"])
    limp = max(float(np.max(np.abs(p44))), 0.005)
    im_p = ax.imshow(p44, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-limp, vcenter=0.0, vmax=limp))
    ax.set_xticks(range(4)); ax.set_xticklabels(PHASE_SHORT, fontsize=7.6)
    ax.set_yticks(range(4)); ax.set_yticklabels(PHASE_SHORT, fontsize=7.6)
    ax.set_xlabel("Later Layer Phase (j mod 4)", fontsize=8.4)
    ax.set_ylabel("Earlier Layer Phase (i mod 4)", fontsize=8.4)
    ax.set_title("4×4 Phase Asymmetry (Fwd − Bwd, Within-A IQ2)", fontsize=9.0, fontweight="bold", color=SLATE_TEXT)
    for r_i in range(4):
        for c_i in range(4):
            val = p44[r_i, c_i]
            tc = "white" if abs(val) > 0.58 * limp else SLATE_TEXT
            ax.text(c_i, r_i, f"{val:+.4f}", ha="center", va="center", fontsize=8.1, fontweight="bold", color=tc)
    fig.colorbar(im_p, ax=ax, fraction=0.046, pad=0.03)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_panel4_consensus_and_checks(npz, s, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), gridspec_kw={"wspace": 0.25})
    fig.patch.set_facecolor("#FAF9F6")

    core_keys = ["AA_iq2", "AA_q4", "AB_iq2", "AB_q4", "BA_iq2", "BA_q4"]
    mask = ~np.eye(40, dtype=bool)
    z_mats = []
    for k in core_keys:
        R = npz[f"{k}_r16_pass3_res"]
        mu, sd = float(np.nanmean(R[mask])), float(np.nanstd(R[mask]))
        z_mats.append((R - mu) / max(sd, 1e-8))
    Z_mean = np.nanmean(np.stack(z_mats, axis=0), axis=0)

    lim = float(np.nanpercentile(np.abs(Z_mean), 98.5))
    im0 = axes[0].imshow(Z_mean, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), aspect="equal", interpolation="nearest")
    axes[0].set_title(
        "Consensus Pass 3 Residual Z-Score\n(All 6 runs: Within-A, A→B, B→A × IQ2/Q4)",
        fontsize=9.0, fontweight="bold", color=SLATE_TEXT,
    )
    style_40x40(axes[0])
    for rec in s["exceptional_r16_all6"]["top_positive"][:6]:
        axes[0].scatter([rec["j"]], [rec["i"]], s=34, facecolors="none", edgecolors="#7A2E00", linewidths=1.2)
    for rec in s["exceptional_r16_all6"]["top_negative"][:6]:
        axes[0].scatter([rec["j"]], [rec["i"]], s=34, facecolors="none", edgecolors="#FFFFFF", linewidths=1.0)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    # 2. Scatter: Pass 3 Residual IQ2 vs Q4 (Cross-session B->A)
    ax = axes[1]
    ax.set_facecolor("#FAF9F6")
    x = npz["BA_iq2_r16_pass3_res"][mask]
    y = npz["BA_q4_r16_pass3_res"][mask]
    r_q = s["replication_r16"]["pass3_resid"]["IQ2_vs_Q4_BA"]["all_1560_r"]
    ax.scatter(x, y, s=8, alpha=0.45, color=INDIGO_MID, edgecolors="none")
    mn, mx = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    ax.plot([mn, mx], [mn, mx], color=AMBER_MID, lw=1.3, ls="--")
    ax.axhline(0, color=SLATE_TEXT, lw=0.6, alpha=0.4)
    ax.axvline(0, color=SLATE_TEXT, lw=0.6, alpha=0.4)
    ax.set_xlabel("Pass 3 Residual — AD-IQ2_XS (B→A)", fontsize=8.5)
    ax.set_ylabel("Pass 3 Residual — AD-Q4_K_M (B→A)", fontsize=8.5)
    ax.set_title(f"Quantization Invariance: IQ2 vs Q4\nAll 1,560 ordered pairs: r = {r_q:+.4f}", fontsize=9.1, fontweight="bold", color=SLATE_TEXT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 3. Scatter: KL-Skill vs Normalized Recall@16 (Pass 2 Conditioned, Within-A IQ2)
    ax = axes[2]
    ax.set_facecolor("#FAF9F6")
    xk = npz["AA_iq2_cond_kl"][mask]
    yr = npz["AA_iq2_cond_r16"][mask]
    r_m = s["runs"]["AA_iq2"]["kl_vs_r16_cond_r"]
    ax.scatter(xk, yr, s=8, alpha=0.45, color=AMBER_MID, edgecolors="none")
    ax.set_xlabel("Pass 2 KL-Skill (bits uncertainty resolved)", fontsize=8.5)
    ax.set_ylabel("Pass 2 Normalized Recall@16 Headroom", fontsize=8.5)
    ax.set_title(f"Metric Agreement (In-Domain Within-A)\nKL-Skill vs Norm R@16: r = {r_m:+.4f}", fontsize=9.1, fontweight="bold", color=SLATE_TEXT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def build_html(s, imgs, out_html):
    def fmt_pair_rows(rows, is_neg=False):
        out = []
        for r in rows[:12]:
            zkey = "max_z" if is_neg else "min_z"
            out.append(
                f"<tr><td><b>L{r['i']:02d} → L{r['j']:02d}</b></td>"
                f"<td>{r['dir']}</td><td>{r['dL']}</td><td>{r['phase']}</td>"
                f"<td>{r['mean_z']:+.2f}</td><td>{r[zkey]:+.2f}</td>"
                f"<td>{r['reverse_mean_z']:+.2f}</td><td>{r['asym_z']:+.2f}</td></tr>"
            )
        return "\n".join(out)

    rep_rows = []
    for key, label in [
        ("IQ2_vs_Q4_withinA", "IQ2 vs Q4 (Within-A)"),
        ("IQ2_vs_Q4_BA",      "IQ2 vs Q4 (Cross B→A)"),
        ("withinA_vs_AB",     "Within-A vs Cross A→B"),
        ("withinA_vs_BA",     "Within-A vs Cross B→A"),
        ("AB_vs_BA",          "Cross A→B vs Cross B→A"),
    ]:
        p1 = s["replication_r16"]["pass1_raw"][key]
        p2 = s["replication_r16"]["pass2_cond"][key]
        p3 = s["replication_r16"]["pass3_resid"][key]
        rep_rows.append(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td>{p1['all_1560_r']:+.3f}</td><td>{p2['all_1560_r']:+.3f}</td>"
            f"<td>{p3['all_1560_r']:+.3f}</td><td>{p2['asym_780_r']:+.3f}</td>"
            f"<td>{p3['asym_780_r']:+.3f}</td></tr>"
        )

    aa = s["runs"]["AA_iq2"]
    ba = s["runs"]["BA_iq2"]
    ab = s["runs"]["AB_iq2"]
    ex = s["exceptional_r16_all6"]

    asym_rows = []
    for tag, r in [("FWD > BWD", x) for x in ex["top_asym_fwd_gt_bwd"][:6]] + [("BWD > FWD", x) for x in ex["top_asym_bwd_gt_fwd"][:6]]:
        asym_rows.append(
            f"<tr><td>{tag}</td><td><b>L{r['i']:02d} ↔ L{r['j']:02d}</b></td><td>{r['dL']}</td><td>{r['phase']}</td>"
            f"<td>{r['mean_asym_z']:+.2f}</td><td>{r['fwd_mean_z']:+.2f}</td><td>{r['bwd_mean_z']:+.2f}</td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>First Question — Bidirectional 3-Pass 40×40 Routing Predictability</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #FAF9F6; color: #1E2430; max-width: 1240px; margin: 28px auto; padding: 0 20px 60px; line-height: 1.5; }}
  h1, h2, h3 {{ color: #0A1636; }}
  .sub {{ color: #526075; font-size: 0.95rem; margin-top: -10px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0; }}
  .kpi {{ background: white; border: 1px solid #E4E1DA; border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #526075; }}
  .kpi .val {{ font-size: 1.25rem; font-weight: 700; color: #0A1636; margin-top: 4px; }}
  .kpi .subv {{ font-size: 0.82rem; color: #526075; margin-top: 2px; }}
  img.panel {{ width: 100%; border-radius: 10px; border: 1px solid #E4E1DA; background: white; margin: 10px 0 24px; }}
  table {{ border-collapse: collapse; width: 100%; background: white; border: 1px solid #E4E1DA; font-size: 0.88rem; margin: 12px 0 24px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #EFECE6; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #F3F0E8; color: #0A1636; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .note {{ background: #FFF8EB; border-left: 4px solid #E59A2D; padding: 12px 16px; border-radius: 6px; margin: 14px 0; font-size: 0.92rem; }}
</style>
</head>
<body>
<h1>Bidirectional 3-Pass 40×40 Cross-Layer Routing Predictability</h1>
<p class="sub">Qwen4-35B-A3B (40 layers × 256 experts, top-8) • All 1,560 ordered pairs (forward i&lt;j &amp; backward i&gt;j) • Training-only baselines &amp; calibration • Target-uncertainty normalized (Normalized Recall@16 headroom + KL-Skill cross-check)</p>

<div class="kpi-row">
  <div class="kpi"><div class="lbl">Cross-Session Pass 2 (A→B vs B→A)</div><div class="val">r = {s['replication_r16']['pass2_cond']['AB_vs_BA']['all_1560_r']:+.4f}</div><div class="subv">Within-A vs A→B: r = {s['replication_r16']['pass2_cond']['withinA_vs_AB']['all_1560_r']:+.4f}</div></div>
  <div class="kpi"><div class="lbl">Cross-Session Pass 3 (A→B vs B→A)</div><div class="val">r = {s['replication_r16']['pass3_resid']['AB_vs_BA']['all_1560_r']:+.4f}</div><div class="subv">Within-A vs A→B: r = {s['replication_r16']['pass3_resid']['withinA_vs_AB']['all_1560_r']:+.4f}</div></div>
  <div class="kpi"><div class="lbl">Quant Invariance Pass 3 (IQ2 vs Q4)</div><div class="val">r = {s['replication_r16']['pass3_resid']['IQ2_vs_Q4_withinA']['all_1560_r']:+.4f}</div><div class="subv">Cross B→A: r = {s['replication_r16']['pass3_resid']['IQ2_vs_Q4_BA']['all_1560_r']:+.4f}</div></div>
  <div class="kpi"><div class="lbl">In-Domain Metric Agreement</div><div class="val">KL vs R@16: r = {aa['kl_vs_r16_cond_r']:+.4f}</div><div class="subv">B→A: r = {ba['kl_vs_r16_cond_r']:+.4f}</div></div>
</div>

<div class="note">
<b>Methodological note on metric robustness:</b> Within-session (<code>Within-A</code>) and broad→narrow cross-session (<code>B→A</code>), calibrated KL-Skill and Normalized Recall@16 agree closely (<code>r = 0.973</code> and <code>0.905</code>). Under severe narrow→broad zero-shot domain shift (<code>A→B</code>: pure prose trained → technical/thinking tested), unclipped log-loss suffers rare-expert tail blowup, whereas target-uncertainty-normalized Recall@16 headroom <code>(R@16 − R@16_base) / (1 − R@16_base)</code> remains bounded, positive, and replicates at <code>r = 0.858</code> (Pass 2) and <code>r = 0.697</code> (Pass 3). All Pass 3 structural distance+phase baselines are fitted strictly on a disjoint session and applied frozen.
</div>

<h2>1. The Three Passes (Within-A IQ2)</h2>
<img class="panel" src="data:image/png;base64,{imgs['p1']}"/>

<h2>2. Cross-Session &amp; Cross-Quantization Replication</h2>
<img class="panel" src="data:image/png;base64,{imgs['p2']}"/>

<table>
<thead><tr><th>Comparison (Normalized R@16)</th><th>Pass 1 Raw r</th><th>Pass 2 Cond r</th><th>Pass 3 Resid r</th><th>Pass 2 Asym r</th><th>Pass 3 Asym r</th></tr></thead>
<tbody>{"".join(rep_rows)}</tbody>
</table>

<h2>3. The Directional Hourglass (Forward vs. Backward) &amp; Baseline Uncertainties</h2>
<img class="panel" src="data:image/png;base64,{imgs['p3']}"/>

<h2>4. Consensus Exceptional Relationships &amp; Invariance Checks</h2>
<img class="panel" src="data:image/png;base64,{imgs['p4']}"/>

<div class="grid2">
  <div>
    <h3>Top Consistently Positive Pass 3 Outliers (All 6 Runs)</h3>
    <table>
      <thead><tr><th>Pair</th><th>Dir</th><th>ΔL</th><th>Phase</th><th>Mean Z</th><th>Min Z</th><th>Rev Z</th><th>Asym Z</th></tr></thead>
      <tbody>{fmt_pair_rows(ex['top_positive'], False)}</tbody>
    </table>
  </div>
  <div>
    <h3>Top Consistently Negative Pass 3 Absences (All 6 Runs)</h3>
    <table>
      <thead><tr><th>Pair</th><th>Dir</th><th>ΔL</th><th>Phase</th><th>Mean Z</th><th>Max Z</th><th>Rev Z</th><th>Asym Z</th></tr></thead>
      <tbody>{fmt_pair_rows(ex['top_negative'], True)}</tbody>
    </table>
  </div>
</div>

<h3>Strongest Consistent Pass 3 Directional Asymmetries (All 6 Runs)</h3>
<table>
<thead><tr><th>Dominance</th><th>Layer Pair</th><th>ΔL</th><th>Phases</th><th>Mean Asym Z</th><th>Fwd Z</th><th>Bwd Z</th></tr></thead>
<tbody>{"".join(asym_rows)}</tbody>
</table>

</body></html>
"""
    with open(out_html, "w") as f:
        f.write(doc)


def main():
    npz = np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz")
    with open(f"{OUT_DIR}/bidir_3pass_summary.json") as f:
        s = json.load(f)

    p1 = f"{OUT_DIR}/panel1_three_passes_40x40.png"
    p2 = f"{OUT_DIR}/panel2_cross_session_and_quant.png"
    p3 = f"{OUT_DIR}/panel3_directional_asymmetry.png"
    p4 = f"{OUT_DIR}/panel4_consensus_and_checks.png"

    plot_panel1_three_passes(npz, s, p1)
    plot_panel2_cross_session_quant(npz, s, p2)
    plot_panel3_asymmetry_and_baselines(npz, s, p3)
    plot_panel4_consensus_and_checks(npz, s, p4)

    build_html(s, {"p1": b64(p1), "p2": b64(p2), "p3": b64(p3), "p4": b64(p4)}, f"{OUT_DIR}/report.html")
    print(f"[bidir_3pass_render] Rendered 4 panels + report.html -> {OUT_DIR}/report.html")


if __name__ == "__main__":
    main()
