#!/usr/bin/env python3
"""First Question (v0.1) — The Three-Tone Lens Observatory Renderer.

Generates a self-contained static HTML report (report.html) + high-DPI PNG panels
from fq_extract.py outputs using the Three-Tone Lens:
  - Warm Amber   : Presence (above fixed-k / residual expectation)
  - Deep Indigo  : Unexpected Absence (high expectation that went sharply dark)
  - Neutral Chalk: Insufficient Expectation / Fog (rare by chance; never confused with silence)
"""
import argparse
import base64
import html
import json
import math
import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fq")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

# Three-Tone Lens Palette
AMBER_HI   = "#FFD166"
AMBER_MID  = "#E59A2D"
AMBER_LO   = "#FFF3D6"
PAPER_ZERO = "#F7F5F0"
INDIGO_LO  = "#D5DFF2"
INDIGO_MID = "#274C9E"
INDIGO_HI  = "#0A1636"
CHALK_FOG  = "#D2CFC7"
SLATE_TEXT = "#1E2430"
MUTED_GRAY = "#6C7480"

THREE_TONE_CMAP = LinearSegmentedColormap.from_list(
    "three_tone_lens",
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
THREE_TONE_CMAP.set_bad(color=CHALK_FOG)

SEG_COLORS = {
    "system": "#E6E4DF",
    "user":   "#E4ECF7",
    "think":  "#F9F0DD",
    "reply":  "#E3F2EA",
    "tool":   "#ECE5F5",
}


def img_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def shade_segments(ax, spans):
    if not spans:
        return
    cur_seg = spans[0]["segment_type"]
    start = 0
    for i, sp in enumerate(spans):
        if sp["segment_type"] != cur_seg:
            ax.axvspan(start - 0.5, i - 0.5, color=SEG_COLORS.get(cur_seg, "#F0F0F0"), alpha=0.55, zorder=0)
            cur_seg = sp["segment_type"]
            start = i
    ax.axvspan(start - 0.5, len(spans) - 0.5, color=SEG_COLORS.get(cur_seg, "#F0F0F0"), alpha=0.55, zorder=0)


def plot_timeline(npz, spans, summary, out_png: str, bookmarks=None):
    S = len(spans)
    x = np.arange(S)

    fig, axes = plt.subplots(6, 1, figsize=(15, 13.5), sharex=True, gridspec_kw={"hspace": 0.22})
    fig.patch.set_facecolor("#FAF9F6")

    def style_ax(ax, title):
        ax.set_facecolor("#FAF9F6")
        shade_segments(ax, spans)
        ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold", color=SLATE_TEXT, pad=4)
        ax.grid(axis="x", linestyle=":", alpha=0.35, color="#999")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.2, colors=SLATE_TEXT)

    # 1. Organ 1: Routed MoE Selectivity
    ax = axes[0]
    style_ax(ax, "[CAUSAL] Organ 1 — MoE Router Selectivity: Boundary Margin Δ(8,9) & JS Novelty")
    m89 = npz["span_causal_router_margin89"]
    jsn = npz["span_causal_router_novelty_js"]
    l1, = ax.plot(x, m89, color=AMBER_MID, lw=1.8, label="Margin Δ(8,9)")
    ax.set_ylabel("Δ(8,9)", fontsize=8.2, color=AMBER_MID)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2, = ax2.plot(x, jsn, color=INDIGO_MID, lw=1.4, ls="--", alpha=0.85, label="JS Novelty (prefix)")
    ax2.set_ylabel("JS (nats)", fontsize=8.2, color=INDIGO_MID)
    ax2.tick_params(labelsize=8, colors=INDIGO_MID)
    ax.legend([l1, l2], ["Margin Δ(8,9)", "JS Novelty"], loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # 2. Organ 2: Shared-Expert Autopilot vs Negative-Space Suppression
    ax = axes[1]
    style_ax(ax, "[CAUSAL] Organ 2 — Autopilot (Shared-Expert Gate) vs. Negative-Space Suppression (bot10_rel)")
    sh = npz["span_causal_shexp_gate"]
    ns = npz["span_causal_router_neg_suppression"]
    l1, = ax.plot(x, sh, color="#3D6B5E", lw=1.8, label="Shared-Expert Gate")
    ax.set_ylabel("Gate σ", fontsize=8.2, color="#3D6B5E")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2, = ax2.plot(x, ns, color=INDIGO_HI, lw=1.4, alpha=0.85, label="Bot-10% Rel Logit (lower=stronger exclusion)")
    ax2.set_ylabel("Bot10 rel", fontsize=8.2, color=INDIGO_HI)
    ax2.tick_params(labelsize=8, colors=INDIGO_HI)
    ax.legend([l1, l2], ["Shared-Expert Gate", "Bot-10% Rel Logit"], loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # 3. Organs 3 & 4: 4-Stream HC Coherence (L20-28) & QSA Sparse Indexer Nonlocal Reach
    ax = axes[2]
    style_ax(ax, "[CAUSAL] Organs 3 & 4 — 4-Stream HC Coherence (L20–L28) & QSA Sparse Indexer Nonlocal Reach")
    hc = npz["span_causal_hc_coherence_mid"]
    qs = npz["span_causal_qsa_nonlocal"]
    l1, = ax.plot(x, hc, color="#9C4A1A", lw=1.8, label="HC Coherence (L20–28)")
    ax.set_ylabel("Mean cos", fontsize=8.2, color="#9C4A1A")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2, = ax2.plot(x, qs, color="#2D5A9E", lw=1.6, alpha=0.9, label="QSA Nonlocal Mass (>32 tok)")
    ax2.set_ylabel("QSA Nonlocal", fontsize=8.2, color="#2D5A9E")
    ax2.tick_params(labelsize=8, colors="#2D5A9E")
    ax.legend([l1, l2], ["HC Coherence (L20–28)", "QSA Nonlocal Mass"], loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # 4. Surface B: External Semantic Selectivity vs Hubness
    ax = axes[3]
    style_ax(ax, "[CAUSAL] Surface B — Independent Semantic Bridge-Span (Selectivity × Island Separation) vs. Hubness")
    br = npz["span_causal_sem_bridge_span"]
    hb = npz["span_causal_sem_hubness"]
    ax.fill_between(x, 0, np.nan_to_num(br, nan=0.0), color=AMBER_MID, alpha=0.35)
    l1, = ax.plot(x, br, color=AMBER_MID, lw=1.8, label="Causal Bridge-Span (selective integration)")
    ax.set_ylabel("Bridge-Span", fontsize=8.2, color=AMBER_MID)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2, = ax2.plot(x, hb, color=MUTED_GRAY, lw=1.3, ls="--", label="Causal Hubness (mean nonlocal affinity)")
    ax2.set_ylabel("Hubness", fontsize=8.2, color=MUTED_GRAY)
    ax2.tick_params(labelsize=8, colors=MUTED_GRAY)
    ax.legend([l1, l2], ["Causal Bridge-Span", "Causal Hubness"], loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # 5. Surface C: Expressive Surprisal, Entropy & Markers
    ax = axes[4]
    style_ax(ax, "[CAUSAL] Surface C — Expressive: Full-Vocab Surprisal, Entropy & Discourse Markers")
    su = npz["span_causal_vocab_surprisal"]
    en = npz["span_causal_vocab_entropy"]
    em = npz["span_causal_punct_emdash"]
    he = npz["span_causal_hesitation_rate"]
    l1, = ax.plot(x, su, color="#B23A48", lw=1.6, label="Token Surprisal (-log p)")
    l2, = ax.plot(x, en, color="#5E548E", lw=1.4, alpha=0.85, label="Vocab Entropy H")
    # Overlay ticks where em-dashes or hesitation markers occur
    em_idx = np.where(em > 0)[0]
    he_idx = np.where(he > 0)[0]
    if len(em_idx) > 0:
        ax.scatter(em_idx, np.nan_to_num(su[em_idx], nan=0.0), marker="^", s=28, color=AMBER_MID, zorder=5, label="Em-dash span")
    if len(he_idx) > 0:
        ax.scatter(he_idx, np.nan_to_num(en[he_idx], nan=0.0), marker="o", s=24, color=INDIGO_HI, zorder=5, label="Hesitation marker")
    ax.set_ylabel("Nats", fontsize=8.2, color=SLATE_TEXT)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True, facecolor="white")

    # 6. Attention-Directing Composite (Presence vs Unexpected Absence)
    ax = axes[5]
    style_ax(ax, "[BLIND ATTENTION INDEX] Positive Excursions (Amber) vs. Unexpected-Absence Intensity (Indigo)")
    pc = npz["pos_composite"]
    ac = npz["abs_composite"]
    ax.bar(x - 0.18, np.maximum(pc, 0), width=0.36, color=AMBER_MID, alpha=0.85, label="Positive Excursion Score")
    ax.bar(x + 0.18, -np.maximum(ac, 0), width=0.36, color=INDIGO_MID, alpha=0.85, label="Unexpected-Absence Score (inverted)")
    ax.axhline(0, color=SLATE_TEXT, lw=0.7)
    ax.set_ylabel("Z-Composite", fontsize=8.2, color=SLATE_TEXT)
    ax.set_xlabel("Span Index (aligned to exact token/turn coordinates)", fontsize=9, color=SLATE_TEXT)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # Optional blind human bookmarks overlay
    if bookmarks:
        for bm in bookmarks:
            # Map bookmark turn_id to last span of that turn
            tid = bm.get("after_turn_id")
            cand = [sp["span_id"] for sp in spans if sp["turn_id"] <= tid]
            if cand:
                bx = cand[-1]
                for ax_i in axes:
                    ax_i.axvline(bx, color="#D62828", lw=1.3, ls="-.", alpha=0.75)

    # Legend for segment shading on top
    present_segs = []
    for s in ["system", "user", "think", "reply", "tool"]:
        if any(sp["segment_type"] == s for sp in spans):
            present_segs.append(Patch(facecolor=SEG_COLORS[s], edgecolor="#AAA", label=f"phase: {s}"))
    fig.legend(handles=present_segs, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=len(present_segs), fontsize=8.5, frameon=False)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_cofiring_three_tone(npz, summary, out_png: str):
    """Side-by-side Raw Co-Firing vs Curveball-Z Three-Tone Lens across 4 representative layers."""
    layers = [11, 22, 30, 39]
    avail = [il for il in layers if f"L{il}_Z" in npz]
    if not avail:
        avail = [int(k.split("_")[0][1:]) for k in npz.files if k.endswith("_Z")][:4]

    fig, axes = plt.subplots(len(avail), 2, figsize=(13.5, 4.4 * len(avail)), gridspec_kw={"wspace": 0.16, "hspace": 0.28})
    if len(avail) == 1:
        axes = np.array([axes])
    fig.patch.set_facecolor("#FAF9F6")

    norm_z = TwoSlopeNorm(vmin=-4.5, vcenter=0.0, vmax=4.5)

    for row_i, il in enumerate(avail):
        order = npz[f"L{il}_active_order"]
        C_raw = npz[f"L{il}_C_raw"][np.ix_(order, order)]
        Z     = npz[f"L{il}_Z"][np.ix_(order, order)].copy()
        fog   = npz[f"L{il}_fog_mask"][np.ix_(order, order)]
        Z_masked = np.ma.array(Z, mask=fog)
        np.fill_diagonal(Z_masked.mask, True)

        # Left: Raw co-firing (marginal popularity dominates)
        ax0 = axes[row_i, 0]
        im0 = ax0.imshow(np.log1p(C_raw), cmap="magma", aspect="equal", interpolation="nearest")
        ax0.set_title(f"[RETRO] Layer {il} — Raw Co-Firing log(1+C)  (top {len(order)} active experts)", fontsize=9.5, fontweight="bold", color=SLATE_TEXT)
        ax0.set_xlabel("Clustered active expert", fontsize=8)
        ax0.set_ylabel("Clustered active expert", fontsize=8)
        cb0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)
        cb0.ax.tick_params(labelsize=7.5)

        # Right: Three-Tone Lens (Curveball fixed-k degree-preserving Z)
        ax1 = axes[row_i, 1]
        im1 = ax1.imshow(Z_masked, cmap=THREE_TONE_CMAP, norm=norm_z, aspect="equal", interpolation="nearest")
        stats_l = summary["cofiring_layers"].get(str(il), {})
        ax1.set_title(
            f"[RETRO] Layer {il} — Three-Tone Lens (Curveball Z) | "
            f"Amber={stats_l.get('n_presence_pairs',0)}  Indigo={stats_l.get('n_absence_pairs',0)}  Chalk=Fog",
            fontsize=9.2, fontweight="bold", color=SLATE_TEXT,
        )
        ax1.set_xlabel("Clustered active expert (same order)", fontsize=8)
        ax1.set_ylabel("Clustered active expert", fontsize=8)
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cb1.set_label("Curveball Z (Indigo=Silence, Amber=Coalition)", fontsize=7.5)
        cb1.ax.tick_params(labelsize=7.5)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_semantic_vs_qsa(npz, spans, summary, out_png: str):
    """3-panel: Raw Semantic vs Residualized Three-Tone Semantic vs Internal QSA Indexer Pointer Matrix."""
    S_raw = npz["S_raw"]
    Z_sem = npz["Z_sem"].copy()
    fog   = npz["sem_fog"]
    Q_qsa = npz["Q_qsa"]

    Z_masked = np.ma.array(Z_sem, mask=fog)
    np.fill_diagonal(Z_masked.mask, True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.1), gridspec_kw={"wspace": 0.22})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. Raw Semantic
    im0 = axes[0].imshow(S_raw, cmap="viridis", vmin=float(np.percentile(S_raw, 5)), vmax=1.0, aspect="equal", interpolation="nearest")
    axes[0].set_title("[RETRO] Raw Semantic Cosine\n(nomic-embed-text-v1.5, unadjusted)", fontsize=9.5, fontweight="bold", color=SLATE_TEXT)
    axes[0].set_xlabel("Span j")
    axes[0].set_ylabel("Span i")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    # 2. Three-Tone Residualized Semantic (anisotropy + lexical + lag/phase controlled)
    norm_s = TwoSlopeNorm(vmin=-3.5, vcenter=0.0, vmax=3.5)
    im1 = axes[1].imshow(Z_masked, cmap=THREE_TONE_CMAP, norm=norm_s, aspect="equal", interpolation="nearest")
    axes[1].set_title("[RETRO] Three-Tone Residual Semantic\n(CSLS + lexical & lag controlled; Chalk=Low-Exp Fog)", fontsize=9.2, fontweight="bold", color=SLATE_TEXT)
    axes[1].set_xlabel("Span j")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    # 3. Internal QSA Sparse Indexer Pointer Matrix (strictly causal lower triangle)
    Q_vis = np.log1p(Q_qsa * 50.0)
    upper_mask = np.triu(np.ones_like(Q_vis, dtype=bool), k=0)
    Q_masked = np.ma.array(Q_vis, mask=upper_mask)
    cmap_q = plt.cm.cividis.copy()
    cmap_q.set_bad(color="#EFECE6")
    im2 = axes[2].imshow(Q_masked, cmap=cmap_q, aspect="equal", interpolation="nearest")
    m = summary.get("mantel_qsa_vs_semantic", {})
    axes[2].set_title(
        f"[CAUSAL] Model Internal QSA Indexer Pointers\n(Mantel vs. Lexical-Free Semantic: r={m.get('r')}, p={m.get('p_mantel')})",
        fontsize=9.2, fontweight="bold", color=SLATE_TEXT,
    )
    axes[2].set_xlabel("Attended past span j < i")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    # Draw phase boundary dividers on all 3 matrices
    bounds = [i - 0.5 for i in range(1, len(spans)) if spans[i]["segment_type"] != spans[i - 1]["segment_type"]]
    for ax in axes:
        for b in bounds:
            ax.axhline(b, color="white", lw=0.9, ls="--", alpha=0.8)
            ax.axvline(b, color="white", lw=0.9, ls="--", alpha=0.8)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_cross_quant_mirror(mirror: dict, out_png: str):
    """The Brewer's Own Stock Test: IQ2_XS vs Q4_K_M fidelity & coalition/absence survival."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6), gridspec_kw={"wspace": 0.25})
    fig.patch.set_facecolor("#FAF9F6")

    # Left: Per-layer top-8 Jaccard
    ax = axes[0]
    ax.set_facecolor("#FAF9F6")
    jacc = mirror["jacc_by_layer"]
    L = len(jacc)
    xs = np.arange(L)
    colors = [INDIGO_MID if (l + 1) % 4 == 0 else AMBER_MID for l in range(L)]
    ax.bar(xs, jacc, color=colors, alpha=0.88, width=0.75)
    ax.axhline(mirror["mean_top8_jaccard"], color=SLATE_TEXT, ls="--", lw=1.2, label=f"Mean = {mirror['mean_top8_jaccard']:.3f}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Transformer Layer (Indigo = Full-Attn+QSA, Amber = Linear SSM)")
    ax.set_ylabel("Top-8 Expert Set Jaccard (IQ2 vs Q4)")
    ax.set_title("Cross-Quant Mirror — Per-Layer Top-8 Routing Survival (IQ2_XS vs Q4_K_M)", fontsize=9.8, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Curveball-Z coalition & unexpected-absence survival
    ax = axes[1]
    ax.set_facecolor("#FAF9F6")
    surv = mirror["cofiring_survival"]
    ls = sorted(surv.keys(), key=int)
    x = np.arange(len(ls))
    z_corr = [surv[l]["z_corr_nonfog"] for l in ls]
    pos_s  = [surv[l]["pos_sign_agree"] or 0.0 for l in ls]
    neg_s  = [surv[l]["neg_sign_agree"] or 0.0 for l in ls]

    w = 0.26
    ax.bar(x - w, z_corr, width=w, color="#4A5568", label="Non-Fog Curveball-Z Corr (r)")
    ax.bar(x,     pos_s,  width=w, color=AMBER_MID, label="Amber Coalition Sign Survival")
    ax.bar(x + w, neg_s,  width=w, color=INDIGO_MID, label="Indigo Absence Sign Survival")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{l}" for l in ls])
    ax.set_ylim(0, 1.08)
    ax.axhline(0.5, color="#999", ls=":", lw=1.0)
    ax.set_ylabel("Correlation / Survival Fraction")
    ax.set_title("The Brewer's Own Stock Test — Do IQ2 Coalitions & Absences Survive in Q4?", fontsize=9.8, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.8, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def build_html(summary, spans, imgs: dict, out_html: str):
    sid = html.escape(summary["session_id"])
    m = summary.get("manifest", {})
    pm = summary.get("probe_meta_summary", {})
    mantel = summary.get("mantel_qsa_vs_semantic", {})

    # Cross-surface table rows
    cs_rows = []
    for row in summary["cross_surface_lags"]:
        p0 = row["lag0"]["p_circ"]
        pb = row["best"]["p_circ"]
        sig0 = " class='sig'" if (isinstance(p0, (int, float)) and p0 < 0.05) else ""
        sigb = " class='sig'" if (isinstance(pb, (int, float)) and pb < 0.05) else ""
        cs_rows.append(
            f"<tr><td><code>{html.escape(row['x'])}</code></td>"
            f"<td><code>{html.escape(row['y'])}</code></td>"
            f"<td{sig0}>{row['lag0']['r']} (p={p0})</td>"
            f"<td{sigb}>lag {row['best_lag']:+d}: {row['best']['r']} (p={pb})</td></tr>"
        )

    # Blind attention-directing ledger rows
    badge_map = {
        "positive_excursion":   ("<span class='badge amber'>POSITIVE EXCURSION</span>", "row-amber"),
        "unexpected_absence":   ("<span class='badge indigo'>UNEXPECTED ABSENCE</span>", "row-indigo"),
        "unremarkable_control": ("<span class='badge chalk'>UNREMARKABLE CONTROL</span>", "row-chalk"),
    }
    ledger_rows = []
    for item in summary["blind_ledger"]:
        badge, cls = badge_map[item["category"]]
        lbl = f"<br><b>{html.escape(item['label'])}</b>" if item.get("label") else ""
        ledger_rows.append(
            f"<tr class='{cls}'>"
            f"<td>{badge}</td>"
            f"<td><b>#{item['span_id']}</b> ({html.escape(item['segment_type'])}){lbl}<br><small>tok {item['tok_range'][0]}–{item['tok_range'][1]}</small></td>"
            f"<td>Δ89={item['router_margin89']}<br>σ_sh={item['shexp_gate']}<br>HC={item['hc_coherence_mid']}<br>QSA={item['qsa_nonlocal']}</td>"
            f"<td>bridge={item['sem_bridge_span']}<br>surp={item['vocab_surprisal']}</td>"
            f"<td class='excerpt'>{html.escape(item['excerpt'])}</td>"
            f"</tr>"
        )

    mirror_html = ""
    if summary.get("cross_quant_mirror") and "mirror" in imgs:
        mir = summary["cross_quant_mirror"]
        oc_items = "".join(
            f"<div class='stat-card'><div class='stat-k'>{html.escape(k)}</div><div class='stat-v'>{v}</div></div>"
            for k, v in mir["organ_corrs"].items() if v is not None
        )
        surv_rows = []
        for l_str in sorted(mir["cofiring_survival"].keys(), key=int):
            sv = mir["cofiring_survival"][l_str]
            surv_rows.append(
                f"<tr><td><b>L{l_str}</b></td><td>{sv['z_corr_nonfog']}</td><td>{sv['n_judgable']}</td>"
                f"<td>{sv['iq2_pos_pairs']} (sign {sv['pos_sign_agree']}, Z&gt;1.5: {sv['pos_survival_z15']})</td>"
                f"<td>{sv['iq2_neg_pairs']} (sign {sv['neg_sign_agree']}, Z&lt;-1.5: {sv['neg_survival_z15']})</td></tr>"
            )
        mirror_html = f"""
        <section class="card">
          <h2>5. Cross-Quant Mirror — The Brewer's Own Stock Test (IQ2_XS vs. Q4_K_M)</h2>
          <p class="sub">Replaying the exact same {mir['n_tokens_compared']} tokens through both <code>AD-IQ2_XS</code> and <code>AD-Q4_K_M</code> separates genuine structural geometry from 2-bit quantization ghosts.</p>
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-k">Mean Top-8 Jaccard</div><div class="stat-v">{mir['mean_top8_jaccard']}</div></div>
            {oc_items}
          </div>
          <img class="panel" src="data:image/png;base64,{imgs['mirror']}" alt="Cross-Quant Mirror"/>
          <table>
            <thead><tr><th>Layer</th><th>Non-Fog Z Corr (r)</th><th>Judgable Pairs</th><th>Amber Coalition Survival (IQ2 → Q4)</th><th>Indigo Absence Survival (IQ2 → Q4)</th></tr></thead>
            <tbody>{''.join(surv_rows)}</tbody>
          </table>
        </section>
        """

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>First Question Observatory — {sid}</title>
<style>
  body {{ font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; background: #F4F2EC; color: #1E2430; margin: 0; padding: 24px; line-height: 1.48; }}
  .wrap {{ max-width: 1460px; margin: 0 auto; }}
  header {{ background: #141B2D; color: #F7F5F0; padding: 24px 28px; border-radius: 10px; margin-bottom: 22px; border-left: 6px solid #E59A2D; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.55rem; letter-spacing: 0.01em; }}
  header p {{ margin: 4px 0; color: #C5CDD9; font-size: 0.92rem; }}
  .legend-bar {{ display: flex; gap: 16px; flex-wrap: wrap; margin-top: 12px; font-size: 0.85rem; }}
  .swatch {{ display: inline-flex; align-items: center; gap: 6px; background: rgba(255,255,255,0.08); padding: 4px 10px; border-radius: 5px; }}
  .dot {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; }}
  .card {{ background: #FAF9F6; border: 1px solid #DFDDD6; border-radius: 10px; padding: 20px 24px; margin-bottom: 22px; box-shadow: 0 2px 6px rgba(0,0,0,0.04); }}
  h2 {{ margin: 0 0 8px 0; font-size: 1.18rem; color: #141B2D; border-bottom: 1px solid #E6E3DB; padding-bottom: 6px; }}
  .sub {{ color: #555D6B; font-size: 0.88rem; margin: 0 0 14px 0; }}
  img.panel {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #E3E0D8; margin: 8px 0 14px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 10px; }}
  th {{ text-align: left; background: #ECEAE3; padding: 8px 10px; border-bottom: 2px solid #D3CFC5; color: #1E2430; }}
  td {{ padding: 7px 10px; border-bottom: 1px solid #E8E5DD; vertical-align: top; }}
  td.sig {{ font-weight: 700; color: #9C4A1A; background: #FDF4E3; }}
  td.excerpt {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; color: #2B3240; max-width: 560px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.03em; }}
  .badge.amber {{ background: #FFE8B6; color: #7C4700; border: 1px solid #E59A2D; }}
  .badge.indigo {{ background: #D7E2F7; color: #0B1A42; border: 1px solid #274C9E; }}
  .badge.chalk {{ background: #E3E1DA; color: #4A4D54; border: 1px solid #BDB9AE; }}
  .stat-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; margin: 12px 0; }}
  .stat-card {{ background: #F1EFE9; border: 1px solid #DFDCD4; border-radius: 6px; padding: 8px 12px; }}
  .stat-k {{ font-size: 0.74rem; color: #5D6573; text-transform: uppercase; letter-spacing: 0.03em; }}
  .stat-v {{ font-size: 1.15rem; font-weight: 700; color: #141B2D; margin-top: 2px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>First Question — An Instrument for What's Unsaid</h1>
    <p>Session: <b>{sid}</b> &nbsp;|&nbsp; Source: <code>{html.escape(str(m.get('source','?')))}</code> &nbsp;|&nbsp;
       Tokens: <b>{summary['n_tokens']}</b> across <b>{summary['n_spans']}</b> spans &nbsp;|&nbsp;
       HC Clamp: <code>{html.escape(pm.get('hc_clamp_env') or 'OFF (unmodified)')}</code> &nbsp;|&nbsp;
       Chunk: <code>{pm.get('capture_chunk')}</code></p>
    <div class="legend-bar">
      <span class="swatch"><span class="dot" style="background:#E59A2D"></span><b>Amber:</b> Presence above null expectation</span>
      <span class="swatch"><span class="dot" style="background:#274C9E"></span><b>Indigo:</b> Unexpected Absence (high expectation, sharply silent)</span>
      <span class="swatch"><span class="dot" style="background:#D2CFC7"></span><b>Chalk Fog:</b> Insufficient expectation (rare by chance — not judged as silence)</span>
    </div>
  </header>

  <section class="card">
    <h2>1. Synchronized Multi-Surface Timeline (4 Computational Organs × Semantic × Expressive)</h2>
    <p class="sub">All tracks prefixed <code>[CAUSAL]</code> are computed strictly from prefix <code>1..t</code> without peeking ahead. Background shading marks phase boundaries (<code>user</code> / <code>think</code> / <code>reply</code>).</p>
    <img class="panel" src="data:image/png;base64,{imgs['timeline']}" alt="Multi-Surface Timeline"/>
  </section>

  <section class="card">
    <h2>2. The Wholy Heat Map — Expert Co-Firing: Raw Popularity vs. Three-Tone Curveball Null</h2>
    <p class="sub">Scope: <b>{summary['cofiring_n_tokens']}</b> <code>{html.escape(summary['cofiring_scope'])}</code> tokens. Fixed-<i>k</i> (<i>k</i>=8) Curveball bipartite swaps preserve every expert's exact marginal frequency so popularity melts away, isolating genuine coalitions (Amber) and unexpectedly dark mutual-exclusion corridors (Indigo).</p>
    <img class="panel" src="data:image/png;base64,{imgs['cofiring']}" alt="Expert Co-Firing Three-Tone Lens"/>
  </section>

  <section class="card">
    <h2>3. External Semantic Recurrence vs. Model's Internal QSA Sparse Indexer Pointers</h2>
    <p class="sub">Independent CPU <code>nomic-embed-text-v1.5</code> embeddings with All-but-the-Top + CSLS + TF-IDF lexical &amp; lag residualization, set side-by-side against Qwen4's own learned long-range QSA indexer pointers (L3, 7, ..., 39). Causal Mantel test: <b>r = {mantel.get('r')}</b>, <b>p = {mantel.get('p_mantel')}</b> (n = {mantel.get('n_pairs')} nonlocal pairs).</p>
    <img class="panel" src="data:image/png;base64,{imgs['sem_qsa']}" alt="Semantic vs QSA"/>
  </section>

  <section class="card">
    <h2>4. Cross-Surface Alignment (Autocorrelation-Safe Circular Time-Shift Nulls, B=500)</h2>
    <p class="sub">Empirical two-sided <i>p</i>-values under random circular shifts. Highlighted cells have <i>p</i> &lt; 0.05 (uncorrected exploratory screen; null results are reported verbatim).</p>
    <table>
      <thead><tr><th>Surface X (Causal)</th><th>Surface Y (Causal)</th><th>Simultaneous (lag 0)</th><th>Strongest Lag (-2..+2 spans)</th></tr></thead>
      <tbody>{''.join(cs_rows)}</tbody>
    </table>
  </section>

  {mirror_html}

  <section class="card">
    <h2>6. Blind Attention-Directing Ledger (Excursions, Unexpected Absences &amp; Matched Unremarkable Controls)</h2>
    <p class="sub">Selected purely from surface geometry without consulting human bookmarks. Always inspect the <b>Unremarkable Controls</b> alongside excursions before interpreting any pattern.</p>
    <table>
      <thead><tr><th>Category</th><th>Span</th><th>Computational Organs</th><th>Sem / Expr</th><th>Verbatim Excerpt</th></tr></thead>
      <tbody>{''.join(ledger_rows)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    with open(out_html, "w") as f:
        f.write(doc)


def main():
    ap = argparse.ArgumentParser(description="First Question Three-Tone Lens renderer")
    ap.add_argument("--extract-dir", required=True, help="Output directory from fq_extract.py")
    ap.add_argument("--bookmarks", default=None, help="Optional blind bookmarks.jsonl to overlay")
    args = ap.parse_args()

    npz = np.load(f"{args.extract_dir}/surfaces.npz")
    with open(f"{args.extract_dir}/summary.json") as f:
        summary = json.load(f)
    with open(f"{args.extract_dir}/spans.json") as f:
        spans = json.load(f)

    bookmarks = None
    if args.bookmarks and os.path.exists(args.bookmarks):
        with open(args.bookmarks) as f:
            bookmarks = [json.loads(line) for line in f if line.strip()]

    p_tl  = f"{args.extract_dir}/timeline.png"
    p_cf  = f"{args.extract_dir}/wholy_heatmap_cofiring.png"
    p_sq  = f"{args.extract_dir}/semantic_vs_qsa.png"
    p_mir = f"{args.extract_dir}/cross_quant_mirror.png"

    print("[fq_render] Plotting multi-surface timeline...")
    plot_timeline(npz, spans, summary, p_tl, bookmarks=bookmarks)
    print("[fq_render] Plotting Three-Tone expert co-firing heatmaps...")
    plot_cofiring_three_tone(npz, summary, p_cf)
    print("[fq_render] Plotting Semantic vs Internal QSA Indexer...")
    plot_semantic_vs_qsa(npz, spans, summary, p_sq)

    imgs = {
        "timeline": img_to_b64(p_tl),
        "cofiring": img_to_b64(p_cf),
        "sem_qsa":  img_to_b64(p_sq),
    }
    if summary.get("cross_quant_mirror"):
        print("[fq_render] Plotting Cross-Quant Mirror (The Brewer's Own Stock Test)...")
        plot_cross_quant_mirror(summary["cross_quant_mirror"], p_mir)
        imgs["mirror"] = img_to_b64(p_mir)

    out_html = f"{args.extract_dir}/report.html"
    build_html(summary, spans, imgs, out_html)
    print(f"[fq_render] Done! Observatory report -> {out_html}")


if __name__ == "__main__":
    main()
