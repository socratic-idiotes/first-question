#!/usr/bin/env python3
"""Render Panel 6: Transferable Scaffold Evaluation (Regimes 1 & 2) + L18<->L26 Autopsy."""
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


def main():
    with open(f"{OUT_DIR}/scaffold_transfer_summary.json") as f:
        sc = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), gridspec_kw={"wspace": 0.25, "hspace": 0.34})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. Regime 1: Sparse Pair Calibration (A->B and B->A)
    ax = axes[0, 0]
    ax.set_facecolor("#FAF9F6")
    fracs = [5, 10, 15, 20, 30]
    fkeys = [f"{p}pct" for p in fracs]

    ab = sc["regime1_sparse_pairs"]["A_to_B_iq2"]["by_frac"]
    ba = sc["regime1_sparse_pairs"]["B_to_A_iq2"]["by_frac"]

    ax.plot(fracs, [ab[k]["M3_scaffold_scaled_plus_marg"]["r2_mean"] for k in fkeys], color=AMBER_MID, lw=2.3, marker="o", label="A→B: Frozen Scaffold Gᵢⱼ + αᵢ+βⱼ")
    ax.plot(fracs, [ab[k]["M1_struct_plus_marg"]["r2_mean"] for k in fkeys], color=AMBER_MID, lw=1.6, ls="--", marker="^", alpha=0.8, label="A→B: Dist+Phase + αᵢ+βⱼ")
    ax.plot(fracs, [ba[k]["M4_decomp_struct_pair_marg"]["r2_mean"] for k in fkeys], color=INDIGO_MID, lw=2.3, marker="s", label="B→A: Decomp Scaffold + αᵢ+βⱼ")
    ax.plot(fracs, [ba[k]["M1_struct_plus_marg"]["r2_mean"] for k in fkeys], color=INDIGO_MID, lw=1.6, ls="--", marker="v", alpha=0.8, label="B→A: Dist+Phase + αᵢ+βⱼ")
    ax.plot(fracs, [ab[k]["M0_marg_only"]["r2_mean"] for k in fkeys], color="#8D99AE", lw=1.3, ls=":", label="A→B: Marginals only (αᵢ+βⱼ)")
    ax.axhline(0, color=SLATE_TEXT, lw=0.7)
    ax.set_xticks(fracs); ax.set_xticklabels([f"{p}%" for p in fracs])
    ax.set_xlabel("% of Target-Domain Layer Pairs Observed for Calibration", fontsize=8.6)
    ax.set_ylabel("Out-of-Sample R² on Remaining Unobserved Pairs", fontsize=8.6)
    ax.set_title("Regime 1: Sparse Pair Calibration (Predict 70–95% Hidden Pairs)", fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 2. Regime 2: Temporal Few-Turn Calibration (B_scaf_on_A_turns & A_scaf_on_B_turns)
    ax = axes[0, 1]
    ax.set_facecolor("#FAF9F6")
    r2_ba = sc["regime2_temporal_few_turn"]["B_scaf_on_A_turns"]
    r2_ab = sc["regime2_temporal_few_turn"]["A_scaf_on_B_turns"]
    ks_ba = [2, 3, 5, 8, 12]
    ax.plot(ks_ba, [r2_ba[str(k)]["raw_k_turns_direct"]["r2"] for k in ks_ba], color=SLATE_TEXT, lw=1.7, ls=":", marker="d", label="B→A: Direct k-turn (1,560 params)")
    ax.plot(ks_ba, [r2_ba[str(k)]["M3_scaffold_plus_marg"]["r2"] for k in ks_ba], color=INDIGO_MID, lw=2.3, marker="s", label="B→A: Frozen Scaffold + αᵢ+βⱼ (82 params)")
    ax.plot(ks_ba, [r2_ba[str(k)]["M1_struct_plus_marg"]["r2"] for k in ks_ba], color=INDIGO_MID, lw=1.5, ls="--", marker="v", alpha=0.75, label="B→A: Dist+Phase + αᵢ+βⱼ")
    ax.plot(ks_ba, [r2_ab[str(k)]["M3_scaffold_plus_marg"]["r2"] for k in ks_ba], color=AMBER_MID, lw=2.1, marker="o", label="A→B: Frozen Scaffold + αᵢ+βⱼ (82 params)")
    ax.plot(ks_ba, [r2_ab[str(k)]["M1_struct_plus_marg"]["r2"] for k in ks_ba], color=AMBER_MID, lw=1.5, ls="--", marker="^", alpha=0.75, label="A→B: Dist+Phase + αᵢ+βⱼ")
    ax.set_xticks(ks_ba)
    ax.set_xlabel("Calibration Turns k (Held-Out = All Remaining Future Turns)", fontsize=8.6)
    ax.set_ylabel("Out-of-Sample R² on Full Held-Out Matrix", fontsize=8.6)
    ax.set_title("Regime 2: Temporal Few-Turn Calibration (82 vs. 1,560 Params)", fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.3, frameon=True, facecolor="white", loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 3. Exact Pass 4 Component Breakdown for L18<->L26 vs L19<->L18 (Within-A IQ2)
    ax = axes[1, 0]
    ax.set_facecolor("#FAF9F6")
    # Values directly from inspect_l18_l26.py (AA_iq2)
    labels = ["L18→L26\n(FWD, dL=8)", "L26→L18\n(BWD, dL=8)", "L19→L18\n(BWD, dL=1)", "L18→L19\n(FWD, dL=1)"]
    f_vals   = np.array([+0.1296, +0.1292, +0.1472, +0.1577])
    a_vals   = np.array([+0.0063, +0.0050, -0.0200, +0.0063])
    b_vals   = np.array([+0.0228, +0.0592, +0.0592, -0.0690])
    eps_vals = np.array([+0.1453, +0.1626, -0.1716, -0.0950])
    tot_vals = f_vals + a_vals + b_vals + eps_vals

    x = np.arange(len(labels))
    w = 0.18
    ax.bar(x - 1.5*w, f_vals,   width=w, color="#8D99AE", label="f(ΔL, phase)")
    ax.bar(x - 0.5*w, a_vals,   width=w, color="#E9C46A", label="αᵢ (source FE)")
    ax.bar(x + 0.5*w, b_vals,   width=w, color="#5C80BC", label="βⱼ (target FE)")
    ax.bar(x + 1.5*w, eps_vals, width=w, color=[AMBER_MID, AMBER_MID, INDIGO_HI, INDIGO_MID], label="εᵢⱼ (pure pairwise!)")
    for idx_t, tv in enumerate(tot_vals):
        ax.text(idx_t, max(f_vals[idx_t], eps_vals[idx_t], 0) + 0.015, f"Total S={tv:+.3f}", ha="center", fontsize=7.9, fontweight="bold", color=SLATE_TEXT)
    ax.axhline(0, color=SLATE_TEXT, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Pass 2 Normalized R@16 Decomposition (Within-A IQ2)", fontsize=8.4)
    ax.set_title("What Happened to L18↔L26 (vs. L19↔L18) in Pass 4?", fontsize=9.3, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.6, frameon=True, facecolor="white", loc="lower left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 4. Effective Active Experts (2^H) across alternating P2 vs P3/P0 layers
    ax = axes[1, 1]
    ax.set_facecolor("#FAF9F6")
    ls = ["L03\n(P3)", "L14\n(P2)", "L15\n(P3)", "L18\n(P2)", "L19\n(P3)", "L20\n(P0)", "L26\n(P2)", "L27\n(P3)", "L39\n(P3)"]
    eff_A = [51.3, 91.5, 53.2, 96.8, 45.9, 41.2, 75.3, 48.0, 59.2]
    eff_B = [115.3, 169.2, 86.9, 141.0, 60.3, 75.2, 110.4, 95.4, 135.5]
    is_p2 = [False, True, False, True, False, False, True, False, False]
    xl = np.arange(len(ls))
    w2 = 0.36
    cols_A = [AMBER_MID if p else INDIGO_MID for p in is_p2]
    cols_B = [AMBER_HI if p else INDIGO_LO for p in is_p2]
    ax.bar(xl - w2/2, eff_A, width=w2, color=cols_A, edgecolor=SLATE_TEXT, linewidth=0.4, label="Session A (Prose) — Amber=P2, Indigo=P3/P0")
    ax.bar(xl + w2/2, eff_B, width=w2, color=cols_B, edgecolor=SLATE_TEXT, linewidth=0.4, label="Session B (Tech/Think)")
    ax.set_xticks(xl); ax.set_xticklabels(ls, fontsize=8.0)
    ax.set_ylabel("Effective Active Experts (2ᴴ out of 256)", fontsize=8.5)
    ax.set_title("Why L18↔L26 Couples While L18↛L19: Specialist vs. Bottleneck Layers", fontsize=9.1, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.4, frameon=True, facecolor="white", loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    p6 = f"{OUT_DIR}/panel6_scaffold_and_l18_l26.png"
    plt.savefig(p6, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Append Section 6 to report.html (idempotent)
    rep_path = f"{OUT_DIR}/report.html"
    with open(rep_path) as f:
        html_doc = f.read()
    marker = "<!-- PASS6_SCAFFOLD_SECTION -->"
    if marker in html_doc:
        html_doc = html_doc.split(marker)[0] + "\n</body></html>\n"

    sec6 = f"""{marker}
<h2>6. Transferable Relational Scaffold &amp; L18 ↔ L26 Autopsy</h2>
<div class="note">
<b>Out-of-sample scaffold transfer test:</b> Learn frozen relational scaffold <code>Gᵢⱼ</code> from one domain, estimate only the 80 domain-specific marginals <code>αᵢ^(d) + βⱼ^(d)</code> from a tiny calibration budget on the new domain, and predict strictly held-out relationships. At just <b>5–10% observed pairs</b>, the frozen scaffold jumps unseen-pair R² from <b>0.20–0.28 → 0.71–0.76</b> (<code>A→B</code>) and <b>0.42–0.52 → 0.71–0.79</b> (<code>B→A</code>).
</div>
<img class="panel" src="data:image/png;base64,{b64(p6)}"/>
"""
    html_doc = html_doc.replace("</body></html>", sec6 + "\n</body></html>")
    with open(rep_path, "w") as f:
        f.write(html_doc)
    print(f"[scaffold_render] Rendered {p6} and updated {rep_path}")


if __name__ == "__main__":
    main()
