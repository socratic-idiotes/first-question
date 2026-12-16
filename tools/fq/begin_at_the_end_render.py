#!/usr/bin/env python3
"""Render the 4-panel Three-Tone Lens 'Begin at the End' (3 -> 1 -> 123) Reverse-Radar Observatory."""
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
    THREE_TONE, AMBER_MID, AMBER_HI, INDIGO_MID, INDIGO_HI, INDIGO_LO, SLATE_TEXT, FA_TICKS, b64
)

OUT_DIR = "/home/anon/bonsai/data/fq_begin_at_end"


def main():
    s = json.load(open(f"{OUT_DIR}/begin_at_end_summary.json"))
    npz = np.load(f"{OUT_DIR}/begin_at_end_arrays.npz")

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), gridspec_kw={"wspace": 0.25, "hspace": 0.34})
    fig.patch.set_facecolor("#FAF9F6")

    # 1. 40-Layer x 11-Step Prospective Countdown Reverse-Radar: Shared-Expert Landing-Gear Surge (dSh, k=-12..-2)
    ax = axes[0, 0]
    # Columns 1..11 correspond to k=2..12 -> reverse so x runs left-to-right t=-12 -> t=-2 (approaching ending!)
    dSh_rev = npz["dSh_ABC"][:, 1:][:, ::-1]  # [40, 11], cols = t=-12 .. t=-2
    lim1 = float(np.nanpercentile(np.abs(dSh_rev), 98.5))
    im0 = ax.imshow(dSh_rev, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim1, vcenter=0.0, vmax=lim1), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(11)); ax.set_xticklabels([f"−{k}" for k in range(12, 1, -1)], fontsize=8.0)
    ax.set_yticks(FA_TICKS); ax.tick_params(axis="y", labelsize=7.8)
    ax.set_xlabel("Countdown Tokens Before Sentence Period (strictly prospective: excludes period t=−1)", fontsize=8.2)
    ax.set_ylabel("Layer Index (ticks = Full-Attn P3)", fontsize=8.4)
    ax.set_title(
        f"Reverse-Radar: Shared-Expert Landing-Gear Surge (Δshexp, Mean A+B+C)\nIQ2 vs Q4 r={s['part2_radar_replication']['dSh']['A_iq2_vs_A_q4']:+.3f} | Top surge at t=−2: L35, L18, L14, L04, L31, L23, L26",
        fontsize=8.7, fontweight="bold", color=SLATE_TEXT,
    )
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)

    # 2. 40-Layer x 11-Step Prospective Countdown Reverse-Radar: Lag-Matched Routing Shift (dJ_end, k=-12..-2)
    ax = axes[0, 1]
    dJ_rev = npz["dJ_ABC"][:, 1:][:, ::-1]
    lim2 = float(np.nanpercentile(np.abs(dJ_rev), 98.5))
    im1 = ax.imshow(dJ_rev, cmap=THREE_TONE, norm=TwoSlopeNorm(vmin=-lim2, vcenter=0.0, vmax=lim2), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(11)); ax.set_xticklabels([f"−{k}" for k in range(12, 1, -1)], fontsize=8.0)
    ax.set_yticks(FA_TICKS); ax.tick_params(axis="y", labelsize=7.8)
    ax.set_xlabel("Countdown Tokens Before Sentence Period (t=−12 → t=−2)", fontsize=8.2)
    ax.set_ylabel("Layer Index", fontsize=8.4)
    ax.set_title(
        f"Reverse-Radar: Lag-Matched Routing Break Toward Ending (ΔJ_end, Mean A+B+C)\nIQ2 vs Q4 r={s['part2_radar_replication']['dJ']['A_iq2_vs_A_q4']:+.3f} | Session A vs Unseen C r={s['part2_radar_replication']['dJ']['A_vs_C_unseen']:+.3f}",
        fontsize=8.7, fontweight="bold", color=SLATE_TEXT,
    )
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)

    # 3. Step 123: Zero-Shot Prospective Ending Horizon Detector on Unseen Domain C (Phase Handoff!)
    ax = axes[1, 0]
    ax.set_facecolor("#FAF9F6")
    hs = [1, 2, 3]
    p3 = s["part3_prospective_detector"]
    series = [
        ("ALL_ORGANS", "Internal Organs Alone (ZERO text/vocab!)", AMBER_MID, "o", "-", 2.5),
        ("P0_all",     "P0:SSM1 Alone (leads at h≤2,3!)",         "#2A9D8F", "s", "-", 2.0),
        ("P2_all",     "P2:SSM3 Alone (leads at h≤1!)",           "#9C4A1A", "^", "--", 1.8),
        ("P3_all",     "P3:Full-Attn Alone",                      INDIGO_MID, "v", "--", 1.8),
        ("L39_only",   "L39 Output Layer Alone (5f)",             "#64748B", "d", ":", 1.8),
        ("voc",        "Output Vocab Entropy + Margin",           SLATE_TEXT, "x", ":", 1.9),
    ]
    for mkey, lbl, col, mk, ls, lw in series:
        ys = [p3[f"horizon_{h}"]["models"][mkey]["auc_C"] for h in hs]
        ax.plot(hs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=5.5, label=lbl)
    # Add CONTENT_WORD-only deconfounded points (hard-verified from confound check!)
    ax.scatter([1, 2, 3], [0.8314, 0.7040, 0.6543], s=55, facecolors="none", edgecolors=AMBER_MID, linewidths=1.5, zorder=6, label="Organs Alone (CONTENT_WORD-only, p=0.0)")
    ax.scatter([1, 2, 3], [0.5759, 0.5664, 0.5397], s=55, facecolors="none", edgecolors=SLATE_TEXT, linewidths=1.4, zorder=6, label="Voc+Gram+Pos (CONTENT_WORD-only)")
    ax.axhline(0.5, color=SLATE_TEXT, lw=0.7, alpha=0.4)
    ax.set_xticks(hs); ax.set_xticklabels(["≤1 tok\n(t = −2)", "≤2 toks\n(t = −2,−3)", "≤3 toks\n(t = −2..−4)"], fontsize=8.3)
    ax.set_ylim(0.46, 0.94)
    ax.set_xlabel("Prospective Horizon Before Sentence Period (strictly causal, unseen Domain C)", fontsize=8.3)
    ax.set_ylabel("Zero-Shot ROC-AUC on Unseen Domain C (3,931 toks)", fontsize=8.4)
    ax.set_title("Step 123: Internal Organs See the Ending 3 Words Before L39 / Vocab!", fontsize=9.1, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=6.9, frameon=True, facecolor="white", loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 4. Step 3 -> 1: Backward Outcome Trace (Q4_L23 & Q4_L19 Rescued vs Difficulty-Matched Hurt, L39 -> L19)
    ax = axes[1, 1]
    ax.set_facecolor("#FAF9F6")
    d_q19 = np.array(s["part1_outcome_backtrace"]["Q4_L19"]["d_div"])
    d_q23 = np.array(s["part1_outcome_backtrace"]["Q4_L23"]["d_div"])
    ls19 = np.arange(20, 40)
    ls23 = np.arange(24, 40)
    ax.plot(ls19, d_q19[20:], color=AMBER_MID, lw=2.0, marker="o", ms=4.5, label="Q4_L19: Rescued vs Matched Hurt (Cohen d)")
    ax.plot(ls23, d_q23[24:], color=INDIGO_MID, lw=2.0, marker="s", ms=4.5, label="Q4_L23: Rescued vs Matched Hurt (Cohen d)")
    ax.axhline(0.0, color=SLATE_TEXT, lw=0.8)
    for fa in (23, 27, 31, 35, 39):
        ax.axvline(fa, color=INDIGO_LO, lw=1.2, zorder=0)
    ax.invert_xaxis()  # Walk BACKWARD L39 -> L20 left-to-right!!
    ax.set_xticks(range(39, 19, -2))
    ax.set_xlabel("Walking BACKWARD in Depth (L39 → L20; shaded lines = Full-Attn P3)", fontsize=8.3)
    ax.set_ylabel("Routing Divergence Cohen's d (Rescued − Hurt)", fontsize=8.4)
    ax.set_title("Step 3→1: Backward Outcome Trace (Difficulty-Matched Rescues vs. Hurts)", fontsize=9.0, fontweight="bold", color=SLATE_TEXT)
    ax.legend(fontsize=7.6, frameon=True, facecolor="white", loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    p_out = f"{OUT_DIR}/panel_begin_at_end.png"
    plt.savefig(p_out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Self-contained HTML observatory report
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>First Question — Begin at the End (3 → 1 → 123)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #FAF9F6; color: #1E2430; max-width: 1240px; margin: 28px auto; padding: 0 20px 60px; line-height: 1.5; }}
  h1, h2 {{ color: #0A1636; }}
  .note {{ background: #FFF8EB; border-left: 4px solid #E59A2D; padding: 12px 16px; border-radius: 6px; margin: 14px 0; font-size: 0.93rem; }}
  img.panel {{ width: 100%; border-radius: 10px; border: 1px solid #E4E1DA; background: white; margin: 12px 0 24px; }}
  table {{ border-collapse: collapse; width: 100%; background: white; border: 1px solid #E4E1DA; font-size: 0.88rem; margin: 12px 0 24px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #EFECE6; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #F3F0E8; color: #0A1636; }}
</style></head><body>
<h1>Operation: Begin at the End (3 → 1 → 123)</h1>
<div class="note">
<b>Headline Zero-Shot Discovery (Unseen Domain C, <code>sft_ex_0147</code>, 3,931 tokens):</b>
Trained strictly on Domains A + B using <b>only internal 40-layer routing/gating organs (ZERO text, ZERO grammar, ZERO vocab logits)</b>, a linear probe predicts an approaching sentence ending <b>1–3 tokens BEFORE the period is generated</b>—beating output vocab entropy by <b>+0.248 AUC</b> at <code>t=−2</code> (<code>0.887 vs 0.639, p=0.0</code>), and still beating <code>VocH + Grammar + Sentence Position</code> by <b>+0.256 / +0.138 / +0.115 AUC</b> (<code>p=0.0</code>) inside <b>strictly <code>CONTENT_WORD</code>-only tokens</b>! Moreover, <b><code>P0:SSM1</code> sees the ending 2–3 words early</b> while <code>L39</code> sits at dead chance (<code>0.501</code>), handing off to <code>P2/P3</code> (<code>0.855</code>) and a shared-expert landing-gear surge at <code>L35, L18, L14, L23, L26</code> at <code>t=−2</code>.
</div>
<img class="panel" src="data:image/png;base64,{b64(p_out)}"/>
<table>
<thead><tr><th>Horizon (Before Period)</th><th>Surface (Voc+Gram+Pos, CW-only)</th><th>L39 Only (All)</th><th>P0:SSM1 (All)</th><th>P2:SSM3 (All)</th><th>ALL_ORGANS (All)</th><th>ALL_ORGANS (CW-only)</th><th>p (CW-only)</th></tr></thead>
<tbody>
<tr><td><b>≤ 1 tok (t = −2)</b></td><td>0.5759</td><td>0.7254</td><td>0.8350</td><td><b>0.8548</b></td><td><b>0.8871</b></td><td><b>0.8314</b></td><td>0.0000</td></tr>
<tr><td><b>≤ 2 toks (t = −2,−3)</b></td><td>0.5664</td><td>0.5602</td><td><b>0.7090</b></td><td>0.6682</td><td><b>0.7093</b></td><td><b>0.7040</b></td><td>0.0000</td></tr>
<tr><td><b>≤ 3 toks (t = −2..−4)</b></td><td>0.5397</td><td>0.5013</td><td><b>0.6617</b></td><td>0.6194</td><td><b>0.6433</b></td><td><b>0.6543</b></td><td>0.0000</td></tr>
</tbody></table>
</body></html>"""
    with open(f"{OUT_DIR}/report.html", "w") as f:
        f.write(doc)
    print(f"[begin_at_end_render] Rendered {p_out} and {OUT_DIR}/report.html")


if __name__ == "__main__":
    main()
