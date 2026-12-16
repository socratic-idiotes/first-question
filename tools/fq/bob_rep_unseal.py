#!/usr/bin/env python3
"""Operation: Bob & Bob — Pre-Registered Unsealing & Pass-Mark Adjudication (N=24 Independent Conversations)."""
import json
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/home/anon/bonsai/data/fq_bob_replication_24"
PKT_DIR = f"{OUT_DIR}/packets"
ALL_DETECTORS = ["TRACK_B", "QWEN4_HIDDEN", "NOMIC", "QWEN4_HC_CTX"]

# Pre-registered Pass Marks (from PREREGISTRATION.md — FROZEN!)
PASS_IRR_MIN = 0.70
PASS_SESOI_STANCE = 0.35
PASS_P_ALPHA = 0.05
PASS_MARGIN_OVER_HIDDEN = 0.15


def cohen_kappa(a, b, cats):
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in cats)
    return float((po - pe) / max(1.0 - pe, 1e-12))


def sign_flip_test(diffs, n_perm=100000, seed=20261216):
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_m = (signs * d[None, :]).mean(axis=1)
    p1 = float((np.sum(perm_m >= obs - 1e-12) + 1) / (n_perm + 1))
    p2 = float((np.sum(np.abs(perm_m) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))

    b_idx = rng.integers(0, n, size=(10000, n))
    b_m = d[b_idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(b_m, [2.5, 97.5])

    nz = d[np.abs(d) > 1e-12]
    p_wilc = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 3 else 1.0
    return {
        "n_filled": n,
        "mean_diff": round(obs, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "w_l_t": f"{int(np.sum(d>1e-12))}W-{int(np.sum(d<-1e-12))}L-{int(np.sum(np.abs(d)<=1e-12))}T",
        "p_1sided": round(p1, 5),
        "p_2sided": round(p2, 5),
        "p_wilcoxon_2s": round(p_wilc, 5),
    }


def main():
    sealed = json.load(open(f"{OUT_DIR}/sealed_key_prereg.json"))
    n_shards = sealed["n_shards"]
    b1_all, b2_all = [], []
    for sh in range(1, n_shards + 1):
        b1_all.extend(json.load(open(f"{PKT_DIR}/bob1_ratings_shard{sh}.json")))
        b2_all.extend(json.load(open(f"{PKT_DIR}/bob2_ratings_shard{sh}.json")))
    b1_map = {r["window_id"]: r for r in b1_all}
    b2_map = {r["window_id"]: r for r in b2_all}

    win_by_uid = {}
    for w in sealed["windows"]:
        r1 = b1_map[w["bob1_id"]]
        r2 = b2_map[w["bob2_id"]]
        t1, s1 = int(r1["topic_shift"]), int(r1["stance_shift"])
        t2, s2 = int(r2["topic_shift"]), int(r2["stance_shift"])
        tm, sm = 0.5 * (t1 + t2), 0.5 * (s1 + s2)
        win_by_uid[w["uid"]] = {
            **w,
            "b1_topic": t1, "b1_stance": s1, "b1_type": r1["primary_type"], "b1_rat": r1["rationale"],
            "b2_topic": t2, "b2_stance": s2, "b2_type": r2["primary_type"], "b2_rat": r2["rationale"],
            "topic_mean": tm, "stance_mean": sm, "stance_minus_topic": round(sm - tm, 4),
        }

    # 1. Inter-rater reliability across the full deduplicated blind union
    ws = list(win_by_uid.values())
    b1_t = [x["b1_topic"] for x in ws];  b2_t = [x["b2_topic"] for x in ws]
    b1_s = [x["b1_stance"] for x in ws]; b2_s = [x["b2_stance"] for x in ws]
    irr = {
        "n_unique_windows": len(ws),
        "stance_pearson_r": round(float(np.corrcoef(b1_s, b2_s)[0, 1]), 4),
        "stance_spearman_r": round(float(stats.spearmanr(b1_s, b2_s).statistic), 4),
        "topic_pearson_r": round(float(np.corrcoef(b1_t, b2_t)[0, 1]), 4),
        "topic_spearman_r": round(float(stats.spearmanr(b1_t, b2_t).statistic), 4),
        "primary_type_exact_agree": round(sum(1 for x in ws if x["b1_type"] == x["b2_type"]) / len(ws), 4),
        "primary_type_kappa": round(cohen_kappa([x["b1_type"] for x in ws], [x["b2_type"] for x in ws], ["NONE", "TOPIC", "STANCE", "BOTH"]), 4),
    }

    # 2. Primary Test & Matched Baselines (EXACT SAME RULE: High - Low per filled conversation!)
    man = sealed["selection_manifest"]
    cids = sorted(man.keys())

    # Random baseline mean across 24 conversations
    rand_st = [win_by_uid[man[c]["RANDOM_uid"]]["stance_mean"] for c in cids]
    rand_tp = [win_by_uid[man[c]["RANDOM_uid"]]["topic_mean"]  for c in cids]

    det_results = {}
    per_convo_diffs = {det: {} for det in ALL_DETECTORS}

    for det in ALL_DETECTORS:
        st_diffs, tp_diffs, stm_diffs, b1_diffs, b2_diffs = [], [], [], [], []
        hi_st, lo_st, hi_tp, lo_tp = [], [], [], []
        for c in cids:
            info = man[c][det]
            if not info["filled"]:
                continue
            wh = win_by_uid[info["high_uid"]]
            wl = win_by_uid[info["low_uid"]]
            ds = wh["stance_mean"] - wl["stance_mean"]
            dt = wh["topic_mean"]  - wl["topic_mean"]
            dst = wh["stance_minus_topic"] - wl["stance_minus_topic"]
            per_convo_diffs[det][c] = ds
            st_diffs.append(ds); tp_diffs.append(dt); stm_diffs.append(dst)
            b1_diffs.append(wh["b1_stance"] - wl["b1_stance"])
            b2_diffs.append(wh["b2_stance"] - wl["b2_stance"])
            hi_st.append(wh["stance_mean"]); lo_st.append(wl["stance_mean"])
            hi_tp.append(wh["topic_mean"]);  lo_tp.append(wl["topic_mean"])

        det_results[det] = {
            "n_filled": len(st_diffs),
            "n_unfilled": 24 - len(st_diffs),
            "high_mean_stance": round(float(np.mean(hi_st)), 4),
            "low_mean_stance":  round(float(np.mean(lo_st)), 4),
            "high_mean_topic":  round(float(np.mean(hi_tp)), 4),
            "low_mean_topic":   round(float(np.mean(lo_tp)), 4),
            "primary_stance_high_minus_low": sign_flip_test(st_diffs),
            "secondary_topic_high_minus_low": sign_flip_test(tp_diffs),
            "secondary_ST_high_minus_low": sign_flip_test(stm_diffs),
            "bob1_mean_stance_diff": round(float(np.mean(b1_diffs)), 4),
            "bob2_mean_stance_diff": round(float(np.mean(b2_diffs)), 4),
        }

    # 3. Head-to-head paired margin: TRACK_B vs QWEN4_HIDDEN, TRACK_B vs NOMIC, TRACK_B vs QWEN4_HC_CTX
    margins = {}
    for rival in ["QWEN4_HIDDEN", "NOMIC", "QWEN4_HC_CTX"]:
        shared = [c for c in cids if c in per_convo_diffs["TRACK_B"] and c in per_convo_diffs[rival]]
        md = [per_convo_diffs["TRACK_B"][c] - per_convo_diffs[rival][c] for c in shared]
        margins[f"TRACK_B_minus_{rival}"] = sign_flip_test(md)

    # 4. Pre-registered Pass-Mark Adjudication (NO post-hoc spin!)
    tb = det_results["TRACK_B"]
    tb_p = tb["primary_stance_high_minus_low"]
    m_hid = margins["TRACK_B_minus_QWEN4_HIDDEN"]

    checks = {
        "irr_ge_0.70":             irr["stance_pearson_r"] >= PASS_IRR_MIN,
        "sesoi_diff_ge_0.35":      tb_p["mean_diff"] >= PASS_SESOI_STANCE,
        "signflip_p2s_lt_0.05":    tb_p["p_2sided"] < PASS_P_ALPHA,
        "both_bobs_positive":      (tb["bob1_mean_stance_diff"] > 0 and tb["bob2_mean_stance_diff"] > 0),
        "margin_over_q4hidden_ge_0.15": m_hid["mean_diff"] >= PASS_MARGIN_OVER_HIDDEN,
    }
    primary_pass = checks["irr_ge_0.70"] and checks["sesoi_diff_ge_0.35"] and checks["signflip_p2s_lt_0.05"] and checks["both_bobs_positive"]
    if primary_pass and checks["margin_over_q4hidden_ge_0.15"]:
        final_verdict = "PASS_ROUTING_INSTRUMENT_EARNED"
    elif primary_pass:
        final_verdict = "PARTIAL_QWEN4_WORKS_BUT_AVERAGED_HIDDEN_MATCHES_IT"
    else:
        final_verdict = "FAIL_NULL_OR_UNDER_SESOI"

    out = {
        "final_verdict": final_verdict,
        "pass_mark_checks": checks,
        "inter_rater_reliability": irr,
        "random_baseline": {
            "n_convos": len(rand_st),
            "mean_stance": round(float(np.mean(rand_st)), 4),
            "mean_topic": round(float(np.mean(rand_tp)), 4),
        },
        "detectors": det_results,
        "head_to_head_margins": margins,
        "per_convo_stance_diffs": per_convo_diffs,
        "windows": ws,
    }
    with open(f"{OUT_DIR}/prereg_verdict.json", "w") as f:
        json.dump(out, f, indent=2)

    print("================ PRE-REGISTERED REPLICATION (N=24 UNSEEN CONVOS): IRR ================")
    for k, v in irr.items():
        print(f"  {k:28s}: {v}")
    print(f"  Random baseline (24 convos) : Stance={out['random_baseline']['mean_stance']:.3f} | Topic={out['random_baseline']['mean_topic']:.3f}")

    print("\n================ IDENTICAL PRIMARY TEST: mean Stance(High) - mean Stance(Low) ================")
    for det in ALL_DETECTORS:
        r = det_results[det]
        ps = r["primary_stance_high_minus_low"]
        pt = r["secondary_topic_high_minus_low"]
        print(f"  {det:14s} (filled={r['n_filled']:2d}/24) | High={r['high_mean_stance']:.2f} Low={r['low_mean_stance']:.2f} | ΔStance={ps['mean_diff']:+.3f} CI={ps['ci95']} {ps['w_l_t']:11s} p_2s={ps['p_2sided']:.5f} (B1={r['bob1_mean_stance_diff']:+.2f}, B2={r['bob2_mean_stance_diff']:+.2f}) | ΔTopic={pt['mean_diff']:+.3f} (p={pt['p_2sided']:.4f})")

    print("\n================ HEAD-TO-HEAD MARGINS (PAIRED ACROSS SHARED FILLED CONVERSATIONS) ================")
    for k, v in margins.items():
        print(f"  {k:28s} (N={v['n_filled']:2d}): margin={v['mean_diff']:+.3f} CI={v['ci95']} {v['w_l_t']:11s} p_2s={v['p_2sided']:.5f}")

    print("\n================ PRE-REGISTERED PASS-MARK ADJUDICATION ================")
    for k, v in checks.items():
        print(f"  {k:34s}: {'PASS' if v else 'FAIL'}")
    print(f"  >>> FINAL PRE-REGISTERED VERDICT: {final_verdict} <<<")

    # Render clean 3-panel adjudication figure
    plt.rcParams.update({
        "figure.facecolor": "#0B0F17", "axes.facecolor": "#121826",
        "axes.edgecolor": "#2A3447", "axes.labelcolor": "#E5E9F0",
        "text.color": "#E5E9F0", "xtick.color": "#A3B1C6", "ytick.color": "#A3B1C6",
        "grid.color": "#1E2638", "font.size": 9.2,
    })
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.5), gridspec_kw={"width_ratios": [1.1, 1.1, 1.2]})
    fig.suptitle(
        f"Operation: Bob & Bob Pre-Registered Replication (N=24 Unseen Conversations, {len(ws)} Blind Windows) — Verdict: {final_verdict}",
        fontsize=11.4, fontweight="bold", color="#F8FAFC", y=0.97
    )

    # Panel A: Primary Test (ΔStance High − Low ± 95% CI) vs Pass Marks
    ax = axes[0]
    dets_plot = ["TRACK_B", "QWEN4_HIDDEN", "QWEN4_HC_CTX", "NOMIC"]
    dlabels = ["Track B\n(P3 Routing)", "Qwen4 Hidden\n(2048-d Mean)", "Qwen4 HC\n(40L Ctx)", "nomic\n(768-d Surf)"]
    means = [det_results[d]["primary_stance_high_minus_low"]["mean_diff"] for d in dets_plot]
    lo_e  = [means[i] - det_results[d]["primary_stance_high_minus_low"]["ci95"][0] for i, d in enumerate(dets_plot)]
    hi_e  = [det_results[d]["primary_stance_high_minus_low"]["ci95"][1] - means[i] for i, d in enumerate(dets_plot)]
    cols  = ["#10B981", "#F59E0B", "#818CF8", "#38BDF8"]
    x = np.arange(len(dets_plot))
    ax.bar(x, means, yerr=[lo_e, hi_e], capsize=5, width=0.55, color=cols, edgecolor="#0B0F17", ecolor="#E2E8F0")
    ax.axhline(0, color="#94A3B8", lw=1.0)
    ax.axhline(PASS_SESOI_STANCE, color="#FACC15", ls="--", lw=1.3, label=f"Pre-reg SESOI (+{PASS_SESOI_STANCE:.2f})")
    for i, d in enumerate(dets_plot):
        p2 = det_results[d]["primary_stance_high_minus_low"]["p_2sided"]
        y_txt = means[i] + hi_e[i] + 0.06 if means[i] >= 0 else means[i] - lo_e[i] - 0.14
        ax.text(i, y_txt, f"{means[i]:+.2f}\n(p={p2:.3f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#F8FAFC")
    ax.set_xticks(x)
    ax.set_xticklabels(dlabels, fontsize=8.0)
    ax.set_ylabel("Paired Δ Stance (High − Low) ± 95% CI")
    ax.set_title("A. Primary Test Across All Detectors", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.6)
    ax.grid(axis="y", alpha=0.35)

    # Panel B: Specificity — ΔStance vs ΔTopic (High − Low) for each detector
    ax = axes[1]
    t_means = [det_results[d]["secondary_topic_high_minus_low"]["mean_diff"] for d in dets_plot]
    w = 0.35
    ax.bar(x - w/2, means, width=w, color="#10B981", label="Δ Stance (High − Low)", edgecolor="#0B0F17")
    ax.bar(x + w/2, t_means, width=w, color="#38BDF8", label="Δ Topic (High − Low)", edgecolor="#0B0F17")
    ax.axhline(0, color="#94A3B8", lw=1.0)
    for i, (sm, tm) in enumerate(zip(means, t_means)):
        ax.text(i - w/2, sm + (0.04 if sm >= 0 else -0.10), f"{sm:+.2f}", ha="center", fontsize=7.6, color="#A7F3D0", fontweight="bold")
        ax.text(i + w/2, tm + (0.04 if tm >= 0 else -0.10), f"{tm:+.2f}", ha="center", fontsize=7.6, color="#BAE6FD", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(dlabels, fontsize=8.0)
    ax.set_ylabel("Mean Paired Difference (High − Low)")
    ax.set_title("B. Specificity: Stance vs. Topic Sensitivity", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.6)
    ax.grid(axis="y", alpha=0.35)

    # Panel C: Per-Conversation Paired Waterfall for Track B (High − Low)
    ax = axes[2]
    tb_vals = [per_convo_diffs["TRACK_B"][c] for c in cids if c in per_convo_diffs["TRACK_B"]]
    tb_ord = sorted(tb_vals, reverse=True)
    bcols = ["#10B981" if v > 0 else ("#F43F5E" if v < 0 else "#64748B") for v in tb_ord]
    ax.bar(np.arange(len(tb_ord)), tb_ord, color=bcols, edgecolor="#0B0F17", width=0.78)
    ax.axhline(0, color="#94A3B8", lw=1.0)
    ax.axhline(tb_p["mean_diff"], color="#FACC15", ls="--", lw=1.4, label=f"Mean={tb_p['mean_diff']:+.2f} ({tb_p['w_l_t']})")
    ax.set_xlabel(f"Filled Unseen Conversations (N={len(tb_ord)}/24 independent units)")
    ax.set_ylabel("Track B Stance(High) − Stance(Low)")
    ax.set_title("C. Conversation-Unit Replication Waterfall", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.8)
    ax.grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    out_png = f"{OUT_DIR}/panel_prereg_replication_24.png"
    plt.savefig(out_png, dpi=165)
    print(f"\n[render] Saved Pre-Registered Replication panel -> {out_png}")


if __name__ == "__main__":
    main()
