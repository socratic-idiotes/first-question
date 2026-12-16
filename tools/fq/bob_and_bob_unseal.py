#!/usr/bin/env python3
"""Operation: Bob & Bob — Unseal Key, Inter-Rater Reliability, Permutation Tests & Verdict Panel."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/home/anon/bonsai/data/fq_exp0_janus/bob_and_bob"
BUCKETS = ["HIGH_DISAGREE_TRACK_B", "HIGH_NOMIC_ONLY", "RANDOM_CTRL", "LOW_NOVELTY_CTRL"]


def spearman_r(x, y):
    def rank(a):
        a = np.asarray(a, dtype=np.float64)
        order = np.argsort(a)
        ranks = np.empty_like(a)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                j += 1
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return ranks
    rx, ry = rank(x), rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def cohen_kappa(a, b, cats):
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in cats)
    return float((po - pe) / max(1.0 - pe, 1e-12))


def perm_diff_p(x_a, x_b, n_perm=10000, seed=42):
    """Two-sided AND one-sided (A > B) exact Monte Carlo permutation test on mean difference."""
    rng = np.random.default_rng(seed)
    a = np.asarray(x_a, dtype=np.float64)
    b = np.asarray(x_b, dtype=np.float64)
    obs = float(a.mean() - b.mean())
    comb = np.concatenate([a, b])
    na = len(a)
    ge_one = 0
    ge_two = 0
    for _ in range(n_perm):
        rng.shuffle(comb)
        d = float(comb[:na].mean() - comb[na:].mean())
        if d >= obs - 1e-12:
            ge_one += 1
        if abs(d) >= abs(obs) - 1e-12:
            ge_two += 1
    return {
        "diff": round(obs, 4),
        "p_one_sided": round((ge_one + 1) / (n_perm + 1), 4),
        "p_two_sided": round((ge_two + 1) / (n_perm + 1), 4),
    }


def partial_corr(x, y, Z):
    """Pearson partial correlation of x and y controlling for covariate matrix Z."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    A = np.column_stack([np.ones(len(x)), Z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    key = json.load(open(f"{OUT_DIR}/sealed_key.json"))
    b1_raw = json.load(open(f"{OUT_DIR}/bob1_ratings.json"))
    b2_raw = json.load(open(f"{OUT_DIR}/bob2_ratings.json"))
    b1_map = {r["window_id"]: r for r in b1_raw}
    b2_map = {r["window_id"]: r for r in b2_raw}

    merged = []
    for k in key:
        r1 = b1_map[k["bob1_id"]]
        r2 = b2_map[k["bob2_id"]]
        t1, s1 = int(r1["topic_shift"]), int(r1["stance_shift"])
        t2, s2 = int(r2["topic_shift"]), int(r2["stance_shift"])
        tm = 0.5 * (t1 + t2)
        sm = 0.5 * (s1 + s2)
        merged.append({
            **k,
            "b1_topic": t1, "b1_stance": s1, "b1_type": r1["primary_type"], "b1_rat": r1["rationale"],
            "b2_topic": t2, "b2_stance": s2, "b2_type": r2["primary_type"], "b2_rat": r2["rationale"],
            "topic_mean": tm,
            "stance_mean": sm,
            "stance_minus_topic": round(sm - tm, 3),
            "both_called_stance": (r1["primary_type"] == "STANCE" and r2["primary_type"] == "STANCE"),
            "any_called_stance": (r1["primary_type"] == "STANCE" or r2["primary_type"] == "STANCE"),
            "any_called_topic": (r1["primary_type"] == "TOPIC" or r2["primary_type"] == "TOPIC"),
        })

    # 1. Inter-rater reliability (BEFORE interpreting buckets!)
    irr = {
        "n_windows": len(merged),
        "topic_pearson_r": round(float(np.corrcoef([m["b1_topic"] for m in merged], [m["b2_topic"] for m in merged])[0, 1]), 4),
        "topic_spearman_r": round(spearman_r([m["b1_topic"] for m in merged], [m["b2_topic"] for m in merged]), 4),
        "stance_pearson_r": round(float(np.corrcoef([m["b1_stance"] for m in merged], [m["b2_stance"] for m in merged])[0, 1]), 4),
        "stance_spearman_r": round(spearman_r([m["b1_stance"] for m in merged], [m["b2_stance"] for m in merged]), 4),
        "stance_minus_topic_r": round(float(np.corrcoef([m["b1_stance"] - m["b1_topic"] for m in merged],
                                                        [m["b2_stance"] - m["b2_topic"] for m in merged])[0, 1]), 4),
        "primary_type_exact_agree": round(sum(1 for m in merged if m["b1_type"] == m["b2_type"]) / len(merged), 4),
        "primary_type_kappa": round(cohen_kappa([m["b1_type"] for m in merged], [m["b2_type"] for m in merged], ["NONE", "TOPIC", "STANCE", "BOTH"]), 4),
    }

    # 2. Bucket summary
    bucket_stats = {}
    for b in BUCKETS:
        sub = [m for m in merged if m["bucket"] == b]
        bucket_stats[b] = {
            "n": len(sub),
            "mean_topic": round(float(np.mean([m["topic_mean"] for m in sub])), 3),
            "mean_stance": round(float(np.mean([m["stance_mean"] for m in sub])), 3),
            "mean_stance_minus_topic": round(float(np.mean([m["stance_minus_topic"] for m in sub])), 3),
            "n_stance_votes_of_12": sum(int(m["b1_type"] == "STANCE") + int(m["b2_type"] == "STANCE") for m in sub),
            "n_topic_votes_of_12": sum(int(m["b1_type"] == "TOPIC") + int(m["b2_type"] == "TOPIC") for m in sub),
            "n_none_votes_of_12": sum(int(m["b1_type"] == "NONE") + int(m["b2_type"] == "NONE") for m in sub),
            "n_both_votes_of_12": sum(int(m["b1_type"] == "BOTH") + int(m["b2_type"] == "BOTH") for m in sub),
            "b1_mean_stance": round(float(np.mean([m["b1_stance"] for m in sub])), 3),
            "b2_mean_stance": round(float(np.mean([m["b2_stance"] for m in sub])), 3),
            "b1_mean_topic": round(float(np.mean([m["b1_topic"] for m in sub])), 3),
            "b2_mean_topic": round(float(np.mean([m["b2_topic"] for m in sub])), 3),
        }

    # 3. Pre-registered permutation contrasts
    def bvals(b, col):
        return [m[col] for m in merged if m["bucket"] == b]

    contrasts = {
        "stance_TrackB_vs_NomicOnly": perm_diff_p(bvals("HIGH_DISAGREE_TRACK_B", "stance_mean"), bvals("HIGH_NOMIC_ONLY", "stance_mean")),
        "stance_TrackB_vs_LowCtrl":   perm_diff_p(bvals("HIGH_DISAGREE_TRACK_B", "stance_mean"), bvals("LOW_NOVELTY_CTRL", "stance_mean")),
        "stance_TrackB_vs_RandCtrl":  perm_diff_p(bvals("HIGH_DISAGREE_TRACK_B", "stance_mean"), bvals("RANDOM_CTRL", "stance_mean")),
        "stance_TrackB_vs_AllOther":  perm_diff_p(bvals("HIGH_DISAGREE_TRACK_B", "stance_mean"), [m["stance_mean"] for m in merged if m["bucket"] != "HIGH_DISAGREE_TRACK_B"]),
        "diff_ST_TrackB_vs_NomicOnly": perm_diff_p(bvals("HIGH_DISAGREE_TRACK_B", "stance_minus_topic"), bvals("HIGH_NOMIC_ONLY", "stance_minus_topic")),
        "diff_ST_TrackB_vs_LowCtrl":   perm_diff_p(bvals("HIGH_DISAGREE_TRACK_B", "stance_minus_topic"), bvals("LOW_NOVELTY_CTRL", "stance_minus_topic")),
        "diff_ST_TrackB_vs_AllOther":  perm_diff_p(bvals("HIGH_DISAGREE_TRACK_B", "stance_minus_topic"), [m["stance_minus_topic"] for m in merged if m["bucket"] != "HIGH_DISAGREE_TRACK_B"]),
        "topic_NomicOnly_vs_TrackB":   perm_diff_p(bvals("HIGH_NOMIC_ONLY", "topic_mean"), bvals("HIGH_DISAGREE_TRACK_B", "topic_mean")),
        "topic_NomicOnly_vs_LowCtrl":  perm_diff_p(bvals("HIGH_NOMIC_ONLY", "topic_mean"), bvals("LOW_NOVELTY_CTRL", "topic_mean")),
    }

    # 4. Continuous correlations & partial correlations across all 24 windows!
    zs = np.array([m["z_surf_jump"] for m in merged])
    zA = np.array([m["z_jump_A"] for m in merged])
    zB = np.array([m["z_jump_B"] for m in merged])
    zL = np.array([m["z_vel_l19"] for m in merged])
    zE = np.array([m["z_excess_B_over_surf"] for m in merged])
    nt = np.array([m["n_tok"] for m in merged], dtype=np.float64)
    yt = np.array([m["topic_mean"] for m in merged])
    ys = np.array([m["stance_mean"] for m in merged])
    yd = np.array([m["stance_minus_topic"] for m in merged])

    cont = {
        "r_zB_vs_stance": round(float(np.corrcoef(zB, ys)[0, 1]), 4),
        "r_zB_vs_topic":  round(float(np.corrcoef(zB, yt)[0, 1]), 4),
        "r_zSurf_vs_stance": round(float(np.corrcoef(zs, ys)[0, 1]), 4),
        "r_zSurf_vs_topic":  round(float(np.corrcoef(zs, yt)[0, 1]), 4),
        "r_zA_vs_stance": round(float(np.corrcoef(zA, ys)[0, 1]), 4),
        "r_zL19_vs_stance": round(float(np.corrcoef(zL, ys)[0, 1]), 4),
        "r_zExcessB_vs_stance": round(float(np.corrcoef(zE, ys)[0, 1]), 4),
        "r_zExcessB_vs_stance_minus_topic": round(float(np.corrcoef(zE, yd)[0, 1]), 4),
        "partial_r_zB_vs_stance_ctrl_surf_topic_len": round(partial_corr(zB, ys, np.column_stack([zs, yt, nt])), 4),
        "partial_r_zSurf_vs_topic_ctrl_zB_stance_len": round(partial_corr(zs, yt, np.column_stack([zB, ys, nt])), 4),
        "partial_r_zExcessB_vs_ST_ctrl_len": round(partial_corr(zE, yd, np.column_stack([nt])), 4),
    }

    res = {
        "inter_rater_reliability": irr,
        "bucket_stats": bucket_stats,
        "permutation_contrasts": contrasts,
        "continuous_correlations": cont,
        "windows": merged,
    }
    with open(f"{OUT_DIR}/bob_and_bob_verdict.json", "w") as f:
        json.dump(res, f, indent=2)

    print("================ OPERATION: BOB & BOB — INTER-RATER RELIABILITY ================")
    for k, v in irr.items():
        print(f"  {k:30s}: {v}")
    print("\n================ UNSEALED 4-BUCKET BLIND SCORES (N=6 WINDOWS/BUCKET, 12 VOTES/BUCKET) ================")
    for b in BUCKETS:
        s = bucket_stats[b]
        print(f"  {b:22s} | Stance={s['mean_stance']:.2f} (B1={s['b1_mean_stance']:.2f}, B2={s['b2_mean_stance']:.2f}) | Topic={s['mean_topic']:.2f} | S-T={s['mean_stance_minus_topic']:+.2f} | votes[STANCE={s['n_stance_votes_of_12']:2d}, TOPIC={s['n_topic_votes_of_12']:2d}, BOTH={s['n_both_votes_of_12']:2d}, NONE={s['n_none_votes_of_12']:2d}]")
    print("\n================ PRE-REGISTERED PERMUTATION TESTS (10,000 SHUFFLES) ================")
    for k, v in contrasts.items():
        print(f"  {k:32s}: diff={v['diff']:+.3f} | p_1sided={v['p_one_sided']:.4f} | p_2sided={v['p_two_sided']:.4f}")
    print("\n================ CONTINUOUS & PARTIAL CORRELATIONS (N=24 WINDOWS) ================")
    for k, v in cont.items():
        print(f"  {k:46s}: r = {v:+.4f}")

    # Render clean 3-panel Operation Bob & Bob verdict figure
    plt.rcParams.update({
        "figure.facecolor": "#0B0F17", "axes.facecolor": "#121826",
        "axes.edgecolor": "#2A3447", "axes.labelcolor": "#E5E9F0",
        "text.color": "#E5E9F0", "xtick.color": "#A3B1C6", "ytick.color": "#A3B1C6",
        "grid.color": "#1E2638", "font.size": 9.2,
    })
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.05, 1.15]})
    fig.suptitle(
        f"Operation: Bob & Bob — Double-Blind Discourse Evaluation (24 Windows, 2 Independent Evaluators, κ={irr['primary_type_kappa']:.2f}, Stance r={irr['stance_pearson_r']:.2f})",
        fontsize=11.6, fontweight="bold", color="#F8FAFC", y=0.97
    )

    # Panel A: Mean Blind Stance vs Topic Shift by Bucket
    ax = axes[0]
    labels = ["Track B Spike\n(Low nomic)", "nomic Spike\n(Low Track B)", "Random\nControl", "Low-Novelty\nControl"]
    st_m = [bucket_stats[b]["mean_stance"] for b in BUCKETS]
    tp_m = [bucket_stats[b]["mean_topic"] for b in BUCKETS]
    x = np.arange(len(BUCKETS))
    w = 0.34
    ax.bar(x - w/2, st_m, width=w, color="#10B981", label="Blind Stance Shift (0–3)\n[Perspective / Strategy / Framing]", edgecolor="#0B0F17")
    ax.bar(x + w/2, tp_m, width=w, color="#38BDF8", label="Blind Topic Shift (0–3)\n[Subject Matter]", edgecolor="#0B0F17")
    for i, (sv, tv) in enumerate(zip(st_m, tp_m)):
        ax.text(i - w/2, sv + 0.06, f"{sv:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#A7F3D0")
        ax.text(i + w/2, tv + 0.06, f"{tv:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#BAE6FD")
    ax.set_ylim(0, 3.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Mean Blind Evaluator Score (0–3)")
    ax.set_title("A. Blind Stance vs. Topic Shift by Bucket", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.3)
    ax.grid(axis="y", alpha=0.35)

    # Panel B: Blind Primary-Type Vote Breakdown (12 votes per bucket = 6 windows x 2 Bobs)
    ax = axes[1]
    v_st = np.array([bucket_stats[b]["n_stance_votes_of_12"] for b in BUCKETS])
    v_bt = np.array([bucket_stats[b]["n_both_votes_of_12"] for b in BUCKETS])
    v_tp = np.array([bucket_stats[b]["n_topic_votes_of_12"] for b in BUCKETS])
    v_no = np.array([bucket_stats[b]["n_none_votes_of_12"] for b in BUCKETS])
    ax.bar(x, v_st, width=0.52, color="#10B981", label="STANCE", edgecolor="#0B0F17")
    ax.bar(x, v_bt, bottom=v_st, width=0.52, color="#F59E0B", label="BOTH", edgecolor="#0B0F17")
    ax.bar(x, v_tp, bottom=v_st + v_bt, width=0.52, color="#38BDF8", label="TOPIC", edgecolor="#0B0F17")
    ax.bar(x, v_no, bottom=v_st + v_bt + v_tp, width=0.52, color="#475569", label="NONE", edgecolor="#0B0F17")
    ax.set_ylim(0, 14.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Blind Votes (out of 12 per bucket)")
    ax.set_title("B. Categorical Vote Distribution (Bob-1 + Bob-2)", fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=4, frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.2)
    ax.grid(axis="y", alpha=0.35)

    # Panel C: Continuous Scatter — (z_TrackB - z_nomic) vs Blind (Stance - Topic)
    ax = axes[2]
    bcols = {"HIGH_DISAGREE_TRACK_B": "#10B981", "HIGH_NOMIC_ONLY": "#38BDF8", "RANDOM_CTRL": "#F59E0B", "LOW_NOVELTY_CTRL": "#94A3B8"}
    for b in BUCKETS:
        sub = [m for m in merged if m["bucket"] == b]
        ax.scatter([m["z_excess_B_over_surf"] for m in sub], [m["stance_minus_topic"] for m in sub],
                   s=64, color=bcols[b], edgecolor="#F8FAFC", lw=0.7, label=b.replace("_", " "))
    # Fit regression line
    slope, intercept = np.polyfit(zE, yd, 1)
    xs_line = np.linspace(zE.min() - 0.2, zE.max() + 0.2, 50)
    ax.plot(xs_line, slope * xs_line + intercept, "--", color="#F8FAFC", lw=1.2, alpha=0.7)
    ax.axhline(0, color="#475569", ls=":", lw=1.0)
    ax.axvline(0, color="#475569", ls=":", lw=1.0)
    ax.set_xlabel("Internal Excess: z(Track B) − z(nomic)")
    ax.set_ylabel("Blind Human-Style Score: Stance − Topic")
    ax.set_title(f"C. Continuous Disagreement (r={cont['r_zExcessB_vs_stance_minus_topic']:+.2f}, ctrl len={cont['partial_r_zExcessB_vs_ST_ctrl_len']:+.2f})", fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=6.9)
    ax.grid(alpha=0.35)

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    out_png = f"{OUT_DIR}/panel_bob_and_bob.png"
    plt.savefig(out_png, dpi=165)
    print(f"\n[render] Saved Operation Bob & Bob verdict panel -> {out_png}")


if __name__ == "__main__":
    main()
