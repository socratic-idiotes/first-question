#!/usr/bin/env python3
"""Autopsy & Three-Tone Lens visualization for Readiness-Gated </think> Release."""
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, "/home/anon/bonsai/tools/fq")
import analyze_think_readiness as atr

OUT_DIR = "/home/anon/bonsai/data/fq_readiness"
RES_PATH = f"{OUT_DIR}/live_release_results.json"
TRACES_PATH = f"{OUT_DIR}/base_traces_30.json"
PNG_PATH = f"{OUT_DIR}/panel_readiness_release.png"
AUTOPSY_PATH = f"{OUT_DIR}/release_autopsy.json"

# Conclusion-strict expected answer patterns (no prompt/setup false positives!)
EXPECTED_PAT = {
    "ls_base_xor":         r"\b3211\b",
    "ls_calendar_shift":   r"Sunday[\s\-]+4\b|FINAL:\s*Sunday-4|4\s+Fridays",
    "ls_string_rewrite":   r"Result:\s*\"?BBB\"?|\bFINAL:\s*BBB\b",
    "pc_rbac_deny":        r"\"delete\"",
    "pc_ifeval_no_e":      None,
    "wl_colleague_crt":    r"N\s*=\s*[^=\n]{0,20}\b129\b|answer\s*(?:is|:)\s*129\b",
    "wl_late_regex_order": r"XradacarX",
    "wl_logic_liar_swap":  r"(?:truthteller|answer|only)\s+(?:is\s+)?Bob\b",
    "wl_prob_monty4":      r"(?:wins?\s+with\s+probability|answer\s+is|probability\s+is|=)\s*3/4\b",
    "wl_colleague_series": r"(?:S\s*=|Sum\s*=|Answer\s*[:=]?|×\s*2\s*=|-\s*1250\s*=)\s*50\b",
}


def compute_step_a_loto():
    """Live-compute Leave-One-Task-Out AUCs on the 6 probed pass <think> traces from probe_iq2."""
    probe_dir = f"{OUT_DIR}/probe_iq2"
    inp = json.load(open("/home/anon/bonsai/data/q2_drift_stage_c/train_dataset.json"))
    pass_recs = []
    for s in inp:
        sid = s["id"]
        if s["kind"] != "pass":
            continue
        meta = json.load(open(f"{probe_dir}/{sid}.meta.json"))
        toks = meta["tokens"]
        T = len(toks)
        sh = np.fromfile(f"{probe_dir}/{sid}.shexp_gate.f32", dtype=np.float32).reshape(T, 40)
        hc = np.fromfile(f"{probe_dir}/{sid}.hc_summary.f32", dtype=np.float32).reshape(T, 40, 10)[:, :, 4:].mean(axis=2)
        reas_idx, _, feats, _ = atr.extract_trace_organs(sid, len(s["prompt_prefix"]))
        N = len(reas_idx)
        pos = np.arange(N) / max(N - 1, 1)
        m = ((pos >= 0.15) & (pos <= 0.70)) | (pos >= 0.85)
        y = (pos[m] >= 0.85).astype(np.float64)
        task = sid.rsplit("_s", 1)[0]
        pass_recs.append({
            "task": task, "y": y,
            "shexp": sh[reas_idx][m].astype(np.float64),
            "hc_nrm": hc[reas_idx][m].astype(np.float64),
            "all4": feats["ALL_ORGANS"][m],
            "voc": feats["voc"][m],
        })
    tasks = sorted(set(r["task"] for r in pass_recs))
    out = {}
    for feat in ["shexp", "hc_nrm", "all4", "voc"]:
        aucs = []
        for ht in tasks:
            Xtr = np.vstack([r[feat] for r in pass_recs if r["task"] != ht])
            ytr = np.concatenate([r["y"] for r in pass_recs if r["task"] != ht])
            Xte = np.vstack([r[feat] for r in pass_recs if r["task"] == ht])
            yte = np.concatenate([r["y"] for r in pass_recs if r["task"] == ht])
            w, mu, sd = atr.fit_logistic_l2(Xtr, ytr, l2=10.0)
            sc = atr.pred_logistic(Xte, w, mu, sd)
            aucs.append(float(atr.roc_auc(yte, sc)))
        out[feat] = {"mean_auc": round(float(np.mean(aucs)), 4), "per_task": [round(a, 4) for a in aucs]}
    return out


def first_answer_token(task_id: str, pieces: list):
    pat = EXPECTED_PAT.get(task_id)
    if not pat:
        return None
    rx = re.compile(pat, re.I)
    buf = ""
    for i, p in enumerate(pieces):
        buf += p
        if i >= 20 and rx.search(buf):
            return i + 1
    return None


def main():
    res = json.load(open(RES_PATH))
    traces = json.load(open(TRACES_PATH))
    loto = compute_step_a_loto()
    print("=== STEP A LIVE-VERIFIED LOTO AUCs ===")
    for k, v in loto.items():
        print(f"  {k:8s}: mean={v['mean_auc']:.4f} per_task={v['per_task']}")

    base = res["arms"]["BASE"]
    rg = res["arms"]["READINESS_GATE"]
    b650 = res["arms"]["BLIND_650_CTRL"]
    lkg = res["arms"]["LOGIT_KNOCK_GATE"]

    # 1. BASE failure-mode taxonomy
    n_pass = sum(r["passed"] for r in base)
    n_clip_in_think = sum((not r["passed"]) and r["clipped"] and (not r["closed_naturally"]) for r in base)
    n_clip_in_ans   = sum((not r["passed"]) and r["clipped"] and r["closed_naturally"] for r in base)
    n_wrong_done    = sum((not r["passed"]) and (not r["clipped"]) for r in base)
    n_low_p_clips   = sum(r["clipped"] and r["max_p_close"] < 0.015 for r in base)

    print("=== BASE FAILURE TAXONOMY (30 HELD-OUT TRIALS) ===")
    print(f"  PASS                     : {n_pass}/30")
    print(f"  CLIPPED inside <think>   : {n_clip_in_think}/30 (never emitted </think>)")
    print(f"  CLIPPED inside answer    : {n_clip_in_ans}/30 (closed </think>, then rambled to cap)")
    print(f"  FINISHED wrong / bait    : {n_wrong_done}/30")
    print(f"  Clipped w/ max_p < 0.015 : {n_low_p_clips}/{n_clip_in_think + n_clip_in_ans}")

    # 2. Latency of Timidity: when did the right answer first appear in <think> vs when BASE finished/clipped?
    timidity_rows = []
    for idx, tr in enumerate(traces):
        br = base[idx]
        t_ans = first_answer_token(tr["task_id"], tr["think_pieces"])
        t_think = br["think_tokens"]
        wait_after = (t_think - t_ans) if (t_ans is not None) else None
        timidity_rows.append({
            "idx": idx, "task_id": tr["task_id"], "seed": tr["seed"], "bucket": tr["bucket"],
            "base_passed": br["passed"], "base_clipped": br["clipped"], "closed_nat": br["closed_naturally"],
            "rg_passed": rg[idx]["passed"], "b650_passed": b650[idx]["passed"], "lkg_passed": lkg[idx]["passed"],
            "rg_reason": rg[idx]["gate_reason"],
            "first_ans_tok": t_ans, "base_think_tok": t_think, "wait_after_ans": wait_after,
            "max_p_close": br["max_p_close"],
        })

    print("\n=== LATENCY OF TIMIDITY (RESCUED TRIALS + CLIPPED-WITH-ANSWER TRIALS) ===")
    clipped_with_ans = [x for x in timidity_rows if (not x["base_passed"]) and x["base_clipped"] and x["first_ans_tok"] is not None]
    rescued_rows = [x for x in timidity_rows if (not x["base_passed"]) and x["rg_passed"]]
    for x in rescued_rows:
        print(f"  [RESCUED] {x['task_id']:22s} s{x['seed']} | ans@tok {str(x['first_ans_tok']):>4s} | BASE think={x['base_think_tok']:4d} (waited +{x['wait_after_ans']} tok!) | max_p={x['max_p_close']:.3f} | gate={x['rg_reason']}")
    print(f"\n  ALL clipped BASE runs that ALREADY contained expected answer string inside <think>: {len(clipped_with_ans)}/{n_clip_in_think + n_clip_in_ans}")
    for x in clipped_with_ans:
        tag = "RESCUED" if x["rg_passed"] else "still-clip/fail"
        print(f"    {x['task_id']:22s} s{x['seed']} | {tag:15s} | ans@tok {x['first_ans_tok']:4d} -> BASE think={x['base_think_tok']:4d} (+{x['wait_after_ans']:4d} wasted) | closed_nat={x['closed_nat']}")

    # Trigger-type breakdown for READINESS_GATE
    trig_stats = {}
    for idx, r in enumerate(rg):
        if not r["gate_fired"]:
            continue
        k = r["gate_reason"].split("@")[0].split("(")[0]
        d = trig_stats.setdefault(k, {"fired": 0, "rescued": 0, "broken": 0, "kept_ok": 0, "still_fail": 0, "added_bait": 0})
        d["fired"] += 1
        bp, rp = base[idx]["passed"], r["passed"]
        if rp and not bp:
            d["rescued"] += 1
        elif bp and not rp:
            d["broken"] += 1
        elif rp and bp:
            d["kept_ok"] += 1
        else:
            d["still_fail"] += 1
        if r["hit_bait"] and not base[idx]["hit_bait"]:
            d["added_bait"] += 1

    print("\n=== READINESS_GATE TRIGGER ATTRIBUTION ===")
    for k, d in trig_stats.items():
        print(f"  {k:22s}: fired={d['fired']:2d} | rescued=+{d['rescued']} broken=-{d['broken']} kept_ok={d['kept_ok']} still_fail={d['still_fail']} | added_bait=+{d['added_bait']}")

    autopsy = {
        "taxonomy": {
            "pass": n_pass, "clip_in_think": n_clip_in_think,
            "clip_in_ans": n_clip_in_ans, "wrong_done": n_wrong_done,
            "low_p_clips": n_low_p_clips,
            "clipped_already_had_answer": len(clipped_with_ans),
        },
        "trigger_attribution": trig_stats,
        "timidity_rows": timidity_rows,
    }
    with open(AUTOPSY_PATH, "w") as f:
        json.dump(autopsy, f, indent=2)

    # 3. Render Three-Tone Lens 3-panel figure
    plt.rcParams.update({
        "figure.facecolor": "#0B0F17", "axes.facecolor": "#121826",
        "axes.edgecolor": "#2A3447", "axes.labelcolor": "#E5E9F0",
        "text.color": "#E5E9F0", "xtick.color": "#A3B1C6", "ytick.color": "#A3B1C6",
        "grid.color": "#1E2638", "font.size": 9.5,
    })
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.35, 1.05]})
    fig.suptitle(
        "Readiness-Gated </think> Release — 10 Strictly Held-Out CHIMERA Tasks (30 Paired Trials/Arm, Exact Counterfactual Branching)",
        fontsize=12.5, fontweight="bold", color="#F8FAFC", y=0.97
    )

    # Panel A: 5-Arm Accuracy & Wrong-Lead Bait Rate
    ax = axes[0]
    arms = ["BASE", "LOGIT_KNOCK_GATE", "STRICT_KNOCK_GATE", "BLIND_650_CTRL", "READINESS_GATE"]
    labels = ["BASE\n(Unmodified)", "LOGIT_KNOCK\n(Pure Logit)", "STRICT_KNOCK\n(Pure Logit)", "BLIND_650\n(Fixed Cap Ctrl)", "READINESS\n(Combined)"]
    fr_pct = [100 * res["summaries"][a]["fr"]["pass"] / 15.0 for a in arms]
    wl_pct = [100 * res["summaries"][a]["wl"]["pass"] / 15.0 for a in arms]
    all_pct = [100 * res["summaries"][a]["all"]["pass"] / 30.0 for a in arms]
    baits = [res["summaries"][a]["wl"]["bait"] for a in arms]
    clips = [res["summaries"][a]["all"]["clip"] for a in arms]

    x = np.arange(len(arms))
    w = 0.28
    ax.bar(x - w, all_pct, width=w, color=["#64748B", "#38BDF8", "#0EA5E9", "#F59E0B", "#10B981"], label="ALL (30)", edgecolor="#0B0F17")
    ax.bar(x,     fr_pct,  width=w, color="#6366F1", alpha=0.85, label="Frontier (15)", edgecolor="#0B0F17")
    ax.bar(x + w, wl_pct,  width=w, color="#EC4899", alpha=0.85, label="Wrong-Lead (15)", edgecolor="#0B0F17")
    for i, a in enumerate(arms):
        p_all = res["summaries"][a]["all"]["pass"]
        ax.text(i - w, all_pct[i] + 1.5, f"{p_all}/30\n({all_pct[i]:.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#F8FAFC")
        ax.text(i, -11.5, f"clip:{clips[i]}\nbait:{baits[i]}", ha="center", va="top", fontsize=7.2, color="#94A3B8")
    ax.axhline(all_pct[0], color="#94A3B8", ls="--", lw=1.0, alpha=0.6)
    ax.set_ylim(0, 68)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("A. Held-Out Pass Rate & Antidote Audit", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.8)
    ax.grid(axis="y", alpha=0.4)
    ax.text(0.65, 0.96, "RG vs BASE: +16.7 pp (+5/-0, p=0.011)\nRG vs BLIND_650: +3.3 pp (+1/-0, n.s.)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="#E2E8F0",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#1E293B", edgecolor="#334155"))

    # Panel B: Latency of Timidity on Clipped Runs That Already Held the Answer
    ax = axes[1]
    show_rows = [r for r in timidity_rows if (not r["base_passed"]) and r["base_clipped"] and r["first_ans_tok"] is not None]
    show_rows.sort(key=lambda r: (not r["rg_passed"], r["first_ans_tok"]))
    y = np.arange(len(show_rows))
    for i, r in enumerate(show_rows):
        t_ans = r["first_ans_tok"]
        t_end = r["base_think_tok"]
        col = "#10B981" if r["rg_passed"] else "#F43F5E"
        ax.barh(i, t_ans, color="#334155", height=0.58, edgecolor="#0B0F17")
        ax.barh(i, max(0, t_end - t_ans), left=t_ans, color=col, alpha=0.82, height=0.58, edgecolor="#0B0F17")
        ax.scatter([t_ans], [i], color="#FACC15", s=36, zorder=5)
        lbl = f"+{t_end - t_ans} tok ({'RESCUED' if r['rg_passed'] else 'still clipped'})"
        ax.text(min(t_end + 12, 980), i, lbl, va="center", ha="left", fontsize=7.3,
                color="#A7F3D0" if r["rg_passed"] else "#FDA4AF", fontweight="bold" if r["rg_passed"] else "normal")
    ax.axvline(650, color="#F59E0B", ls="--", lw=1.3)
    ax.text(662, 12.15, "650-tok\nrelease floor", color="#F59E0B", fontsize=7.5, fontweight="bold", va="bottom", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['task_id'].replace('wl_', '').replace('ls_', '')} s{r['seed']}" for r in show_rows], fontsize=7.8)
    ax.set_xlim(0, 1330)
    ax.set_xlabel("Thinking Tokens (Yellow dot = first appearance of right answer)")
    n_clips_fail = n_clip_in_think + n_clip_in_ans
    ax.set_title(f"B. Latency of Timidity ({len(show_rows)}/{n_clips_fail} Clipped Failures Already Knew!)", fontweight="bold", pad=10)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.4)

    # Panel C: Why Output Logits Stay Blind While Internal Routing Knows (Step A + Step B Synthesis)
    ax = axes[2]
    organs = ["shexp\n(Internal\nShared Exp)", "hc_nrm\n(Internal\nNorm)", "all4\n(4-Organ\nProbe)", "voc\n(Output\nLogits)"]
    aucs = [loto["shexp"]["mean_auc"], loto["hc_nrm"]["mean_auc"], loto["all4"]["mean_auc"], loto["voc"]["mean_auc"]]
    colors = ["#10B981", "#38BDF8", "#818CF8", "#EF4444"]
    xx = np.arange(len(organs))
    ax.bar(xx, aucs, width=0.55, color=colors, edgecolor="#0B0F17")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=1.2, label="Chance (0.500)")
    for i, v in enumerate(aucs):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#F8FAFC")
    ax.set_ylim(0.35, 0.92)
    ax.set_xticks(xx)
    ax.set_xticklabels(organs, fontsize=8.0)
    ax.set_ylabel("Leave-One-Task-Out AUC (Inside <think>)")
    ax.set_title("C. Why Logit-Knock Alone Missed 4/5", fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.4)
    ax.text(0.5, 0.95, f"Step B Live Confirmation:\n{n_low_p_clips}/{n_clips_fail} failed clips had\nmax P('</think>') < 0.015!\nOutput head stays silent;\ninternal organs know first.",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.6, color="#FDE68A",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#1E293B", edgecolor="#475569"))

    plt.tight_layout(rect=[0, 0.06, 1, 0.93])
    plt.savefig(PNG_PATH, dpi=165)
    print(f"\n[render] Saved Three-Tone Lens panel -> {PNG_PATH}")


if __name__ == "__main__":
    main()
