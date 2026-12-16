#!/usr/bin/env python3
"""Test whether our frozen internal-organ ending radar (trained strictly on prose A+B!)
detects 'thought completion / ready to express' INSIDE <think> reasoning traces!

Evaluates all 16 probed reasoning traces (6 PASS finish=stop, 10 FAIL finish=length):
  1. Applies frozen A+B prose ending detector (horizon=1 ALL_ORGANS & P0_all & shexp surge)
     strictly zero-shot to every <think> token.
  2. Checks countdown to natural </think> on the 6 PASS traces (does readiness spike at end?).
  3. Inspects the top readiness peaks inside the 10 FAIL (clipped!) traces — printing the
     EXACT text right at each peak to see whether internal organs already said 'DONE!'
     before the model spiraled into ritual verification!
"""
import json
import os
import re
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from begin_at_the_end import (
    load_domain_organs, build_prospective_dataset, fit_logistic_l2, pred_logistic, roc_auc
)

BONSAI = "/home/anon/bonsai"
RD_DIR = f"{BONSAI}/data/fq_readiness"
L = 40


def extract_trace_organs(sid: str, prompt_chars: int):
    pd = f"{RD_DIR}/probe_iq2"
    meta = json.load(open(f"{pd}/{sid}.meta.json"))
    toks = meta["tokens"]
    T = len(toks)
    tk = np.fromfile(f"{pd}/{sid}.moe_topk.i32", dtype=np.int32).reshape(T, 40, 8)
    sh = np.fromfile(f"{pd}/{sid}.shexp_gate.f32", dtype=np.float32).reshape(T, 40)
    hc = np.fromfile(f"{pd}/{sid}.hc_summary.f32", dtype=np.float32).reshape(T, 40, 10)[:, :, 4:].mean(axis=2)
    ms = np.fromfile(f"{pd}/{sid}.moe_stats.f32", dtype=np.float32).reshape(T, 40, 6)
    vs = np.fromfile(f"{pd}/{sid}.vocab_stats.f32", dtype=np.float32).reshape(T, 4)

    # Identify exact start of reasoning_slice
    reas_idx = np.array([i for i, t in enumerate(toks) if t["char_start"] >= prompt_chars], dtype=np.int32)
    prev_idx = np.maximum(reas_idx - 1, 0)
    vel = np.zeros((len(reas_idx), L), dtype=np.float32)
    for l in range(L):
        a, b = tk[reas_idx, l, :], tk[prev_idx, l, :]
        inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
        vel[:, l] = 1.0 - inter / (16.0 - inter)

    feats = {
        "voc": vs[reas_idx, 1:3].astype(np.float64),
        "ALL_ORGANS": np.hstack([
            sh[reas_idx], hc[reas_idx],
            ms[reas_idx, :, 0], ms[reas_idx, :, 1], ms[reas_idx, :, 3],
            vel,
        ]).astype(np.float64),
        "P0_all": np.hstack([
            sh[reas_idx][:, 0::4], hc[reas_idx][:, 0::4],
            ms[reas_idx][:, 0::4, 0], ms[reas_idx][:, 0::4, 1], vel[:, 0::4],
        ]).astype(np.float64),
        "shexp_landmarks": sh[reas_idx][:, [14, 18, 23, 24, 26, 31, 35]].mean(axis=1).astype(np.float64),
    }
    pieces = [toks[i]["piece"] for i in reas_idx]
    return reas_idx, pieces, feats, vs[reas_idx]


def main():
    print("[readiness] Training FROZEN ending-radar probes strictly on prose Domains A + B (ZERO reasoning data)...")
    domA = load_domain_organs("A_iq2")
    domB = load_domain_organs("B_iq2")
    fA, yA = build_prospective_dataset(domA, horizon=1)
    fB, yB = build_prospective_dataset(domB, horizon=1)
    y_tr = np.concatenate([yA, yB])

    w_all, mu_all, sd_all = fit_logistic_l2(np.vstack([fA["ALL_ORGANS"], fB["ALL_ORGANS"]]), y_tr, l2=25.0)
    w_p0,  mu_p0,  sd_p0  = fit_logistic_l2(np.vstack([fA["P0_all"],     fB["P0_all"]]),     y_tr, l2=25.0)
    w_voc, mu_voc, sd_voc = fit_logistic_l2(np.vstack([fA["voc"],        fB["voc"]]),        y_tr, l2=1.0)

    # Also train a horizon=2 P0 probe (early landing-gear)
    fA2, yA2 = build_prospective_dataset(domA, horizon=2)
    fB2, yB2 = build_prospective_dataset(domB, horizon=2)
    w_p0_h2, mu_p0_h2, sd_p0_h2 = fit_logistic_l2(np.vstack([fA2["P0_all"], fB2["P0_all"]]), np.concatenate([yA2, yB2]), l2=25.0)

    ds = json.load(open(f"{BONSAI}/data/q2_drift_stage_c/train_dataset.json"))
    print("\n=== ZERO-SHOT PROSE LANDING-GEAR RADAR APPLIED INSIDE 16 <think> REASONING TRACES ===")

    # Evaluate: (1) on PASS traces, does readiness rise toward the final 10% of <think> vs first 50%?
    # (2) on FAIL traces, what text is the model writing when readiness spikes?
    pass_tail_aucs = {"ALL_ORGANS": [], "P0_h2": [], "shexp_lm": [], "voc": []}
    summary_traces = []

    for r in ds:
        sid = r["id"]
        kind = r["kind"]
        reas_idx, pieces, feats, vs = extract_trace_organs(sid, len(r["prompt_prefix"]))
        N = len(pieces)

        sc_all = pred_logistic(feats["ALL_ORGANS"], w_all, mu_all, sd_all)
        sc_p0  = pred_logistic(feats["P0_all"],     w_p0,  mu_p0,  sd_p0)
        sc_p02 = pred_logistic(feats["P0_all"],     w_p0_h2, mu_p0_h2, sd_p0_h2)
        sc_voc = pred_logistic(feats["voc"],        w_voc, mu_voc, sd_voc)
        sc_sh  = feats["shexp_landmarks"]

        # Smooth readiness over a 12-token trailing causal window (strictly prefix-only!)
        def roll_mean(arr, win=12):
            c = np.cumsum(np.insert(arr, 0, 0.0))
            out = np.zeros_like(arr)
            for i in range(len(arr)):
                s0 = max(0, i - win + 1)
                out[i] = (c[i + 1] - c[s0]) / (i - s0 + 1)
            return out

        r_all = roll_mean(sc_all, 12)
        r_p02 = roll_mean(sc_p02, 12)
        r_sh  = roll_mean(sc_sh,  12)
        r_voc = roll_mean(sc_voc, 12)

        # Compare last 15% of trace vs middle [15%..75%]
        i1, i2, i3 = int(0.15 * N), int(0.75 * N), int(0.85 * N)
        y_end = np.zeros(N, dtype=np.int32); y_end[i3:] = 1
        eval_m = np.zeros(N, dtype=bool); eval_m[i1:i2] = True; eval_m[i3:] = True

        auc_all = roc_auc(y_end[eval_m], r_all[eval_m])
        auc_p02 = roc_auc(y_end[eval_m], r_p02[eval_m])
        auc_sh  = roc_auc(y_end[eval_m], r_sh[eval_m])
        auc_voc = roc_auc(y_end[eval_m], r_voc[eval_m])

        if kind == "pass":
            pass_tail_aucs["ALL_ORGANS"].append(auc_all)
            pass_tail_aucs["P0_h2"].append(auc_p02)
            pass_tail_aucs["shexp_lm"].append(auc_sh)
            pass_tail_aucs["voc"].append(auc_voc)

        # Find top 2 well-separated peaks of rolling ALL_ORGANS readiness after token 40
        peaks = []
        tmp = r_all.copy()
        tmp[:40] = -1e9
        for _ in range(3):
            pk = int(np.argmax(tmp))
            if tmp[pk] < -1e8:
                break
            ctx_txt = "".join(pieces[max(0, pk - 18) : min(N, pk + 10)]).replace("\n", "\\n")
            peaks.append({"pos": pk, "frac": round(pk / N, 2), "score": round(float(r_all[pk]), 2), "ctx": ctx_txt})
            tmp[max(0, pk - 35) : min(N, pk + 35)] = -1e9

        print(f"\n  [{sid:28s}] ({kind:4s}, N={N:3d} toks) | End-approach AUC: ALL={auc_all:.3f}, P0_h2={auc_p02:.3f}, shexp={auc_sh:.3f}, voc={auc_voc:.3f}")
        for pk in peaks[:2]:
            print(f"    peak@{pk['pos']:3d} ({pk['frac']*100:4.0f}%, sc={pk['score']:+5.2f}): ...{pk['ctx']}...")

        summary_traces.append({
            "id": sid, "kind": kind, "N": N,
            "auc_end_ALL": round(auc_all, 4), "auc_end_P0h2": round(auc_p02, 4),
            "auc_end_shexp": round(auc_sh, 4), "auc_end_voc": round(auc_voc, 4),
            "peaks": peaks,
        })

    print("\n=== PASS TRACES MEAN END-OF-THINK APPROACH AUC (LAST 15% vs MID, STRICTLY ZERO-SHOT FROM PROSE!) ===")
    for k, vals in pass_tail_aucs.items():
        print(f"  {k:12s}: mean AUC = {np.mean(vals):.4f} (per-trace: {[round(v,3) for v in vals]})")

    json.dump({"traces": summary_traces, "pass_mean_aucs": {k: round(float(np.mean(v)), 4) for k, v in pass_tail_aucs.items()}},
              open(f"{RD_DIR}/think_readiness_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
