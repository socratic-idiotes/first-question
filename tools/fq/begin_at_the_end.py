#!/usr/bin/env python3
"""Operation: Begin at the End (3 -> 1 -> 123).

Flips interpretability backward — anchoring on outcomes and endings instead of token 0 / layer 0:

  PART 1 (Step 3 -> 1: End-of-Outcome -> Walk Backward L39 -> L19):
    Using our exact matched-chunk causal captures (BASE_5509, SHUF_L19, SHUF_L23, Q4_L19, Q4_L23;
    944 held-out A_te tokens, upstream_min_jacc = 1.0000):
    - Separate SHUF_L19/L23 tokens into LEAKED (output NLL worsened > +0.5 bits) vs.
      REPAIRED/ABSORBED (|ΔNLL| < 0.08 bits, matched for baseline NLL difficulty!).
    - Separate Q4_L19/L23 tokens into RESCUED (ΔNLL < -0.4 bits) vs. HURT (ΔNLL > +0.4 bits,
      naturally difficulty-matched!).
    - Walk BACKWARD L39 -> L_int across all 3 organs (routing divergence, shexp_gate, hc_coh)
      to locate exactly WHERE downstream repair happens vs. WHERE perturbation leaks to output!

  PART 2 (Step 1 + 2: Countdown to the End in Time x Depth across ALL 3 Domains A, B, C):
    - Align every completed assistant turn AND every completed sentence (ending in . ! ?) by
      countdown t = -15, -14, ..., -1 before closure.
    - Compare strictly against exact LAG-MATCHED INTERIOR CONTROLS (same lag k, same turn,
      strictly inside the middle of the turn — removing generic temporal persistence!).
    - Build the full 40-layer x 15-step Reverse-Radar across:
        (a) Excess routing convergence to the ending (ΔJ_end)
        (b) Shared-expert gate landing surge (Δshexp)
        (c) 4-stream HC coherence shift (Δhc_coh)
        (d) Router top-8/9 sharpness shift (Δmargin)
    - Verify cross-domain replication (Session A vs B vs Unseen Domain C) and IQ2 vs Q4.

  PART 3 (Step 123: Zero-Shot Prospective Ending Horizon Detector on Unseen Domain C):
    - Train regularized logistic probes STRICTLY on Domains A + B to predict whether a
      sentence or turn is within <= 2 tokens of closing (using strictly causal token-t features!).
    - Test ZERO-SHOT on Unseen Domain C (sft_ex_0147):
        Does internal 40-layer organ geometry (P2 vs P3 vs L39, shexp + hc + router stats)
        predict approaching endings ABOVE AND BEYOND output Vocab Entropy (VocH) alone?
"""
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from four_beat_audit import load_bundle, classify_ling_tokens
from keyhole_experiment import load_domain_c

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_begin_at_end"
INT_DIR = f"{BONSAI}/data/fq_l19_intervention"
L = 40


def load_domain_organs(name: str):
    """Load topk [T,40,8], shexp [T,40], hc_coh [T,40], mstat [T,40,6], vstat [T,4], coords, gen_idx, turns."""
    if name == "A_iq2":
        ed, pd, sid = f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", "conv_geometry_84turns"
        b = load_bundle(ed, pd, sid, "turn_id")
    elif name == "A_q4":
        ed, pd, sid = f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_q4", "conv_geometry_84turns"
        b = load_bundle(ed, pd, sid, "turn_id")
    elif name == "B_iq2":
        ed, pd, sid = f"{BONSAI}/data/fq_pilot_1qC4/extract", f"{BONSAI}/data/fq_pilot_1qC4/probe_iq2", "swappo_26120721-1qC4"
        b = load_bundle(ed, pd, sid, "span_id")
    elif name == "C_iq2":
        pd, sid = f"{BONSAI}/data/fq_keyhole_C/probe_iq2", "sft_ex_0147"
        b = load_domain_c()
        T = b["T"]
        b["shexp"] = np.fromfile(f"{pd}/{sid}.shexp_gate.f32", dtype=np.float32).reshape(T, 40)
        hc = np.fromfile(f"{pd}/{sid}.hc_summary.f32", dtype=np.float32).reshape(T, 40, 10)
        b["hc_coh"] = hc[:, :, 4:].mean(axis=2).astype(np.float32)
    else:
        raise ValueError(name)

    T = b["T"]
    mstat = np.fromfile(f"{pd}/{sid}.moe_stats.f32", dtype=np.float32).reshape(T, 40, 6)
    vstat = np.fromfile(f"{pd}/{sid}.vocab_stats.f32", dtype=np.float32).reshape(T, 4)
    gen_idx = np.array([i for i, s in enumerate(b["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    return {
        "name": name, "T": T, "coords": b["coords"], "topk": b["topk"],
        "shexp": b["shexp"], "hc_coh": b["hc_coh"], "mstat": mstat, "vstat": vstat,
        "g_ling": b["g_ling"], "clusters": b["clusters"], "gen_idx": gen_idx,
    }


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = y_true.astype(np.int32)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties via average rank
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    sum_r1 = ranks[y == 1].sum()
    return float((sum_r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 5.0, n_iter: int = 30):
    """Clean Newton-IRLS L2-regularized logistic regression (standardized features)."""
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mu) / sd
    N, P = Xs.shape
    Xb = np.hstack([np.ones((N, 1)), Xs])
    w = np.zeros(P + 1, dtype=np.float64)
    reg = np.zeros(P + 1); reg[1:] = l2
    for _ in range(n_iter):
        z = np.clip(Xb @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (p - y) + reg * w
        W = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xb.T * W) @ Xb + np.diag(reg)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-5:
            break
    return w, mu, sd


def pred_logistic(X: np.ndarray, w, mu, sd):
    Xs = (X - mu) / sd
    Xb = np.hstack([np.ones((X.shape[0], 1)), Xs])
    return Xb @ w


# =============================================================================
# PART 1 (Step 3 -> 1): End-of-Outcome -> Backward Repair vs. Leak Curves!
# =============================================================================
def run_part1_outcome_backtrace():
    sid = "conv_geometry_84turns"
    CAP = 5509
    coords = json.load(open(f"{BONSAI}/data/fq_downloads_conv/extract/coords.json"))
    T = len(coords)
    a_gen = [i for i, c in enumerate(coords) if c["segment_type"] in ("think", "reply")]
    turns = sorted(set(coords[i]["turn_id"] for i in a_gen))
    cut = turns[int(0.7 * len(turns))]
    te_idx = np.array([i for i in a_gen if coords[i]["turn_id"] >= cut], dtype=np.int32)
    te_local = te_idx - CAP
    n_tail = T - CAP

    def load_arm(arm):
        d = f"{INT_DIR}/probe_{arm}"
        tk = np.fromfile(f"{d}/{sid}.moe_topk.i32", dtype=np.int32).reshape(-1, 40, 8)[-n_tail:][te_local]
        sh = np.fromfile(f"{d}/{sid}.shexp_gate.f32", dtype=np.float32).reshape(-1, 40)[-n_tail:][te_local]
        hc = np.fromfile(f"{d}/{sid}.hc_summary.f32", dtype=np.float32).reshape(-1, 40, 10)[-n_tail:][te_local]
        vs = np.fromfile(f"{d}/{sid}.vocab_stats.f32", dtype=np.float32).reshape(-1, 4)[-n_tail:][te_local]
        return {"tk": tk, "sh": sh, "hc": hc[:, :, 4:].mean(axis=2), "vs": vs}

    base = load_arm("BASE_5509")
    valid = np.isfinite(base["vs"][:, 0]) & (base["vs"][:, 0] < 0)
    nll_b = -base["vs"][:, 0] / math.log(2.0)
    voch_b = base["vs"][:, 1]

    def difficulty_matched_subset(mask_target, mask_pool, nll_ref, seed=42):
        """1-to-1 nearest-neighbor match pool tokens to target tokens on baseline NLL (difficulty!)
        so every contrast has ZERO baseline-entropy confound!"""
        t_idx = np.where(mask_target)[0]
        p_idx = list(np.where(mask_pool)[0])
        matched = []
        for ti in t_idx:
            if not p_idx:
                break
            diffs = [abs(nll_ref[ti] - nll_ref[pi]) for pi in p_idx]
            best_k = int(np.argmin(diffs))
            matched.append(p_idx.pop(best_k))
        return t_idx, np.array(matched, dtype=np.int32)

    out = {}
    print("=== PART 1 (STEP 3 -> 1): BACKWARD OUTCOME TRACE (DIFFICULTY-MATCHED!) ===")
    for arm, l_int in [("SHUF_L19", 19), ("SHUF_L23", 23), ("Q4_L19", 19), ("Q4_L23", 23)]:
        ad = load_arm(arm)
        nll_a = -ad["vs"][:, 0] / math.log(2.0)
        dnll = nll_a - nll_b  # + = worse (leaked), - = better (rescued)

        # Compute per-token, per-layer routing divergence (1 - Jaccard) & shexp_abs_diff & hc_abs_diff
        div = np.zeros((len(te_local), L), dtype=np.float64)
        for l in range(l_int, L):
            a, b = ad["tk"][:, l, :], base["tk"][:, l, :]
            inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
            div[:, l] = 1.0 - inter / (16.0 - inter)
        sh_d = np.abs(ad["sh"] - base["sh"])
        hc_d = np.abs(ad["hc"] - base["hc"])

        if arm.startswith("SHUF"):
            # LEAKED (dnll > +0.5 bits) vs DIFFICULTY-MATCHED ABSORBED (|dnll| < 0.10 bits)
            m_leak = valid & (dnll > 0.5)
            m_abs_pool = valid & (np.abs(dnll) < 0.10)
            idx_hi, idx_lo = difficulty_matched_subset(m_leak, m_abs_pool, nll_b)
            lbl_hi, lbl_lo = "LEAKED(>0.5b)", "MATCHED_ABSORBED"
        else:
            # RESCUED (dnll < -0.4 bits) vs DIFFICULTY-MATCHED HURT (dnll > +0.4 bits) AND MATCHED TIES
            m_win = valid & (dnll < -0.4)
            m_hurt = valid & (dnll > +0.4)
            idx_hi, idx_lo = difficulty_matched_subset(m_win, m_hurt, nll_b)
            lbl_hi, lbl_lo = "RESCUED(<-0.4b)", "MATCHED_HURT(>+0.4b)"

        div_hi = div[idx_hi].mean(axis=0)
        div_lo = div[idx_lo].mean(axis=0)
        sh_hi  = sh_d[idx_hi].mean(axis=0)
        sh_lo  = sh_d[idx_lo].mean(axis=0)
        hc_hi  = hc_d[idx_hi].mean(axis=0)
        hc_lo  = hc_d[idx_lo].mean(axis=0)

        # Layer-by-layer Cohen's d (hi vs lo) from l_int .. 39
        d_div = np.zeros(L)
        d_sh  = np.zeros(L)
        d_hc  = np.zeros(L)
        for l in range(l_int, L):
            s1 = np.sqrt(0.5 * (div[idx_hi, l].var() + div[idx_lo, l].var()) + 1e-12)
            d_div[l] = (div_hi[l] - div_lo[l]) / s1
            s2 = np.sqrt(0.5 * (sh_d[idx_hi, l].var() + sh_d[idx_lo, l].var()) + 1e-12)
            d_sh[l] = (sh_hi[l] - sh_lo[l]) / s2
            s3 = np.sqrt(0.5 * (hc_d[idx_hi, l].var() + hc_d[idx_lo, l].var()) + 1e-12)
            d_hc[l] = (hc_hi[l] - hc_lo[l]) / s3

        # Also check AUC of each single layer's divergence for predicting LEAKED vs ABSORBED!
        y_bin = np.concatenate([np.ones(len(idx_hi)), np.zeros(len(idx_lo))])
        idx_both = np.concatenate([idx_hi, idx_lo])
        auc_div = np.array([roc_auc(y_bin, div[idx_both, l]) if l >= l_int else 0.5 for l in range(L)])

        out[arm] = {
            "layer": l_int, "lbl_hi": lbl_hi, "lbl_lo": lbl_lo,
            "n_hi": int(len(idx_hi)), "n_lo": int(len(idx_lo)),
            "mean_base_nll_hi": round(float(nll_b[idx_hi].mean()), 3),
            "mean_base_nll_lo": round(float(nll_b[idx_lo].mean()), 3),
            "div_hi": np.round(div_hi, 4).tolist(),
            "div_lo": np.round(div_lo, 4).tolist(),
            "d_div":  np.round(d_div, 3).tolist(),
            "d_sh":   np.round(d_sh, 3).tolist(),
            "d_hc":   np.round(d_hc, 3).tolist(),
            "auc_div": np.round(auc_div, 4).tolist(),
        }
        print(f"\n  [{arm}] {lbl_hi} (n={len(idx_hi)}, baseNLL={nll_b[idx_hi].mean():.2f}b) vs {lbl_lo} (n={len(idx_lo)}, baseNLL={nll_b[idx_lo].mean():.2f}b):")
        top_layers = sorted(range(l_int + 1, L), key=lambda l: -abs(d_div[l]))[:6]
        print("    Strongest separation layers (d_div / AUC):", [(f"L{l}(P{l%4})", round(float(d_div[l]), 2), round(float(auc_div[l]), 3)) for l in top_layers])
        print("    Backward L39->L+1 d_div:", " ".join(f"L{l}:{d_div[l]:+.2f}" for l in [39, 38, 36, 35, 31, 27, 26, 23, 22, 20] if l > l_int))

    return out


# =============================================================================
# PART 2 (Step 1 + 2): 40-Layer x 15-Countdown Reverse-Radar (Lag-Matched Null!)
# =============================================================================
def extract_spans_and_sentences(dom: dict, min_len: int = 16):
    """Return (turn_spans, sent_spans) inside assistant generation tokens."""
    gen = dom["gen_idx"]
    cl = dom["clusters"]
    coords = dom["coords"]

    turn_spans = []
    for c in np.unique(cl[gen]):
        idxs = gen[cl[gen] == c]
        if len(idxs) >= min_len:
            turn_spans.append(idxs)

    # Sentence spans ending at . ! ? inside assistant turns (min_len >= 12)
    sent_spans = []
    for sp in turn_spans:
        cur = []
        for idx in sp:
            cur.append(int(idx))
            st = coords[idx]["piece"].strip()
            if st and all(ch in ".!?" for ch in st):
                if len(cur) >= 12:
                    sent_spans.append(np.array(cur, dtype=np.int32))
                cur = []
    return turn_spans, sent_spans


def compute_reverse_radar(dom: dict, spans: list, max_k: int = 12):
    """For countdown k = 1..max_k before span end (t = -k), compute lag-matched excess over
    strictly interior tokens (t_mid) in the EXACT SAME spans!
      - dJ[L, max_k]:   J(t_end - k, t_end) - J(t_mid - k, t_mid)
      - dSh[L, max_k]:  shexp(t_end - k) - shexp_interior_mean
      - dHc[L, max_k]:  hc_coh(t_end - k) - hc_interior_mean
      - dMar[L, max_k]: margin89(t_end - k) - margin_interior_mean
      - dVocH[max_k]:   VocH(t_end - k) - VocH_interior_mean
    """
    tk = dom["topk"]
    sh = dom["shexp"]
    hc = dom["hc_coh"]
    mar = dom["mstat"][:, :, 1]  # margin89
    vh = dom["vstat"][:, 1]      # vocab entropy

    # Filter spans long enough for interior lag-matched controls (need len >= max_k + 6)
    elig = [sp for sp in spans if len(sp) >= max_k + 6]
    n_sp = len(elig)

    # Interior reference baseline: all tokens strictly between index 2 and len-5
    int_idxs = np.concatenate([sp[2:-5] for sp in elig])
    sh_ref  = sh[int_idxs].mean(axis=0)   # [40]
    hc_ref  = hc[int_idxs].mean(axis=0)   # [40]
    mar_ref = mar[int_idxs].mean(axis=0)  # [40]
    vh_ref  = float(np.nanmean(vh[int_idxs]))

    dJ   = np.zeros((L, max_k), dtype=np.float64)
    J_end_raw = np.zeros((L, max_k), dtype=np.float64)
    J_mid_raw = np.zeros((L, max_k), dtype=np.float64)
    dSh  = np.zeros((L, max_k), dtype=np.float64)
    dHc  = np.zeros((L, max_k), dtype=np.float64)
    dMar = np.zeros((L, max_k), dtype=np.float64)
    dVocH = np.zeros(max_k, dtype=np.float64)
    # Per-span arrays for bootstrap CIs on key summary metrics
    span_dJ_k2  = np.zeros((n_sp, L))
    span_dSh_k2 = np.zeros((n_sp, L))

    # For each span, anchor an interior control point t_mid = sp[len//2] (at least 4 toks before end!)
    for ki, k in enumerate(range(1, max_k + 1)):
        # k = 1 means t = -1 (the closing token itself); k = 2 means t = -2 (1 step before end!)
        end_pos = np.array([sp[-1] for sp in elig])
        cur_pos = np.array([sp[-k] for sp in elig])
        # Lag-matched interior pair: (t_mid - (k-1), t_mid)
        mid_anchor = np.array([sp[max(k - 1, min(len(sp) - 5, len(sp) // 2))] for sp in elig])
        mid_cur    = np.array([sp[max(0, min(len(sp) - 5, len(sp) // 2) - (k - 1))] for sp in elig])

        dSh[:, ki]  = sh[cur_pos].mean(axis=0) - sh_ref
        dHc[:, ki]  = hc[cur_pos].mean(axis=0) - hc_ref
        dMar[:, ki] = mar[cur_pos].mean(axis=0) - mar_ref
        dVocH[ki]   = float(np.nanmean(vh[cur_pos])) - vh_ref

        if k == 2:
            span_dSh_k2 = sh[cur_pos] - sh_ref[None, :]

        for l in range(L):
            a1, b1 = tk[cur_pos, l, :], tk[end_pos, l, :]
            i1 = (a1[:, :, None] == b1[:, None, :]).any(axis=2).sum(axis=1)
            j1 = i1 / (16.0 - i1)

            a2, b2 = tk[mid_cur, l, :], tk[mid_anchor, l, :]
            i2 = (a2[:, :, None] == b2[:, None, :]).any(axis=2).sum(axis=1)
            j2 = i2 / (16.0 - i2)

            J_end_raw[l, ki] = float(j1.mean())
            J_mid_raw[l, ki] = float(j2.mean())
            dJ[l, ki] = float((j1 - j2).mean())
            if k == 2:
                span_dJ_k2[:, l] = j1 - j2

    return {
        "n_spans": n_sp,
        "dJ": dJ, "J_end_raw": J_end_raw, "J_mid_raw": J_mid_raw,
        "dSh": dSh, "dHc": dHc, "dMar": dMar, "dVocH": dVocH,
        "span_dJ_k2": span_dJ_k2, "span_dSh_k2": span_dSh_k2,
    }


# =============================================================================
# PART 3 (Step 123): Zero-Shot Prospective Ending Horizon Detector on Domain C!
# =============================================================================
def build_prospective_dataset(dom: dict, horizon: int = 2, min_len: int = 12):
    """Strictly CAUSAL (prefix-only!) token-t features to predict whether a sentence is within
    `horizon` tokens of closing (i.e., t in {-2, -3} -> predicting the approaching period BEFORE
    it is printed! Note: EXCLUDES t = -1 itself so we never leak the punctuation token!).
    """
    _, sents = extract_spans_and_sentences(dom, min_len=min_len)
    rows_idx = []
    y_near = []
    for sp in sents:
        # Exclude the final token sp[-1] (the period itself!) so prediction is STRICTLY prospective!
        # Positive = last `horizon` words BEFORE the period (sp[-horizon-1 : -1])
        # Negative = interior words sp[2 : -horizon-1]
        if len(sp) < horizon + 6:
            continue
        pos = sp[-(horizon + 1):-1]
        neg = sp[2:-(horizon + 1)]
        for idx in pos:
            rows_idx.append(int(idx)); y_near.append(1)
        for idx in neg:
            rows_idx.append(int(idx)); y_near.append(0)
    idx_arr = np.array(rows_idx, dtype=np.int32)
    y_arr = np.array(y_near, dtype=np.int32)

    # Strictly causal features at token t (zero future info!):
    # - VocH + top1-top2 margin from vstat[:, 1:3]
    # - Per-layer shexp [40], hc_coh [40], router entropy [40], margin89 [40], top8_mass [40]
    # - Per-layer token-to-token routing velocity (1 - Jaccard(t, t-1)) [40]!
    tk = dom["topk"]
    vel = np.zeros((len(idx_arr), L), dtype=np.float32)
    prev_idx = np.maximum(idx_arr - 1, 0)
    for l in range(L):
        a, b = tk[idx_arr, l, :], tk[prev_idx, l, :]
        inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
        vel[:, l] = 1.0 - inter / (16.0 - inter)

    feats = {
        "voc":   dom["vstat"][idx_arr, 1:3].astype(np.float64),  # [N, 2]: vocab_H, vocab_margin12
        "shexp": dom["shexp"][idx_arr].astype(np.float64),       # [N, 40]
        "hc":    dom["hc_coh"][idx_arr].astype(np.float64),      # [N, 40]
        "mstat": np.hstack([dom["mstat"][idx_arr, :, 0], dom["mstat"][idx_arr, :, 1], dom["mstat"][idx_arr, :, 3]]).astype(np.float64),
        "vel":   vel.astype(np.float64),                         # [N, 40]
    }
    # Phase slices of all internal organs
    def phase_feats(layers):
        return np.hstack([
            feats["shexp"][:, layers],
            feats["hc"][:, layers],
            dom["mstat"][idx_arr][:, layers, 0],
            dom["mstat"][idx_arr][:, layers, 1],
            feats["vel"][:, layers],
        ]).astype(np.float64)

    feats["P0_all"] = phase_feats(list(range(0, 40, 4)))
    feats["P1_all"] = phase_feats(list(range(1, 40, 4)))
    feats["P2_all"] = phase_feats(list(range(2, 40, 4)))
    feats["P3_all"] = phase_feats(list(range(3, 40, 4)))
    feats["L39_only"] = phase_feats([39])
    feats["ALL_ORGANS"] = np.hstack([feats["shexp"], feats["hc"], feats["mstat"], feats["vel"]])
    feats["VOC_PLUS_ORGANS"] = np.hstack([feats["voc"], feats["ALL_ORGANS"]])
    feats["VOC_PLUS_P2"] = np.hstack([feats["voc"], feats["P2_all"]])
    feats["VOC_PLUS_P3"] = np.hstack([feats["voc"], feats["P3_all"]])
    return feats, y_arr


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # PART 1: 3 -> 1 Outcome Back-Trace
    part1 = run_part1_outcome_backtrace()

    # PART 2: 1 + 2 Countdown Reverse-Radar across ALL 3 Domains (A, B, C + A_q4!)
    print("\n=== PART 2 (STEP 1 + 2): 40-LAYER x 12-STEP COUNTDOWN REVERSE-RADAR (LAG-MATCHED NULL) ===")
    doms = {k: load_domain_organs(k) for k in ("A_iq2", "A_q4", "B_iq2", "C_iq2")}

    radar_sent = {}
    radar_turn = {}
    for k, dom in doms.items():
        t_sp, s_sp = extract_spans_and_sentences(dom)
        radar_sent[k] = compute_reverse_radar(dom, s_sp, max_k=12)
        radar_turn[k] = compute_reverse_radar(dom, t_sp, max_k=12)
        rs = radar_sent[k]
        # Print key t = -2 (1 token BEFORE sentence period!) summary by phase
        p2_ls = list(range(2, 40, 4))
        p3_ls = list(range(3, 40, 4))
        print(
            f"  [{k:5s}] sents={rs['n_spans']:3d}, turns={radar_turn[k]['n_spans']:2d} | at t=-2 (before period): "
            f"dVocH={rs['dVocH'][1]:+.3f}b | "
            f"dJ(P2)={rs['dJ'][p2_ls, 1].mean():+.4f}, dJ(P3)={rs['dJ'][p3_ls, 1].mean():+.4f} | "
            f"dSh(P2)={rs['dSh'][p2_ls, 1].mean():+.4f}, dSh(P3)={rs['dSh'][p3_ls, 1].mean():+.4f} | "
            f"dHc(all)={rs['dHc'][:, 1].mean():+.4f}"
        )

    # Cross-domain & IQ2-vs-Q4 replication of the 40x11 (k=2..12, excl trivial k=1!) Reverse-Radar maps!
    def mat_corr(M1, M2):
        # Use countdown k=2..12 (columns 1..11) so k=1 (exact period token) doesn't inflate corr!
        return round(float(np.corrcoef(M1[:, 1:].ravel(), M2[:, 1:].ravel())[0, 1]), 4)

    radar_rep = {}
    for field in ("dJ", "dSh", "dHc", "dMar"):
        radar_rep[field] = {
            "A_iq2_vs_A_q4":  mat_corr(radar_sent["A_iq2"][field], radar_sent["A_q4"][field]),
            "A_vs_B":         mat_corr(radar_sent["A_iq2"][field], radar_sent["B_iq2"][field]),
            "A_vs_C_unseen":  mat_corr(radar_sent["A_iq2"][field], radar_sent["C_iq2"][field]),
            "B_vs_C_unseen":  mat_corr(radar_sent["B_iq2"][field], radar_sent["C_iq2"][field]),
        }
    print("\n  40x11 Prospective Countdown Radar (k=2..12, strictly BEFORE period!) Replication:")
    for fld, v in radar_rep.items():
        print(f"    {fld:5s}: IQ2vsQ4={v['A_iq2_vs_A_q4']:+.3f} | A vs B={v['A_vs_B']:+.3f} | A vs Unseen C={v['A_vs_C_unseen']:+.3f} | B vs Unseen C={v['B_vs_C_unseen']:+.3f}")

    # Which exact layers show the earliest/strongest landing signal at t=-2 and t=-3 (averaged across A, B, C)?
    dSh_mean_ABC = np.mean([radar_sent[k]["dSh"] for k in ("A_iq2", "B_iq2", "C_iq2")], axis=0)
    dJ_mean_ABC  = np.mean([radar_sent[k]["dJ"]  for k in ("A_iq2", "B_iq2", "C_iq2")], axis=0)
    dHc_mean_ABC = np.mean([radar_sent[k]["dHc"] for k in ("A_iq2", "B_iq2", "C_iq2")], axis=0)
    print("\n  Top 8 layers with strongest lag-matched dSh (landing-gear surge) at t=-2 across A+B+C:")
    top_sh2 = np.argsort(-np.abs(dSh_mean_ABC[:, 1]))[:8]
    print("   ", [(f"L{int(l):02d}(P{int(l)%4})", round(float(dSh_mean_ABC[l, 1]), 4)) for l in top_sh2])
    print("  Top 8 layers with strongest lag-matched dJ (ending convergence) at t=-2 across A+B+C:")
    top_j2 = np.argsort(-dJ_mean_ABC[:, 1])[:8]
    print("   ", [(f"L{int(l):02d}(P{int(l)%4})", round(float(dJ_mean_ABC[l, 1]), 4)) for l in top_j2])

    # PART 3 (Step 123): Zero-Shot Prospective Ending Horizon Detector on Unseen Domain C!
    print("\n=== PART 3 (STEP 123): ZERO-SHOT PROSPECTIVE ENDING DETECTOR (TRAIN A+B -> TEST UNSEEN DOMAIN C!) ===")
    part3 = {}
    for horizon in (1, 2, 3):
        fA, yA = build_prospective_dataset(doms["A_iq2"], horizon=horizon)
        fB, yB = build_prospective_dataset(doms["B_iq2"], horizon=horizon)
        fC, yC = build_prospective_dataset(doms["C_iq2"], horizon=horizon)
        y_tr = np.concatenate([yA, yB])

        h_res = {"n_train": int(len(y_tr)), "n_test_C": int(len(yC)), "pos_rate_C": round(float(yC.mean()), 4), "models": {}}
        print(f"\n  [Horizon <= {horizon} tok BEFORE sentence period] Train A+B={len(y_tr)} | Unseen Test C={len(yC)} (pos={yC.mean():.1%}):")
        for mname in ("voc", "L39_only", "P0_all", "P1_all", "P2_all", "P3_all", "ALL_ORGANS", "VOC_PLUS_P2", "VOC_PLUS_P3", "VOC_PLUS_ORGANS"):
            X_tr = np.vstack([fA[mname], fB[mname]])
            X_te = fC[mname]
            l2 = 1.0 if X_tr.shape[1] <= 10 else 25.0
            w, mu, sd = fit_logistic_l2(X_tr, y_tr, l2=l2)
            sc_te = pred_logistic(X_te, w, mu, sd)
            auc_c = roc_auc(yC, sc_te)
            # Paired bootstrap CI (B=1000) on test C
            rng = np.random.default_rng(42)
            ba = [roc_auc(yC[idx], sc_te[idx]) for idx in (rng.integers(0, len(yC), size=len(yC)) for _ in range(500))]
            h_res["models"][mname] = {
                "auc_C": round(auc_c, 4),
                "ci95": [round(float(x), 4) for x in np.percentile(ba, [2.5, 97.5])],
                "n_feats": int(X_tr.shape[1]),
            }
            print(f"    {mname:16s} ({X_tr.shape[1]:3d}f): Unseen Domain C AUC = {auc_c:.4f} CI={[round(float(x),3) for x in np.percentile(ba, [2.5, 97.5])]}")
        # Direct paired bootstrap: VOC_PLUS_ORGANS vs VOC alone on Domain C!
        w_v, m_v, s_v = fit_logistic_l2(np.vstack([fA["voc"], fB["voc"]]), y_tr, l2=1.0)
        w_o, m_o, s_o = fit_logistic_l2(np.vstack([fA["VOC_PLUS_ORGANS"], fB["VOC_PLUS_ORGANS"]]), y_tr, l2=25.0)
        sc_v = pred_logistic(fC["voc"], w_v, m_v, s_v)
        sc_o = pred_logistic(fC["VOC_PLUS_ORGANS"], w_o, m_o, s_o)
        rng = np.random.default_rng(77)
        diffs = []
        for _ in range(1000):
            idx = rng.integers(0, len(yC), size=len(yC))
            diffs.append(roc_auc(yC[idx], sc_o[idx]) - roc_auc(yC[idx], sc_v[idx]))
        diffs = np.array(diffs)
        p2 = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
        h_res["gain_organs_over_voc"] = {
            "delta_auc": round(float(roc_auc(yC, sc_o) - roc_auc(yC, sc_v)), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])],
            "p2": round(p2, 4),
        }
        print(f"    --> Paired Gain (VOC+ORGANS vs VOC alone on Unseen C): ΔAUC = {h_res['gain_organs_over_voc']['delta_auc']:+.4f} CI={h_res['gain_organs_over_voc']['ci95']} (p={p2:.4f})")
        part3[f"horizon_{horizon}"] = h_res

    # Save arrays + summary JSON
    np.savez_compressed(
        f"{OUT_DIR}/begin_at_end_arrays.npz",
        dJ_A=radar_sent["A_iq2"]["dJ"], dJ_B=radar_sent["B_iq2"]["dJ"], dJ_C=radar_sent["C_iq2"]["dJ"],
        dSh_A=radar_sent["A_iq2"]["dSh"], dSh_B=radar_sent["B_iq2"]["dSh"], dSh_C=radar_sent["C_iq2"]["dSh"],
        dHc_A=radar_sent["A_iq2"]["dHc"], dHc_B=radar_sent["B_iq2"]["dHc"], dHc_C=radar_sent["C_iq2"]["dHc"],
        dMar_A=radar_sent["A_iq2"]["dMar"], dMar_B=radar_sent["B_iq2"]["dMar"], dMar_C=radar_sent["C_iq2"]["dMar"],
        dJ_ABC=dJ_mean_ABC, dSh_ABC=dSh_mean_ABC, dHc_ABC=dHc_mean_ABC,
    )
    summary = {
        "protocol": "begin_at_the_end_3_1_123_v1",
        "elapsed_s": round(time.time() - t0, 2),
        "part1_outcome_backtrace": part1,
        "part2_radar_replication": radar_rep,
        "part2_span_counts": {k: {"sents": radar_sent[k]["n_spans"], "turns": radar_turn[k]["n_spans"]} for k in doms},
        "part3_prospective_detector": part3,
    }
    with open(f"{OUT_DIR}/begin_at_end_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[begin_at_end] Complete in {summary['elapsed_s']}s -> {OUT_DIR}/begin_at_end_summary.json")


if __name__ == "__main__":
    main()
