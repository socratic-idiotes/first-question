#!/usr/bin/env python3
"""First Question — Dense 40x40 Grammar-Conditioned Four-Beat Architecture Audit.

Implements Visom's frozen protocol (four_beat_protocol.json) directly on archived shards:
  1. Nested predictors P0 (marginal), P1 (independent linguistic grammar G_ling + P1_tok),
     and P2 (G_ling + earlier-layer routing S_i) across all 780 pairs (0 <= i < j < 40).
  2. Smooth distance-and-depth detrending (no mod-4 terms) -> residual matrix R[i, j],
     lag profile (dL=1..20), 4x4 architectural phase table, and turn-clustered bootstrap
     CIs resampling all 780 pairs jointly (preserving cross-pair dependence).
  3. Residue of Invariance: IQ2_XS vs Q4_K_M on identical token positions (individual Jaccard,
     Delta_21 r, residual R r, 4x4 phase r, and frozen IQ2-trained -> Q4-tested transfer)
     plus cross-domain transfer A->B and B->A.
  4. Convergence vs. Routine Generation (two-sided, frozen predictor, grammar + position
     propensity-matched routine baseline, aggregate + phase-disaggregated 4x4 difference).
  5. Whole-Organ Comparison: raw and covariate-adjusted (speaker + G_ling + position + len)
     40x40 cross-layer correlation matrices for shared_expert_gate and hc_coherence.
"""
import collections
import json
import math
import os
import re
import sys
import time
import numpy as np

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_four_beat"

FUNC_WORDS = {
    "the", "a", "an", "of", "to", "in", "and", "that", "it", "is", "was", "for", "on",
    "with", "as", "you", "i", "we", "he", "she", "they", "this", "be", "are", "have",
    "has", "had", "can", "could", "would", "should", "will", "not", "'t", "'s", "'re",
    "'m", "'ve", "'ll", "'d", "but", "or", "if", "from", "by", "at", "my", "your", "its",
    "their", "our", "his", "her", "what", "which", "who", "whom", "all", "no", "so",
    "than", "then", "there", "here", "when", "where", "how", "why", "do", "does", "did",
    "been", "being", "about", "into", "out", "up", "down", "over", "under", "just",
    "more", "most", "some", "any", "each", "other", "such", "only", "also", "very",
    "too", "now", "like", "one", "me", "him", "us", "them", "these", "those",
}
GRAM_NAMES = ["SENT_PUNCT", "CLAUSE_PUNCT", "SUBWORD_CONT", "FUNC_WORD", "CONTENT_WORD"]
N_GRAM = len(GRAM_NAMES)


def classify_ling_tokens(coords: list) -> np.ndarray:
    """Independent surface/morphological grammar classifier (ZERO downstream routing info)."""
    T = len(coords)
    g = np.zeros(T, dtype=np.int32)
    prev_alnum = False
    for t, c in enumerate(coords):
        p = c["piece"]
        st = p.strip()
        if not st:
            g[t] = 1  # CLAUSE_PUNCT / whitespace / newline
            prev_alnum = False
            continue
        if all(ch in ".!?" for ch in st):
            g[t] = 0  # SENT_PUNCT
            prev_alnum = False
            continue
        if all(not ch.isalnum() for ch in st):
            g[t] = 1  # CLAUSE_PUNCT
            prev_alnum = False
            continue
        low = st.lower()
        # Contraction / possessive suffixes count as FUNC_WORD
        if low in FUNC_WORDS:
            g[t] = 3  # FUNC_WORD
            prev_alnum = any(ch.isalnum() for ch in st)
            continue
        # Mid-word BPE continuation: no leading whitespace and preceded by alphanumeric char
        has_lead_space = (p[0] in " \t\n\r")
        if (not has_lead_space) and prev_alnum and st[0].isalnum():
            g[t] = 2  # SUBWORD_CONT
            prev_alnum = True
            continue
        g[t] = 4  # CONTENT_WORD
        prev_alnum = any(ch.isalnum() for ch in st)
    return g


def load_bundle(extract_dir: str, probe_dir: str, sid: str, cluster_key: str):
    with open(f"{extract_dir}/coords.json") as f:
        coords = json.load(f)
    with open(f"{extract_dir}/spans.json") as f:
        spans = json.load(f)
    npz = np.load(f"{extract_dir}/surfaces.npz")

    T = len(coords)
    topk = np.fromfile(f"{probe_dir}/{sid}.moe_topk.i32", dtype=np.int32).reshape(T, 40, 8)
    shexp = np.fromfile(f"{probe_dir}/{sid}.shexp_gate.f32", dtype=np.float32).reshape(T, 40)
    hc_sum = np.fromfile(f"{probe_dir}/{sid}.hc_summary.f32", dtype=np.float32).reshape(T, 40, 10)
    hc_coh = hc_sum[:, :, 4:].mean(axis=2).astype(np.float32)  # [T, 40] mean pairwise stream cos

    g_ling = classify_ling_tokens(coords)
    tok_ids = np.array([c["token_id"] for c in coords], dtype=np.int32)
    seg_types = [c["segment_type"] for c in coords]

    tok_to_span = np.full(T, -1, dtype=np.int32)
    span_len = np.ones(T, dtype=np.float32)
    pos_in_span = np.zeros(T, dtype=np.float32)
    for sp in spans:
        s0, s1 = sp["tok_start"], sp["tok_end"]
        tok_to_span[s0:s1] = sp["span_id"]
        n_s = max(s1 - s0, 1)
        span_len[s0:s1] = float(n_s)
        pos_in_span[s0:s1] = np.arange(s1 - s0, dtype=np.float32) / float(n_s)

    if cluster_key == "turn_id":
        clusters = np.array([c["turn_id"] for c in coords], dtype=np.int32)
    else:
        clusters = tok_to_span.copy()

    return {
        "sid": sid, "T": T, "coords": coords, "spans": spans, "npz": npz,
        "topk": topk, "shexp": shexp, "hc_coh": hc_coh,
        "g_ling": g_ling, "tok_ids": tok_ids, "seg_types": seg_types,
        "clusters": clusters, "tok_to_span": tok_to_span,
        "span_len": span_len, "pos_in_span": pos_in_span,
    }


def eval_dense_40x40(tr_bundle, tr_idx, te_bundle, te_idx, K=16, alpha=2.0, return_per_token=False):
    """Fit P0, P1, P1_tok, and P2(i->j) on tr_bundle[tr_idx]; evaluate all 780 pairs on te_bundle[te_idx].

    Fast fully-vectorized NumPy implementation (~3s per full 40x40 evaluation!).
    """
    L = 40
    E = 256
    N_tr = len(tr_idx)
    N_te = len(te_idx)

    tr_topk = tr_bundle["topk"][tr_idx]     # [N_tr, 40, 8]
    te_topk = te_bundle["topk"][te_idx]     # [N_te, 40, 8]
    tr_g    = tr_bundle["g_ling"][tr_idx]   # [N_tr]
    te_g    = te_bundle["g_ling"][te_idx]   # [N_te]
    tr_tid  = tr_bundle["tok_ids"][tr_idx]
    te_tid  = te_bundle["tok_ids"][te_idx]

    # Build dense binary matrices M_tr [L, N_tr, E] and M_te [L, N_te, E]
    M_tr = np.zeros((L, N_tr, E), dtype=np.float32)
    M_te = np.zeros((L, N_te, E), dtype=np.float32)
    r_tr = np.repeat(np.arange(N_tr), 8)
    r_te = np.repeat(np.arange(N_te), 8)
    for l in range(L):
        M_tr[l, r_tr, tr_topk[:, l, :].ravel()] = 1.0
        M_te[l, r_te, te_topk[:, l, :].ravel()] = 1.0

    # --- P0: target marginal frequency ---
    marg = M_tr.sum(axis=1)  # [L, E]
    p0_prob = (marg + 1.0) / (N_tr + 2.0)  # [L, E]
    p0_topK = np.argsort(-p0_prob, axis=1)[:, :K]  # [L, K]
    p0_mask = np.zeros((L, E), dtype=np.float32)
    for l in range(L):
        p0_mask[l, p0_topK[l]] = 1.0
    # Per-token Recall@K for P0: [L, N_te]
    rec_p0_tok = np.einsum("lne,le->ln", M_te, p0_mask) / 8.0

    # --- P1: grammar-conditioned P(e in S_j | g) ---
    p1_prob = np.zeros((L, N_GRAM, E), dtype=np.float32)
    p1_mask = np.zeros((L, N_GRAM, E), dtype=np.float32)
    g_cnts = np.zeros(N_GRAM, dtype=np.float32)
    for g in range(N_GRAM):
        gm = (tr_g == g)
        ng = float(gm.sum())
        g_cnts[g] = ng
        # Shrink toward P0 when grammar count is small
        cnt_eg = M_tr[:, gm, :].sum(axis=1) if ng > 0 else np.zeros((L, E), dtype=np.float32)
        p1_prob[:, g, :] = (cnt_eg + 2.0 * p0_prob) / (ng + 2.0)
        top_g = np.argsort(-p1_prob[:, g, :], axis=1)[:, :K]
        for l in range(L):
            p1_mask[l, g, top_g[l]] = 1.0

    rec_p1_tok = np.zeros((L, N_te), dtype=np.float32)
    for g in range(N_GRAM):
        gm = (te_g == g)
        if np.any(gm):
            rec_p1_tok[:, gm] = np.einsum("lne,le->ln", M_te[:, gm, :], p1_mask[:, g, :]) / 8.0

    # --- P1_tok: exact token-ID predictor backed off to G_ling (when count < 5) ---
    tid_counts = collections.Counter(tr_tid.tolist())
    freq_tids = [tid for tid, c in tid_counts.items() if c >= 5]
    p1_tok_masks = {}
    for tid in freq_tids:
        tm = (tr_tid == tid)
        nt = float(tm.sum())
        g_of_tid = int(tr_g[tm][0])
        cnt_et = M_tr[:, tm, :].sum(axis=1)
        prob_et = (cnt_et + 2.0 * p1_prob[:, g_of_tid, :]) / (nt + 2.0)
        top_t = np.argsort(-prob_et, axis=1)[:, :K]
        msk = np.zeros((L, E), dtype=np.float32)
        for l in range(L):
            msk[l, top_t[l]] = 1.0
        p1_tok_masks[tid] = msk

    rec_p1tok_tok = rec_p1_tok.copy()
    for tid, msk in p1_tok_masks.items():
        tm = (te_tid == tid)
        if np.any(tm):
            rec_p1tok_tok[:, tm] = np.einsum("lne,le->ln", M_te[:, tm, :], msk) / 8.0

    # --- P2(i -> j): grammar + earlier-layer routing (vectorized over all 780 pairs) ---
    # For each grammar class g, precompute log P1(e|g) and per-(i,j) log-lift matrix W_g[a, e]
    # Note: W_g[a, e] = log((C_g(a, e) + alpha * P1(e|g)) / ((C_g(a) + alpha) * P1(e|g)))
    # Fast matmul: C_g = M_tr_i_g.T @ M_tr_j_g is [256, 256] in <0.1ms!
    delta21 = np.full((L, L), np.nan, dtype=np.float32)
    p2_mean = np.full((L, L), np.nan, dtype=np.float32)
    per_tok_delta = np.zeros((780, N_te), dtype=np.float32) if return_per_token else None

    # Pre-split training and test indices by grammar class
    tr_by_g = [np.where(tr_g == g)[0] for g in range(N_GRAM)]
    te_by_g = [np.where(te_g == g)[0] for g in range(N_GRAM)]
    log_p1 = np.log(np.maximum(p1_prob, 1e-6))  # [L, N_GRAM, E]

    # Precompute row sums C_g(a) for every (layer i, g): [L, N_GRAM, E]
    cnt_src_g = np.zeros((L, N_GRAM, E), dtype=np.float32)
    for g in range(N_GRAM):
        idx_g = tr_by_g[g]
        if len(idx_g) > 0:
            cnt_src_g[:, g, :] = M_tr[:, idx_g, :].sum(axis=1)

    pair_idx = 0
    for i in range(L):
        for j in range(i + 1, L):
            rec_ij = np.zeros(N_te, dtype=np.float32)
            for g in range(N_GRAM):
                idx_te_g = te_by_g[g]
                if len(idx_te_g) == 0:
                    continue
                idx_tr_g = tr_by_g[g]
                if len(idx_tr_g) < 3:
                    # Pure fallback to P1
                    rec_ij[idx_te_g] = rec_p1_tok[j, idx_te_g]
                    continue

                # Co-occurrence [E_src, E_tgt] strictly within grammar class g
                C_ij = M_tr[i, idx_tr_g, :].T @ M_tr[j, idx_tr_g, :]  # [256, 256]
                p1_jg = p1_prob[j, g, :][None, :]  # [1, 256]
                denom = (cnt_src_g[i, g, :][:, None] + alpha) * p1_jg
                numer = C_ij + alpha * p1_jg
                W = np.log(np.maximum(numer, 1e-8) / np.maximum(denom, 1e-8))  # [256, 256]

                # Score test tokens in grammar g: log P1 + mean_{a in S_i} W[a, :]
                # M_te[i, idx_te_g] @ W / 8.0
                scores = log_p1[j, g, :][None, :] + (M_te[i, idx_te_g, :] @ W) / 8.0  # [n_g, 256]
                # Fast top-K via argpartition
                top_idx = np.argpartition(-scores, K - 1, axis=1)[:, :K]  # [n_g, K]
                # Check hits in M_te[j, idx_te_g]
                rows_g = np.arange(len(idx_te_g))[:, None]
                hits = M_te[j, idx_te_g, :][rows_g, top_idx].sum(axis=1) / 8.0
                rec_ij[idx_te_g] = hits

            d_ij = rec_ij - rec_p1_tok[j]
            p2_mean[i, j] = float(rec_ij.mean())
            delta21[i, j] = float(d_ij.mean())
            if return_per_token:
                per_tok_delta[pair_idx] = d_ij
            pair_idx += 1

    return {
        "p0_by_layer": rec_p0_tok.mean(axis=1).astype(np.float32),
        "p1_by_layer": rec_p1_tok.mean(axis=1).astype(np.float32),
        "p1tok_by_layer": rec_p1tok_tok.mean(axis=1).astype(np.float32),
        "p2_mat": p2_mean,
        "delta21_mat": delta21,
        "per_tok_delta": per_tok_delta,
    }


def detrend_upper_tri(M: np.ndarray):
    """Smooth distance-and-depth OLS baseline (zero mod-4 terms) -> residual matrix R[i, j]."""
    L = M.shape[0]
    ii, jj = np.triu_indices(L, 1)
    y = M[ii, jj].astype(np.float64)
    dL = (jj - ii).astype(np.float64)
    fi = ii.astype(np.float64) / 39.0
    fj = jj.astype(np.float64) / 39.0
    X = np.column_stack([
        np.ones_like(dL),
        np.log(dL),
        dL / 39.0,
        fi, fj, fi * fj, fi * fi, fj * fj,
    ])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    R = np.full((L, L), np.nan, dtype=np.float32)
    B_mat = np.full((L, L), np.nan, dtype=np.float32)
    R[ii, jj] = (y - yhat).astype(np.float32)
    B_mat[ii, jj] = yhat.astype(np.float32)
    return R, B_mat, beta


def summarize_rhythm(R: np.ndarray):
    """Lag profile (dL=1..20), 4x4 phase table, and harmonic vs off-harmonic contrast."""
    L = R.shape[0]
    ii, jj = np.triu_indices(L, 1)
    dL = jj - ii
    vals = R[ii, jj]

    lag_profile = {}
    for lag in range(1, 21):
        m = (dL == lag)
        lag_profile[str(lag)] = round(float(np.nanmean(vals[m])), 5) if np.any(m) else None

    harm_mask = np.isin(dL, [4, 8, 12, 16, 20])
    off_mask_ge2 = (dL >= 2) & (dL <= 20) & (dL % 4 != 0)
    off_mask_all = (dL >= 1) & (dL <= 20) & (dL % 4 != 0)

    harm_mean = float(np.nanmean(vals[harm_mask]))
    off_ge2   = float(np.nanmean(vals[off_mask_ge2]))
    off_all   = float(np.nanmean(vals[off_mask_all]))

    phase_4x4 = np.zeros((4, 4), dtype=np.float32)
    for p1 in range(4):
        for p2 in range(4):
            pm = (ii % 4 == p1) & (jj % 4 == p2) & (dL <= 20)
            phase_4x4[p1, p2] = float(np.nanmean(vals[pm])) if np.any(pm) else np.nan

    return {
        "harmonic_mean_4_20": round(harm_mean, 5),
        "off_harmonic_ge2":   round(off_ge2, 5),
        "rhythm_contrast_ge2": round(harm_mean - off_ge2, 5),
        "rhythm_contrast_all": round(harm_mean - off_all, 5),
        "lag_profile": lag_profile,
        "phase_4x4": np.round(phase_4x4, 5).tolist(),
    }


def bootstrap_rhythm_by_turn(per_tok_delta: np.ndarray, clusters: np.ndarray, B: int = 1000, seed: int = 42):
    """Jointly resample whole turns across all 780 pairs -> exact CI accounting for pair dependence!"""
    L = 40
    ii, jj = np.triu_indices(L, 1)
    dL = jj - ii
    fi = ii.astype(np.float64) / 39.0
    fj = jj.astype(np.float64) / 39.0
    X = np.column_stack([
        np.ones_like(dL, dtype=np.float64), np.log(dL), dL / 39.0,
        fi, fj, fi * fj, fi * fi, fj * fj,
    ])
    # Precompute projection matrix (I - H) once! (780 x 780) -> O(780) residualization per boot!
    pinv_X = np.linalg.pinv(X)  # [8, 780]

    harm_mask = np.isin(dL, [4, 8, 12, 16, 20])
    off_ge2   = (dL >= 2) & (dL <= 20) & (dL % 4 != 0)
    off_all   = (dL >= 1) & (dL <= 20) & (dL % 4 != 0)

    uniq = np.unique(clusters)
    n_cl = len(uniq)
    # Sum per_tok_delta [780, N] per turn -> [n_cl, 780]
    cl_sums = np.zeros((n_cl, 780), dtype=np.float64)
    cl_cnts = np.zeros(n_cl, dtype=np.float64)
    for k, c in enumerate(uniq):
        m = (clusters == c)
        cl_sums[k] = per_tok_delta[:, m].sum(axis=1)
        cl_cnts[k] = float(m.sum())

    rng = np.random.default_rng(seed)
    boot_ge2 = np.zeros(B, dtype=np.float64)
    boot_all = np.zeros(B, dtype=np.float64)
    boot_p44 = np.zeros((B, 4, 4), dtype=np.float64)

    pmasks = [[(ii % 4 == p1) & (jj % 4 == p2) & (dL <= 20) for p2 in range(4)] for p1 in range(4)]

    for b in range(B):
        idx = rng.integers(0, n_cl, size=n_cl)
        mean_780 = cl_sums[idx].sum(axis=0) / max(cl_cnts[idx].sum(), 1.0)
        resid = mean_780 - X @ (pinv_X @ mean_780)
        hm = resid[harm_mask].mean()
        boot_ge2[b] = hm - resid[off_ge2].mean()
        boot_all[b] = hm - resid[off_all].mean()
        for p1 in range(4):
            for p2 in range(4):
                boot_p44[b, p1, p2] = resid[pmasks[p1][p2]].mean()

    return {
        "rhythm_contrast_ge2_ci95": [round(float(x), 5) for x in np.percentile(boot_ge2, [2.5, 97.5])],
        "rhythm_contrast_all_ci95": [round(float(x), 5) for x in np.percentile(boot_all, [2.5, 97.5])],
        "p_boot_ge2_gt0": round(float(np.mean(boot_ge2 <= 0.0)), 4),
        "phase_4x4_ci_lo": np.round(np.percentile(boot_p44, 2.5, axis=0), 5).tolist(),
        "phase_4x4_ci_hi": np.round(np.percentile(boot_p44, 97.5, axis=0), 5).tolist(),
    }


def whole_organ_40x40(bundle, idx):
    """Raw & covariate-adjusted (speaker + G_ling + pos + span_len) 40x40 matrices for shexp_gate & hc_coh."""
    shexp = bundle["shexp"][idx].astype(np.float64)   # [N, 40]
    hccoh = bundle["hc_coh"][idx].astype(np.float64)  # [N, 40]
    g     = bundle["g_ling"][idx]
    roles = np.array([1.0 if bundle["seg_types"][i] in ("think", "reply") else 0.0 for i in idx], dtype=np.float64)
    gpos  = idx.astype(np.float64) / max(bundle["T"], 1)
    p_in  = bundle["pos_in_span"][idx].astype(np.float64)
    slen  = np.log(bundle["span_len"][idx].astype(np.float64))

    # Design matrix: intercept + role + 4 grammar dummies + global_pos + pos_in_span + log_span_len
    G_dum = np.column_stack([(g == k).astype(np.float64) for k in range(1, N_GRAM)])
    X = np.column_stack([np.ones(len(idx)), roles, G_dum, gpos, gpos * gpos, p_in, slen])
    pinv_X = np.linalg.pinv(X)

    def corr_and_resid(Y):
        C_raw = np.corrcoef(Y.T).astype(np.float32)
        Y_adj = Y - X @ (pinv_X @ Y)
        C_adj = np.corrcoef(Y_adj.T).astype(np.float32)
        R_adj, _, _ = detrend_upper_tri(C_adj)
        return C_raw, C_adj, R_adj

    sh_raw, sh_adj, sh_R = corr_and_resid(shexp)
    hc_raw, hc_adj, hc_R = corr_and_resid(hccoh)
    return {
        "shexp_raw": sh_raw, "shexp_adj": sh_adj, "shexp_R": sh_R,
        "hc_raw": hc_raw, "hc_adj": hc_adj, "hc_R": hc_R,
    }


def convergence_vs_routine_test(per_tok_delta: np.ndarray, te_bundle, te_idx, B: int = 1000, seed: int = 99):
    """Two-sided test: top-quartile causal_sem_bridge_span vs grammar+position-matched routine turns.

    Uses frozen predictor's per_tok_delta [780, N_te] on A-only turns (speaker fixed!).
    """
    L = 40
    ii, jj = np.triu_indices(L, 1)
    dL = jj - ii
    fi = ii.astype(np.float64) / 39.0
    fj = jj.astype(np.float64) / 39.0
    X = np.column_stack([
        np.ones_like(dL, dtype=np.float64), np.log(dL), dL / 39.0,
        fi, fj, fi * fj, fi * fi, fj * fj,
    ])
    pinv_X = np.linalg.pinv(X)
    harm_mask = np.isin(dL, [4, 8, 12, 16, 20])
    off_ge2   = (dL >= 2) & (dL <= 20) & (dL % 4 != 0)
    pmasks = [[(ii % 4 == p1) & (jj % 4 == p2) & (dL <= 20) for p2 in range(4)] for p1 in range(4)]

    bridge_span = te_bundle["npz"]["span_causal_sem_bridge_span"]
    tok_span = te_bundle["tok_to_span"][te_idx]
    tok_br   = np.array([bridge_span[s] if s >= 0 else np.nan for s in tok_span], dtype=np.float64)
    tok_g    = te_bundle["g_ling"][te_idx]
    tok_cl   = te_bundle["clusters"][te_idx]
    tok_pos  = te_idx.astype(np.float64)

    # Eligible turns: have finite causal_sem_bridge_span (strictly prefix-only!)
    uniq_turns = np.unique(tok_cl)
    turn_br = {}
    for cl in uniq_turns:
        vals = tok_br[tok_cl == cl]
        if np.any(np.isfinite(vals)):
            turn_br[int(cl)] = float(np.nanmean(vals))
    elig_turns = sorted(turn_br.keys())
    br_vals = np.array([turn_br[c] for c in elig_turns])
    q75 = float(np.percentile(br_vals, 75))
    conv_turns = sorted([c for c in elig_turns if turn_br[c] >= q75])
    rout_turns = sorted([c for c in elig_turns if turn_br[c] < q75])

    conv_mask = np.isin(tok_cl, conv_turns)
    rout_mask = np.isin(tok_cl, rout_turns)

    # Propensity-match routine tokens to convergent tokens on (G_ling x position_half)
    pos_med = float(np.median(tok_pos[conv_mask | rout_mask]))
    strata = tok_g * 2 + (tok_pos >= pos_med).astype(np.int32)
    weights = np.zeros(len(te_idx), dtype=np.float64)
    weights[conv_mask] = 1.0
    for st in range(N_GRAM * 2):
        mc = conv_mask & (strata == st)
        mr = rout_mask & (strata == st)
        if mc.sum() > 0 and mr.sum() > 0:
            weights[mr] = float(mc.sum()) / float(mr.sum())

    def weighted_metrics(mask_bool, w_arr):
        w = w_arr * mask_bool
        m780 = (per_tok_delta @ w) / max(w.sum(), 1e-8)
        res = m780 - X @ (pinv_X @ m780)
        rc = float(res[harm_mask].mean() - res[off_ge2].mean())
        p44 = np.array([[float(res[pmasks[p1][p2]].mean()) for p2 in range(4)] for p1 in range(4)])
        return m780, res, rc, p44

    m_conv, r_conv, rc_conv, p44_conv = weighted_metrics(conv_mask, weights)
    m_rout, r_rout, rc_rout, p44_rout = weighted_metrics(rout_mask, weights)

    # Turn-clustered bootstrap over conv_turns & rout_turns independently
    c_sums = np.array([per_tok_delta[:, tok_cl == c].sum(axis=1) for c in conv_turns])
    c_ws   = np.array([weights[tok_cl == c].sum() for c in conv_turns])
    r_sums = np.array([(per_tok_delta[:, tok_cl == c] * weights[tok_cl == c][None, :]).sum(axis=1) for c in rout_turns])
    r_ws   = np.array([weights[tok_cl == c].sum() for c in rout_turns])

    rng = np.random.default_rng(seed)
    boot_diff_rc = np.zeros(B)
    boot_diff_raw = np.zeros(B)
    boot_diff_p44 = np.zeros((B, 4, 4))
    for b in range(B):
        ic = rng.integers(0, len(conv_turns), size=len(conv_turns))
        ir = rng.integers(0, len(rout_turns), size=len(rout_turns))
        mc = c_sums[ic].sum(axis=0) / max(c_ws[ic].sum(), 1e-8)
        mr = r_sums[ir].sum(axis=0) / max(r_ws[ir].sum(), 1e-8)
        rc_b = mc - X @ (pinv_X @ mc)
        rr_b = mr - X @ (pinv_X @ mr)
        boot_diff_raw[b] = float(mc.mean() - mr.mean())
        boot_diff_rc[b]  = float((rc_b[harm_mask].mean() - rc_b[off_ge2].mean()) - (rr_b[harm_mask].mean() - rr_b[off_ge2].mean()))
        for p1 in range(4):
            for p2 in range(4):
                boot_diff_p44[b, p1, p2] = float(rc_b[pmasks[p1][p2]].mean() - rr_b[pmasks[p1][p2]].mean())

    diff_mat = np.full((L, L), np.nan, dtype=np.float32)
    diff_mat[ii, jj] = (r_conv - r_rout).astype(np.float32)

    return {
        "n_conv_turns": len(conv_turns), "n_conv_tokens": int(conv_mask.sum()),
        "n_rout_turns": len(rout_turns), "n_rout_tokens": int(rout_mask.sum()),
        "bridge_q75_thresh": round(q75, 4),
        "conv_mean_delta21": round(float(m_conv.mean()), 5),
        "rout_mean_delta21": round(float(m_rout.mean()), 5),
        "diff_mean_delta21": round(float(m_conv.mean() - m_rout.mean()), 5),
        "diff_mean_delta21_ci95": [round(float(x), 5) for x in np.percentile(boot_diff_raw, [2.5, 97.5])],
        "conv_rhythm_contrast": round(rc_conv, 5),
        "rout_rhythm_contrast": round(rc_rout, 5),
        "diff_rhythm_contrast": round(rc_conv - rc_rout, 5),
        "diff_rhythm_contrast_ci95": [round(float(x), 5) for x in np.percentile(boot_diff_rc, [2.5, 97.5])],
        "p_two_sided_rhythm_diff": round(float(2.0 * min(np.mean(boot_diff_rc <= 0), np.mean(boot_diff_rc >= 0))), 4),
        "p44_conv": np.round(p44_conv, 5).tolist(),
        "p44_rout": np.round(p44_rout, 5).tolist(),
        "p44_diff": np.round(p44_conv - p44_rout, 5).tolist(),
        "p44_diff_ci_lo": np.round(np.percentile(boot_diff_p44, 2.5, axis=0), 5).tolist(),
        "p44_diff_ci_hi": np.round(np.percentile(boot_diff_p44, 97.5, axis=0), 5).tolist(),
        "diff_R_mat": diff_mat,
    }


def upper_corr(A: np.ndarray, B: np.ndarray) -> float:
    ii, jj = np.triu_indices(A.shape[0], 1)
    a, b = A[ii, jj].astype(np.float64), B[ii, jj].astype(np.float64)
    v = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[v], b[v])[0, 1])


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("[four_beat] Loading archived IQ2_XS and Q4_K_M shards for Sessions A & B...")
    A_iq2 = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", "conv_geometry_84turns", "turn_id")
    A_q4  = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_q4",  "conv_geometry_84turns", "turn_id")
    B_iq2 = load_bundle(f"{BONSAI}/data/fq_pilot_1qC4/extract",     f"{BONSAI}/data/fq_pilot_1qC4/probe_iq2",     "swappo_26120721-1qC4",  "span_id")
    B_q4  = load_bundle(f"{BONSAI}/data/fq_pilot_1qC4/extract",     f"{BONSAI}/data/fq_pilot_1qC4/probe_q4",      "swappo_26120721-1qC4",  "span_id")

    # Splits: assistant reply/think tokens
    A_gen = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    B_gen = np.array([i for i, s in enumerate(B_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    A_all = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s != "meta"], dtype=np.int32)

    A_turns = np.unique(A_iq2["clusters"][A_gen])
    cut_turn = A_turns[int(0.7 * len(A_turns))]
    A_tr = A_gen[A_iq2["clusters"][A_gen] < cut_turn]
    A_te = A_gen[A_iq2["clusters"][A_gen] >= cut_turn]

    print(f"  Session A reply split: train={len(A_tr)} toks (29 turns), test={len(A_te)} toks (13 turns)")
    print(f"  Session B think+reply: total={len(B_gen)} toks (25 spans)")
    g_cnts = collections.Counter(A_iq2["g_ling"][A_gen].tolist())
    print("  Independent G_ling counts (Session A reply):", {GRAM_NAMES[k]: g_cnts[k] for k in range(N_GRAM)})

    # 1. Within-Session A (IQ2_XS & Q4_K_M on identical token splits!)
    print("\n[1/5] Running 40x40 nested P0/P1/P2 on Within-Session A (IQ2_XS & Q4_K_M)...")
    res_AA_iq2 = eval_dense_40x40(A_iq2, A_tr, A_iq2, A_te, K=16, return_per_token=True)
    res_AA_q4  = eval_dense_40x40(A_q4,  A_tr, A_q4,  A_te, K=16, return_per_token=True)
    # Also frozen IQ2-trained predictor evaluated directly on Q4 test tokens!
    res_AA_iq2_on_q4 = eval_dense_40x40(A_iq2, A_tr, A_q4, A_te, K=16, return_per_token=False)

    R_AA_iq2, B_AA_iq2, _ = detrend_upper_tri(res_AA_iq2["delta21_mat"])
    R_AA_q4,  B_AA_q4,  _ = detrend_upper_tri(res_AA_q4["delta21_mat"])
    R_AA_iq2_on_q4, _, _  = detrend_upper_tri(res_AA_iq2_on_q4["delta21_mat"])

    ry_AA_iq2 = summarize_rhythm(R_AA_iq2)
    ry_AA_q4  = summarize_rhythm(R_AA_q4)
    ci_AA_iq2 = bootstrap_rhythm_by_turn(res_AA_iq2["per_tok_delta"], A_iq2["clusters"][A_te], B=1000, seed=42)
    ci_AA_q4  = bootstrap_rhythm_by_turn(res_AA_q4["per_tok_delta"],  A_q4["clusters"][A_te],  B=1000, seed=43)

    print(f"  Within-A IQ2: P0={res_AA_iq2['p0_by_layer'].mean():.3f} -> P1={res_AA_iq2['p1_by_layer'].mean():.3f} -> P1_tok={res_AA_iq2['p1tok_by_layer'].mean():.3f} | mean Δ21={np.nanmean(res_AA_iq2['delta21_mat']):+.4f}")
    print(f"    Rhythm contrast (harm - off>=2): IQ2={ry_AA_iq2['rhythm_contrast_ge2']:+.5f} CI={ci_AA_iq2['rhythm_contrast_ge2_ci95']} (p={ci_AA_iq2['p_boot_ge2_gt0']})")
    print(f"    Rhythm contrast (harm - off>=2): Q4 ={ry_AA_q4['rhythm_contrast_ge2']:+.5f} CI={ci_AA_q4['rhythm_contrast_ge2_ci95']} (p={ci_AA_q4['p_boot_ge2_gt0']})")

    # 2. Cross-Session Zero-Shot Transfer (A -> B and B -> A)
    print("\n[2/5] Running 40x40 zero-shot cross-session transfer (A -> B and B -> A)...")
    res_AB_iq2 = eval_dense_40x40(A_iq2, A_gen, B_iq2, B_gen, K=16, return_per_token=True)
    res_BA_iq2 = eval_dense_40x40(B_iq2, B_gen, A_iq2, A_gen, K=16, return_per_token=True)
    res_BA_q4  = eval_dense_40x40(B_q4,  B_gen, A_q4,  A_gen, K=16, return_per_token=True)

    R_AB_iq2, _, _ = detrend_upper_tri(res_AB_iq2["delta21_mat"])
    R_BA_iq2, _, _ = detrend_upper_tri(res_BA_iq2["delta21_mat"])
    R_BA_q4,  _, _ = detrend_upper_tri(res_BA_q4["delta21_mat"])

    ry_AB_iq2 = summarize_rhythm(R_AB_iq2)
    ry_BA_iq2 = summarize_rhythm(R_BA_iq2)
    ry_BA_q4  = summarize_rhythm(R_BA_q4)
    ci_AB_iq2 = bootstrap_rhythm_by_turn(res_AB_iq2["per_tok_delta"], B_iq2["clusters"][B_gen], B=1000, seed=51)
    ci_BA_iq2 = bootstrap_rhythm_by_turn(res_BA_iq2["per_tok_delta"], A_iq2["clusters"][A_gen], B=1000, seed=52)
    ci_BA_q4  = bootstrap_rhythm_by_turn(res_BA_q4["per_tok_delta"],  A_q4["clusters"][A_gen],  B=1000, seed=53)

    print(f"  A->B IQ2 rhythm contrast: {ry_AB_iq2['rhythm_contrast_ge2']:+.5f} CI={ci_AB_iq2['rhythm_contrast_ge2_ci95']} (p={ci_AB_iq2['p_boot_ge2_gt0']})")
    print(f"  B->A IQ2 rhythm contrast: {ry_BA_iq2['rhythm_contrast_ge2']:+.5f} CI={ci_BA_iq2['rhythm_contrast_ge2_ci95']} (p={ci_BA_iq2['p_boot_ge2_gt0']})")
    print(f"  B->A Q4  rhythm contrast: {ry_BA_q4['rhythm_contrast_ge2']:+.5f} CI={ci_BA_q4['rhythm_contrast_ge2_ci95']} (p={ci_BA_q4['p_boot_ge2_gt0']})")

    # 3. Residue of Invariance (Quantization & Domain)
    print("\n[3/5] Computing Residue of Invariance (IQ2 vs Q4 & Cross-Domain)...")
    # Individual top-8 Jaccard on A_te
    jacc_te = []
    for l in range(40):
        a = A_iq2["topk"][A_te, l, :]
        b = A_q4["topk"][A_te, l, :]
        inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
        jacc_te.append(float(np.mean(inter / (16.0 - inter))))

    invariance = {
        "individual_top8_jaccard_Ate": round(float(np.mean(jacc_te)), 4),
        "delta21_r_IQ2_vs_Q4_withinA": round(upper_corr(res_AA_iq2["delta21_mat"], res_AA_q4["delta21_mat"]), 4),
        "residual_R_r_IQ2_vs_Q4_withinA": round(upper_corr(R_AA_iq2, R_AA_q4), 4),
        "phase4x4_r_IQ2_vs_Q4_withinA": round(float(np.corrcoef(np.ravel(ry_AA_iq2["phase_4x4"]), np.ravel(ry_AA_q4["phase_4x4"]))[0, 1]), 4),
        "frozen_IQ2_pred_on_Q4_R_r": round(upper_corr(R_AA_iq2, R_AA_iq2_on_q4), 4),
        "delta21_r_IQ2_vs_Q4_BA": round(upper_corr(res_BA_iq2["delta21_mat"], res_BA_q4["delta21_mat"]), 4),
        "residual_R_r_IQ2_vs_Q4_BA": round(upper_corr(R_BA_iq2, R_BA_q4), 4),
        "cross_domain_R_r_AA_vs_AB": round(upper_corr(R_AA_iq2, R_AB_iq2), 4),
        "cross_domain_R_r_AA_vs_BA": round(upper_corr(R_AA_iq2, R_BA_iq2), 4),
        "cross_domain_R_r_AB_vs_BA": round(upper_corr(R_AB_iq2, R_BA_iq2), 4),
        "cross_domain_phase4x4_r_AA_vs_AB": round(float(np.corrcoef(np.ravel(ry_AA_iq2["phase_4x4"]), np.ravel(ry_AB_iq2["phase_4x4"]))[0, 1]), 4),
        "cross_domain_phase4x4_r_AA_vs_BA": round(float(np.corrcoef(np.ravel(ry_AA_iq2["phase_4x4"]), np.ravel(ry_BA_iq2["phase_4x4"]))[0, 1]), 4),
    }
    print("  Invariance:", json.dumps(invariance, indent=2))

    # 4. Convergence vs. Routine Generation (Two-Sided, Frozen B->A Predictor on all 42 A-turns, IQ2 & Q4!)
    print("\n[4/5] Running two-sided Convergence vs. Matched-Routine test (frozen B->A on IQ2 & Q4)...")
    conv_BA_iq2 = convergence_vs_routine_test(res_BA_iq2["per_tok_delta"], A_iq2, A_gen, B=1000, seed=91)
    conv_BA_q4  = convergence_vs_routine_test(res_BA_q4["per_tok_delta"],  A_q4,  A_gen, B=1000, seed=92)
    print(f"  IQ2 Convergence vs Routine: Δmean_21={conv_BA_iq2['diff_mean_delta21']:+.5f} {conv_BA_iq2['diff_mean_delta21_ci95']} | Δrhythm={conv_BA_iq2['diff_rhythm_contrast']:+.5f} {conv_BA_iq2['diff_rhythm_contrast_ci95']} (p={conv_BA_iq2['p_two_sided_rhythm_diff']})")
    print(f"  Q4  Convergence vs Routine: Δmean_21={conv_BA_q4['diff_mean_delta21']:+.5f} {conv_BA_q4['diff_mean_delta21_ci95']} | Δrhythm={conv_BA_q4['diff_rhythm_contrast']:+.5f} {conv_BA_q4['diff_rhythm_contrast_ci95']} (p={conv_BA_q4['p_two_sided_rhythm_diff']})")

    # 5. Whole-Organ Comparison (Raw & Covariate-Adjusted 40x40 for shared_expert_gate & hc_coherence)
    print("\n[5/5] Computing Whole-Organ Raw & Covariate-Adjusted 40x40 resonance matrices...")
    org_A_iq2 = whole_organ_40x40(A_iq2, A_all)
    org_A_q4  = whole_organ_40x40(A_q4,  A_all)
    org_B_iq2 = whole_organ_40x40(B_iq2, B_gen)

    ry_sh_A = summarize_rhythm(org_A_iq2["shexp_R"])
    ry_hc_A = summarize_rhythm(org_A_iq2["hc_R"])
    ry_sh_B = summarize_rhythm(org_B_iq2["shexp_R"])
    ry_hc_B = summarize_rhythm(org_B_iq2["hc_R"])

    organ_alignment = {
        "shexp_A_rhythm_contrast_ge2": ry_sh_A["rhythm_contrast_ge2"],
        "hc_A_rhythm_contrast_ge2":    ry_hc_A["rhythm_contrast_ge2"],
        "shexp_B_rhythm_contrast_ge2": ry_sh_B["rhythm_contrast_ge2"],
        "hc_B_rhythm_contrast_ge2":    ry_hc_B["rhythm_contrast_ge2"],
        "R_corr_MoE_vs_shexp_A": round(upper_corr(R_AA_iq2, org_A_iq2["shexp_R"]), 4),
        "R_corr_MoE_vs_hc_A":    round(upper_corr(R_AA_iq2, org_A_iq2["hc_R"]), 4),
        "R_corr_shexp_vs_hc_A":  round(upper_corr(org_A_iq2["shexp_R"], org_A_iq2["hc_R"]), 4),
        "R_corr_shexp_IQ2_vs_Q4": round(upper_corr(org_A_iq2["shexp_R"], org_A_q4["shexp_R"]), 4),
        "R_corr_hc_IQ2_vs_Q4":    round(upper_corr(org_A_iq2["hc_R"], org_A_q4["hc_R"]), 4),
        "R_corr_shexp_A_vs_B":    round(upper_corr(org_A_iq2["shexp_R"], org_B_iq2["shexp_R"]), 4),
        "R_corr_hc_A_vs_B":       round(upper_corr(org_A_iq2["hc_R"], org_B_iq2["hc_R"]), 4),
    }
    print("  Whole-Organ Alignment:", json.dumps(organ_alignment, indent=2))

    # Save arrays + summary JSON
    np.savez_compressed(
        f"{OUT_DIR}/four_beat_matrices.npz",
        p0_AA_iq2=res_AA_iq2["p0_by_layer"],
        p1_AA_iq2=res_AA_iq2["p1_by_layer"],
        p1tok_AA_iq2=res_AA_iq2["p1tok_by_layer"],
        p2_AA_iq2=res_AA_iq2["p2_mat"],
        delta21_AA_iq2=res_AA_iq2["delta21_mat"],
        delta21_AA_q4=res_AA_q4["delta21_mat"],
        R_AA_iq2=R_AA_iq2,
        R_AA_q4=R_AA_q4,
        R_AA_iq2_on_q4=R_AA_iq2_on_q4,
        delta21_AB_iq2=res_AB_iq2["delta21_mat"],
        R_AB_iq2=R_AB_iq2,
        delta21_BA_iq2=res_BA_iq2["delta21_mat"],
        R_BA_iq2=R_BA_iq2,
        R_BA_q4=R_BA_q4,
        conv_diff_R_iq2=conv_BA_iq2["diff_R_mat"],
        conv_diff_R_q4=conv_BA_q4["diff_R_mat"],
        shexp_raw_A=org_A_iq2["shexp_raw"],
        shexp_adj_A=org_A_iq2["shexp_adj"],
        shexp_R_A=org_A_iq2["shexp_R"],
        hc_raw_A=org_A_iq2["hc_raw"],
        hc_adj_A=org_A_iq2["hc_adj"],
        hc_R_A=org_A_iq2["hc_R"],
    )

    conv_iq2_json = {k: v for k, v in conv_BA_iq2.items() if k != "diff_R_mat"}
    conv_q4_json  = {k: v for k, v in conv_BA_q4.items()  if k != "diff_R_mat"}

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "grammar_counts_A_reply": {GRAM_NAMES[k]: g_cnts[k] for k in range(N_GRAM)},
        "within_A_iq2": {**ry_AA_iq2, **ci_AA_iq2, "mean_P0": round(float(res_AA_iq2["p0_by_layer"].mean()), 4), "mean_P1": round(float(res_AA_iq2["p1_by_layer"].mean()), 4), "mean_P1tok": round(float(res_AA_iq2["p1tok_by_layer"].mean()), 4), "mean_delta21": round(float(np.nanmean(res_AA_iq2["delta21_mat"])), 5)},
        "within_A_q4":  {**ry_AA_q4,  **ci_AA_q4,  "mean_P0": round(float(res_AA_q4["p0_by_layer"].mean()), 4),  "mean_P1": round(float(res_AA_q4["p1_by_layer"].mean()), 4),  "mean_delta21": round(float(np.nanmean(res_AA_q4["delta21_mat"])), 5)},
        "transfer_AB_iq2": {**ry_AB_iq2, **ci_AB_iq2, "mean_delta21": round(float(np.nanmean(res_AB_iq2["delta21_mat"])), 5)},
        "transfer_BA_iq2": {**ry_BA_iq2, **ci_BA_iq2, "mean_delta21": round(float(np.nanmean(res_BA_iq2["delta21_mat"])), 5)},
        "transfer_BA_q4":  {**ry_BA_q4,  **ci_BA_q4,  "mean_delta21": round(float(np.nanmean(res_BA_q4["delta21_mat"])), 5)},
        "invariance": invariance,
        "convergence_vs_routine_iq2": conv_iq2_json,
        "convergence_vs_routine_q4":  conv_q4_json,
        "whole_organ": {
            "alignment": organ_alignment,
            "shexp_A": ry_sh_A,
            "hc_A": ry_hc_A,
            "shexp_B": ry_sh_B,
            "hc_B": ry_hc_B,
        },
    }
    with open(f"{OUT_DIR}/four_beat_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[four_beat] Complete in {summary['elapsed_s']}s -> {OUT_DIR}/four_beat_summary.json")


if __name__ == "__main__":
    main()
