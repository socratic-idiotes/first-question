#!/usr/bin/env python3
"""First Question — Bidirectional 3-Pass 40x40 Cross-Layer Routing Predictability Audit.

Constructs full 40x40 cross-layer routing predictability matrices in BOTH directions
(forward i < j and backward i > j; 1,560 ordered pairs) across three passes:
  - Pass 1 (Raw):        Predictability over target layer marginal baseline P0
  - Pass 2 (Conditioned): Predictability beyond hierarchical exact-token + grammar baseline P_tg
  - Pass 3 (Residual):   Subtract expected predictability for direction, layer distance, and
                         4-beat architectural phase (i mod 4, j mod 4)

Key methodological guarantees:
  - All per-token baselines (P0, P_gram, P_tg), cross-layer log-lifts, convex calibration
    temperatures tau_{i->j}, and Pass 3 structural distance+phase baselines are fitted
    STRICTLY on training data only (using turn-grouped inner CV inside training).
  - Predictive improvement is normalized against each target layer's baseline uncertainty:
      Primary:   KL-Skill S_KL(i->j) = 1 - D_KL(u_j || q_{i->j}) / D_KL(u_j || q_base)
                 (exact out-of-sample fraction of target layer's reducible bits explained)
      Cross-chk: Normalized Recall@16 Headroom Reduction
                 S_R16(i->j) = (R@16_{i->j} - R@16_base) / (1 - R@16_base)
  - Validated within-session (A_tr -> A_te), cross-session (A -> B and B -> A), across
    quantizations (AD-IQ2_XS and AD-Q4_K_M), and checked on all-non-meta vs gen-only tokens.
"""
import collections
import json
import math
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from four_beat_audit import load_bundle, GRAM_NAMES, N_GRAM

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_bidir_3pass"
L = 40
E = 256
LOG2_8 = 3.0  # log2(8) floor for uniform distribution over 8 active experts


def make_turn_folds(clusters: np.ndarray, n_folds: int = 3) -> np.ndarray:
    """Assign contiguous/round-robin turn clusters to n_folds (zero turn leakage across folds)."""
    uniq = np.unique(clusters)
    fold_map = {int(c): i % n_folds for i, c in enumerate(uniq)}
    return np.array([fold_map[int(c)] for c in clusters], dtype=np.int32)


def build_binary_M(topk: np.ndarray) -> np.ndarray:
    """topk: [N, 40, 8] -> M: [40, N, 256] float32."""
    N = topk.shape[0]
    M = np.zeros((L, N, E), dtype=np.float32)
    rows = np.repeat(np.arange(N), 8)
    for l in range(L):
        M[l, rows, topk[:, l, :].ravel()] = 1.0
    return M


def fit_baselines(M_tr, g_tr, tid_tr, beta_gram=2.0, beta_tok=2.0, eps_p0=0.5):
    """Fit P0 (marginal), P_gram (grammar), and P_tg (exact token -> grammar -> marginal) on train."""
    N_tr = M_tr.shape[1]
    cnt_0 = M_tr.sum(axis=1)  # [L, E]
    # Activation probability p0(l, e) in (0, 1), sums to ~8
    p0 = (cnt_0 + eps_p0) / (N_tr + 2.0 * eps_p0)  # [L, E]
    q0 = p0 / p0.sum(axis=1, keepdims=True)        # [L, E] sums to 1

    # Grammar conditional activation prob p_gram[L, N_GRAM, E]
    p_gram = np.zeros((L, N_GRAM, E), dtype=np.float32)
    for g in range(N_GRAM):
        gm = (g_tr == g)
        ng = float(gm.sum())
        cnt_g = M_tr[:, gm, :].sum(axis=1) if ng > 0 else np.zeros((L, E), dtype=np.float32)
        p_gram[:, g, :] = (cnt_g + beta_gram * p0) / (ng + beta_gram)

    # Exact token counts for all training token IDs
    uniq_tids, inv = np.unique(tid_tr, return_inverse=True)
    n_uniq = len(uniq_tids)
    # Accumulate counts per (layer, uniq_tid, expert) via sparse-like indexing
    # Since n_uniq <= ~2000, build a dict mapping tid -> (count, sum_M[L, E], modal_g)
    tok_stats = {}
    # Group indices by tid fast
    order = np.argsort(inv)
    inv_sorted = inv[order]
    splits = np.flatnonzero(np.diff(inv_sorted)) + 1
    groups = np.split(order, splits) if len(order) > 0 else []
    for k, grp in enumerate(groups):
        tid = int(uniq_tids[k])
        nt = float(len(grp))
        g_tid = int(g_tr[grp[0]])
        cnt_t = M_tr[:, grp, :].sum(axis=1)  # [L, E]
        p_t = (cnt_t + beta_tok * p_gram[:, g_tid, :]) / (nt + beta_tok)
        tok_stats[tid] = p_t.astype(np.float32)

    return {
        "p0": p0.astype(np.float32),
        "q0": q0.astype(np.float32),
        "p_gram": p_gram.astype(np.float32),
        "tok_stats": tok_stats,
    }


def predict_baselines(model, g_arr, tid_arr):
    """Return P0 [L, N, E], Q0 [L, N, E], P_tg [L, N, E], Q_tg [L, N, E]."""
    N = len(g_arr)
    q0 = model["q0"]          # [L, E]
    p_gram = model["p_gram"]  # [L, N_GRAM, E]
    tok_stats = model["tok_stats"]

    P_tg = p_gram[:, g_arr, :].copy()  # [L, N, E]
    # Overwrite seen token IDs
    seen_groups = collections.defaultdict(list)
    for idx, tid in enumerate(tid_arr.tolist()):
        if tid in tok_stats:
            seen_groups[tid].append(idx)
    for tid, idxs in seen_groups.items():
        P_tg[:, idxs, :] = tok_stats[tid][:, None, :]

    Q_tg = P_tg / np.maximum(P_tg.sum(axis=2, keepdims=True), 1e-12)
    return P_tg, Q_tg


def kl_bits_per_token(M_layer: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    """Excess cross-entropy D_KL(u || q) in bits for each token [N].
    M_layer: [N, E] (8 ones per row), log_q: [N, E] (natural log probs summing to 1).
    """
    # log_q is natural log; convert to log2
    # Mean log_q over the 8 active experts:
    active_mean_nat = (M_layer * log_q).sum(axis=1) / 8.0
    return (-active_mean_nat / math.log(2.0)) - LOG2_8


def fit_tau_newton(log_q_base: np.ndarray, ev: np.ndarray, M_tgt: np.ndarray, n_iter: int = 5) -> float:
    """Find exact convex optimal tau >= 0 minimizing mean D_KL(u || softmax(log_q_base + tau * ev)).
    log_q_base: [N, E] or [1, E], ev: [N, E], M_tgt: [N, E].
    """
    # Active target mean of ev: [N]
    v_bar = (M_tgt * ev).sum(axis=1) / 8.0  # [N]

    # Check gradient at tau = 0
    q0 = np.exp(log_q_base - log_q_base.max(axis=-1, keepdims=True))
    q0 = q0 / q0.sum(axis=-1, keepdims=True)
    if q0.shape[0] == 1:
        e_v0 = (ev @ q0[0])
    else:
        e_v0 = (q0 * ev).sum(axis=1)
    g0 = float(np.mean(e_v0 - v_bar))
    if g0 >= -1e-7:
        return 0.0

    tau = 1.0
    for _ in range(n_iter):
        z = log_q_base + tau * ev
        z = z - z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / ez.sum(axis=1, keepdims=True)
        e_v = (p * ev).sum(axis=1)
        e_v2 = (p * (ev * ev)).sum(axis=1)
        grad = float(np.mean(e_v - v_bar))
        hess = float(np.mean(np.maximum(e_v2 - e_v * e_v, 0.0)))
        if hess < 1e-10:
            break
        step = grad / hess
        tau_new = max(0.0, min(8.0, tau - step))
        if abs(tau_new - tau) < 1e-3:
            tau = tau_new
            break
        tau = tau_new
    return float(tau)


def eval_kl_and_r16(log_q_base: np.ndarray, ev: np.ndarray, M_tgt: np.ndarray, tau: float, K: int = 16):
    """Evaluate per-token KL bits [N] and Recall@K [N] for softmax(log_q_base + tau * ev)."""
    z = log_q_base + tau * ev
    z_max = z.max(axis=1, keepdims=True)
    z_shift = z - z_max
    lse = np.log(np.exp(z_shift).sum(axis=1, keepdims=True))
    log_q = z_shift - lse
    kl_tok = kl_bits_per_token(M_tgt, log_q)

    # Recall@K
    top_idx = np.argpartition(-z, K - 1, axis=1)[:, :K]
    rows = np.arange(z.shape[0])[:, None]
    r16_tok = M_tgt[rows, top_idx].sum(axis=1) / 8.0
    return kl_tok.astype(np.float32), r16_tok.astype(np.float32)


def tune_beta_tok(M_tr, g_tr, tid_tr, folds, candidates=(0.5, 1.0, 2.0, 4.0, 8.0)):
    """Select optimal beta_tok strictly by turn-grouped OOF KL across all 40 layers."""
    n_folds = int(folds.max()) + 1
    best_b, best_kl = 2.0, 1e9
    for b in candidates:
        tot_kl = 0.0
        for f in range(n_folds):
            tr_m = (folds != f)
            va_m = (folds == f)
            mod = fit_baselines(M_tr[:, tr_m, :], g_tr[tr_m], tid_tr[tr_m], beta_tok=b)
            _, Q_va = predict_baselines(mod, g_tr[va_m], tid_tr[va_m])
            log_q = np.log(np.maximum(Q_va, 1e-12))
            # Mean KL across layers and val tokens
            active = (M_tr[:, va_m, :] * log_q).sum(axis=2) / 8.0
            kl_f = (-active / math.log(2.0) - LOG2_8).mean()
            tot_kl += float(kl_f) * float(va_m.sum())
        mean_kl = tot_kl / M_tr.shape[1]
        if mean_kl < best_kl:
            best_kl = mean_kl
            best_b = b
    return best_b, best_kl


_WORK_CTX = {}


def _worker_src_layer(i: int):
    """Compute all 39 targets j != i for a single source layer i (runs in forked worker)."""
    ctx = _WORK_CTX
    M_tr = ctx["M_tr"]
    M_te = ctx["M_te"]
    fold_tr_idx = ctx["fold_tr_idx"]
    fold_va_idx = ctx["fold_va_idx"]
    M_tr_fold_cnt = ctx["M_tr_fold_cnt"]
    M_tr_full_cnt = ctx["M_tr_full_cnt"]
    P_0_fold = ctx["P_0_fold"]
    P_tg_oof = ctx["P_tg_oof"]
    log_Q0_oof = ctx["log_Q0_oof"]
    log_Qtg_oof = ctx["log_Qtg_oof"]
    U0_oof = ctx["U0_oof"]
    Utg_oof = ctx["Utg_oof"]
    p0_full = ctx["p0_full"]
    log_q0_full = ctx["log_q0_full"]
    log_Qtg_te = ctx["log_Qtg_te"]
    U0_te = ctx["U0_te"]
    Utg_te = ctx["Utg_te"]
    R0_te = ctx["R0_te"]
    Rtg_te = ctx["Rtg_te"]
    alpha = ctx["alpha"]
    K = ctx["K"]
    return_per_token = ctx["return_per_token"]

    N_tr = M_tr.shape[1]
    N_te = M_te.shape[1]
    n_folds = len(fold_tr_idx)

    Mi_full = M_tr[i]
    Mi_te   = M_te[i]
    na_full = M_tr_full_cnt[i]
    Mi_folds_tr = [M_tr[i, idx, :] for idx in fold_tr_idx]
    Mi_folds_va = [M_tr[i, idx, :] for idx in fold_va_idx]
    na_folds    = [M_tr_fold_cnt[f][i] for f in range(n_folds)]

    out = []
    for j in range(L):
        if i == j:
            continue

        ev_raw_oof  = np.zeros((N_tr, E), dtype=np.float32)
        ev_cond_oof = np.zeros((N_tr, E), dtype=np.float32)

        for f in range(n_folds):
            tr_f = fold_tr_idx[f]
            va_f = fold_va_idx[f]
            Mi_f = Mi_folds_tr[f]
            Mj_f = M_tr[j, tr_f, :]
            p0_jf = P_0_fold[f][j][None, :]

            O_f = Mi_f.T @ Mj_f
            E0_f = na_folds[f][:, None] * p0_jf
            W_raw_f = np.log((O_f + alpha * p0_jf) / (E0_f + alpha * p0_jf))
            ev_raw_oof[va_f] = (Mi_folds_va[f] @ W_raw_f) / 8.0

            Etg_f = Mi_f.T @ P_tg_oof[j, tr_f, :]
            W_cond_f = np.log((O_f + alpha * p0_jf) / (Etg_f + alpha * p0_jf))
            ev_cond_oof[va_f] = (Mi_folds_va[f] @ W_cond_f) / 8.0

        tau_r = fit_tau_newton(log_Q0_oof[j],  ev_raw_oof,  M_tr[j], n_iter=4)
        tau_c = fit_tau_newton(log_Qtg_oof[j], ev_cond_oof, M_tr[j], n_iter=4)

        kl_r_oof, _ = eval_kl_and_r16(log_Q0_oof[j],  ev_raw_oof,  M_tr[j], tau_r, K=K)
        kl_c_oof, _ = eval_kl_and_r16(log_Qtg_oof[j], ev_cond_oof, M_tr[j], tau_c, K=K)
        r_oof_val = float(1.0 - kl_r_oof.mean() / max(U0_oof[j], 1e-8))
        c_oof_val = float(1.0 - kl_c_oof.mean() / max(Utg_oof[j], 1e-8))

        O_full = Mi_full.T @ M_tr[j]
        p0_j = p0_full[j][None, :]

        E0_full = na_full[:, None] * p0_j
        W_raw_full = np.log((O_full + alpha * p0_j) / (E0_full + alpha * p0_j))
        ev_raw_te = (Mi_te @ W_raw_full) / 8.0

        Etg_full = Mi_full.T @ P_tg_oof[j]
        W_cond_full = np.log((O_full + alpha * p0_j) / (Etg_full + alpha * p0_j))
        ev_cond_te = (Mi_te @ W_cond_full) / 8.0

        kl_r_te, r16_r_te = eval_kl_and_r16(log_q0_full[j][None, :], ev_raw_te,  M_te[j], tau_r, K=K)
        kl_c_te, r16_c_te = eval_kl_and_r16(log_Qtg_te[j],           ev_cond_te, M_te[j], tau_c, K=K)

        r_kl_val  = float(1.0 - kl_r_te.mean() / max(U0_te[j], 1e-8))
        c_kl_val  = float(1.0 - kl_c_te.mean() / max(Utg_te[j], 1e-8))
        r_r16_val = float((r16_r_te.mean() - R0_te[j]) / max(1.0 - R0_te[j], 1e-8))
        c_r16_val = float((r16_c_te.mean() - Rtg_te[j]) / max(1.0 - Rtg_te[j], 1e-8))

        out.append((
            j, tau_r, tau_c, r_oof_val, c_oof_val,
            r_kl_val, c_kl_val, r_r16_val, c_r16_val,
            kl_r_te if return_per_token else None,
            kl_c_te if return_per_token else None,
        ))
    return i, out


def run_bidir_passes_1_2(tr_bundle, tr_idx, te_bundle, te_idx, alpha=4.0, K=16, return_per_token=False, n_workers=6):
    """Fit Pass 1 (Raw) and Pass 2 (Conditioned beyond token+grammar) strictly on train,
    calibrate tau_{i->j} via turn-grouped inner CV on train, produce BOTH:
      - Training OOF 40x40 matrices (for fitting Pass 3 structural baselines on train ONLY!)
      - Held-out test 40x40 matrices (KL-skill and Normalized Recall@16)
    """
    global _WORK_CTX
    t0 = time.time()
    M_tr = build_binary_M(tr_bundle["topk"][tr_idx])  # [L, N_tr, E]
    M_te = build_binary_M(te_bundle["topk"][te_idx])  # [L, N_te, E]
    g_tr = tr_bundle["g_ling"][tr_idx]
    g_te = te_bundle["g_ling"][te_idx]
    tid_tr = tr_bundle["tok_ids"][tr_idx]
    tid_te = te_bundle["tok_ids"][te_idx]
    cl_tr = tr_bundle["clusters"][tr_idx]

    N_tr = len(tr_idx)
    N_te = len(te_idx)
    folds = make_turn_folds(cl_tr, n_folds=3)
    n_folds = int(folds.max()) + 1

    # 1. Tune beta_tok strictly on training inner CV
    beta_tok, oof_tg_kl_mean = tune_beta_tok(M_tr, g_tr, tid_tr, folds)

    # 2. Build out-of-fold training baseline predictions (for unbiased E_tg and tau calibration!)
    P_tg_oof = np.zeros((L, N_tr, E), dtype=np.float32)
    Q_tg_oof = np.zeros((L, N_tr, E), dtype=np.float32)
    Q_0_oof  = np.zeros((L, N_tr, E), dtype=np.float32)
    P_0_fold = []
    for f in range(n_folds):
        tr_m = (folds != f)
        va_m = (folds == f)
        mod_f = fit_baselines(M_tr[:, tr_m, :], g_tr[tr_m], tid_tr[tr_m], beta_tok=beta_tok)
        P_va, Q_va = predict_baselines(mod_f, g_tr[va_m], tid_tr[va_m])
        P_tg_oof[:, va_m, :] = P_va
        Q_tg_oof[:, va_m, :] = Q_va
        Q_0_oof[:, va_m, :]  = mod_f["q0"][:, None, :]
        P_0_fold.append(mod_f["p0"])

    log_Q0_oof  = np.log(np.maximum(Q_0_oof, 1e-12))
    log_Qtg_oof = np.log(np.maximum(Q_tg_oof, 1e-12))

    U0_oof  = np.zeros(L, dtype=np.float32)
    Utg_oof = np.zeros(L, dtype=np.float32)
    for j in range(L):
        U0_oof[j]  = float(kl_bits_per_token(M_tr[j], log_Q0_oof[j]).mean())
        Utg_oof[j] = float(kl_bits_per_token(M_tr[j], log_Qtg_oof[j]).mean())

    # 3. Fit full training baselines and predict on held-out test set
    mod_full = fit_baselines(M_tr, g_tr, tid_tr, beta_tok=beta_tok)
    P_tg_te, Q_tg_te = predict_baselines(mod_full, g_te, tid_te)
    p0_full = mod_full["p0"]
    q0_full = mod_full["q0"]
    log_q0_full = np.log(np.maximum(q0_full, 1e-12))
    log_Qtg_te  = np.log(np.maximum(Q_tg_te, 1e-12))

    U0_te_tok  = np.zeros((L, N_te), dtype=np.float32)
    Utg_te_tok = np.zeros((L, N_te), dtype=np.float32)
    R0_te_tok  = np.zeros((L, N_te), dtype=np.float32)
    Rtg_te_tok = np.zeros((L, N_te), dtype=np.float32)
    Ugram_te   = np.zeros(L, dtype=np.float32)

    for j in range(L):
        lq0_j = np.broadcast_to(log_q0_full[j][None, :], (N_te, E))
        U0_te_tok[j]  = kl_bits_per_token(M_te[j], lq0_j)
        Utg_te_tok[j] = kl_bits_per_token(M_te[j], log_Qtg_te[j])

        p_g_te = mod_full["p_gram"][j, g_te, :]
        q_g_te = p_g_te / np.maximum(p_g_te.sum(axis=1, keepdims=True), 1e-12)
        Ugram_te[j] = float(kl_bits_per_token(M_te[j], np.log(np.maximum(q_g_te, 1e-12))).mean())

        top0 = np.argpartition(-q0_full[j], K - 1)[:K]
        R0_te_tok[j] = M_te[j][:, top0].sum(axis=1) / 8.0

        top_tg = np.argpartition(-Q_tg_te[j], K - 1, axis=1)[:, :K]
        rows_te = np.arange(N_te)[:, None]
        Rtg_te_tok[j] = M_te[j][rows_te, top_tg].sum(axis=1) / 8.0

    U0_te  = U0_te_tok.mean(axis=1)
    Utg_te = Utg_te_tok.mean(axis=1)
    R0_te  = R0_te_tok.mean(axis=1)
    Rtg_te = Rtg_te_tok.mean(axis=1)

    fold_tr_idx = [np.where(folds != f)[0] for f in range(n_folds)]
    fold_va_idx = [np.where(folds == f)[0] for f in range(n_folds)]
    M_tr_fold_cnt = [M_tr[:, idx, :].sum(axis=1) for idx in fold_tr_idx]
    M_tr_full_cnt = M_tr.sum(axis=1)

    raw_kl_te   = np.full((L, L), np.nan, dtype=np.float32)
    cond_kl_te  = np.full((L, L), np.nan, dtype=np.float32)
    raw_r16_te  = np.full((L, L), np.nan, dtype=np.float32)
    cond_r16_te = np.full((L, L), np.nan, dtype=np.float32)
    raw_kl_oof  = np.full((L, L), np.nan, dtype=np.float32)
    cond_kl_oof = np.full((L, L), np.nan, dtype=np.float32)
    tau_raw_mat  = np.full((L, L), np.nan, dtype=np.float32)
    tau_cond_mat = np.full((L, L), np.nan, dtype=np.float32)

    per_tok_cond_kl = np.zeros((L * (L - 1), N_te), dtype=np.float32) if return_per_token else None
    per_tok_raw_kl  = np.zeros((L * (L - 1), N_te), dtype=np.float32) if return_per_token else None

    _WORK_CTX = {
        "M_tr": M_tr, "M_te": M_te,
        "fold_tr_idx": fold_tr_idx, "fold_va_idx": fold_va_idx,
        "M_tr_fold_cnt": M_tr_fold_cnt, "M_tr_full_cnt": M_tr_full_cnt,
        "P_0_fold": P_0_fold, "P_tg_oof": P_tg_oof,
        "log_Q0_oof": log_Q0_oof, "log_Qtg_oof": log_Qtg_oof,
        "U0_oof": U0_oof, "Utg_oof": Utg_oof,
        "p0_full": p0_full, "log_q0_full": log_q0_full, "log_Qtg_te": log_Qtg_te,
        "U0_te": U0_te, "Utg_te": Utg_te, "R0_te": R0_te, "Rtg_te": Rtg_te,
        "alpha": alpha, "K": K, "return_per_token": return_per_token,
    }

    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=n_workers) as pool:
        results = pool.map(_worker_src_layer, range(L))
    _WORK_CTX = {}

    # Unpack in canonical (i, j != i) order
    results.sort(key=lambda x: x[0])
    pair_ptr = 0
    for i, row_list in results:
        for (j, tau_r, tau_c, r_oof_val, c_oof_val,
             r_kl_val, c_kl_val, r_r16_val, c_r16_val, kl_r_te, kl_c_te) in row_list:
            tau_raw_mat[i, j]  = tau_r
            tau_cond_mat[i, j] = tau_c
            raw_kl_oof[i, j]   = r_oof_val
            cond_kl_oof[i, j]  = c_oof_val
            raw_kl_te[i, j]    = r_kl_val
            cond_kl_te[i, j]   = c_kl_val
            raw_r16_te[i, j]   = r_r16_val
            cond_r16_te[i, j]  = c_r16_val
            if return_per_token:
                per_tok_raw_kl[pair_ptr]  = kl_r_te
                per_tok_cond_kl[pair_ptr] = kl_c_te
            pair_ptr += 1

    elapsed = round(time.time() - t0, 2)
    return {
        "elapsed_s": elapsed,
        "beta_tok": beta_tok,
        "U0_te": U0_te, "Ugram_te": Ugram_te, "Utg_te": Utg_te,
        "R0_te": R0_te, "Rtg_te": Rtg_te,
        "U0_te_tok": U0_te_tok if return_per_token else None,
        "Utg_te_tok": Utg_te_tok if return_per_token else None,
        "raw_kl_te": raw_kl_te,
        "cond_kl_te": cond_kl_te,
        "raw_r16_te": raw_r16_te,
        "cond_r16_te": cond_r16_te,
        "raw_kl_oof": raw_kl_oof,
        "cond_kl_oof": cond_kl_oof,
        "tau_raw": tau_raw_mat,
        "tau_cond": tau_cond_mat,
        "per_tok_raw_kl": per_tok_raw_kl,
        "per_tok_cond_kl": per_tok_cond_kl,
    }


def _struct_design(ii: np.ndarray, jj: np.ndarray, include_depth: bool = False):
    """Distance + 4-beat architectural phase design matrix for one direction (780 pairs).
    Features:
      - Smooth distance curve: [1, log(dL), 1/dL, dL/39, (dL/39)^2]  (5 params)
      - 4x4 architectural phase dummies (p_i = i%4, p_j = j%4)       (15 free params)
      - Phase x distance decay (1/sqrt(dL) centered)                 (15 free params)
      - Optional smooth depth [fi, fj, fi*fj, fi^2, fj^2]            (5 params)
    """
    dL = np.abs(jj - ii).astype(np.float64)
    inv_sqrt = 1.0 / np.sqrt(dL)
    inv_sqrt_c = inv_sqrt - inv_sqrt.mean()
    pi = ii % 4
    pj = jj % 4

    cols = [
        np.ones_like(dL),
        np.log(dL),
        1.0 / dL,
        dL / 39.0,
        (dL / 39.0) ** 2,
    ]
    for a in range(4):
        for b in range(4):
            if a == 0 and b == 0:
                continue
            ind = ((pi == a) & (pj == b)).astype(np.float64)
            cols.append(ind)
            cols.append(ind * inv_sqrt_c)
    if include_depth:
        fi = ii.astype(np.float64) / 39.0
        fj = jj.astype(np.float64) / 39.0
        cols.extend([fi, fj, fi * fj, fi * fi, fj * fj])
    return np.column_stack(cols)


def fit_and_apply_pass3(train_mat: np.ndarray, val_mat: np.ndarray, include_depth: bool = False):
    """Fit Pass 3 (distance + architectural phase) baseline STRICTLY on train_mat (per direction),
    then apply frozen to val_mat! Also compute within-val refit residual as a cross-check.
    """
    ii_f, jj_f = np.triu_indices(L, 1)  # forward: i < j
    ii_b, jj_b = np.tril_indices(L, -1) # backward: i > j

    X_f = _struct_design(ii_f, jj_f, include_depth=include_depth)
    X_b = _struct_design(ii_b, jj_b, include_depth=include_depth)

    y_tr_f = train_mat[ii_f, jj_f].astype(np.float64)
    y_tr_b = train_mat[ii_b, jj_b].astype(np.float64)
    y_va_f = val_mat[ii_f, jj_f].astype(np.float64)
    y_va_b = val_mat[ii_b, jj_b].astype(np.float64)

    beta_f, _, _, _ = np.linalg.lstsq(X_f, y_tr_f, rcond=None)
    beta_b, _, _, _ = np.linalg.lstsq(X_b, y_tr_b, rcond=None)

    pred_tr_f = X_f @ beta_f
    pred_tr_b = X_b @ beta_b

    # Frozen residual: subtract training structural expectation directly
    # (Also compute mean-aligned frozen residual so cross-session level shift doesn't distort outlier ranking)
    exp_frozen = np.full((L, L), np.nan, dtype=np.float32)
    exp_frozen[ii_f, jj_f] = pred_tr_f.astype(np.float32)
    exp_frozen[ii_b, jj_b] = pred_tr_b.astype(np.float32)

    resid_frozen = (val_mat - exp_frozen).astype(np.float32)

    # Mean-shift-adjusted frozen residual (subtracts scalar domain offset per direction, keeps frozen shape!)
    resid_aligned = np.full((L, L), np.nan, dtype=np.float32)
    rf = y_va_f - pred_tr_f
    rb = y_va_b - pred_tr_b
    resid_aligned[ii_f, jj_f] = (rf - rf.mean()).astype(np.float32)
    resid_aligned[ii_b, jj_b] = (rb - rb.mean()).astype(np.float32)

    # Diagnostic R^2 of frozen structural model on train and on val (shape variance explained)
    def r2_shape(y, yhat):
        # Variance explained after scalar mean alignment (captures shape fit)
        r = (y - yhat) - np.mean(y - yhat)
        return float(1.0 - np.var(r) / max(np.var(y), 1e-12))

    # Also refit on val itself (purely for invariance check against frozen)
    bv_f, _, _, _ = np.linalg.lstsq(X_f, y_va_f, rcond=None)
    bv_b, _, _, _ = np.linalg.lstsq(X_b, y_va_b, rcond=None)
    resid_refit = np.full((L, L), np.nan, dtype=np.float32)
    resid_refit[ii_f, jj_f] = (y_va_f - X_f @ bv_f).astype(np.float32)
    resid_refit[ii_b, jj_b] = (y_va_b - X_b @ bv_b).astype(np.float32)

    return {
        "expected_frozen": exp_frozen,
        "resid_frozen": resid_frozen,
        "resid_aligned": resid_aligned,
        "resid_refit": resid_refit,
        "r2_train_fwd": round(r2_shape(y_tr_f, pred_tr_f), 4),
        "r2_train_bwd": round(r2_shape(y_tr_b, pred_tr_b), 4),
        "r2_val_fwd":   round(r2_shape(y_va_f, pred_tr_f), 4),
        "r2_val_bwd":   round(r2_shape(y_va_b, pred_tr_b), 4),
        "frozen_vs_refit_r": round(offdiag_corr(resid_aligned, resid_refit), 4),
    }


def offdiag_corr(A: np.ndarray, B: np.ndarray) -> float:
    mask = ~np.eye(A.shape[0], dtype=bool)
    a, b = A[mask].astype(np.float64), B[mask].astype(np.float64)
    v = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[v], b[v])[0, 1])


def upper_corr(A: np.ndarray, B: np.ndarray) -> float:
    ii, jj = np.triu_indices(A.shape[0], 1)
    a, b = A[ii, jj].astype(np.float64), B[ii, jj].astype(np.float64)
    v = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[v], b[v])[0, 1])


def asym_stats(M: np.ndarray):
    """Directional asymmetry A[i, j] = M[i, j] - M[j, i] for i < j (positive = forward > backward)."""
    ii, jj = np.triu_indices(L, 1)
    fwd = M[ii, jj].astype(np.float64)
    bwd = M[jj, ii].astype(np.float64)
    diff = fwd - bwd
    dL = jj - ii

    # Lag profile of asymmetry for dL = 1..20
    lag_asym = {}
    for lag in range(1, 21):
        m = (dL == lag)
        lag_asym[str(lag)] = round(float(np.mean(diff[m])), 5)

    # 4x4 phase asymmetry (for upper triangle p_early -> p_late vs p_late -> p_early)
    p44_fwd = np.zeros((4, 4))
    p44_bwd = np.zeros((4, 4))
    for p1 in range(4):
        for p2 in range(4):
            m = (ii % 4 == p1) & (jj % 4 == p2) & (dL <= 20)
            p44_fwd[p1, p2] = float(np.mean(fwd[m]))
            p44_bwd[p1, p2] = float(np.mean(bwd[m]))

    # Depth-zone asymmetry (Early 0-11, Mid 12-27, Late 28-39)
    zones = [("early(0-11)", 0, 12), ("mid(12-27)", 12, 28), ("late(28-39)", 28, 40)]
    zone_asym = {}
    for z1, a1, b1 in zones:
        for z2, a2, b2 in zones:
            if a1 > a2:
                continue
            m = (ii >= a1) & (ii < b1) & (jj >= a2) & (jj < b2)
            if np.any(m):
                zone_asym[f"{z1}->{z2}"] = {
                    "fwd": round(float(np.mean(fwd[m])), 5),
                    "bwd": round(float(np.mean(bwd[m])), 5),
                    "diff": round(float(np.mean(diff[m])), 5),
                    "frac_fwd_gt_bwd": round(float(np.mean(diff[m] > 0)), 4),
                }

    return {
        "mean_fwd": round(float(np.mean(fwd)), 5),
        "mean_bwd": round(float(np.mean(bwd)), 5),
        "mean_diff_fwd_minus_bwd": round(float(np.mean(diff)), 5),
        "frac_fwd_gt_bwd": round(float(np.mean(diff > 0)), 4),
        "corr_fwd_vs_bwd": round(float(np.corrcoef(fwd, bwd)[0, 1]), 4),
        "lag_asym": lag_asym,
        "p44_fwd": np.round(p44_fwd, 5).tolist(),
        "p44_bwd": np.round(p44_bwd, 5).tolist(),
        "p44_diff": np.round(p44_fwd - p44_bwd, 5).tolist(),
        "zone_asym": zone_asym,
    }


def bootstrap_bidir_asym(res: dict, clusters: np.ndarray, B: int = 1000, seed: int = 42):
    """Turn-clustered bootstrap for global forward-minus-backward asymmetry (Pass 1 & Pass 2)
    and per-pair Pass 2 asymmetry significance!
    """
    uniq = np.unique(clusters)
    n_cl = len(uniq)

    # Map pair_ptr to (i, j)
    pairs = [(i, j) for i in range(L) for j in range(L) if i != j]
    pair_to_idx = {p: k for k, p in enumerate(pairs)}
    ii_f, jj_f = np.triu_indices(L, 1)
    fwd_idxs = np.array([pair_to_idx[(int(i), int(j))] for i, j in zip(ii_f, jj_f)])
    bwd_idxs = np.array([pair_to_idx[(int(j), int(i))] for i, j in zip(ii_f, jj_f)])

    # Sum per-cluster KL for baseline and models
    def cluster_sums(arr):
        out = np.zeros((n_cl, arr.shape[0]), dtype=np.float64)
        for k, c in enumerate(uniq):
            out[k] = arr[:, clusters == c].sum(axis=1)
        return out

    u0_cl   = cluster_sums(res["U0_te_tok"])       # [n_cl, L]
    utg_cl  = cluster_sums(res["Utg_te_tok"])      # [n_cl, L]
    raw_cl  = cluster_sums(res["per_tok_raw_kl"])  # [n_cl, 1560]
    cond_cl = cluster_sums(res["per_tok_cond_kl"]) # [n_cl, 1560]

    rng = np.random.default_rng(seed)
    boot_raw_diff  = np.zeros(B)
    boot_cond_diff = np.zeros(B)
    boot_cond_fwd  = np.zeros(B)
    boot_cond_bwd  = np.zeros(B)
    # Track per-zone (early/mid/late) conditioned asymmetry CIs
    zones = [(0, 12), (12, 28), (28, 40)]
    z_masks = {}
    for a1, b1 in zones:
        for a2, b2 in zones:
            if a1 > a2:
                continue
            key = f"({a1}-{b1-1})->({a2}-{b2-1})"
            z_masks[key] = (ii_f >= a1) & (ii_f < b1) & (jj_f >= a2) & (jj_f < b2)
    boot_zones = {k: np.zeros(B) for k in z_masks}

    tgt_fwd = jj_f
    tgt_bwd = ii_f

    for b in range(B):
        idx = rng.integers(0, n_cl, size=n_cl)
        u0_b  = u0_cl[idx].sum(axis=0)
        utg_b = utg_cl[idx].sum(axis=0)
        r_b   = raw_cl[idx].sum(axis=0)
        c_b   = cond_cl[idx].sum(axis=0)

        sr_f = 1.0 - r_b[fwd_idxs] / np.maximum(u0_b[tgt_fwd], 1e-12)
        sr_b = 1.0 - r_b[bwd_idxs] / np.maximum(u0_b[tgt_bwd], 1e-12)
        sc_f = 1.0 - c_b[fwd_idxs] / np.maximum(utg_b[tgt_fwd], 1e-12)
        sc_b = 1.0 - c_b[bwd_idxs] / np.maximum(utg_b[tgt_bwd], 1e-12)

        boot_raw_diff[b]  = float(np.mean(sr_f - sr_b))
        boot_cond_diff[b] = float(np.mean(sc_f - sc_b))
        boot_cond_fwd[b]  = float(np.mean(sc_f))
        boot_cond_bwd[b]  = float(np.mean(sc_b))
        for k, zm in z_masks.items():
            boot_zones[k][b] = float(np.mean(sc_f[zm] - sc_b[zm]))

    def ci_and_p(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p2 = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
        return [round(float(lo), 5), round(float(hi), 5)], round(p2, 4)

    r_ci, r_p = ci_and_p(boot_raw_diff)
    c_ci, c_p = ci_and_p(boot_cond_diff)
    z_out = {}
    for k, arr in boot_zones.items():
        zci, zp = ci_and_p(arr)
        z_out[k] = {"ci95": zci, "p_two_sided": zp}

    return {
        "raw_asym_ci95": r_ci, "raw_asym_p2": r_p,
        "cond_asym_ci95": c_ci, "cond_asym_p2": c_p,
        "cond_fwd_ci95": [round(float(x), 5) for x in np.percentile(boot_cond_fwd, [2.5, 97.5])],
        "cond_bwd_ci95": [round(float(x), 5) for x in np.percentile(boot_cond_bwd, [2.5, 97.5])],
        "zone_cond_asym_boot": z_out,
    }


def extract_exceptional_pairs(R_list: list, labels: list, top_n: int = 15):
    """Find layer pairs (i, j) that are CONSISTENTLY exceptional across all supplied Pass 3
    residual matrices (e.g. Within-A IQ2, A->B IQ2, B->A IQ2, Within-A Q4, B->A Q4).
    Uses z-scored residuals per matrix, then ranks by minimum-across-runs (worst-case consistency)
    and mean z-score!
    """
    mask = ~np.eye(L, dtype=bool)
    z_mats = []
    for R in R_list:
        vals = R[mask]
        sd = float(np.nanstd(vals))
        mu = float(np.nanmean(vals))
        Z = (R - mu) / max(sd, 1e-8)
        z_mats.append(Z)
    Z_stack = np.stack(z_mats, axis=0)  # [M, 40, 40]
    Z_mean = np.nanmean(Z_stack, axis=0)
    Z_min  = np.nanmin(Z_stack, axis=0)
    Z_max  = np.nanmax(Z_stack, axis=0)

    pos_rows = []
    neg_rows = []
    for i in range(L):
        for j in range(L):
            if i == j:
                continue
            zm = float(Z_mean[i, j])
            zmin = float(Z_min[i, j])
            zmax = float(Z_max[i, j])
            rec = {
                "i": i, "j": j,
                "dir": "fwd" if i < j else "bwd",
                "dL": abs(j - i),
                "phase": f"P{i%4}->P{j%4}",
                "mean_z": round(zm, 3),
                "min_z": round(zmin, 3),
                "max_z": round(zmax, 3),
                "per_run_z": {lbl: round(float(Z_stack[k, i, j]), 2) for k, lbl in enumerate(labels)},
                "per_run_R": {lbl: round(float(R_list[k][i, j]), 5) for k, lbl in enumerate(labels)},
                "reverse_mean_z": round(float(Z_mean[j, i]), 3),
                "asym_z": round(float(Z_mean[i, j] - Z_mean[j, i]), 3),
            }
            if zmin > 0:  # positive in EVERY single split/session/quant!
                pos_rows.append(rec)
            if zmax < 0:  # negative in EVERY single split/session/quant!
                neg_rows.append(rec)

    pos_rows.sort(key=lambda r: (r["min_z"], r["mean_z"]), reverse=True)
    neg_rows.sort(key=lambda r: (r["max_z"], r["mean_z"]))

    # Also find strongest consistent DIRECTIONAL ASYMMETRIES in Pass 3 (i < j)
    asym_stack = np.stack([Z - Z.T for Z in z_mats], axis=0)  # [M, 40, 40]
    asym_mean = np.nanmean(asym_stack, axis=0)
    asym_min  = np.nanmin(asym_stack, axis=0)
    asym_max  = np.nanmax(asym_stack, axis=0)
    asym_fwd_dom = []
    asym_bwd_dom = []
    for i in range(L):
        for j in range(i + 1, L):
            rec = {
                "i": i, "j": j, "dL": j - i, "phase": f"P{i%4}<->P{j%4}",
                "mean_asym_z": round(float(asym_mean[i, j]), 3),
                "min_asym_z":  round(float(asym_min[i, j]), 3),
                "max_asym_z":  round(float(asym_max[i, j]), 3),
                "fwd_mean_z":  round(float(Z_mean[i, j]), 3),
                "bwd_mean_z":  round(float(Z_mean[j, i]), 3),
            }
            if asym_min[i, j] > 0:
                asym_fwd_dom.append(rec)
            elif asym_max[i, j] < 0:
                asym_bwd_dom.append(rec)
    asym_fwd_dom.sort(key=lambda r: r["mean_asym_z"], reverse=True)
    asym_bwd_dom.sort(key=lambda r: r["mean_asym_z"])

    return {
        "n_consistently_pos": len(pos_rows),
        "n_consistently_neg": len(neg_rows),
        "top_positive": pos_rows[:top_n],
        "top_negative": neg_rows[:top_n],
        "top_asym_fwd_gt_bwd": asym_fwd_dom[:12],
        "top_asym_bwd_gt_fwd": asym_bwd_dom[:12],
    }


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("[bidir_3pass] Loading archived IQ2_XS and Q4_K_M routing captures (Sessions A & B)...")

    A_iq2 = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", "conv_geometry_84turns", "turn_id")
    A_q4  = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_q4",  "conv_geometry_84turns", "turn_id")
    B_iq2 = load_bundle(f"{BONSAI}/data/fq_pilot_1qC4/extract",     f"{BONSAI}/data/fq_pilot_1qC4/probe_iq2",     "swappo_26120721-1qC4",  "span_id")
    B_q4  = load_bundle(f"{BONSAI}/data/fq_pilot_1qC4/extract",     f"{BONSAI}/data/fq_pilot_1qC4/probe_q4",      "swappo_26120721-1qC4",  "span_id")

    # Primary: generated assistant tokens (think + reply) — matches four_beat_audit.py
    A_gen = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    B_gen = np.array([i for i, s in enumerate(B_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)

    A_turns = np.unique(A_iq2["clusters"][A_gen])
    cut_turn = A_turns[int(0.7 * len(A_turns))]
    A_tr = A_gen[A_iq2["clusters"][A_gen] < cut_turn]
    A_te = A_gen[A_iq2["clusters"][A_gen] >= cut_turn]

    # Secondary robustness check: all non-meta/system tokens (user + think + reply) for higher N!
    A_all = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s not in ("meta", "system")], dtype=np.int32)
    B_all = np.array([i for i, s in enumerate(B_iq2["seg_types"]) if s not in ("meta", "system")], dtype=np.int32)

    print(f"  Gen splits: A_tr={len(A_tr)} (29 turns), A_te={len(A_te)} (13 turns), A_gen={len(A_gen)}, B_gen={len(B_gen)}")
    print(f"  All non-meta splits: A_all={len(A_all)}, B_all={len(B_all)}")

    runs = {}
    specs = [
        ("AA_iq2",     A_iq2, A_tr,  A_iq2, A_te,  True),
        ("AA_q4",      A_q4,  A_tr,  A_q4,  A_te,  True),
        ("AB_iq2",     A_iq2, A_gen, B_iq2, B_gen, True),
        ("AB_q4",      A_q4,  A_gen, B_q4,  B_gen, False),
        ("BA_iq2",     B_iq2, B_gen, A_iq2, A_gen, True),
        ("BA_q4",      B_q4,  B_gen, A_q4,  A_gen, True),
        ("AB_all_iq2", A_iq2, A_all, B_iq2, B_all, False),
        ("BA_all_iq2", B_iq2, B_all, A_iq2, A_all, False),
    ]

    for idx_s, (name, tr_b, tr_i, te_b, te_i, need_tok) in enumerate(specs, 1):
        print(f"\n[{idx_s}/{len(specs)}] Running bidirectional 40x40 Pass 1 & Pass 2: {name} (N_tr={len(tr_i)}, N_te={len(te_i)})...")
        r = run_bidir_passes_1_2(tr_b, tr_i, te_b, te_i, alpha=4.0, K=16, return_per_token=need_tok)
        p3 = fit_and_apply_pass3(r["cond_kl_oof"], r["cond_kl_te"], include_depth=False)
        p3_depth = fit_and_apply_pass3(r["cond_kl_oof"], r["cond_kl_te"], include_depth=True)
        r["pass3"] = p3
        r["pass3_depth"] = p3_depth

        a_raw  = asym_stats(r["raw_kl_te"])
        a_cond = asym_stats(r["cond_kl_te"])
        a_res  = asym_stats(p3["resid_aligned"])
        a_r16  = asym_stats(r["cond_r16_te"])

        boot = None
        if need_tok:
            boot = bootstrap_bidir_asym(r, te_b["clusters"][te_i], B=1000, seed=100 + idx_s)

        r["summary"] = {
            "elapsed_s": r["elapsed_s"],
            "N_tr": int(len(tr_i)), "N_te": int(len(te_i)),
            "beta_tok": r["beta_tok"],
            "mean_U0_bits": round(float(r["U0_te"].mean()), 4),
            "mean_Ugram_bits": round(float(r["Ugram_te"].mean()), 4),
            "mean_Utg_bits": round(float(r["Utg_te"].mean()), 4),
            "frac_U0_explained_by_tg": round(float(1.0 - r["Utg_te"].mean() / r["U0_te"].mean()), 4),
            "mean_R0": round(float(r["R0_te"].mean()), 4),
            "mean_Rtg": round(float(r["Rtg_te"].mean()), 4),
            "mean_tau_raw": round(float(np.nanmean(r["tau_raw"])), 3),
            "mean_tau_cond": round(float(np.nanmean(r["tau_cond"])), 3),
            "kl_vs_r16_raw_r": round(offdiag_corr(r["raw_kl_te"], r["raw_r16_te"]), 4),
            "kl_vs_r16_cond_r": round(offdiag_corr(r["cond_kl_te"], r["cond_r16_te"]), 4),
            "pass1_raw": a_raw,
            "pass2_cond": a_cond,
            "pass2_cond_r16": {
                "mean_fwd": a_r16["mean_fwd"],
                "mean_bwd": a_r16["mean_bwd"],
                "mean_diff_fwd_minus_bwd": a_r16["mean_diff_fwd_minus_bwd"],
                "frac_fwd_gt_bwd": a_r16["frac_fwd_gt_bwd"],
            },
            "pass3_resid": {
                "r2_train_fwd": p3["r2_train_fwd"],
                "r2_train_bwd": p3["r2_train_bwd"],
                "r2_val_fwd": p3["r2_val_fwd"],
                "r2_val_bwd": p3["r2_val_bwd"],
                "frozen_vs_refit_r": p3["frozen_vs_refit_r"],
                "asym": a_res,
            },
            "pass3_depth_resid": {
                "r2_train_fwd": p3_depth["r2_train_fwd"],
                "r2_train_bwd": p3_depth["r2_train_bwd"],
                "r2_val_fwd": p3_depth["r2_val_fwd"],
                "r2_val_bwd": p3_depth["r2_val_bwd"],
                "frozen_vs_refit_r": p3_depth["frozen_vs_refit_r"],
            },
            "bootstrap": boot,
        }
        runs[name] = r

        bstr = ""
        if boot:
            bstr = f" | boot CI={boot['cond_asym_ci95']} (p={boot['cond_asym_p2']})"
        print(f"  done in {r['elapsed_s']}s | beta_tok={r['beta_tok']} | U0={r['U0_te'].mean():.3f}b -> U_tg={r['Utg_te'].mean():.3f}b")
        print(f"  Pass 1 Raw  KL-skill: fwd={a_raw['mean_fwd']:.4f}, bwd={a_raw['mean_bwd']:.4f}, diff={a_raw['mean_diff_fwd_minus_bwd']:+.4f} (fwd>bwd: {a_raw['frac_fwd_gt_bwd']:.1%})")
        print(f"  Pass 2 Cond KL-skill: fwd={a_cond['mean_fwd']:.4f}, bwd={a_cond['mean_bwd']:.4f}, diff={a_cond['mean_diff_fwd_minus_bwd']:+.4f} (fwd>bwd: {a_cond['frac_fwd_gt_bwd']:.1%}){bstr}")
        print(f"  Pass 2 Cond R@16-norm: fwd={a_r16['mean_fwd']:.4f}, bwd={a_r16['mean_bwd']:.4f}, diff={a_r16['mean_diff_fwd_minus_bwd']:+.4f} | r(KL, R16)={r['summary']['kl_vs_r16_cond_r']:.4f}")
        print(f"  Pass 3 Struct R^2 (val): fwd={p3['r2_val_fwd']:.4f}, bwd={p3['r2_val_bwd']:.4f} | frozen-vs-refit r={p3['frozen_vs_refit_r']:.4f}")

    # Cross-session & Cross-quant replication diagnostics
    def corr_pair(k1, k2, field):
        if field == "pass3":
            m1, m2 = runs[k1]["pass3"]["resid_aligned"], runs[k2]["pass3"]["resid_aligned"]
        else:
            m1, m2 = runs[k1][field], runs[k2][field]
        return {
            "all_1560_r": round(offdiag_corr(m1, m2), 4),
            "fwd_780_r":  round(upper_corr(m1, m2), 4),
            "bwd_780_r":  round(upper_corr(m1.T, m2.T), 4),
            "asym_780_r": round(upper_corr(m1 - m1.T, m2 - m2.T), 4),
        }

    replication = {
        "pass1_raw": {
            "IQ2_vs_Q4_withinA": corr_pair("AA_iq2", "AA_q4", "raw_kl_te"),
            "IQ2_vs_Q4_BA":      corr_pair("BA_iq2", "BA_q4", "raw_kl_te"),
            "withinA_vs_AB":     corr_pair("AA_iq2", "AB_iq2", "raw_kl_te"),
            "withinA_vs_BA":     corr_pair("AA_iq2", "BA_iq2", "raw_kl_te"),
            "AB_vs_BA":          corr_pair("AB_iq2", "BA_iq2", "raw_kl_te"),
            "AB_gen_vs_all":     corr_pair("AB_iq2", "AB_all_iq2", "raw_kl_te"),
            "BA_gen_vs_all":     corr_pair("BA_iq2", "BA_all_iq2", "raw_kl_te"),
        },
        "pass2_cond": {
            "IQ2_vs_Q4_withinA": corr_pair("AA_iq2", "AA_q4", "cond_kl_te"),
            "IQ2_vs_Q4_BA":      corr_pair("BA_iq2", "BA_q4", "cond_kl_te"),
            "withinA_vs_AB":     corr_pair("AA_iq2", "AB_iq2", "cond_kl_te"),
            "withinA_vs_BA":     corr_pair("AA_iq2", "BA_iq2", "cond_kl_te"),
            "AB_vs_BA":          corr_pair("AB_iq2", "BA_iq2", "cond_kl_te"),
            "AB_gen_vs_all":     corr_pair("AB_iq2", "AB_all_iq2", "cond_kl_te"),
            "BA_gen_vs_all":     corr_pair("BA_iq2", "BA_all_iq2", "cond_kl_te"),
        },
        "pass3_resid": {
            "IQ2_vs_Q4_withinA": corr_pair("AA_iq2", "AA_q4", "pass3"),
            "IQ2_vs_Q4_BA":      corr_pair("BA_iq2", "BA_q4", "pass3"),
            "withinA_vs_AB":     corr_pair("AA_iq2", "AB_iq2", "pass3"),
            "withinA_vs_BA":     corr_pair("AA_iq2", "BA_iq2", "pass3"),
            "AB_vs_BA":          corr_pair("AB_iq2", "BA_iq2", "pass3"),
            "AB_gen_vs_all":     corr_pair("AB_iq2", "AB_all_iq2", "pass3"),
            "BA_gen_vs_all":     corr_pair("BA_iq2", "BA_all_iq2", "pass3"),
        },
    }

    # Exceptional relationships consistent across ALL 6 primary gen splits (Within-A IQ2/Q4, A->B IQ2/Q4, B->A IQ2/Q4)
    core_keys = ["AA_iq2", "AA_q4", "AB_iq2", "AB_q4", "BA_iq2", "BA_q4"]
    exceptional = extract_exceptional_pairs(
        [runs[k]["pass3"]["resid_aligned"] for k in core_keys],
        core_keys,
        top_n=20,
    )
    exceptional_depth = extract_exceptional_pairs(
        [runs[k]["pass3_depth"]["resid_aligned"] for k in core_keys],
        core_keys,
        top_n=20,
    )
    # Also compute cross-session ONLY consistency (A->B and B->A across IQ2 & Q4)
    xsession_keys = ["AB_iq2", "AB_q4", "BA_iq2", "BA_q4"]
    exceptional_xsession = extract_exceptional_pairs(
        [runs[k]["pass3"]["resid_aligned"] for k in xsession_keys],
        xsession_keys,
        top_n=15,
    )

    # Save compressed arrays for rendering & further inspection
    npz_dict = {}
    for k, r in runs.items():
        npz_dict[f"{k}_U0"]          = r["U0_te"]
        npz_dict[f"{k}_Ugram"]       = r["Ugram_te"]
        npz_dict[f"{k}_Utg"]         = r["Utg_te"]
        npz_dict[f"{k}_raw_kl"]      = r["raw_kl_te"]
        npz_dict[f"{k}_cond_kl"]     = r["cond_kl_te"]
        npz_dict[f"{k}_raw_r16"]     = r["raw_r16_te"]
        npz_dict[f"{k}_cond_r16"]    = r["cond_r16_te"]
        npz_dict[f"{k}_pass3_exp"]   = r["pass3"]["expected_frozen"]
        npz_dict[f"{k}_pass3_res"]   = r["pass3"]["resid_aligned"]
        npz_dict[f"{k}_pass3_rawres"] = r["pass3"]["resid_frozen"]
        npz_dict[f"{k}_pass3_refit"] = r["pass3"]["resid_refit"]
        npz_dict[f"{k}_pass3d_res"]  = r["pass3_depth"]["resid_aligned"]
    np.savez_compressed(f"{OUT_DIR}/bidir_3pass_matrices.npz", **npz_dict)

    summary = {
        "protocol": "bidir_3pass_40x40_v1",
        "total_elapsed_s": round(time.time() - t0, 2),
        "runs": {k: r["summary"] for k, r in runs.items()},
        "replication": replication,
        "exceptional_all6": exceptional,
        "exceptional_depth_all6": exceptional_depth,
        "exceptional_cross_session4": exceptional_xsession,
    }
    with open(f"{OUT_DIR}/bidir_3pass_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ REPLICATION SUMMARY ================")
    for p in ("pass1_raw", "pass2_cond", "pass3_resid"):
        print(f"  {p}:")
        for k, v in replication[p].items():
            print(f"    {k:20s}: all={v['all_1560_r']:+.4f} | fwd={v['fwd_780_r']:+.4f} | bwd={v['bwd_780_r']:+.4f} | asym={v['asym_780_r']:+.4f}")

    print("\n================ TOP EXCEPTIONAL POSITIVE (ALL 6 RUNS) ================")
    for rec in exceptional["top_positive"][:10]:
        print(f"  L{rec['i']:02d} -> L{rec['j']:02d} ({rec['dir']}, dL={rec['dL']:2d}, {rec['phase']:8s}): mean_z={rec['mean_z']:+.2f}, min_z={rec['min_z']:+.2f}, rev_z={rec['reverse_mean_z']:+.2f}")

    print("\n================ TOP EXCEPTIONAL NEGATIVE (ALL 6 RUNS) ================")
    for rec in exceptional["top_negative"][:10]:
        print(f"  L{rec['i']:02d} -> L{rec['j']:02d} ({rec['dir']}, dL={rec['dL']:2d}, {rec['phase']:8s}): mean_z={rec['mean_z']:+.2f}, max_z={rec['max_z']:+.2f}, rev_z={rec['reverse_mean_z']:+.2f}")

    print(f"\n[bidir_3pass] Complete in {summary['total_elapsed_s']}s -> {OUT_DIR}/bidir_3pass_summary.json")


if __name__ == "__main__":
    main()
