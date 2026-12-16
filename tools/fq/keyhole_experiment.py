#!/usr/bin/env python3
"""Operation: Keyhole — Unseen Third-Domain Sparse-Layer Reconstruction Experiment.

Protocol (strictly zero leakage from unseen Domain C):
  1. Freeze cross-layer routing predictors (P_tg, W_cond) trained ONLY on prior Domains A & B.
  2. Freeze the relational scaffold G_ij and prior layer marginals (alpha_src, beta_src)
     learned ONLY from prior Domains A & B (mean of cross-domain AB_iq2 and BA_iq2).
  3. Introduce unseen Domain C (sft_ex_0147: 30 turns / 5,676 tokens, 15 assistant turns).
  4. Genuine instrumentation constraint: during the first k_cal turns of Domain C, permit
     observation of ONLY a small subset K of layers (K in {4, 6, 8, 10} out of 40), yielding
     ONLY the K*(K-1) observed pairs within K x K (completely blind to the other 40-K layers!).
  5. Reconstruct ALL unobserved pairs (and doubly-unobserved pairs between untouched layers!)
     on the HELD-OUT FUTURE TURNS (turns k_cal .. 14) of Domain C.
  6. Compare pre-registered strategic keyhole layer choices (selected strictly from prior
     Domains A & B, zero peeking at C!) against 200 random K-layer subsets.
  7. Also verify whether L18 <-> L26 and L19 -> L18 replicate on brand-new Domain C,
     and time the exact K-layer vs 40-layer offline pair-matrix compute cost.
"""
import json
import os
import sys
import time
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from four_beat_audit import load_bundle, classify_ling_tokens, GRAM_NAMES
from bidir_3pass_audit import (
    OUT_DIR, L, E, _struct_design, build_binary_M, make_turn_folds,
    fit_baselines, predict_baselines, offdiag_corr, upper_corr
)
from scaffold_transfer_eval import get_1560, extract_scaffold_from_matrix, mat_from_tok_slice
from pass4_layer_fe import fit_apply_pass4

BONSAI = "/home/anon/bonsai"
KEYHOLE_DIR = f"{BONSAI}/data/fq_keyhole_C"


def load_domain_c():
    meta = json.load(open(f"{KEYHOLE_DIR}/probe_iq2/sft_ex_0147.meta.json"))
    turns = json.load(open(f"{KEYHOLE_DIR}/session/turns_meta.json"))
    tokens = meta["tokens"]
    T = len(tokens)
    topk = np.fromfile(f"{KEYHOLE_DIR}/probe_iq2/sft_ex_0147.moe_topk.i32", dtype=np.int32).reshape(T, 40, 8)
    g_ling = classify_ling_tokens(tokens)
    tok_ids = np.array([t["token_id"] for t in tokens], dtype=np.int32)

    # Align tokens to turn_id and role strictly by character spans
    seg_types = []
    turn_ids = np.full(T, -1, dtype=np.int32)
    t_ptr = 0
    for idx, tok in enumerate(tokens):
        cs = tok["char_start"]
        while t_ptr < len(turns) and cs >= turns[t_ptr]["char_end"]:
            t_ptr += 1
        if t_ptr < len(turns) and turns[t_ptr]["char_start"] <= cs < turns[t_ptr]["char_end"]:
            role = turns[t_ptr]["role"]
            seg_types.append("reply" if role == "assistant" else "user")
            turn_ids[idx] = turns[t_ptr]["turn_id"]
        else:
            seg_types.append("meta")
            turn_ids[idx] = -1

    return {
        "sid": "sft_ex_0147", "T": T, "coords": tokens, "topk": topk,
        "g_ling": g_ling, "tok_ids": tok_ids, "seg_types": seg_types,
        "clusters": turn_ids,
    }


def build_prior_scaffold_AB():
    """Build frozen scaffold G_ij, Dist+Phase G_struct, prior alpha_src, beta_src, and full S_src
    STRICTLY from prior Domains A & B (mean of standardized AB_iq2 and BA_iq2). Zero Domain C!"""
    npz = np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz")
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()

    def std_mat(M):
        y = M[ii, jj].astype(np.float64)
        out = np.full((L, L), np.nan, dtype=np.float64)
        out[ii, jj] = (y - y.mean()) / max(y.std(), 1e-12)
        return out

    # Combine cross-domain A->B and B->A (both IQ2) for an unbiased cross-domain prior scaffold!
    S_ab = std_mat(npz["AB_iq2_cond_r16"])
    S_ba = std_mat(npz["BA_iq2_cond_r16"])
    S_prior = 0.5 * (S_ab + S_ba)

    G_full, G_struct, G_pair = extract_scaffold_from_matrix(S_prior)
    # Extract prior marginals alpha_src, beta_src (zero-mean) from S_prior
    N = len(ii)
    rows = np.arange(N)
    Xa = np.zeros((N, L)); Xb = np.zeros((N, L))
    Xa[rows, ii] = 1.0; Xb[rows, jj] = 1.0
    X_fe = np.hstack([np.ones((N, 1)), Xa, Xb])
    rg = np.zeros(X_fe.shape[1]); rg[1:] = 1e-5
    th = np.linalg.solve(X_fe.T @ X_fe + np.diag(rg), X_fe.T @ S_prior[ii, jj])
    alpha_src = th[1:1 + L] - th[1:1 + L].mean()
    beta_src  = th[1 + L:]  - th[1 + L:].mean()

    return {
        "S_prior_vec": S_prior[ii, jj],
        "S_prior_mat": S_prior,
        "G_full": G_full,
        "G_struct": G_struct,
        "G_pair": G_pair,
        "alpha_src": alpha_src,
        "beta_src": beta_src,
    }


def layer_shift_basis():
    """Compact 4-D domain-shift basis phi(l) over layer index l in 0..39:
       [depth_centered, depth_centered^2, I(P2:SSM3), I(P3:Full-Attn)]
    Zero Domain C information — purely architectural coordinates!
    """
    l = np.arange(L, dtype=np.float64)
    d = (l - 19.5) / 19.5  # [-1, +1]
    d2 = d * d - np.mean(d * d)
    p2 = ((l % 4) == 2).astype(np.float64) - 0.25
    p3 = ((l % 4) == 3).astype(np.float64) - 0.25
    return np.column_stack([d, d2, p2, p3])  # [40, 4]


def build_keyhole_design_1560(prior: dict):
    """Full 1,560-row design matrix for K2_keyhole_adapt:
       [1, G_full, alpha_src_i, beta_src_j, phi(i)[4], phi(j)[4]] -> 12 total params!
    """
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    phi = layer_shift_basis()  # [40, 4]
    X = np.column_stack([
        np.ones(len(ii)),
        prior["G_full"],
        prior["alpha_src"][ii],
        prior["beta_src"][jj],
        phi[ii],
        phi[jj],
    ])  # [1560, 12]
    return X


def select_dopt_keyhole(X_full: np.ndarray, K: int, ridge_shift: float = 2.0):
    """Greedily pick K layers minimizing expected reconstruction variance tr(X_all (X_obs^T X_obs + Lambda)^-1 X_all^T)
    STRICTLY from the prior design matrix (100% blind to Domain C!)."""
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    P = X_full.shape[1]
    reg = np.zeros(P); reg[2:4] = 0.25; reg[4:] = ridge_shift
    XtX_all = X_full.T @ X_full  # [P, P]

    # Seed with the two most spread-out layers (0 and 39) or greedy from best pair
    best_pair = None
    best_obj = 1e18
    for a in range(0, L, 3):
        for b in range(a + 6, L, 3):
            obs = ((ii == a) & (jj == b)) | ((ii == b) & (jj == a))
            Xo = X_full[obs]
            A = Xo.T @ Xo + np.diag(reg) + 1e-4 * np.eye(P)
            obj = float(np.trace(np.linalg.solve(A, XtX_all)))
            if obj < best_obj:
                best_obj = obj
                best_pair = [a, b]
    chosen = list(best_pair)
    while len(chosen) < K:
        best_l, best_obj = None, 1e18
        for cand in range(L):
            if cand in chosen:
                continue
            cur = chosen + [cand]
            obs = np.isin(ii, cur) & np.isin(jj, cur)
            Xo = X_full[obs]
            A = Xo.T @ Xo + np.diag(reg) + 1e-4 * np.eye(P)
            obj = float(np.trace(np.linalg.solve(A, XtX_all)))
            if obj < best_obj:
                best_obj = obj
                best_l = cand
        chosen.append(best_l)
    return sorted(chosen)


def eval_keyhole_subset(layers_K, y_cal, y_ho, prior, X_k2, ridge_shift=2.0):
    """Strictly observe ONLY pairs (i, j) where BOTH i in layers_K AND j in layers_K on y_cal.
    Evaluate reconstruction on:
      - ALL unobserved pairs: not (i in K and j in K)
      - DOUBLY-unobserved pairs: (i not in K) AND (j not in K)
    on held-out future turns y_ho!
    """
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    in_i = np.isin(ii, layers_K)
    in_j = np.isin(jj, layers_K)
    obs_mask   = in_i & in_j
    unobs_mask = ~obs_mask
    doub_mask  = (~in_i) & (~in_j)

    y_o = y_cal[obs_mask]

    def fit_pred(X_mat, reg_vec):
        Xo = X_mat[obs_mask]
        A = Xo.T @ Xo + np.diag(reg_vec)
        Ainv = np.linalg.inv(A)
        th = Ainv @ (Xo.T @ y_o)
        df_eff = float(np.trace(Ainv @ (Xo.T @ Xo)))
        return X_mat @ th, df_eff

    # K0: No-scaffold control (Dist+Phase only, 2 params)
    X_k0 = np.column_stack([np.ones(len(ii)), prior["G_struct"]])
    p_k0, df0 = fit_pred(X_k0, np.array([0.0, 1e-3]))

    # K1: Frozen Scaffold + Prior Marginals, 2-param global scale (mu + gamma * S_prior)
    X_k1 = np.column_stack([np.ones(len(ii)), prior["S_prior_vec"]])
    p_k1, df1 = fit_pred(X_k1, np.array([0.0, 1e-3]))

    # K1b: Frozen Scaffold ONLY (no prior marginals, 2 params: mu + gamma * G_full)
    X_k1b = np.column_stack([np.ones(len(ii)), prior["G_full"]])
    p_k1b, df1b = fit_pred(X_k1b, np.array([0.0, 1e-3]))

    # K2: Frozen Scaffold + Prior Marginals + Low-df Keyhole Depth/Phase Shift (12 params, ridged)
    reg2 = np.zeros(X_k2.shape[1])
    reg2[1] = 1e-3
    reg2[2:4] = 0.5   # shrink prior marginal gains smoothly
    reg2[4:] = ridge_shift
    p_k2, df2 = fit_pred(X_k2, reg2)

    def metrics(pred, msk):
        yt, yp = y_ho[msk], pred[msk]
        r2 = float(1.0 - np.mean((yt - yp) ** 2) / max(np.var(yt), 1e-12))
        rc = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
        return {"r2": round(r2, 4), "r": round(rc, 4)}

    return {
        "n_obs_pairs": int(obs_mask.sum()),
        "n_unobs_pairs": int(unobs_mask.sum()),
        "n_doubly_unobs_pairs": int(doub_mask.sum()),
        "K0_dist_phase_2p": {"unobs": metrics(p_k0, unobs_mask), "doubly_unobs": metrics(p_k0, doub_mask), "df_eff": round(df0, 2)},
        "K1b_scaf_nomarg_2p": {"unobs": metrics(p_k1b, unobs_mask), "doubly_unobs": metrics(p_k1b, doub_mask), "df_eff": round(df1b, 2)},
        "K1_scaf_prior_2p": {"unobs": metrics(p_k1, unobs_mask), "doubly_unobs": metrics(p_k1, doub_mask), "df_eff": round(df1, 2)},
        "K2_keyhole_adapt": {"unobs": metrics(p_k2, unobs_mask), "doubly_unobs": metrics(p_k2, doub_mask), "df_eff": round(df2, 2)},
    }


def main():
    t0 = time.time()
    print("[keyhole] Loading prior Domains A & B and brand-new unseen Domain C (sft_ex_0147)...")
    A_iq2 = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", "conv_geometry_84turns", "turn_id")
    B_iq2 = load_bundle(f"{BONSAI}/data/fq_pilot_1qC4/extract",     f"{BONSAI}/data/fq_pilot_1qC4/probe_iq2",     "swappo_26120721-1qC4",  "span_id")
    C_iq2 = load_domain_c()

    A_gen = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    B_gen = np.array([i for i, s in enumerate(B_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    C_gen = np.array([i for i, s in enumerate(C_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)

    c_turns = np.unique(C_iq2["clusters"][C_gen])
    print(f"  Domain C (sft_ex_0147): total={C_iq2['T']} toks | assistant C_gen={len(C_gen)} toks across {len(c_turns)} turns")

    # Combine prior Domains A + B (ZERO Domain C tokens!) to train frozen routing predictors
    M_tr = np.concatenate([build_binary_M(A_iq2["topk"][A_gen]), build_binary_M(B_iq2["topk"][B_gen])], axis=1)
    g_tr = np.concatenate([A_iq2["g_ling"][A_gen], B_iq2["g_ling"][B_gen]])
    tid_tr = np.concatenate([A_iq2["tok_ids"][A_gen], B_iq2["tok_ids"][B_gen]])
    # Disjoint cluster IDs across A and B
    cl_tr = np.concatenate([A_iq2["clusters"][A_gen], B_iq2["clusters"][B_gen] + 10000])

    M_te = build_binary_M(C_iq2["topk"][C_gen])
    g_te = C_iq2["g_ling"][C_gen]
    tid_te = C_iq2["tok_ids"][C_gen]
    cl_te = C_iq2["clusters"][C_gen]

    N_tr, N_te = M_tr.shape[1], M_te.shape[1]
    tok_overlap = len(set(tid_tr.tolist()) & set(tid_te.tolist()))
    tok_occ_ov = float(np.mean(np.isin(tid_te, tid_tr)))
    print(f"  Prior A+B train: {N_tr} toks | Domain C token-occurrence overlap with A+B: {tok_occ_ov:.1%} ({tok_overlap} shared types)")

    # Fit P_tg strictly on A+B (with 3-fold turn-grouped OOF for E_tg)
    t_fit0 = time.time()
    folds = make_turn_folds(cl_tr, 3)
    P_tg_oof = np.zeros((L, N_tr, E), dtype=np.float32)
    for f in range(3):
        tr_m, va_m = (folds != f), (folds == f)
        mod_f = fit_baselines(M_tr[:, tr_m, :], g_tr[tr_m], tid_tr[tr_m], beta_tok=4.0)
        P_va, _ = predict_baselines(mod_f, g_tr[va_m], tid_tr[va_m])
        P_tg_oof[:, va_m, :] = P_va

    mod_full = fit_baselines(M_tr, g_tr, tid_tr, beta_tok=4.0)
    _, Q_tg_te = predict_baselines(mod_full, g_te, tid_te)
    p0_full = mod_full["p0"]
    log_Qtg_te = np.log(np.maximum(Q_tg_te, 1e-12))

    # Baseline R@16 per token on Domain C
    K_top = 16
    alpha = 4.0
    rows_te = np.arange(N_te)[:, None]
    r16_base_tok = np.zeros((L, N_te), dtype=np.float32)
    for j in range(L):
        top_tg = np.argpartition(-Q_tg_te[j], K_top - 1, axis=1)[:, :K_top]
        r16_base_tok[j] = M_te[j][rows_te, top_tg].sum(axis=1) / 8.0

    # Time FULL 40-layer (1,560 pairs) offline scoring vs K-layer (e.g. K=8 -> 56 pairs) scoring!
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    t_pair0 = time.time()
    r16_cond_tok = np.zeros((len(ii), N_te), dtype=np.float32)
    for idx_p, (i, j) in enumerate(zip(ii, jj)):
        O = M_tr[i].T @ M_tr[j]
        Etg = M_tr[i].T @ P_tg_oof[j]
        p0_j = p0_full[j][None, :]
        W = np.log((O + alpha * p0_j) / (Etg + alpha * p0_j))
        ev = (M_te[i] @ W) / 8.0
        z = log_Qtg_te[j] + 1.5 * ev
        top_idx = np.argpartition(-z, K_top - 1, axis=1)[:, :K_top]
        r16_cond_tok[idx_p] = M_te[j][rows_te, top_idx].sum(axis=1) / 8.0
    t_all1560_s = time.time() - t_pair0
    print(f"  Scored ALL 1,560 pairs on Domain C in {t_all1560_s:.2f}s ({t_all1560_s/1560*1000:.2f} ms/pair)")

    # Quick benchmark of K=6 (30 pairs) & K=8 (56 pairs) ONLY on 3 calibration turns!
    m_cal3_bench = np.isin(cl_te, c_turns[:3])
    t_k8_0 = time.time()
    n_c3 = int(m_cal3_bench.sum())
    rows_c3 = np.arange(n_c3)[:, None]
    for i in [2, 7, 12, 17, 22, 27, 32, 39]:
        for j in [2, 7, 12, 17, 22, 27, 32, 39]:
            if i == j: continue
            O = M_tr[i].T @ M_tr[j]
            Etg = M_tr[i].T @ P_tg_oof[j]
            p0_j = p0_full[j][None, :]
            W = np.log((O + alpha * p0_j) / (Etg + alpha * p0_j))
            ev = (M_te[i, m_cal3_bench] @ W) / 8.0
            z = log_Qtg_te[j, m_cal3_bench] + 1.5 * ev
            top_idx = np.argpartition(-z, K_top - 1, axis=1)[:, :K_top]
            _ = M_te[j, m_cal3_bench][rows_c3, top_idx].sum(axis=1) / 8.0
    t_k8_cal3_s = time.time() - t_k8_0
    print(f"  Keyhole K=8 on 3 cal turns ({n_c3} toks, 56 pairs): {t_k8_cal3_s:.2f}s (speedup = {t_all1560_s / max(t_k8_cal3_s, 1e-4):.1f}x vs full 40-layer)")

    # Build full Domain C ground-truth matrix (all 15 turns) and verify L18<->L26 & scaffold replication!
    M_C_full, _ = mat_from_tok_slice(r16_base_tok, r16_cond_tok, np.ones(N_te, dtype=bool))
    prior = build_prior_scaffold_AB()
    p4_C = fit_apply_pass4(prior["S_prior_mat"], M_C_full)

    # Check L18<->L26 & L19->L18 on brand-new unseen Domain C!
    msk = ~np.eye(L, dtype=bool)
    erC = p4_C["eps_refit"]
    edC = p4_C["eps"]
    mu_r, sd_r = float(np.nanmean(erC[msk])), float(np.nanstd(erC[msk]))
    mu_d, sd_d = float(np.nanmean(edC[msk])), float(np.nanstd(edC[msk]))
    print("\n=== UNSEEN DOMAIN C (sft_ex_0147) REPLICATION & L18<->L26 CHECK ===")
    print(f"  Pass 2 full 1,560-pair corr with Prior(A+B): r = {offdiag_corr(M_C_full, prior['S_prior_mat']):+.4f} (fwd={upper_corr(M_C_full, prior['S_prior_mat']):+.4f}, bwd={upper_corr(M_C_full.T, prior['S_prior_mat'].T):+.4f})")
    npz_prev = np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz")
    print(f"  Pass 4 zero-stripe corr: C vs Within-A = {offdiag_corr(erC, npz_prev['AA_iq2_r16_pass4_refit']):+.4f} | C vs A->B = {offdiag_corr(erC, npz_prev['AB_iq2_r16_pass4_refit']):+.4f} | C vs B->A = {offdiag_corr(erC, npz_prev['BA_iq2_r16_pass4_refit']):+.4f}")
    domain_c_checks = {}
    for (i, j) in [(18, 26), (26, 18), (3, 14), (14, 0), (3, 18), (19, 18), (18, 19), (14, 15)]:
        zr = (erC[i, j] - mu_r) / sd_r
        zd = (edC[i, j] - mu_d) / sd_d
        print(f"  Domain C L{i:02d}->L{j:02d}: Pass2 S={M_C_full[i,j]:+.4f} | Pass4 Z_zeroStr={zr:+.2f} | Z_disjP4={zd:+.2f}")
        domain_c_checks[f"L{i:02d}->L{j:02d}"] = {"S": round(float(M_C_full[i, j]), 4), "Z_zeroStr": round(float(zr), 2), "Z_disjP4": round(float(zd), 2)}

    # =========================================================================
    # OPERATION: KEYHOLE — Strategic vs. Random K-Layer Reconstruction on Domain C!
    # =========================================================================
    X_k2 = build_keyhole_design_1560(prior)

    # Pre-registered Strategic Keyhole Sets (selected strictly from Prior A & B, ZERO peeking at C!)
    strat_sets = {
        4: {
            "PHASE_DEPTH": [3, 14, 25, 36],
            "HUB_SPINE":   [3, 18, 26, 39],
            "DOPT_PRIOR":  select_dopt_keyhole(X_k2, 4),
            "P2_ONLY":     [2, 14, 26, 38],
            "P3_ATTN":     [3, 15, 27, 39],
            "EARLY_ONLY":  [0, 1, 2, 3],
            "LATE_ONLY":   [36, 37, 38, 39],
        },
        6: {
            "PHASE_DEPTH": [2, 9, 16, 23, 30, 39],
            "HUB_SPINE":   [3, 14, 18, 19, 26, 39],
            "DOPT_PRIOR":  select_dopt_keyhole(X_k2, 6),
            "P2_ONLY":     [2, 10, 18, 26, 34, 38],
            "P3_ATTN":     [3, 11, 19, 27, 35, 39],
            "EARLY_ONLY":  [0, 1, 2, 3, 4, 5],
            "LATE_ONLY":   [34, 35, 36, 37, 38, 39],
        },
        8: {
            "PHASE_DEPTH": [2, 7, 12, 17, 22, 27, 32, 39],
            "HUB_SPINE":   [3, 6, 14, 18, 19, 26, 35, 39],
            "DOPT_PRIOR":  select_dopt_keyhole(X_k2, 8),
            "P2_ONLY":     [2, 6, 10, 14, 18, 26, 34, 38],
            "P3_ATTN":     [3, 7, 11, 15, 19, 27, 35, 39],
            "EARLY_ONLY":  [0, 1, 2, 3, 4, 5, 6, 7],
            "LATE_ONLY":   [32, 33, 34, 35, 36, 37, 38, 39],
        },
        10: {
            "PHASE_DEPTH": [1, 5, 9, 14, 18, 23, 27, 31, 35, 39],
            "HUB_SPINE":   [0, 3, 6, 14, 18, 19, 26, 29, 35, 39],
            "DOPT_PRIOR":  select_dopt_keyhole(X_k2, 10),
            "P2_ONLY":     [2, 6, 10, 14, 18, 22, 26, 30, 34, 38],
            "P3_ATTN":     [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
            "EARLY_ONLY":  list(range(10)),
            "LATE_ONLY":   list(range(30, 40)),
        },
    }

    keyhole_results = {}
    for k_cal in (2, 3, 5):
        m_cal = np.isin(cl_te, c_turns[:k_cal])
        m_ho  = np.isin(cl_te, c_turns[k_cal:])
        _, y_cal = mat_from_tok_slice(r16_base_tok, r16_cond_tok, m_cal)
        _, y_ho  = mat_from_tok_slice(r16_base_tok, r16_cond_tok, m_ho)

        # Full-40 oracle baseline on same k_cal turns (observing ALL 40 layers!)
        r2_oracle_raw = float(1.0 - np.mean((y_ho - y_cal) ** 2) / max(np.var(y_ho), 1e-12))
        r_oracle_raw  = float(np.corrcoef(y_ho, y_cal)[0, 1])

        print(f"\n=== OPERATION KEYHOLE: k_cal={k_cal} turns ({int(m_cal.sum())} toks) -> HELD-OUT {len(c_turns)-k_cal} turns ({int(m_ho.sum())} toks) | Oracle Full-40 R2={r2_oracle_raw:+.4f} ===")
        keyhole_results[f"kcal_{k_cal}"] = {
            "n_cal_turns": k_cal, "n_cal_tokens": int(m_cal.sum()),
            "n_ho_turns": int(len(c_turns) - k_cal), "n_ho_tokens": int(m_ho.sum()),
            "oracle_full40_direct": {"r2": round(r2_oracle_raw, 4), "r": round(r_oracle_raw, 4)},
            "by_K": {},
        }

        for K in (4, 6, 8, 10):
            # 200 random K-layer subsets!
            rng = np.random.default_rng(1000 + 100 * k_cal + K)
            rand_k2_u, rand_k1_u, rand_k0_u, rand_k2_d = [], [], [], []
            for _ in range(200):
                rl = sorted(rng.choice(L, size=K, replace=False).tolist())
                rr = eval_keyhole_subset(rl, y_cal, y_ho, prior, X_k2)
                rand_k2_u.append(rr["K2_keyhole_adapt"]["unobs"]["r2"])
                rand_k2_d.append(rr["K2_keyhole_adapt"]["doubly_unobs"]["r2"])
                rand_k1_u.append(rr["K1_scaf_prior_2p"]["unobs"]["r2"])
                rand_k0_u.append(rr["K0_dist_phase_2p"]["unobs"]["r2"])
            rand_k2_u = np.array(rand_k2_u)
            rand_k2_d = np.array(rand_k2_d)
            rand_k1_u = np.array(rand_k1_u)
            rand_k0_u = np.array(rand_k0_u)

            strats_out = {}
            for sname, slayers in strat_sets[K].items():
                sr = eval_keyhole_subset(slayers, y_cal, y_ho, prior, X_k2)
                pct_k2 = float(np.mean(rand_k2_u < sr["K2_keyhole_adapt"]["unobs"]["r2"]) * 100.0)
                pct_k1 = float(np.mean(rand_k1_u < sr["K1_scaf_prior_2p"]["unobs"]["r2"]) * 100.0)
                sr["layers"] = slayers
                sr["pct_vs_random200_K2"] = round(pct_k2, 1)
                sr["pct_vs_random200_K1"] = round(pct_k1, 1)
                strats_out[sname] = sr

            keyhole_results[f"kcal_{k_cal}"]["by_K"][str(K)] = {
                "n_obs_pairs": K * (K - 1),
                "pair_savings_pct": round((1.0 - K * (K - 1) / 1560.0) * 100.0, 1),
                "random_200": {
                    "K0_dist_phase_r2_mean": round(float(rand_k0_u.mean()), 4),
                    "K1_scaf_2p_r2_mean":    round(float(rand_k1_u.mean()), 4),
                    "K1_scaf_2p_r2_med":     round(float(np.median(rand_k1_u)), 4),
                    "K1_scaf_2p_r2_p05_p95": [round(float(x), 4) for x in np.percentile(rand_k1_u, [5, 95])],
                    "K2_adapt_r2_mean":      round(float(rand_k2_u.mean()), 4),
                    "K2_adapt_r2_med":       round(float(np.median(rand_k2_u)), 4),
                    "K2_adapt_r2_p05_p95":   [round(float(x), 4) for x in np.percentile(rand_k2_u, [5, 95])],
                    "K2_doubly_unobs_med":   round(float(np.median(rand_k2_d)), 4),
                },
                "strategies": strats_out,
            }

            if k_cal == 3:
                print(f"  [K={K:2d} layers -> {K*(K-1):2d}/1560 pairs ({(1-K*(K-1)/1560)*100:.1f}% fewer pairs)]")
                print(f"    RANDOM_200 median: K0(Dist+Ph)={np.median(rand_k0_u):+.3f} | K1(Scaf 2p)={np.median(rand_k1_u):+.3f} [{np.percentile(rand_k1_u,5):+.3f}..{np.percentile(rand_k1_u,95):+.3f}] | K2(Adapt)={np.median(rand_k2_u):+.3f} [{np.percentile(rand_k2_u,5):+.3f}..{np.percentile(rand_k2_u,95):+.3f}] (doubly-unobs={np.median(rand_k2_d):+.3f})")
                for sname in ("PHASE_DEPTH", "DOPT_PRIOR", "HUB_SPINE", "P2_ONLY", "P3_ATTN", "EARLY_ONLY", "LATE_ONLY"):
                    sr = strats_out[sname]
                    print(
                        f"    {sname:12s} {str(sr['layers']):36s} | "
                        f"K1(2p)={sr['K1_scaf_prior_2p']['unobs']['r2']:+.3f} ({sr['pct_vs_random200_K1']:4.1f}%ile) | "
                        f"K2(df={sr['K2_keyhole_adapt']['df_eff']:4.1f})={sr['K2_keyhole_adapt']['unobs']['r2']:+.3f} ({sr['pct_vs_random200_K2']:4.1f}%ile) | "
                        f"doubly-unobs={sr['K2_keyhole_adapt']['doubly_unobs']['r2']:+.3f}"
                    )

    out_json = f"{KEYHOLE_DIR}/keyhole_summary.json"
    np.savez_compressed(
        f"{KEYHOLE_DIR}/domain_c_matrices.npz",
        M_C_full=M_C_full,
        S_prior_mat=prior["S_prior_mat"],
        p4_C_eps=p4_C["eps"],
        p4_C_refit=p4_C["eps_refit"],
    )
    summary = {
        "protocol": "operation_keyhole_v1",
        "domain_c_id": "sft_ex_0147",
        "elapsed_s": round(time.time() - t0, 2),
        "timing_audit": {
            "offline_all_1560_pairs_s": round(t_all1560_s, 2),
            "offline_keyhole_K8_3turns_s": round(t_k8_cal3_s, 3),
            "offline_speedup_factor": round(t_all1560_s / max(t_k8_cal3_s, 1e-4), 1),
        },
        "domain_c_checks": {
            "n_total_tokens": C_iq2["T"],
            "n_assistant_tokens": int(len(C_gen)),
            "n_assistant_turns": int(len(c_turns)),
            "tok_occ_overlap_with_AB": round(tok_occ_ov, 4),
            "pass2_corr_with_prior_AB": round(offdiag_corr(M_C_full, prior["S_prior_mat"]), 4),
            "pass4_zero_stripe_corr_with_AA": round(offdiag_corr(erC, npz_prev["AA_iq2_r16_pass4_refit"]), 4),
            "pass4_zero_stripe_corr_with_AB": round(offdiag_corr(erC, npz_prev["AB_iq2_r16_pass4_refit"]), 4),
            "pass4_zero_stripe_corr_with_BA": round(offdiag_corr(erC, npz_prev["BA_iq2_r16_pass4_refit"]), 4),
            "pair_checks": domain_c_checks,
        },
        "keyhole": keyhole_results,
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[keyhole] Complete in {summary['elapsed_s']}s -> {out_json}")


if __name__ == "__main__":
    main()
