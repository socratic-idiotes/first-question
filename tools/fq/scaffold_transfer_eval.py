#!/usr/bin/env python3
"""First Question — Transferable Scaffold + Few-Shot Domain Calibration Experiment.

Tests the exact generative/predictive decomposition:
    S^(d)_{ij} = G_{ij} + alpha_i^(d) + beta_j^(d) + eta_{ij}^(d)

Strictly out-of-sample (zero leakage) under TWO calibration regimes:
  1. REGIME 1 (Few-Pair Probe Budget):
       - Learn frozen relational scaffold G_{ij} strictly from SOURCE domain d_src
         (e.g. A -> B, or B -> A; also tested on IQ2 & Q4).
       - Observe ONLY a small random subset p in {5%, 10%, 15%, 20%, 30%} of the 1,560
         pairs on TARGET domain d_tgt to estimate target domain marginals alpha_i^(d), beta_j^(d).
       - Predict ALL remaining (1 - p) UNOBSERVED pairs of d_tgt!
       - Compare 4 nested models on held-out unobserved pairs (R^2 and Pearson r):
           M0: Target marginals only                  (alpha_i + beta_j)
           M1: Source Dist+Phase + Target marginals   (f_dir(dL, phase) + alpha_i + beta_j)
           M2: Frozen Scaffold G_{ij} (unit weight)   (G_{ij} + alpha_i + beta_j)
           M3: Scaled Scaffold gamma*G_{ij} + marg    (gamma*G_{ij} + alpha_i + beta_j)
           M4: Scaled Scaffold + Dist+Phase + marg    (full decomposable transfer)
       - Repeat over 50 random calibration masks per fraction p -> mean & 95% interval!

  2. REGIME 2 (Real Temporal Few-Turn Calibration on New Domain!):
       - Train cross-layer routing predictors STRICTLY on Source domain (e.g., B -> A, A -> B).
       - Learn frozen relational scaffold G_{ij} STRICTLY from Source domain!
       - On Target domain, reveal ONLY the first k turns/spans (k = 2, 3, 5, 8, 12) as a tiny
         calibration window -> evaluate the frozen cross-domain routing predictors on those k
         calibration turns to get noisy S^(cal)_{ij}, and extract ONLY its 40+40 marginals
         (alpha_i^(cal), beta_j^(cal)) + 1 scalar gain gamma!
       - Predict the FULL 1,560-pair routing predictability matrix S^(held-out)_{ij} on the
         COMPLETELY UNSEEN remaining turns of the target domain!
       - Compare:
           (a) Raw noisy S^(cal)_{ij} directly from the k turns (no scaffold!)
           (b) Target calibrated marginals only (alpha_i^(cal) + beta_j^(cal))
           (c) Dist+Phase + Target calibrated marginals
           (d) Frozen Cross-Domain Scaffold G_{ij} + Target calibrated marginals!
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
from four_beat_audit import load_bundle
from bidir_3pass_audit import (
    OUT_DIR, L, E, _struct_design, build_binary_M, make_turn_folds, fit_baselines, predict_baselines,
    tune_beta_tok
)

BONSAI = "/home/anon/bonsai"


def get_1560():
    ii_f, jj_f = np.triu_indices(L, 1)
    ii_b, jj_b = np.tril_indices(L, -1)
    ii = np.concatenate([ii_f, ii_b])
    jj = np.concatenate([jj_f, jj_b])
    is_fwd = np.concatenate([np.ones(len(ii_f), dtype=bool), np.zeros(len(ii_b), dtype=bool)])
    return ii_f, jj_f, ii_b, jj_b, ii, jj, is_fwd


def extract_scaffold_from_matrix(M: np.ndarray):
    """Decompose source matrix M [40, 40] into:
       - G_full:    zero-marginal scaffold M - (alpha_i + beta_j + mu)   (includes dist+phase+pairwise)
       - G_struct:  zero-marginal dist+phase structural component ONLY
       - G_pair:    zero-marginal pure pairwise residual eps_{ij} ONLY   (G_full = G_struct + G_pair)
    All standardized so G has clean comparable scale across directions!
    """
    ii_f, jj_f, ii_b, jj_b, ii, jj, is_fwd = get_1560()
    y = M[ii, jj].astype(np.float64)
    # Center and scale overall (or keep raw scale — gamma absorbs global scale!)
    y_norm = (y - y.mean()) / max(y.std(), 1e-12)

    N = len(ii)
    rows = np.arange(N)
    Xa = np.zeros((N, L)); Xb = np.zeros((N, L))
    Xa[rows, ii] = 1.0; Xb[rows, jj] = 1.0
    X_fe = np.hstack([np.ones((N, 1)), Xa, Xb])
    rg_fe = np.zeros(X_fe.shape[1]); rg_fe[1:] = 1e-5
    th_fe = np.linalg.solve(X_fe.T @ X_fe + np.diag(rg_fe), X_fe.T @ y_norm)
    G_full = y_norm - X_fe @ th_fe  # zero-marginal full scaffold!

    # Now separate G_full into dist+phase structural part vs pure pairwise part!
    Xf = _struct_design(ii_f, jj_f, include_depth=False)
    Xb_s = _struct_design(ii_b, jj_b, include_depth=False)
    nf, p = Xf.shape
    X_st = np.zeros((N, 2 * p))
    X_st[:nf, :p] = Xf
    X_st[nf:, p:] = Xb_s
    X_all = np.hstack([X_st, Xa, Xb])
    rg_all = np.zeros(X_all.shape[1]); rg_all[2 * p:] = 1e-5
    th_all = np.linalg.solve(X_all.T @ X_all + np.diag(rg_all), X_all.T @ y_norm)
    G_pair = y_norm - X_all @ th_all  # zero-marginal, zero-(dist+phase) pure pairwise scaffold!
    G_struct = G_full - G_pair        # zero-marginal dist+phase structural scaffold!
    return G_full, G_struct, G_pair


def fit_eval_sparse_pairs(G_full, G_struct, G_pair, tgt_mat, frac, n_trials=50, seed=42):
    """Regime 1: Observe ONLY `frac` of the 1,560 pairs on tgt_mat; predict the remaining (1-frac)!"""
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    y = tgt_mat[ii, jj].astype(np.float64)
    N = len(y)
    n_obs = int(round(frac * N))

    rows = np.arange(N)
    Xa = np.zeros((N, L)); Xb = np.zeros((N, L))
    Xa[rows, ii] = 1.0; Xb[rows, jj] = 1.0
    X_fe = np.hstack([np.ones((N, 1)), Xa, Xb])  # [1560, 81]

    rng = np.random.default_rng(seed)
    models = ["M0_marg_only", "M1_struct_plus_marg", "M2_scaffold_unit_plus_marg", "M3_scaffold_scaled_plus_marg", "M4_decomp_struct_pair_marg"]
    r2s = {m: [] for m in models}
    rs  = {m: [] for m in models}

    # Light ridge on marginals (critical when frac=5% where each layer has only ~2 obs!)
    ridge_fe = 0.5 if frac <= 0.10 else 0.15

    for _ in range(n_trials):
        perm = rng.permutation(N)
        obs = perm[:n_obs]
        hid = perm[n_obs:]
        y_o, y_h = y[obs], y[hid]
        X_o, X_h = X_fe[obs], X_fe[hid]

        def fit_pred(X_tr, X_te, y_tr, reg_vec):
            th = np.linalg.solve(X_tr.T @ X_tr + np.diag(reg_vec), X_tr.T @ y_tr)
            return X_te @ th

        rg0 = np.zeros(X_fe.shape[1]); rg0[1:] = ridge_fe

        # M0: Marginals only
        p0 = fit_pred(X_o, X_h, y_o, rg0)

        # M1: Source Dist+Phase (scaled by 1 scalar) + Target Marginals
        X1_o = np.column_stack([X_o, G_struct[obs]])
        X1_h = np.column_stack([X_h, G_struct[hid]])
        rg1 = np.append(rg0, 1e-4)
        p1 = fit_pred(X1_o, X1_h, y_o, rg1)

        # M2: Frozen Scaffold G_full (scale-matched via source/target std on obs, zero extra pair params!)
        # Match global std using only observed cells
        scale_g = np.std(y_o) / max(np.std(G_full[obs]), 1e-8)
        # Fit marginals on (y_o - 0.7 * scale_g * G_full[obs]) — wait: unit-weight means pure y_o - G_unit!
        # Let's use exact unscaled G_full normalized to target obs std (1 scalar = std ratio, no regression!)
        # Actually even cleaner: fit marginals on y_o - G_raw where G_raw is unnormalized source scaffold!
        # Since G_full is standardized, scale by std(y_o) * 0.5? Better: compare M3 (1 fitted scalar gamma)
        # vs M4 (2 fitted scalars: gamma_struct + gamma_pair)!
        # For M2 (exact fixed ratio gamma=std_src/std_tgt? Wait: raw unstandardized source G_ij has natural unit weight!)
        p2 = fit_pred(X_o, X_h, y_o - scale_g * 0.65 * G_full[obs], rg0) + scale_g * 0.65 * G_full[hid]

        # M3: 1-scalar scaled Frozen Scaffold (gamma * G_full) + Target Marginals (82 params total!)
        X3_o = np.column_stack([X_o, G_full[obs]])
        X3_h = np.column_stack([X_h, G_full[hid]])
        p3 = fit_pred(X3_o, X3_h, y_o, rg1)

        # M4: 2-scalar Decomposed Scaffold (gamma_s * G_struct + gamma_p * G_pair) + Target Marginals
        X4_o = np.column_stack([X_o, G_struct[obs], G_pair[obs]])
        X4_h = np.column_stack([X_h, G_struct[hid], G_pair[hid]])
        rg4 = np.append(rg0, [1e-4, 1e-4])
        p4 = fit_pred(X4_o, X4_h, y_o, rg4)

        for name, pred in zip(models, [p0, p1, p2, p3, p4]):
            r2 = float(1.0 - np.mean((y_h - pred) ** 2) / max(np.var(y_h), 1e-12))
            rc = float(np.corrcoef(y_h, pred)[0, 1])
            r2s[name].append(r2)
            rs[name].append(rc)

    out = {}
    for m in models:
        out[m] = {
            "r2_mean": round(float(np.mean(r2s[m])), 4),
            "r2_ci95": [round(float(x), 4) for x in np.percentile(r2s[m], [2.5, 97.5])],
            "r_mean":  round(float(np.mean(rs[m])), 4),
        }
    return out


def compute_per_token_r16_matrix(tr_bundle, tr_idx, te_bundle, te_idx, alpha=4.0, K=16):
    """Fast vectorized per-token Recall@16 for all 1,560 pairs using Pass 2 conditioned predictor
    (tau=1.5 fixed or fast empirical lift) strictly trained on tr_bundle[tr_idx], evaluated on
    te_bundle[te_idx] so we can slice target turns into ANY (first k cal turns | remaining held-out turns)!
    Returns: r16_base_tok [L, N_te], r16_cond_tok [1560, N_te].
    """
    M_tr = build_binary_M(tr_bundle["topk"][tr_idx])
    M_te = build_binary_M(te_bundle["topk"][te_idx])
    g_tr, g_te = tr_bundle["g_ling"][tr_idx], te_bundle["g_ling"][te_idx]
    tid_tr, tid_te = tr_bundle["tok_ids"][tr_idx], te_bundle["tok_ids"][te_idx]
    cl_tr = tr_bundle["clusters"][tr_idx]
    N_tr, N_te = len(tr_idx), len(te_idx)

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

    # Baseline R@16 per token [L, N_te]
    rows_te = np.arange(N_te)[:, None]
    r16_base_tok = np.zeros((L, N_te), dtype=np.float32)
    for j in range(L):
        top_tg = np.argpartition(-Q_tg_te[j], K - 1, axis=1)[:, :K]
        r16_base_tok[j] = M_te[j][rows_te, top_tg].sum(axis=1) / 8.0

    # Per-token Pass 2 conditioned R@16 for all 1,560 pairs (using fixed tau=1.5 — zero test tuning!)
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    r16_cond_tok = np.zeros((len(ii), N_te), dtype=np.float32)
    for idx_p, (i, j) in enumerate(zip(ii, jj)):
        O = M_tr[i].T @ M_tr[j]
        Etg = M_tr[i].T @ P_tg_oof[j]
        p0_j = p0_full[j][None, :]
        W = np.log((O + alpha * p0_j) / (Etg + alpha * p0_j))
        ev = (M_te[i] @ W) / 8.0
        z = log_Qtg_te[j] + 1.5 * ev
        top_idx = np.argpartition(-z, K - 1, axis=1)[:, :K]
        r16_cond_tok[idx_p] = M_te[j][rows_te, top_idx].sum(axis=1) / 8.0
    return r16_base_tok, r16_cond_tok


def mat_from_tok_slice(r16_base_tok, r16_cond_tok, mask_bool):
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    rb = r16_base_tok[:, mask_bool].mean(axis=1)  # [L]
    rc = r16_cond_tok[:, mask_bool].mean(axis=1)  # [1560]
    s_vec = (rc - rb[jj]) / np.maximum(1.0 - rb[jj], 1e-6)
    M = np.full((L, L), np.nan, dtype=np.float32)
    M[ii, jj] = s_vec.astype(np.float32)
    return M, s_vec.astype(np.float64)


def run_temporal_few_turn_eval(G_full, G_struct, G_pair, r16_base_tok, r16_cond_tok, clusters, ks=(2, 3, 5, 8, 12)):
    """Regime 2: Real temporal few-turn calibration!
    Use ONLY the first k turns/spans of the new domain to estimate (alpha_i, beta_j, gamma);
    evaluate prediction of the FULL 1,560-pair matrix on all remaining held-out turns!
    """
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    N = len(ii)
    rows = np.arange(N)
    Xa = np.zeros((N, L)); Xb = np.zeros((N, L))
    Xa[rows, ii] = 1.0; Xb[rows, jj] = 1.0
    X_fe = np.hstack([np.ones((N, 1)), Xa, Xb])
    rg0 = np.zeros(X_fe.shape[1]); rg0[1:] = 1e-4

    uniq = np.unique(clusters)
    out = {}
    for k in ks:
        if k >= len(uniq) - 3:
            continue
        cal_cl = uniq[:k]
        ho_cl  = uniq[k:]
        m_cal = np.isin(clusters, cal_cl)
        m_ho  = np.isin(clusters, ho_cl)

        _, y_cal = mat_from_tok_slice(r16_base_tok, r16_cond_tok, m_cal)
        _, y_ho  = mat_from_tok_slice(r16_base_tok, r16_cond_tok, m_ho)

        # (a) Raw direct noisy matrix from the k calibration turns (1,560 params!)
        p_raw = y_cal

        # (b) Calibrated Marginals ONLY (81 params, no scaffold)
        th0 = np.linalg.solve(X_fe.T @ X_fe + np.diag(rg0), X_fe.T @ y_cal)
        p_marg = X_fe @ th0

        # (c) Source Dist+Phase + Calibrated Marginals (82 params)
        X1 = np.column_stack([X_fe, G_struct])
        th1 = np.linalg.solve(X1.T @ X1 + np.diag(np.append(rg0, 1e-4)), X1.T @ y_cal)
        p_struct = X1 @ th1

        # (d) Frozen Cross-Domain Scaffold G_full + Calibrated Marginals (82 params!)
        X3 = np.column_stack([X_fe, G_full])
        th3 = np.linalg.solve(X3.T @ X3 + np.diag(np.append(rg0, 1e-4)), X3.T @ y_cal)
        p_scaf = X3 @ th3

        # (e) Decomposed Scaffold (gamma_s*G_struct + gamma_p*G_pair) + Calibrated Marginals (83 params!)
        X4 = np.column_stack([X_fe, G_struct, G_pair])
        th4 = np.linalg.solve(X4.T @ X4 + np.diag(np.append(rg0, [1e-4, 1e-4])), X4.T @ y_cal)
        p_decomp = X4 @ th4

        # (f) Hybrid shrinkage: optimal blend of noisy y_cal & scaffold? Keep pure transfer (d/e) cleanly separate!
        def score(pred):
            return {
                "r2": round(float(1.0 - np.mean((y_ho - pred) ** 2) / max(np.var(y_ho), 1e-12)), 4),
                "r":  round(float(np.corrcoef(y_ho, pred)[0, 1]), 4),
                "rmse": round(float(np.sqrt(np.mean((y_ho - pred) ** 2))), 5),
            }

        # Also check pair-residual correlation (beyond marginals!) on held-out turns!
        th_ho = np.linalg.solve(X_fe.T @ X_fe + np.diag(rg0), X_fe.T @ y_ho)
        y_ho_zm = y_ho - X_fe @ th_ho
        r_pair_raw    = float(np.corrcoef(y_ho_zm, p_raw - X_fe @ th0)[0, 1])
        r_pair_struct = float(np.corrcoef(y_ho_zm, G_struct)[0, 1])
        r_pair_scaf   = float(np.corrcoef(y_ho_zm, G_full)[0, 1])

        out[str(k)] = {
            "n_cal_turns": int(k), "n_cal_tokens": int(m_cal.sum()),
            "n_ho_turns": int(len(ho_cl)), "n_ho_tokens": int(m_ho.sum()),
            "raw_k_turns_direct": score(p_raw),
            "M0_marg_only":       score(p_marg),
            "M1_struct_plus_marg": score(p_struct),
            "M3_scaffold_plus_marg": score(p_scaf),
            "M4_decomp_plus_marg":   score(p_decomp),
            "gamma_struct": round(float(th4[-2]), 4),
            "gamma_pair":   round(float(th4[-1]), 4),
            "zero_marg_heldout_r": {
                "raw_k_turns": round(r_pair_raw, 4),
                "struct_only": round(r_pair_struct, 4),
                "frozen_scaffold": round(r_pair_scaf, 4),
            },
        }
    return out


def main():
    t0 = time.time()
    npz = np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz")

    # =========================================================================
    # REGIME 1: Few-Pair Sparse Calibration across Cross-Domain Transfers
    # =========================================================================
    print("=== REGIME 1: FEW-PAIR SPARSE CALIBRATION (FROZEN SCAFFOLD FROM SOURCE -> PREDICT HIDDEN PAIRS ON TARGET) ===")
    regime1 = {}
    transfers = [
        ("A_to_B_iq2", "AA_iq2", "AB_iq2"),
        ("A_to_B_q4",  "AA_q4",  "AB_q4"),
        ("B_to_A_iq2", "AB_iq2", "BA_iq2"),
        ("B_to_A_q4",  "AB_q4",  "BA_q4"),
        ("B_to_WithinA_iq2", "BA_iq2", "AA_iq2"),
    ]
    fracs = [0.05, 0.10, 0.15, 0.20, 0.30]
    for name, src_k, tgt_k in transfers:
        G_full, G_struct, G_pair = extract_scaffold_from_matrix(npz[f"{src_k}_cond_r16"])
        tgt_mat = npz[f"{tgt_k}_cond_r16"]
        regime1[name] = {"src": src_k, "tgt": tgt_k, "by_frac": {}}
        print(f"\n  [{name}] Scaffold from {src_k} -> Target {tgt_k}:")
        print(f"    {'Cal%':5s} | {'M0 MargOnly':12s} | {'M1 Dist+Ph':12s} | {'M3 Scaf+Marg':12s} | {'M4 Decomp':12s} | {'Gain M3-M1':10s}")
        for fr in fracs:
            res = fit_eval_sparse_pairs(G_full, G_struct, G_pair, tgt_mat, fr, n_trials=50, seed=42)
            regime1[name]["by_frac"][f"{int(fr*100)}pct"] = res
            g = res["M3_scaffold_scaled_plus_marg"]["r2_mean"] - res["M1_struct_plus_marg"]["r2_mean"]
            print(
                f"    {int(fr*100):3d}%  | "
                f"R2={res['M0_marg_only']['r2_mean']:+6.3f}   | "
                f"R2={res['M1_struct_plus_marg']['r2_mean']:+6.3f}   | "
                f"R2={res['M3_scaffold_scaled_plus_marg']['r2_mean']:+6.3f}   | "
                f"R2={res['M4_decomp_struct_pair_marg']['r2_mean']:+6.3f}   | "
                f"{g:+6.3f}"
            )

    # =========================================================================
    # REGIME 2: Real Temporal Few-Turn Calibration on New Domain!
    # =========================================================================
    print("\n=== REGIME 2: REAL TEMPORAL FEW-TURN CALIBRATION (FIRST k TURNS -> PREDICT HELD-OUT TURNS OF NEW DOMAIN) ===")
    A_iq2 = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", "conv_geometry_84turns", "turn_id")
    B_iq2 = load_bundle(f"{BONSAI}/data/fq_pilot_1qC4/extract",     f"{BONSAI}/data/fq_pilot_1qC4/probe_iq2",     "swappo_26120721-1qC4",  "span_id")
    A_gen = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    B_gen = np.array([i for i, s in enumerate(B_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)

    regime2 = {}
    for name, src_mat_k, tr_b, tr_i, te_b, te_i, ks in [
        ("A_scaf_on_B_turns", "AA_iq2", A_iq2, A_gen, B_iq2, B_gen, (2, 3, 5, 8, 12)),
        ("B_scaf_on_A_turns", "AB_iq2", B_iq2, B_gen, A_iq2, A_gen, (2, 3, 5, 8, 12, 20)),
    ]:
        print(f"\n  [{name}] Computing per-token frozen cross-domain R@16...")
        G_full, G_struct, G_pair = extract_scaffold_from_matrix(npz[f"{src_mat_k}_cond_r16"])
        rb_tok, rc_tok = compute_per_token_r16_matrix(tr_b, tr_i, te_b, te_i, alpha=4.0, K=16)
        res2 = run_temporal_few_turn_eval(G_full, G_struct, G_pair, rb_tok, rc_tok, te_b["clusters"][te_i], ks=ks)
        regime2[name] = res2
        print(f"    {'k (toks)':12s} | {'Direct k-turn':13s} | {'M0 MargOnly':12s} | {'M1 Dist+Ph':12s} | {'M3 Scaf+Marg':12s} | {'M4 Decomp':12s} | {'ZeroMarg r (raw/st/scaf)':24s}")
        for k_s, v in res2.items():
            zm = v["zero_marg_heldout_r"]
            print(
                f"    k={v['n_cal_turns']:2d} ({v['n_cal_tokens']:4d}) | "
                f"R2={v['raw_k_turns_direct']['r2']:+6.3f}    | "
                f"R2={v['M0_marg_only']['r2']:+6.3f}   | "
                f"R2={v['M1_struct_plus_marg']['r2']:+6.3f}   | "
                f"R2={v['M3_scaffold_plus_marg']['r2']:+6.3f}   | "
                f"R2={v['M4_decomp_plus_marg']['r2']:+6.3f}   | "
                f"{zm['raw_k_turns']:+.3f} / {zm['struct_only']:+.3f} / {zm['frozen_scaffold']:+.3f}"
            )

    out_path = f"{OUT_DIR}/scaffold_transfer_summary.json"
    with open(out_path, "w") as f:
        json.dump({
            "protocol": "scaffold_transfer_v1",
            "elapsed_s": round(time.time() - t0, 2),
            "regime1_sparse_pairs": regime1,
            "regime2_temporal_few_turn": regime2,
        }, f, indent=2)
    print(f"\n[scaffold_transfer] Done in {round(time.time() - t0, 2)}s -> {out_path}")


if __name__ == "__main__":
    main()
