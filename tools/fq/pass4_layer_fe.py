#!/usr/bin/env python3
"""First Question — Pass 4: Removing Source (alpha_i) and Target (beta_j) Layer Fixed Effects.

Fits strictly on disjoint session data:
    S_{ij} = f_dir(Delta L, phase) + alpha_i + beta_j + eps_{ij}
across all 1,560 ordered pairs (i != j), then applies the frozen model to the held-out
validation matrix to test which exceptional pairs survive once the horizontal/vertical
layer bands (inherent source predictiveness alpha_i and target predictability beta_j)
are removed.

Also runs two stricter adversarial cross-checks:
  - Pass 4B (Direction-specific alpha_i^dir + beta_j^dir, lightly regularized at edge layers)
  - Pass 4M (Multiplicative stripe-intersection control: adds gamma * alpha_i * beta_j,
             testing whether bright intersections like L18<->L26 exceed a rank-1 product!)
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bidir_3pass_audit import (
    OUT_DIR, L, _struct_design, offdiag_corr, upper_corr, extract_exceptional_pairs
)


def _full_1560_indices():
    ii_f, jj_f = np.triu_indices(L, 1)
    ii_b, jj_b = np.tril_indices(L, -1)
    ii = np.concatenate([ii_f, ii_b])
    jj = np.concatenate([jj_f, jj_b])
    is_fwd = np.concatenate([np.ones(len(ii_f), dtype=bool), np.zeros(len(ii_b), dtype=bool)])
    return ii_f, jj_f, ii_b, jj_b, ii, jj, is_fwd


def _design_pass4_joint(ii_f, jj_f, ii_b, jj_b):
    """Joint 1,560-row design matrix for:
       S_{ij} = f_fwd(dL, phase)*I(fwd) + f_bwd(dL, phase)*I(bwd) + alpha_i + beta_j
    Returns X [1560, P] and slices for (struct_fwd, struct_bwd, alpha[40], beta[40]).
    """
    Xf = _struct_design(ii_f, jj_f, include_depth=False)  # [780, 35]
    Xb = _struct_design(ii_b, jj_b, include_depth=False)  # [780, 35]
    nf, p = Xf.shape
    nb = Xb.shape[0]
    N = nf + nb

    # Block-diagonal structural features (70 cols)
    X_struct = np.zeros((N, 2 * p), dtype=np.float64)
    X_struct[:nf, :p] = Xf
    X_struct[nf:, p:] = Xb

    ii = np.concatenate([ii_f, ii_b])
    jj = np.concatenate([jj_f, jj_b])

    # Source fixed effects alpha_i (40 cols) and Target fixed effects beta_j (40 cols)
    X_alpha = np.zeros((N, L), dtype=np.float64)
    X_beta  = np.zeros((N, L), dtype=np.float64)
    rows = np.arange(N)
    X_alpha[rows, ii] = 1.0
    X_beta[rows, jj]  = 1.0

    X = np.hstack([X_struct, X_alpha, X_beta])
    return X, (2 * p, 2 * p + L, 2 * p + 2 * L)


def _standardize_by_dir(mat, ii_f, jj_f, ii_b, jj_b):
    """Standardize forward and backward triangles independently (preserving zero-shot shape transfer)."""
    yf = mat[ii_f, jj_f].astype(np.float64)
    yb = mat[ii_b, jj_b].astype(np.float64)
    mf, sf = yf.mean(), max(yf.std(), 1e-12)
    mb, sb = yb.mean(), max(yb.std(), 1e-12)
    zf = (yf - mf) / sf
    zb = (yb - mb) / sb
    return np.concatenate([zf, zb]), (mf, sf, mb, sb)


def fit_apply_pass4(tr_mat: np.ndarray, va_mat: np.ndarray):
    """Fit Pass 4 (Joint alpha_i + beta_j + f_dir(dL, phase)) strictly on tr_mat; apply frozen to va_mat.
    Also fits:
      - Pass 4B: Direction-specific alpha_i^dir + beta_j^dir (ridge=1e-2 on FE to avoid single-cell absorption)
      - Pass 4M: Multiplicative stripe-intersection check (adds gamma * alpha_i * beta_j)
    """
    ii_f, jj_f, ii_b, jj_b, ii, jj, is_fwd = _full_1560_indices()
    nf = len(ii_f)
    X, (c_a0, c_b0, c_end) = _design_pass4_joint(ii_f, jj_f, ii_b, jj_b)

    z_tr, _ = _standardize_by_dir(tr_mat, ii_f, jj_f, ii_b, jj_b)
    z_va, (mf_v, sf_v, mb_v, sb_v) = _standardize_by_dir(va_mat, ii_f, jj_f, ii_b, jj_b)

    # Tiny ridge on FE block (1e-6) uniquely resolves sum-to-zero / phase-collinearity gauge cleanly
    P = X.shape[1]
    reg = np.zeros(P, dtype=np.float64)
    reg[c_a0:] = 1e-5
    A = X.T @ X + np.diag(reg)
    theta = np.linalg.solve(A, X.T @ z_tr)

    # Extract zero-mean alpha and beta for interpretable layer profiles
    alpha_raw = theta[c_a0:c_b0]
    beta_raw  = theta[c_b0:c_end]
    alpha_tr = alpha_raw - alpha_raw.mean()
    beta_tr  = beta_raw  - beta_raw.mean()

    pred_va_z = X @ theta
    res_va_z  = z_va - pred_va_z

    # Convert back to val's native units per direction
    scale_vec = np.where(is_fwd, sf_v, sb_v)
    eps_mat = np.full((L, L), np.nan, dtype=np.float32)
    eps_mat[ii, jj] = (res_va_z * scale_vec).astype(np.float32)

    # Refit on val itself (diagnostic only: how well does frozen match refit?)
    theta_va = np.linalg.solve(A, X.T @ z_va)
    res_refit_z = z_va - X @ theta_va
    eps_refit = np.full((L, L), np.nan, dtype=np.float32)
    eps_refit[ii, jj] = (res_refit_z * scale_vec).astype(np.float32)

    # --- Pass 4M: Multiplicative stripe-intersection check (adds gamma * alpha_i * beta_j, fit on train!) ---
    ab_prod = alpha_tr[ii] * beta_tr[jj]
    X_m = np.column_stack([X, ab_prod, ab_prod * is_fwd.astype(np.float64)])
    reg_m = np.zeros(X_m.shape[1], dtype=np.float64)
    reg_m[c_a0:c_end] = 1e-5
    theta_m = np.linalg.solve(X_m.T @ X_m + np.diag(reg_m), X_m.T @ z_tr)
    res_m_z = z_va - X_m @ theta_m
    eps_mult = np.full((L, L), np.nan, dtype=np.float32)
    eps_mult[ii, jj] = (res_m_z * scale_vec).astype(np.float32)

    # --- Pass 4B: Direction-specific alpha_i^dir + beta_j^dir (ridge=0.25 on FE so edge layers stay honest) ---
    Xf_s = _struct_design(ii_f, jj_f, include_depth=False)
    Xb_s = _struct_design(ii_b, jj_b, include_depth=False)
    def fit_dir_fe(Xs, id_i, id_j, ztr_d, zva_d, ridge_fe=0.25):
        n = len(id_i)
        Xa = np.zeros((n, L)); Xb = np.zeros((n, L))
        Xa[np.arange(n), id_i] = 1.0
        Xb[np.arange(n), id_j] = 1.0
        Xd = np.hstack([Xs, Xa, Xb])
        rg = np.zeros(Xd.shape[1]); rg[Xs.shape[1]:] = ridge_fe
        th = np.linalg.solve(Xd.T @ Xd + np.diag(rg), Xd.T @ ztr_d)
        return zva_d - Xd @ th, Xd @ th
    res_4b_f, pred_4b_f = fit_dir_fe(Xf_s, ii_f, jj_f, z_tr[:nf], z_va[:nf])
    res_4b_b, pred_4b_b = fit_dir_fe(Xb_s, ii_b, jj_b, z_tr[nf:], z_va[nf:])
    eps_4b = np.full((L, L), np.nan, dtype=np.float32)
    eps_4b[ii_f, jj_f] = (res_4b_f * sf_v).astype(np.float32)
    eps_4b[ii_b, jj_b] = (res_4b_b * sb_v).astype(np.float32)

    # Out-of-sample R^2 metrics (correlation^2 & true variance explained on standardized val!)
    def r2_oos(y, yhat):
        return float(1.0 - np.var(y - yhat) / max(np.var(y), 1e-12))

    # Row/col stripe energy check: how much of residual variance is still explained by row+col means?
    def stripe_var_frac(M):
        rm = np.nanmean(M, axis=1)
        cm = np.nanmean(M, axis=0)
        tot = np.nanvar(M)
        # Reconstruct additive row+col mean
        add = rm[:, None] + cm[None, :] - np.nanmean(M)
        np.fill_diagonal(add, np.nan)
        return float(np.nanvar(add) / max(tot, 1e-12))

    return {
        "eps": eps_mat,
        "eps_refit": eps_refit,
        "eps_mult": eps_mult,
        "eps_dir_fe": eps_4b,
        "alpha_tr": alpha_tr.astype(np.float32),
        "beta_tr":  beta_tr.astype(np.float32),
        "r2_oos_all": round(r2_oos(z_va, pred_va_z), 4),
        "r2_oos_fwd": round(r2_oos(z_va[:nf], pred_va_z[:nf]), 4),
        "r2_oos_bwd": round(r2_oos(z_va[nf:], pred_va_z[nf:]), 4),
        "r2_self_all": round(r2_oos(z_va, X @ theta_va), 4),
        "r2_oos_mult_all": round(r2_oos(z_va, X_m @ theta_m), 4),
        "r2_oos_dirfe_fwd": round(r2_oos(z_va[:nf], pred_4b_f), 4),
        "r2_oos_dirfe_bwd": round(r2_oos(z_va[nf:], pred_4b_b), 4),
        "frozen_vs_refit_r": round(offdiag_corr(eps_mat, eps_refit), 4),
        "gamma_mult_bwd": round(float(theta_m[-2]), 4),
        "gamma_mult_fwd_delta": round(float(theta_m[-1]), 4),
        "stripe_var_frac_pass4": round(stripe_var_frac(eps_mat), 4),
    }


def main():
    npz = dict(np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz"))
    with open(f"{OUT_DIR}/bidir_3pass_summary.json") as f:
        s = json.load(f)

    # Disjoint-session structural+FE fit map (exact same disjoint convention as Pass 3!)
    tr_map = {
        "AA_iq2": "BA_iq2",
        "AA_q4":  "BA_q4",
        "AB_iq2": "AA_iq2",
        "AB_q4":  "AA_q4",
        "BA_iq2": "AB_iq2",
        "BA_q4":  "AB_q4",
        "AB_all_iq2": "AA_iq2",
        "BA_all_iq2": "AB_all_iq2",
    }

    p4_out = {}
    print("=== PASS 4 (f_dir(dL, phase) + alpha_i + beta_j) DISJOINT-FIT DIAGNOSTICS ===")
    for k, tr_k in tr_map.items():
        res = fit_apply_pass4(npz[f"{tr_k}_cond_r16"], npz[f"{k}_cond_r16"])
        p4_out[k] = res
        npz[f"{k}_r16_pass4_eps"]    = res["eps"]
        npz[f"{k}_r16_pass4_refit"]  = res["eps_refit"]
        npz[f"{k}_r16_pass4m_eps"]   = res["eps_mult"]
        npz[f"{k}_r16_pass4b_eps"]   = res["eps_dir_fe"]
        npz[f"{k}_r16_pass4_alpha"]  = res["alpha_tr"]
        npz[f"{k}_r16_pass4_beta"]   = res["beta_tr"]

        # Compare Pass 3 stripe variance vs Pass 4 stripe variance!
        p3m = npz[f"{k}_r16_pass3_res"]
        p3_rm, p3_cm = np.nanmean(p3m, axis=1), np.nanmean(p3m, axis=0)
        p3_add = p3_rm[:, None] + p3_cm[None, :] - np.nanmean(p3m)
        np.fill_diagonal(p3_add, np.nan)
        p3_stripe = float(np.nanvar(p3_add) / max(np.nanvar(p3m), 1e-12))

        p3_r2_f = s["runs"][k]["pass3_r16_resid"]["r2_frozen_shape_fwd"]
        p3_r2_b = s["runs"][k]["pass3_r16_resid"]["r2_frozen_shape_bwd"]
        print(
            f"  {k:10s} (fit on {tr_k:10s}): "
            f"Pass3 R2={p3_r2_f:.2f}/{p3_r2_b:.2f} -> Pass4 R2={res['r2_oos_fwd']:.2f}/{res['r2_oos_bwd']:.2f} "
            f"(+mult={res['r2_oos_mult_all']:.2f}, dirFE={res['r2_oos_dirfe_fwd']:.2f}/{res['r2_oos_dirfe_bwd']:.2f}) | "
            f"stripeVar: {p3_stripe:.1%}->{res['stripe_var_frac_pass4']:.1%} | frz-vs-refit={res['frozen_vs_refit_r']:.3f}"
        )

    def corr_pair(k1, k2, suffix):
        m1, m2 = npz[f"{k1}_{suffix}"], npz[f"{k2}_{suffix}"]
        return {
            "all_1560_r": round(offdiag_corr(m1, m2), 4),
            "fwd_780_r":  round(upper_corr(m1, m2), 4),
            "bwd_780_r":  round(upper_corr(m1.T, m2.T), 4),
            "asym_780_r": round(upper_corr(m1 - m1.T, m2 - m2.T), 4),
        }

    pairs_to_check = [
        ("IQ2_vs_Q4_withinA", "AA_iq2", "AA_q4"),
        ("IQ2_vs_Q4_BA",      "BA_iq2", "BA_q4"),
        ("withinA_vs_AB",     "AA_iq2", "AB_iq2"),
        ("withinA_vs_BA",     "AA_iq2", "BA_iq2"),
        ("AB_vs_BA",          "AB_iq2", "BA_iq2"),
        ("AB_gen_vs_all",     "AB_iq2", "AB_all_iq2"),
        ("BA_gen_vs_all",     "BA_iq2", "BA_all_iq2"),
    ]
    rep_p4  = {lbl: corr_pair(k1, k2, "r16_pass4_eps")  for lbl, k1, k2 in pairs_to_check}
    rep_p4r = {lbl: corr_pair(k1, k2, "r16_pass4_refit") for lbl, k1, k2 in pairs_to_check}
    rep_p4m = {lbl: corr_pair(k1, k2, "r16_pass4m_eps") for lbl, k1, k2 in pairs_to_check}
    rep_p4b = {lbl: corr_pair(k1, k2, "r16_pass4b_eps") for lbl, k1, k2 in pairs_to_check}

    print("\n=== PASS 4 REPLICATION (AFTER REMOVING HORIZONTAL/VERTICAL BANDS) ===")
    for lbl, k1, k2 in pairs_to_check[:5]:
        v = rep_p4[lbl]; vm = rep_p4m[lbl]; vb = rep_p4b[lbl]
        print(f"  {lbl:20s}: P4 all={v['all_1560_r']:+.4f} (asym {v['asym_780_r']:+.4f}) | P4-Mult all={vm['all_1560_r']:+.4f} | P4-DirFE all={vb['all_1560_r']:+.4f}")

    core_keys = ["AA_iq2", "AA_q4", "AB_iq2", "AB_q4", "BA_iq2", "BA_q4"]
    ex_p4  = extract_exceptional_pairs([npz[f"{k}_r16_pass4_eps"]   for k in core_keys], core_keys, top_n=20)
    ex_p4r = extract_exceptional_pairs([npz[f"{k}_r16_pass4_refit"] for k in core_keys], core_keys, top_n=20)
    ex_p4m = extract_exceptional_pairs([npz[f"{k}_r16_pass4m_eps"]  for k in core_keys], core_keys, top_n=20)
    ex_p4b = extract_exceptional_pairs([npz[f"{k}_r16_pass4b_eps"]  for k in core_keys], core_keys, top_n=20)

    print("\n=== PASS 4 TOP POSITIVE PAIRWISE RESIDUALS (ALL 6 RUNS, DESCRIPTIVE Z) ===")
    for r in ex_p4["top_positive"][:12]:
        print(f"  L{r['i']:02d} -> L{r['j']:02d} ({r['dir']}, dL={r['dL']:2d}, {r['phase']:8s}): mean_z={r['mean_z']:+.2f}, min_z={r['min_z']:+.2f}, rev_z={r['reverse_mean_z']:+.2f}")

    print("\n=== PASS 4 TOP NEGATIVE PAIRWISE ABSENCES (ALL 6 RUNS, DESCRIPTIVE Z) ===")
    for r in ex_p4["top_negative"][:12]:
        print(f"  L{r['i']:02d} -> L{r['j']:02d} ({r['dir']}, dL={r['dL']:2d}, {r['phase']:8s}): mean_z={r['mean_z']:+.2f}, max_z={r['max_z']:+.2f}, rev_z={r['reverse_mean_z']:+.2f}")

    print("\n=== PASS 4-MULT (WITH gamma * alpha_i * beta_j) TOP POSITIVE (ALL 6 RUNS) ===")
    for r in ex_p4m["top_positive"][:10]:
        print(f"  L{r['i']:02d} -> L{r['j']:02d} ({r['dir']}, dL={r['dL']:2d}, {r['phase']:8s}): mean_z={r['mean_z']:+.2f}, min_z={r['min_z']:+.2f}, rev_z={r['reverse_mean_z']:+.2f}")

    print("\n=== PASS 4-DIRFE (DIRECTION-SPECIFIC alpha+beta) TOP POSITIVE (ALL 6 RUNS) ===")
    for r in ex_p4b["top_positive"][:10]:
        print(f"  L{r['i']:02d} -> L{r['j']:02d} ({r['dir']}, dL={r['dL']:2d}, {r['phase']:8s}): mean_z={r['mean_z']:+.2f}, min_z={r['min_z']:+.2f}, rev_z={r['reverse_mean_z']:+.2f}")

    # Direct survival scorecard for our Pass 3 headline pairs!
    mask = ~np.eye(L, dtype=bool)
    def consensus_z(suffix):
        zs = []
        for k in core_keys:
            M = npz[f"{k}_{suffix}"]
            zs.append((M - np.nanmean(M[mask])) / max(np.nanstd(M[mask]), 1e-8))
        st = np.stack(zs, axis=0)
        return np.nanmean(st, axis=0), np.nanmin(st, axis=0), np.nanmax(st, axis=0)

    z3_m, z3_lo, z3_hi     = consensus_z("r16_pass3_res")
    z4_m, z4_lo, z4_hi     = consensus_z("r16_pass4_eps")
    z4m_m, z4m_lo, z4m_hi  = consensus_z("r16_pass4m_eps")
    z4b_m, z4b_lo, z4b_hi  = consensus_z("r16_pass4b_eps")

    watchlist = [
        (18, 26), (26, 18), (14, 18), (18, 14),
        (3, 14), (14, 3), (3, 18), (18, 3),
        (18, 39), (39, 18), (26, 39), (39, 26),
        (38, 39), (39, 38), (35, 29), (29, 35),
        (2, 6), (6, 2), (14, 15), (18, 19), (19, 18), (14, 10),
    ]
    scorecard = []
    print("\n=== SURVIVAL SCORECARD: PASS 3 -> PASS 4 (ADD) -> PASS 4M (MULT) -> PASS 4B (DIR-FE) ===")
    print(f"  {'Pair':9s} | {'Pass3 Z (min..max)':19s} | {'Pass4 Z (min..max)':19s} | {'Pass4M Z (min..max)':19s} | {'Pass4B Z (min..max)':19s}")
    for i, j in watchlist:
        rec = {
            "i": i, "j": j,
            "p3_mean": round(float(z3_m[i, j]), 2), "p3_min": round(float(z3_lo[i, j]), 2), "p3_max": round(float(z3_hi[i, j]), 2),
            "p4_mean": round(float(z4_m[i, j]), 2), "p4_min": round(float(z4_lo[i, j]), 2), "p4_max": round(float(z4_hi[i, j]), 2),
            "p4m_mean": round(float(z4m_m[i, j]), 2), "p4m_min": round(float(z4m_lo[i, j]), 2), "p4m_max": round(float(z4m_hi[i, j]), 2),
            "p4b_mean": round(float(z4b_m[i, j]), 2), "p4b_min": round(float(z4b_lo[i, j]), 2), "p4b_max": round(float(z4b_hi[i, j]), 2),
        }
        scorecard.append(rec)
        print(
            f"  L{i:02d}->L{j:02d}  | "
            f"{rec['p3_mean']:+5.2f} ({rec['p3_min']:+5.2f},{rec['p3_max']:+5.2f}) | "
            f"{rec['p4_mean']:+5.2f} ({rec['p4_min']:+5.2f},{rec['p4_max']:+5.2f}) | "
            f"{rec['p4m_mean']:+5.2f} ({rec['p4m_min']:+5.2f},{rec['p4m_max']:+5.2f}) | "
            f"{rec['p4b_mean']:+5.2f} ({rec['p4b_min']:+5.2f},{rec['p4b_max']:+5.2f})"
        )

    # Layer FE profile (mean across AA_iq2, AB_iq2, BA_iq2)
    alpha_mean = np.mean([npz[f"{k}_r16_pass4_alpha"] for k in ("AA_iq2", "AB_iq2", "BA_iq2")], axis=0)
    beta_mean  = np.mean([npz[f"{k}_r16_pass4_beta"]  for k in ("AA_iq2", "AB_iq2", "BA_iq2")], axis=0)
    print("\n=== TOP SOURCE PREDICTIVENESS (alpha_i) & TARGET PREDICTABILITY (beta_j) LAYERS ===")
    top_a = np.argsort(-alpha_mean)[:8]
    top_b = np.argsort(-beta_mean)[:8]
    top_sink = np.argsort(-(beta_mean - alpha_mean))[:6]
    top_src  = np.argsort(-(alpha_mean - beta_mean))[:6]
    print("  Top alpha (source):      ", [(int(l), round(float(alpha_mean[l]), 3)) for l in top_a])
    print("  Top beta  (target):      ", [(int(l), round(float(beta_mean[l]), 3))  for l in top_b])
    print("  Top sink  (beta - alpha):", [(int(l), round(float(beta_mean[l] - alpha_mean[l]), 3)) for l in top_sink])
    print("  Top bcast (alpha - beta):", [(int(l), round(float(alpha_mean[l] - beta_mean[l]), 3)) for l in top_src])

    # Save into NPZ and JSON
    s["pass4"] = {
        "per_run": {k: {fk: fv for fk, fv in v.items() if not isinstance(fv, np.ndarray)} for k, v in p4_out.items()},
        "replication": {"pass4_disjoint": rep_p4, "pass4_zero_stripe": rep_p4r, "pass4_mult": rep_p4m, "pass4_dirfe": rep_p4b},
        "exceptional_all6": ex_p4,
        "exceptional_zero_stripe_all6": ex_p4r,
        "exceptional_mult_all6": ex_p4m,
        "exceptional_dirfe_all6": ex_p4b,
        "survival_scorecard": scorecard,
        "alpha_mean_iq2": np.round(alpha_mean, 4).tolist(),
        "beta_mean_iq2":  np.round(beta_mean, 4).tolist(),
    }
    np.savez_compressed(f"{OUT_DIR}/bidir_3pass_matrices.npz", **npz)
    with open(f"{OUT_DIR}/bidir_3pass_summary.json", "w") as f:
        json.dump(s, f, indent=2)
    print(f"\n[pass4] Saved Pass 4 matrices & summary -> {OUT_DIR}/bidir_3pass_summary.json")


if __name__ == "__main__":
    main()
