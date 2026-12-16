#!/usr/bin/env python3
"""Surgical autopsy of L18 <-> L26 (and adjacent negative control L19 -> L18) in Pass 4.

1. Exact decomposition of S_{18,26} and S_{26,18} into:
     Pass 2 Conditioned = f_dir(dL, phase) + alpha_i + beta_j + eps_{ij}
   across all 6 core runs (AA, AB, BA x IQ2, Q4).
2. Expert-level dissection: which specific (e_18, e_26) expert pairs carry the beyond-token+grammar
   log-lift W_cond in BOTH Session A and Session B (and IQ2 & Q4)? Is it 1 hub pair or a coalition?
3. Token/context inspection for top coupled (e_18, e_26) pairs vs L18<->L19 decoupling.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from four_beat_audit import load_bundle, GRAM_NAMES
from bidir_3pass_audit import OUT_DIR, L, E, build_binary_M, make_turn_folds, fit_baselines, predict_baselines
from pass4_layer_fe import _full_1560_indices, _design_pass4_joint, _standardize_by_dir

BONSAI = "/home/anon/bonsai"


def decompose_pair_across_runs():
    npz = np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz")
    ii_f, jj_f, ii_b, jj_b, ii, jj, is_fwd = _full_1560_indices()
    X, (c_a0, c_b0, c_end) = _design_pass4_joint(ii_f, jj_f, ii_b, jj_b)
    P = X.shape[1]
    reg = np.zeros(P); reg[c_a0:] = 1e-5
    A_mat = X.T @ X + np.diag(reg)

    # Map (i, j) -> row index in 1560 ordering
    p2r = {(int(a), int(b)): idx for idx, (a, b) in enumerate(zip(ii, jj))}

    keys = ["AA_iq2", "AA_q4", "AB_iq2", "AB_q4", "BA_iq2", "BA_q4"]
    tr_map = {"AA_iq2":"BA_iq2", "AA_q4":"BA_q4", "AB_iq2":"AA_iq2", "AB_q4":"AA_q4", "BA_iq2":"AB_iq2", "BA_q4":"AB_q4"}

    print("=== 1. EXACT COMPONENT DECOMPOSITION OF L18 <-> L26 (AND L19 -> L18) ===")
    for (src, tgt, tag) in [(18, 26, "L18->L26 FWD"), (26, 18, "L26->L18 BWD"), (19, 18, "L19->L18 NEG"), (18, 19, "L18->L19 NEG")]:
        row_idx = p2r[(src, tgt)]
        print(f"\n  [{tag}]")
        print(f"    {'Run':8s} | {'Pass2 S_ij':10s} | {'f(dL,ph)':9s} | {'alpha_i':8s} | {'beta_j':8s} | {'eps_refit':9s} | {'Z_zeroStr':9s} | {'Z_disjP4':8s} | {'Rank/1560':9s}")
        for k in keys:
            M_va = npz[f"{k}_cond_r16"]
            z_va, (mf, sf, mb, sb) = _standardize_by_dir(M_va, ii_f, jj_f, ii_b, jj_b)
            scale = sf if src < tgt else sb
            mean_d = mf if src < tgt else mb

            # Within-matrix exact decomposition
            th = np.linalg.solve(A_mat, X.T @ z_va)
            alpha = th[c_a0:c_b0]; beta = th[c_b0:c_end]
            a_c = alpha - alpha.mean(); b_c = beta - beta.mean()
            f_val = float((X[row_idx, :c_a0] @ th[:c_a0]) + alpha.mean() + beta.mean()) * scale + mean_d
            a_val = float(a_c[src]) * scale
            b_val = float(b_c[tgt]) * scale
            eps_val = float(z_va[row_idx] - X[row_idx] @ th) * scale

            # Z-scores & rank
            er = npz[f"{k}_r16_pass4_refit"]
            ed = npz[f"{k}_r16_pass4_eps"]
            msk = ~np.eye(L, dtype=bool)
            zr = float((er[src, tgt] - np.nanmean(er[msk])) / np.nanstd(er[msk]))
            zd = float((ed[src, tgt] - np.nanmean(ed[msk])) / np.nanstd(ed[msk]))
            vals_all = er[msk]
            if er[src, tgt] >= 0:
                rk = int(np.sum(vals_all > er[src, tgt]) + 1)
                rk_s = f"#{rk} hi"
            else:
                rk = int(np.sum(vals_all < er[src, tgt]) + 1)
                rk_s = f"#{rk} lo"

            print(f"    {k:8s} | {M_va[src,tgt]:+10.4f} | {f_val:+9.4f} | {a_val:+8.4f} | {b_val:+8.4f} | {eps_val:+9.4f} | {zr:+9.2f} | {zd:+8.2f} | {rk_s:9s}")


def expert_level_dissection():
    print("\n=== 2. EXPERT-LEVEL DISSECTION OF L18 <-> L26 (BEYOND TOKEN+GRAMMAR) ===")
    A_iq2 = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", "conv_geometry_84turns", "turn_id")
    B_iq2 = load_bundle(f"{BONSAI}/data/fq_pilot_1qC4/extract",     f"{BONSAI}/data/fq_pilot_1qC4/probe_iq2",     "swappo_26120721-1qC4",  "span_id")
    A_q4  = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_q4",  "conv_geometry_84turns", "turn_id")

    A_gen = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    B_gen = np.array([i for i, s in enumerate(B_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)

    def get_W_cond(bundle, idx, src, tgt, alpha=4.0):
        M = build_binary_M(bundle["topk"][idx])
        g = bundle["g_ling"][idx]
        tid = bundle["tok_ids"][idx]
        cl = bundle["clusters"][idx]
        folds = make_turn_folds(cl, 3)
        N = len(idx)
        P_tg_oof = np.zeros((L, N, E), dtype=np.float32)
        for f in range(3):
            tr, va = (folds != f), (folds == f)
            mod = fit_baselines(M[:, tr, :], g[tr], tid[tr], beta_tok=4.0)
            P_va, _ = predict_baselines(mod, g[va], tid[va])
            P_tg_oof[:, va, :] = P_va
        mod_full = fit_baselines(M, g, tid, beta_tok=4.0)
        p0_t = mod_full["p0"][tgt][None, :]
        O = M[src].T @ M[tgt]               # [256, 256]
        E_tg = M[src].T @ P_tg_oof[tgt]     # [256, 256]
        W = np.log((O + alpha * p0_t) / (E_tg + alpha * p0_t))
        # Excess co-occurrences (observed - expected under tok+gram!)
        excess = O - E_tg
        return W, O, E_tg, excess, M[src], M[tgt]

    W_A, O_A, E_A, ex_A, M18_A, M26_A = get_W_cond(A_iq2, A_gen, 18, 26)
    W_B, O_B, E_B, ex_B, M18_B, M26_B = get_W_cond(B_iq2, B_gen, 18, 26)
    W_Q, _, _, _, _, _                = get_W_cond(A_q4,  A_gen, 18, 26)

    # Also compute a matched distance-8 P2->P2 control (L10->L18 and L22->L30) and adjacent negative (L18->L19)!
    W_A_neg, _, _, ex_A_neg, _, _ = get_W_cond(A_iq2, A_gen, 19, 18)
    W_B_neg, _, _, ex_B_neg, _, _ = get_W_cond(B_iq2, B_gen, 19, 18)
    W_A_ctl, _, _, _, _, _        = get_W_cond(A_iq2, A_gen, 22, 30)
    W_B_ctl, _, _, _, _, _        = get_W_cond(B_iq2, B_gen, 22, 30)

    print(f"  256x256 W_cond cross-session corr (A vs B):")
    print(f"    L18 -> L26 (target, dL=8 P2->P2): r(A, B) = {np.corrcoef(W_A.ravel(), W_B.ravel())[0,1]:+.4f} | r(IQ2, Q4 on A) = {np.corrcoef(W_A.ravel(), W_Q.ravel())[0,1]:+.4f}")
    print(f"    L22 -> L30 (ctrl,   dL=8 P2->P2): r(A, B) = {np.corrcoef(W_A_ctl.ravel(), W_B_ctl.ravel())[0,1]:+.4f}")
    print(f"    L19 -> L18 (neg,    dL=1 P3->P2): r(A, B) = {np.corrcoef(W_A_neg.ravel(), W_B_neg.ravel())[0,1]:+.4f}")

    # Concentration check: what fraction of total positive excess (O - E_tg > 0) comes from top-1, top-10, top-50, top-200 expert pairs?
    pos_A = np.maximum(ex_A, 0.0).ravel()
    pos_B = np.maximum(ex_B, 0.0).ravel()
    # Jointly positive pairs in both A & B
    joint_score = np.minimum(W_A, W_B) * (O_A >= 15) * (O_B >= 8)
    flat_idx = np.argsort(-joint_score.ravel())
    tot_ex_A = pos_A.sum()
    tot_ex_B = pos_B.sum()
    sA_ord = np.sort(pos_A)[::-1]
    sB_ord = np.sort(pos_B)[::-1]
    print(f"  Concentration of positive excess co-occurrences (L18->L26):")
    for k in (1, 5, 10, 25, 50, 100, 250):
        print(f"    Top-{k:3d} pairs: {sA_ord[:k].sum()/tot_ex_A:5.1%} of Session A excess | {sB_ord[:k].sum()/tot_ex_B:5.1%} of Session B excess")

    # Inspect top 12 cross-session consistent (e_18, e_26) expert pairs!
    print("\n  Top 12 Cross-Session Consistent Expert Pairs (e_18 -> e_26) beyond Token+Grammar:")
    print(f"    {'e18->e26':10s} | {'W_A':6s} {'O_A/E_A':11s} | {'W_B':6s} {'O_B/E_B':11s} | {'W_Q4':6s} | Sample tokens where BOTH fire (Session A)")
    coords_A = A_iq2["coords"]
    coords_B = B_iq2["coords"]
    shown = 0
    top_pairs_summary = []
    for fi in flat_idx:
        if joint_score.ravel()[fi] <= 0 or shown >= 12:
            break
        e18, e26 = divmod(int(fi), E)
        both_A = np.where((M18_A[:, e18] > 0) & (M26_A[:, e26] > 0))[0]
        both_B = np.where((M18_B[:, e18] > 0) & (M26_B[:, e26] > 0))[0]
        # Top most frequent surface pieces among tokens where both fire
        pcs_A = {}
        for t in both_A:
            p = repr(coords_A[A_gen[t]]["piece"])
            pcs_A[p] = pcs_A.get(p, 0) + 1
        top_pA = [f"{p}({c})" for p, c in sorted(pcs_A.items(), key=lambda x: -x[1])[:5]]
        # Grammar breakdown of those tokens in A
        gs = A_iq2["g_ling"][A_gen[both_A]]
        dom_g = GRAM_NAMES[int(np.bincount(gs, minlength=5).argmax())]
        print(f"    E{e18:03d}->E{e26:03d} | {W_A[e18,e26]:+5.2f} {O_A[e18,e26]:4.0f}/{E_A[e18,e26]:5.1f} | {W_B[e18,e26]:+5.2f} {O_B[e18,e26]:4.0f}/{E_B[e18,e26]:5.1f} | {W_Q[e18,e26]:+5.2f} | [{dom_g}] {', '.join(top_pA)}")
        top_pairs_summary.append({
            "e18": e18, "e26": e26,
            "W_A": round(float(W_A[e18, e26]), 3), "O_A": int(O_A[e18, e26]), "E_A": round(float(E_A[e18, e26]), 1),
            "W_B": round(float(W_B[e18, e26]), 3), "O_B": int(O_B[e18, e26]), "E_B": round(float(E_B[e18, e26]), 1),
            "W_Q4": round(float(W_Q[e18, e26]), 3),
            "dom_grammar": dom_g, "sample_pieces_A": top_pA,
        })
        shown += 1

    # Also check: how many UNIQUE e18 and e26 experts appear in the top 50 cross-session positive pairs?
    top50 = [divmod(int(fi), E) for fi in flat_idx[:50] if joint_score.ravel()[fi] > 0]
    u18 = sorted(set(a for a, _ in top50))
    u26 = sorted(set(b for _, b in top50))
    print(f"\n  Top-50 cross-session (e18->e26) pairs span {len(u18)} unique L18 experts and {len(u26)} unique L26 experts!")

    # Check entropy / active expert diversity of L18, L19, L26!
    print("\n  Effective Active Expert Count (2^H) & Marginals at L14, L15, L18, L19, L26, L27:")
    M_A = build_binary_M(A_iq2["topk"][A_gen])
    M_B = build_binary_M(B_iq2["topk"][B_gen])
    for l in (3, 14, 15, 18, 19, 20, 26, 27, 39):
        pA = M_A[l].sum(0) / M_A[l].sum()
        pB = M_B[l].sum(0) / M_B[l].sum()
        hA = -np.sum(pA[pA > 0] * np.log2(pA[pA > 0]))
        hB = -np.sum(pB[pB > 0] * np.log2(pB[pB > 0]))
        cos_marg = float(np.dot(pA, pB) / (np.linalg.norm(pA) * np.linalg.norm(pB)))
        top5A = np.sort(pA)[::-1][:5].sum()
        print(f"    L{l:02d} (P{l%4}): eff_exp A={2**hA:5.1f} B={2**hB:5.1f} | top5_mass_A={top5A:4.1%} | marg_cos(A,B)={cos_marg:.3f}")


if __name__ == "__main__":
    decompose_pair_across_runs()
    expert_level_dissection()
