#!/usr/bin/env python3
"""Fast post-processor adding domain-shift-robust scale-matched Pass 3 on Normalized Recall@16
(fitting structural distance+phase baselines strictly on cross-split/training matrices)
into bidir_3pass_matrices.npz and bidir_3pass_summary.json."""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bidir_3pass_audit import (
    OUT_DIR, L, _struct_design, offdiag_corr, upper_corr, asym_stats, extract_exceptional_pairs
)


def fit_pass3_scale_matched(train_mat: np.ndarray, val_mat: np.ndarray, include_depth: bool = False):
    """Fit Pass 3 (direction + layer distance + 4-beat architectural phase) strictly on standardized
    train_mat, then apply frozen structural shape to standardized val_mat (returned in val units)."""
    ii_f, jj_f = np.triu_indices(L, 1)
    ii_b, jj_b = np.tril_indices(L, -1)
    Xf = _struct_design(ii_f, jj_f, include_depth=include_depth)
    Xb = _struct_design(ii_b, jj_b, include_depth=include_depth)

    yf_tr = train_mat[ii_f, jj_f].astype(np.float64)
    yb_tr = train_mat[ii_b, jj_b].astype(np.float64)
    zf_tr = (yf_tr - yf_tr.mean()) / max(yf_tr.std(), 1e-12)
    zb_tr = (yb_tr - yb_tr.mean()) / max(yb_tr.std(), 1e-12)

    bf, _, _, _ = np.linalg.lstsq(Xf, zf_tr, rcond=None)
    bb, _, _, _ = np.linalg.lstsq(Xb, zb_tr, rcond=None)

    yf_va = val_mat[ii_f, jj_f].astype(np.float64)
    yb_va = val_mat[ii_b, jj_b].astype(np.float64)
    zf_va = (yf_va - yf_va.mean()) / max(yf_va.std(), 1e-12)
    zb_va = (yb_va - yb_va.mean()) / max(yb_va.std(), 1e-12)

    pf_z = Xf @ bf
    pb_z = Xb @ bb
    rf = (zf_va - pf_z) * yf_va.std()
    rb = (zb_va - pb_z) * yb_va.std()

    R = np.full((L, L), np.nan, dtype=np.float32)
    R[ii_f, jj_f] = rf.astype(np.float32)
    R[ii_b, jj_b] = rb.astype(np.float32)

    # Diagnostic refit on val itself
    bvf, _, _, _ = np.linalg.lstsq(Xf, yf_va, rcond=None)
    bvb, _, _, _ = np.linalg.lstsq(Xb, yb_va, rcond=None)
    R_refit = np.full((L, L), np.nan, dtype=np.float32)
    R_refit[ii_f, jj_f] = (yf_va - Xf @ bvf).astype(np.float32)
    R_refit[ii_b, jj_b] = (yb_va - Xb @ bvb).astype(np.float32)

    r_shape_f = float(np.corrcoef(pf_z, yf_va)[0, 1])
    r_shape_b = float(np.corrcoef(pb_z, yb_va)[0, 1])
    r2_self_f = float(1.0 - np.var(yf_va - Xf @ bvf) / max(np.var(yf_va), 1e-12))
    r2_self_b = float(1.0 - np.var(yb_va - Xb @ bvb) / max(np.var(yb_va), 1e-12))

    return {
        "resid": R,
        "resid_refit": R_refit,
        "r_shape_fwd": round(r_shape_f, 4),
        "r_shape_bwd": round(r_shape_b, 4),
        "r2_frozen_shape_fwd": round(r_shape_f ** 2, 4),
        "r2_frozen_shape_bwd": round(r_shape_b ** 2, 4),
        "r2_self_fwd": round(r2_self_f, 4),
        "r2_self_bwd": round(r2_self_b, 4),
        "frozen_vs_refit_r": round(offdiag_corr(R, R_refit), 4),
    }


def main():
    npz = dict(np.load(f"{OUT_DIR}/bidir_3pass_matrices.npz"))
    with open(f"{OUT_DIR}/bidir_3pass_summary.json") as f:
        s = json.load(f)

    # Cross-session training structural baseline map (zero leakage: structural baseline ALWAYS fitted on disjoint session!)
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

    r16_p3 = {}
    r16_p3d = {}
    for k, tr_k in tr_map.items():
        p3  = fit_pass3_scale_matched(npz[f"{tr_k}_cond_r16"], npz[f"{k}_cond_r16"], include_depth=False)
        p3d = fit_pass3_scale_matched(npz[f"{tr_k}_cond_r16"], npz[f"{k}_cond_r16"], include_depth=True)
        r16_p3[k]  = p3
        r16_p3d[k] = p3d
        npz[f"{k}_r16_pass3_res"]  = p3["resid"]
        npz[f"{k}_r16_pass3d_res"] = p3d["resid"]

        s["runs"][k]["pass1_raw_r16"]  = asym_stats(npz[f"{k}_raw_r16"])
        s["runs"][k]["pass2_cond_r16_full"] = asym_stats(npz[f"{k}_cond_r16"])
        s["runs"][k]["pass3_r16_resid"] = {
            "struct_fit_source": tr_k,
            "r2_frozen_shape_fwd": p3["r2_frozen_shape_fwd"],
            "r2_frozen_shape_bwd": p3["r2_frozen_shape_bwd"],
            "r2_self_fwd": p3["r2_self_fwd"],
            "r2_self_bwd": p3["r2_self_bwd"],
            "frozen_vs_refit_r": p3["frozen_vs_refit_r"],
            "asym": asym_stats(p3["resid"]),
        }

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
    s["replication_r16"] = {
        "pass1_raw":   {lbl: corr_pair(k1, k2, "raw_r16") for lbl, k1, k2 in pairs_to_check},
        "pass2_cond":  {lbl: corr_pair(k1, k2, "cond_r16") for lbl, k1, k2 in pairs_to_check},
        "pass3_resid": {lbl: corr_pair(k1, k2, "r16_pass3_res") for lbl, k1, k2 in pairs_to_check},
        "pass3_depth": {lbl: corr_pair(k1, k2, "r16_pass3d_res") for lbl, k1, k2 in pairs_to_check},
    }

    core_keys = ["AA_iq2", "AA_q4", "AB_iq2", "AB_q4", "BA_iq2", "BA_q4"]
    s["exceptional_r16_all6"] = extract_exceptional_pairs([npz[f"{k}_r16_pass3_res"] for k in core_keys], core_keys, top_n=20)
    s["exceptional_r16_depth_all6"] = extract_exceptional_pairs([npz[f"{k}_r16_pass3d_res"] for k in core_keys], core_keys, top_n=20)

    np.savez_compressed(f"{OUT_DIR}/bidir_3pass_matrices.npz", **npz)
    with open(f"{OUT_DIR}/bidir_3pass_summary.json", "w") as f:
        json.dump(s, f, indent=2)
    print("[bidir_3pass_finalize] Updated NPZ + summary JSON with domain-shift-robust R@16-norm Pass 3!")


if __name__ == "__main__":
    main()
