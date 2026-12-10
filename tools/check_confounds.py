#!/usr/bin/env python3
"""Deconfound the 4-stream HC probe: inspect trace topics, fit pure within-spiral direction, and re-check all 40 layers x 4 streams."""
import json
import os
import re
import numpy as np

DATASET_PATH = "/tmp/qwen4_probe_dataset.json"
PROBE_DIR = "/tmp/qwen4_probe_out"
HES_RE = re.compile(r"\b(hmm|wait)\b", re.I)
HES_TOK_RE = re.compile(r"(hmm|wait|hold|actually|—|--)", re.I)
QSA_LAYERS = set(range(3, 40, 4))


def auroc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = all_s[order]
    n = len(all_s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def cos_sim(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def main():
    with open(DATASET_PATH) as f:
        ds_list = json.load(f)

    print("=== 1. TRACE TOPIC / SLICE AUDIT ===")
    traces = []
    for d in ds_list:
        tid = d["id"]
        uc = d["prompt_prefix"].replace("\n", " ")[:110]
        rs = d["reasoning_slice"].replace("\n", " ")[:110]
        print(f"  {tid:15s} ({d['kind']:6s}/{d['split']:5s}) | U: {uc}")
        print(f"  {' ':29s} | R: {rs}")
        meta = json.load(open(os.path.join(PROBE_DIR, f"{tid}.meta.json")))
        ns, nl, nst, ne = meta["n_samples"], meta["n_layers"], meta["n_streams"], meta["n_embd"]
        hc = np.fromfile(os.path.join(PROBE_DIR, f"{tid}.hc.f32"), dtype=np.float32).reshape(ns, nl, nst, ne)
        norm = np.fromfile(os.path.join(PROBE_DIR, f"{tid}.norm.f32"), dtype=np.float32).reshape(ns, ne)
        rtxt = d["reasoning_slice"]
        for s in meta["samples"]:
            c0 = s["char_start"]
            s["back_hes"] = len(HES_RE.findall(rtxt[max(0, c0 - 1000) : c0]))
            s["fwd_hes"] = len(HES_RE.findall(rtxt[c0 : min(len(rtxt), c0 + 1000)]))
            near = rtxt[max(0, c0 - 24) : min(len(rtxt), c0 + 8)]
            s["is_hes_tok"] = bool(HES_TOK_RE.search(s["piece"])) or bool(HES_RE.search(near))
        traces.append({"id": tid, "kind": d["kind"], "split": d["split"], "meta": meta, "hc": hc, "norm": norm})

    all_hc = np.concatenate([t["hc"] for t in traces], axis=0)
    all_norm = np.concatenate([t["norm"] for t in traces], axis=0)
    kind_arr = np.array([t["kind"] for t in traces for _ in t["meta"]["samples"]])
    split_arr = np.array([t["split"] for t in traces for _ in t["meta"]["samples"]])
    tid_arr = np.array([t["id"] for t in traces for _ in t["meta"]["samples"]])
    tok_pos = np.array([s["reason_tok_idx"] for t in traces for s in t["meta"]["samples"]])
    back_hes = np.array([s["back_hes"] for t in traces for s in t["meta"]["samples"]])
    fwd_hes = np.array([s["fwd_hes"] for t in traces for s in t["meta"]["samples"]])
    non_hes = np.array([not s["is_hes_tok"] for t in traces for s in t["meta"]["samples"]])

    # Pure within-spiral contrast:
    # For EACH trace individually, compute (mean of deep-spiral tokens) - (mean of low-hes tokens),
    # OR pool train spiral traces: low-hes (back<=5) vs high-hes (back>=16)
    # Wait: check per-trace counts of back_hes quantiles first!
    print("\n=== 2. WITHIN-SPIRAL BACK_HES DISTRIBUTION ===")
    for t in traces:
        if t["kind"] != "spiral":
            continue
        bh = np.array([s["back_hes"] for s in t["meta"]["samples"]])
        nh = np.array([not s["is_hes_tok"] for s in t["meta"]["samples"]])
        print(f"  {t['id']:15s} ({t['split']:5s}): n_nh={nh.sum():3d} | back<=3: {(nh & (bh<=3)).sum():2d} | back<=6: {(nh & (bh<=6)).sum():2d} | back>=15: {(nh & (bh>=15)).sum():2d} | back>=20: {(nh & (bh>=20)).sum():2d}")

    # TEST A: Fit direction PURELY on within-spiral low-hes (back<=6) vs high-hes (back>=15) on TRAIN spirals!
    # Zero clean traces used in training! Zero topic difference between pos and neg!
    # Then evaluate on:
    #   1) Held-out TEST spirals: low-hes (back<=6) vs high-hes (back>=15) (within-spiral generalization!)
    #   2) Held-out TEST spirals (back>=15) vs ALL 6 CLEAN traces (cross-trace generalization!)
    #   3) Spearman correlation with continuous back_hes on HELD-OUT test spirals AND across ALL 12 traces!
    m_tr_lo = non_hes & (kind_arr == "spiral") & (split_arr == "train") & (back_hes <= 6)
    m_tr_hi = non_hes & (kind_arr == "spiral") & (split_arr == "train") & (back_hes >= 15)
    m_te_lo = non_hes & (kind_arr == "spiral") & (split_arr == "test") & (back_hes <= 6)
    m_te_hi = non_hes & (kind_arr == "spiral") & (split_arr == "test") & (back_hes >= 15)
    m_all_cln = non_hes & (kind_arr == "clean") & (back_hes <= 2)
    m_te_spl_all = non_hes & (kind_arr == "spiral") & (split_arr == "test")

    # Wait: also compute a POSITION-DECONFOUNDED within-spiral check:
    # In clean traces, compare EARLY tokens (tok_pos < 600) vs LATE tokens (tok_pos > 1500)!
    # If our within-spiral vector is just a "late token position" vector, it will score high on clean late vs early!
    m_cln_early = m_all_cln & (tok_pos < 600)
    m_cln_late = m_all_cln & (tok_pos > 1500)

    print(f"\nCounts: tr_lo={m_tr_lo.sum()} tr_hi={m_tr_hi.sum()} | te_lo={m_te_lo.sum()} te_hi={m_te_hi.sum()} | all_cln={m_all_cln.sum()} (early={m_cln_early.sum()}, late={m_cln_late.sum()})")
    print("\n=== 3. PURE WITHIN-SPIRAL DIRECTION (FIT ONLY ON TRAIN SPIRAL lo<=6 vs hi>=15) ===")
    print("  Columns:")
    print("    te_Wi : AUROC on held-out TEST spirals (lo<=6 vs hi>=15)")
    print("    vsCln : AUROC on held-out TEST spirals (hi>=15) vs ALL 6 CLEAN traces (never seen in train!)")
    print("    posCk : CONTROL! AUROC on CLEAN late (>1500) vs CLEAN early (<600) [0.50 = ZERO position confounder!]")
    print("    r_te  : Pearson corr(score, back_hes) inside held-out TEST spirals")
    print(f"{'L':>2s} {'Typ':3s} | {'s0_vC':>6s} {'s1_vC':>6s} {'s2_vC':>6s} {'s3_vC':>6s} | {'te_Wi':>6s} {'vsCln':>6s} {'posCk':>6s} {'r_te':>6s} | {'dCos':>5s}")

    best_clean_il = -1
    best_score = -1.0
    w_within = {}

    for il in range(40):
        ltype = "QSA" if il in QSA_LAYERS else "GDN"
        sv = []
        for s in range(4):
            Xs = all_hc[:, il, s, :]
            ws = Xs[m_tr_hi].mean(0) - Xs[m_tr_lo].mean(0)
            ws /= np.linalg.norm(ws) + 1e-12
            mask_vc = m_te_hi | m_all_cln
            sv.append(auroc(Xs[mask_vc] @ ws, m_te_hi[mask_vc].astype(np.int32)))

        Xm = all_hc[:, il].mean(axis=1)
        w = Xm[m_tr_hi].mean(0) - Xm[m_tr_lo].mean(0)
        w /= np.linalg.norm(w) + 1e-12
        w_te = Xm[m_te_hi].mean(0) - Xm[m_te_lo].mean(0)
        w_te /= np.linalg.norm(w_te) + 1e-12
        w_within[il] = w

        mask_wi = m_te_hi | m_te_lo
        auc_wi = auroc(Xm[mask_wi] @ w, m_te_hi[mask_wi].astype(np.int32))
        mask_vc = m_te_hi | m_all_cln
        auc_vc = auroc(Xm[mask_vc] @ w, m_te_hi[mask_vc].astype(np.int32))
        mask_pc = m_cln_late | m_cln_early
        auc_pc = auroc(Xm[mask_pc] @ w, m_cln_late[mask_pc].astype(np.int32))
        sc_te = Xm[m_te_spl_all] @ w
        bh_te = back_hes[m_te_spl_all].astype(np.float64)
        r_te = float(np.corrcoef(sc_te, bh_te)[0, 1])
        dc = cos_sim(w, w_te)

        if auc_vc > best_score:
            best_score = auc_vc
            best_clean_il = il

        print(f"{il:2d} {ltype:3s} | {sv[0]:6.3f} {sv[1]:6.3f} {sv[2]:6.3f} {sv[3]:6.3f} | {auc_wi:6.3f} {auc_vc:6.3f} {auc_pc:6.3f} {r_te:+6.3f} | {dc:5.2f}")

    # result_norm
    w_rn = all_norm[m_tr_hi].mean(0) - all_norm[m_tr_lo].mean(0)
    w_rn /= np.linalg.norm(w_rn) + 1e-12
    w_rn_te = all_norm[m_te_hi].mean(0) - all_norm[m_te_lo].mean(0)
    w_rn_te /= np.linalg.norm(w_rn_te) + 1e-12
    auc_wi = auroc(all_norm[m_te_hi | m_te_lo] @ w_rn, m_te_hi[m_te_hi | m_te_lo].astype(np.int32))
    auc_vc = auroc(all_norm[m_te_hi | m_all_cln] @ w_rn, m_te_hi[m_te_hi | m_all_cln].astype(np.int32))
    auc_pc = auroc(all_norm[m_cln_late | m_cln_early] @ w_rn, m_cln_late[m_cln_late | m_cln_early].astype(np.int32))
    r_te = float(np.corrcoef(all_norm[m_te_spl_all] @ w_rn, back_hes[m_te_spl_all])[0, 1])
    print("-" * 84)
    print(f"RN     | {'-':>6s} {'-':>6s} {'-':>6s} {'-':>6s} | {auc_wi:6.3f} {auc_vc:6.3f} {auc_pc:6.3f} {r_te:+6.3f} | {cos_sim(w_rn, w_rn_te):5.2f}")

    # TEST B: ALSO project out the "position direction" (clean_late - clean_early) orthogonalized!
    print("\n=== 4. POSITION-ORTHOGONALIZED PURE WITHIN-SPIRAL PROBE (w_perp = w - proj(w, w_pos)) ===")
    print(f"{'L':>2s} {'Typ':3s} | {'te_Wi':>6s} {'vsCln':>6s} {'posCk':>6s} {'r_te':>6s} | {'s0_vC':>6s} {'s1_vC':>6s} {'s2_vC':>6s} {'s3_vC':>6s}")
    for il in [1, 3, 6, 10, 14, 19, 23, 27, 31, 35, 36, 37, 38, 39]:
        ltype = "QSA" if il in QSA_LAYERS else "GDN"
        Xm = all_hc[:, il].mean(axis=1)
        w = Xm[m_tr_hi].mean(0) - Xm[m_tr_lo].mean(0)
        w_pos = Xm[m_cln_late].mean(0) - Xm[m_cln_early].mean(0)
        w_pos /= np.linalg.norm(w_pos) + 1e-12
        w_p = w - np.dot(w, w_pos) * w_pos
        w_p /= np.linalg.norm(w_p) + 1e-12

        auc_wi = auroc(Xm[m_te_hi | m_te_lo] @ w_p, m_te_hi[m_te_hi | m_te_lo].astype(np.int32))
        auc_vc = auroc(Xm[m_te_hi | m_all_cln] @ w_p, m_te_hi[m_te_hi | m_all_cln].astype(np.int32))
        auc_pc = auroc(Xm[m_cln_late | m_cln_early] @ w_p, m_cln_late[m_cln_late | m_cln_early].astype(np.int32))
        r_te = float(np.corrcoef(Xm[m_te_spl_all] @ w_p, back_hes[m_te_spl_all])[0, 1])

        sv = []
        for s in range(4):
            Xs = all_hc[:, il, s, :]
            ws = Xs[m_tr_hi].mean(0) - Xs[m_tr_lo].mean(0)
            wp_s = Xs[m_cln_late].mean(0) - Xs[m_cln_early].mean(0)
            wp_s /= np.linalg.norm(wp_s) + 1e-12
            ws = ws - np.dot(ws, wp_s) * wp_s
            ws /= np.linalg.norm(ws) + 1e-12
            sv.append(auroc(Xs[m_te_hi | m_all_cln] @ ws, m_te_hi[m_te_hi | m_all_cln].astype(np.int32)))

        print(f"{il:2d} {ltype:3s} | {auc_wi:6.3f} {auc_vc:6.3f} {auc_pc:6.3f} {r_te:+6.3f} | {sv[0]:6.3f} {sv[1]:6.3f} {sv[2]:6.3f} {sv[3]:6.3f}")

    # Per-trace scores using position-orthogonalized within-spiral vector at best layer (say L37 or L38)
    print("\n=== 5. PER-TRACE BREAKDOWN WITH POSITION-ORTHOGONALIZED WITHIN-SPIRAL VECTOR AT L37 ===")
    Xm = all_hc[:, 37].mean(axis=1)
    w = Xm[m_tr_hi].mean(0) - Xm[m_tr_lo].mean(0)
    w_pos = Xm[m_cln_late].mean(0) - Xm[m_cln_early].mean(0)
    w_pos /= np.linalg.norm(w_pos) + 1e-12
    w_p = w - np.dot(w, w_pos) * w_pos
    w_p /= np.linalg.norm(w_p) + 1e-12
    cln_p = Xm[m_all_cln] @ w_p
    mu0, sd0 = cln_p.mean(), cln_p.std() + 1e-12
    for t in traces:
        Xt = t["hc"][:, 37].mean(axis=1)
        z = (Xt @ w_p - mu0) / sd0
        bh = np.array([s["back_hes"] for s in t["meta"]["samples"]])
        fh = np.array([s["fwd_hes"] for s in t["meta"]["samples"]])
        nh = np.array([not s["is_hes_tok"] for s in t["meta"]["samples"]])
        b_lo = nh & (bh <= 3)
        b_hi = nh & (bh >= 15)
        s_lo = f"{z[b_lo].mean():+5.2f}(n={b_lo.sum():3d})" if b_lo.sum() else "       -      "
        s_hi = f"{z[b_hi].mean():+5.2f}(n={b_hi.sum():3d})" if b_hi.sum() else "       -      "
        print(f"  {t['id']:15s} ({t['kind']:6s}/{t['split']:5s}) | lo(<=3)={s_lo:14s} | hi(>=15)={s_hi:14s} | all={z[nh].mean():+5.2f}")


if __name__ == "__main__":
    main()
