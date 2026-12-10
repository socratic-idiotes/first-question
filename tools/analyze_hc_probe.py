#!/usr/bin/env python3
"""Analyze 4-stream Hyper-Connection activation geometry across clean, onset, and spiral traces."""
import json
import os
import re
import numpy as np

DATASET_PATH = "/tmp/qwen4_probe_dataset.json"
PROBE_DIR = "/tmp/qwen4_probe_out"

HES_RE = re.compile(r"\b(hmm|wait)\b", re.I)
HES_TOK_RE = re.compile(r"(hmm|wait|hold|actually|—|--)", re.I)
QSA_LAYERS = set(range(3, 40, 4))  # 3,7,11,15,19,23,27,31,35,39


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact AUROC via rank statistic. labels in {0, 1}."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average rank
    sorted_s = all_s[order]
    n = len(all_s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    n_pos = len(pos)
    n_neg = len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    with open(DATASET_PATH) as f:
        ds_list = json.load(f)
    ds_map = {d["id"]: d for d in ds_list}

    traces = []
    for d in ds_list:
        tid = d["id"]
        meta_path = os.path.join(PROBE_DIR, f"{tid}.meta.json")
        hc_path = os.path.join(PROBE_DIR, f"{tid}.hc.f32")
        norm_path = os.path.join(PROBE_DIR, f"{tid}.norm.f32")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        ns = meta["n_samples"]
        nl = meta["n_layers"]
        nst = meta["n_streams"]
        ne = meta["n_embd"]
        hc = np.fromfile(hc_path, dtype=np.float32).reshape(ns, nl, nst, ne)
        norm = np.fromfile(norm_path, dtype=np.float32).reshape(ns, ne)

        rtxt = d["reasoning_slice"]
        # Annotate every sample with backward/forward hesitation density & non-hesitation filter
        samples = meta["samples"]
        for s in samples:
            c0 = s["char_start"]
            back_txt = rtxt[max(0, c0 - 1000) : c0]
            fwd_txt = rtxt[c0 : min(len(rtxt), c0 + 1000)]
            near_txt = rtxt[max(0, c0 - 24) : min(len(rtxt), c0 + 8)]
            s["back_hes"] = len(HES_RE.findall(back_txt))
            s["fwd_hes"] = len(HES_RE.findall(fwd_txt))
            s["is_hes_tok"] = bool(HES_TOK_RE.search(s["piece"])) or bool(HES_RE.search(near_txt))

        traces.append({"id": tid, "kind": d["kind"], "split": d["split"], "meta": meta, "hc": hc, "norm": norm})

    # Flatten metadata & index arrays for fast slicing
    all_hc = np.concatenate([t["hc"] for t in traces], axis=0)      # [N, 40, 4, 2048]
    all_norm = np.concatenate([t["norm"] for t in traces], axis=0)  # [N, 2048]

    N = all_hc.shape[0]
    n_layers = all_hc.shape[1]
    n_streams = all_hc.shape[2]

    kind_arr = np.array([t["kind"] for t in traces for _ in t["meta"]["samples"]])
    split_arr = np.array([t["split"] for t in traces for _ in t["meta"]["samples"]])
    tid_arr = np.array([t["id"] for t in traces for _ in t["meta"]["samples"]])
    tok_pos = np.array([s["reason_tok_idx"] for t in traces for s in t["meta"]["samples"]])
    back_hes = np.array([s["back_hes"] for t in traces for s in t["meta"]["samples"]])
    fwd_hes = np.array([s["fwd_hes"] for t in traces for s in t["meta"]["samples"]])
    is_hes_tok = np.array([s["is_hes_tok"] for t in traces for s in t["meta"]["samples"]])

    # Confound-controlled masks (STRICTLY excluding tokens near literal hmm/wait!)
    non_hes = ~is_hes_tok
    m_clean = non_hes & (kind_arr == "clean") & (back_hes <= 2) & (fwd_hes <= 2)
    m_spiral = non_hes & (kind_arr == "spiral") & (back_hes >= 10)
    m_onset = non_hes & (kind_arr == "spiral") & (back_hes <= 2) & (fwd_hes >= 6)
    m_onset_zero = non_hes & (kind_arr == "spiral") & (back_hes == 0) & (fwd_hes >= 4)

    m_train = split_arr == "train"
    m_test = split_arr == "test"

    print("=" * 84)
    print(f"TOTAL SAMPLED TOKENS: {N} across {len(traces)} traces (40 layers x 4 streams x 2048)")
    print(f"Non-hesitation filtered counts:")
    print(f"  CLEAN        : train={np.sum(m_clean & m_train):4d}  test={np.sum(m_clean & m_test):4d}")
    print(f"  DEEP_SPIRAL  : train={np.sum(m_spiral & m_train):4d}  test={np.sum(m_spiral & m_test):4d}")
    print(f"  EARLY_ONSET  : total={np.sum(m_onset):4d} (back<=2, fwd>=6) | STRICT_ZERO (back==0, fwd>=4): {np.sum(m_onset_zero)}")
    # Position-matched subset [400, 2200]
    m_pos = (tok_pos >= 400) & (tok_pos <= 2200)
    print(f"  POS-MATCHED  : clean_test={np.sum(m_clean & m_test & m_pos):4d}  spiral_test={np.sum(m_spiral & m_test & m_pos):4d}")
    print("=" * 84)

    # Helper to evaluate difference-of-means probe fit on train_pos vs train_neg
    def eval_vec_space(X: np.ndarray):
        """X: [N, D]"""
        tr_pos = X[m_spiral & m_train]
        tr_neg = X[m_clean & m_train]
        te_pos = X[m_spiral & m_test]
        te_neg = X[m_clean & m_test]

        w_tr = tr_pos.mean(axis=0) - tr_neg.mean(axis=0)
        w_tr_u = w_tr / (np.linalg.norm(w_tr) + 1e-12)

        w_te = te_pos.mean(axis=0) - te_neg.mean(axis=0)
        w_te_u = w_te / (np.linalg.norm(w_te) + 1e-12)

        # Held-out test AUROC
        te_mask = (m_spiral | m_clean) & m_test
        te_y = (m_spiral[te_mask]).astype(np.int32)
        te_scores = X[te_mask] @ w_tr_u
        auc_te = auroc(te_scores, te_y)

        # Position-matched held-out AUROC
        pm_mask = (m_spiral | m_clean) & m_test & m_pos
        pm_y = (m_spiral[pm_mask]).astype(np.int32)
        auc_pm = auroc(X[pm_mask] @ w_tr_u, pm_y)

        # Early-onset AUROC (evaluated against test clean, using direction fit ONLY on deep spiral vs clean!)
        # For onset, evaluate across ALL onset tokens (and test-only onset if available)
        on_mask = m_onset | (m_clean & m_test)
        on_y = m_onset[on_mask].astype(np.int32)
        auc_on = auroc(X[on_mask] @ w_tr_u, on_y)

        on0_mask = m_onset_zero | (m_clean & m_test)
        on0_y = m_onset_zero[on0_mask].astype(np.int32)
        auc_on0 = auroc(X[on0_mask] @ w_tr_u, on0_y)

        return {
            "auc_te": auc_te,
            "auc_pm": auc_pm,
            "auc_on": auc_on,
            "auc_on0": auc_on0,
            "dir_cos": cos_sim(w_tr_u, w_te_u),
            "w_tr": w_tr_u,
            "w_te": w_te_u,
        }

    # 1. Layer-by-layer and stream-by-stream table
    print("\n--- LAYER x STREAM HELD-OUT AUROC (Diff-of-Means fit on train traces -> eval on unseen test traces) ---")
    print(f"{'L':>2s} {'Typ':3s} | {'s0':>6s} {'s1':>6s} {'s2':>6s} {'s3':>6s} | {'mean':>6s} {'posM':>6s} {'onst':>6s} {'on0':>6s} | {'dCos':>5s} | {'sCos_cln':>8s} {'sCos_spl':>8s}")

    layer_results = []
    for il in range(n_layers):
        ltype = "QSA" if il in QSA_LAYERS else "GDN"
        s_res = [eval_vec_space(all_hc[:, il, s, :]) for s in range(n_streams)]
        hc_mean = all_hc[:, il, :, :].mean(axis=1)
        m_res = eval_vec_space(hc_mean)

        # Inter-stream pairwise cosine similarity on clean vs spiral tokens (measure stream divergence/collapse!)
        def mean_inter_stream_cos(mask):
            sub = all_hc[mask, il, :, :]  # [M, 4, 2048]
            norms = np.linalg.norm(sub, axis=-1, keepdims=True) + 1e-12
            u = sub / norms
            # [M, 4, 4]
            gram = np.einsum("msd,mtd->mst", u, u)
            iu = np.triu_indices(4, k=1)
            return float(gram[:, iu[0], iu[1]].mean())

        sc_cln = mean_inter_stream_cos(m_clean & m_test)
        sc_spl = mean_inter_stream_cos(m_spiral & m_test)

        # Cross-stream direction cosine matrix (are s0..s3 encoding the same spiral vector?)
        ws = np.stack([r["w_tr"] for r in s_res], axis=0)  # [4, 2048]
        w_gram = ws @ ws.T
        iu = np.triu_indices(4, k=1)
        w_scos = float(w_gram[iu].mean())

        layer_results.append({
            "il": il, "ltype": ltype, "streams": s_res, "mean": m_res,
            "sc_cln": sc_cln, "sc_spl": sc_spl, "w_scos": w_scos, "w_gram": w_gram,
        })
        print(
            f"{il:2d} {ltype:3s} | "
            f"{s_res[0]['auc_te']:6.3f} {s_res[1]['auc_te']:6.3f} {s_res[2]['auc_te']:6.3f} {s_res[3]['auc_te']:6.3f} | "
            f"{m_res['auc_te']:6.3f} {m_res['auc_pm']:6.3f} {m_res['auc_on']:6.3f} {m_res['auc_on0']:6.3f} | "
            f"{m_res['dir_cos']:5.2f} | {sc_cln:8.4f} {sc_spl:8.4f}"
        )

    # result_norm
    rn_res = eval_vec_space(all_norm)
    print("-" * 84)
    print(
        f"RN     | {'-':>6s} {'-':>6s} {'-':>6s} {'-':>6s} | "
        f"{rn_res['auc_te']:6.3f} {rn_res['auc_pm']:6.3f} {rn_res['auc_on']:6.3f} {rn_res['auc_on0']:6.3f} | "
        f"{rn_res['dir_cos']:5.2f} |"
    )

    # 2. Stream specialization summary across all layers
    print("\n--- 4-STREAM SPECIALIZATION & CROSS-STREAM DIRECTION SIMILARITY ---")
    stream_aucs = np.array([[lr["streams"][s]["auc_te"] for s in range(4)] for lr in layer_results])
    stream_onsets = np.array([[lr["streams"][s]["auc_on"] for s in range(4)] for lr in layer_results])
    for s in range(4):
        print(
            f"  Stream s{s}: mean AUROC={stream_aucs[:, s].mean():.4f} "
            f"max={stream_aucs[:, s].max():.4f} (L{int(stream_aucs[:, s].argmax()):02d}) | "
            f"onset mean={stream_onsets[:, s].mean():.4f} max={stream_onsets[:, s].max():.4f} (L{int(stream_onsets[:, s].argmax()):02d})"
        )

    # Check concatenated 8192-d HC vector vs mean 2048-d at top layers
    best_il = int(np.argmax([lr["mean"]["auc_te"] for lr in layer_results]))
    best_on_il = int(np.argmax([lr["mean"]["auc_on"] for lr in layer_results]))
    print(f"\nBest deep-spiral layer (hc_mean): L{best_il:02d} ({layer_results[best_il]['ltype']}) "
          f"AUROC={layer_results[best_il]['mean']['auc_te']:.4f} posM={layer_results[best_il]['mean']['auc_pm']:.4f} "
          f"onset={layer_results[best_il]['mean']['auc_on']:.4f} dirCos={layer_results[best_il]['mean']['dir_cos']:.3f}")
    print(f"Best early-onset layer (hc_mean): L{best_on_il:02d} ({layer_results[best_on_il]['ltype']}) "
          f"onset={layer_results[best_on_il]['mean']['auc_on']:.4f} on0={layer_results[best_on_il]['mean']['auc_on0']:.4f} "
          f"deep={layer_results[best_on_il]['mean']['auc_te']:.4f} dirCos={layer_results[best_on_il]['mean']['dir_cos']:.3f}")

    # Print pairwise stream direction cosine matrix at best_il and mid-layer L20
    for chk_il in sorted(set([10, 20, best_il, best_on_il, 39])):
        g = layer_results[chk_il]["w_gram"]
        norms_cln = [float(np.linalg.norm(all_hc[m_clean & m_test, chk_il, s, :], axis=-1).mean()) for s in range(4)]
        norms_spl = [float(np.linalg.norm(all_hc[m_spiral & m_test, chk_il, s, :], axis=-1).mean()) for s in range(4)]
        print(f"\nLayer L{chk_il:02d} ({layer_results[chk_il]['ltype']}):")
        print(f"  Stream L2 norms clean : {[round(x, 1) for x in norms_cln]}")
        print(f"  Stream L2 norms spiral: {[round(x, 1) for x in norms_spl]}")
        print(f"  Spiral-direction cosine across s0..s3:")
        for r in range(4):
            print("    " + " ".join(f"{g[r, c]:6.3f}" for c in range(4)))
        # Also test 8192-d concat at this layer
        concat_X = all_hc[:, chk_il, :, :].reshape(N, -1)
        c_res = eval_vec_space(concat_X)
        # Also test pairwise stream difference (s_i - mean) norm or direction!
        diff_X = (all_hc[:, chk_il, :, :] - all_hc[:, chk_il, :, :].mean(axis=1, keepdims=True)).reshape(N, -1)
        d_res = eval_vec_space(diff_X)
        print(f"  hc_mean(2048)  : te={layer_results[chk_il]['mean']['auc_te']:.4f} pm={layer_results[chk_il]['mean']['auc_pm']:.4f} onset={layer_results[chk_il]['mean']['auc_on']:.4f}")
        print(f"  hc_concat(8192): te={c_res['auc_te']:.4f} pm={c_res['auc_pm']:.4f} onset={c_res['auc_on']:.4f}")
        print(f"  hc_diff(8192)  : te={d_res['auc_te']:.4f} pm={d_res['auc_pm']:.4f} onset={d_res['auc_on']:.4f} dirCos={d_res['dir_cos']:.3f}")

    # 3. Within-trace contrast (same trace, clean-start vs deep-spiral!)
    print("\n--- WITHIN-TRACE GENERALIZATION (Direction fit on train traces -> tested INSIDE each spiral trace!) ---")
    w_best = layer_results[best_il]["mean"]["w_tr"]
    # Calibrate z-score on clean train tokens
    cln_proj = all_hc[m_clean & m_train, best_il].mean(axis=1) @ w_best
    mu0, sd0 = cln_proj.mean(), cln_proj.std() + 1e-12

    for t in traces:
        tid = t["id"]
        X_t = t["hc"][:, best_il].mean(axis=1)
        z = (X_t @ w_best - mu0) / sd0
        bh = np.array([s["back_hes"] for s in t["meta"]["samples"]])
        fh = np.array([s["fwd_hes"] for s in t["meta"]["samples"]])
        nh = np.array([not s["is_hes_tok"] for s in t["meta"]["samples"]])
        # Compute z-score in 3 buckets: back<=2 & fwd<=2, back<=2 & fwd>=6 (PRE-ONSET!), back>=10 (DEEP SPIRAL)
        b_cln = nh & (bh <= 2) & (fh <= 2)
        b_on = nh & (bh <= 2) & (fh >= 6)
        b_spl = nh & (bh >= 10)
        s_cln = f"{z[b_cln].mean():+5.2f}(n={b_cln.sum():2d})" if b_cln.sum() > 0 else "      -      "
        s_on = f"{z[b_on].mean():+5.2f}(n={b_on.sum():2d})" if b_on.sum() > 0 else "      -      "
        s_spl = f"{z[b_spl].mean():+5.2f}(n={b_spl.sum():2d})" if b_spl.sum() > 0 else "      -      "
        print(f"  {tid:15s} ({t['kind']:6s}/{t['split']:5s}) | clean_seg={s_cln:13s} | PRE-ONSET={s_on:13s} | DEEP_SPIRAL={s_spl:13s} | overall_mean={z[nh].mean():+5.2f}")

    # 4. Trajectory print for 2 held-out test spiral traces (binned into ~10 segments)
    print(f"\n--- HELD-OUT SPIRAL TRAJECTORY AT L{best_il:02d} (z-score relative to clean train baseline) ---")
    for t in traces:
        if t["kind"] == "spiral" and t["split"] == "test":
            X_t = t["hc"][:, best_il].mean(axis=1)
            z = (X_t @ w_best - mu0) / sd0
            bh = np.array([s["back_hes"] for s in t["meta"]["samples"]])
            fh = np.array([s["fwd_hes"] for s in t["meta"]["samples"]])
            cs = np.array([s["char_start"] for s in t["meta"]["samples"]])
            nh = np.array([not s["is_hes_tok"] for s in t["meta"]["samples"]])
            print(f"\nTrace {t['id']} (HELD-OUT TEST SPIRAL):")
            bins = np.array_split(np.arange(len(z)), 10)
            for bi, idx in enumerate(bins):
                idx_nh = idx[nh[idx]]
                if len(idx_nh) == 0:
                    continue
                bar_n = int(max(0, min(30, round((z[idx_nh].mean() + 1.0) * 5))))
                print(
                    f"  ch {cs[idx[0]]:5d}-{cs[idx[-1]]:5d} | back_hes={bh[idx_nh].mean():4.1f} "
                    f"fwd_hes={fh[idx_nh].mean():4.1f} | z={z[idx_nh].mean():+5.2f} | {'#' * bar_n}"
                )

    # 5. Cross-layer cosine similarity of the spiral direction (does the same direction persist across layers?)
    print("\n--- CROSS-LAYER DIRECTION PERSISTENCE cos(w_L, w_{L+1}) & GDN vs QSA jump ---")
    gdn_jumps = []
    qsa_jumps = []
    for il in range(1, n_layers):
        prev_auc = layer_results[il - 1]["mean"]["auc_te"]
        cur_auc = layer_results[il]["mean"]["auc_te"]
        dc = cos_sim(layer_results[il - 1]["mean"]["w_tr"], layer_results[il]["mean"]["w_tr"])
        delta = cur_auc - prev_auc
        if il in QSA_LAYERS:
            qsa_jumps.append((il, delta, dc))
        else:
            gdn_jumps.append((il, delta, dc))
    print(f"  Mean AUROC delta at GDN layers (n={len(gdn_jumps)}): {np.mean([x[1] for x in gdn_jumps]):+.4f}, adj cos={np.mean([x[2] for x in gdn_jumps]):.3f}")
    print(f"  Mean AUROC delta at QSA layers (n={len(qsa_jumps)}): {np.mean([x[1] for x in qsa_jumps]):+.4f}, adj cos={np.mean([x[2] for x in qsa_jumps]):.3f}")

    # 6. Leave-one-spiral-trace-out & Ridge regression sanity check at best_il
    print(f"\n--- RIDGE LINEAR PROBE CROSS-CHECK AT L{best_il:02d} (lambda=1e3) ---")
    X_m = all_hc[:, best_il].mean(axis=1)
    tr_mask = (m_spiral | m_clean) & m_train
    te_mask = (m_spiral | m_clean) & m_test
    Xtr = X_m[tr_mask]
    ytr = (m_spiral[tr_mask].astype(np.float64) * 2.0 - 1.0)
    mu_tr = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu_tr
    # Dual ridge (fast since N_tr ~ 500 < D = 2048!)
    lam = 1e3
    K = Xtr_c @ Xtr_c.T + lam * np.eye(len(Xtr_c))
    alpha = np.linalg.solve(K, ytr)
    w_ridge = Xtr_c.T @ alpha
    w_ridge /= (np.linalg.norm(w_ridge) + 1e-12)
    auc_r_te = auroc((X_m[te_mask] - mu_tr) @ w_ridge, m_spiral[te_mask].astype(np.int32))
    pm_mask = (m_spiral | m_clean) & m_test & m_pos
    auc_r_pm = auroc((X_m[pm_mask] - mu_tr) @ w_ridge, m_spiral[pm_mask].astype(np.int32))
    on_mask = m_onset | (m_clean & m_test)
    auc_r_on = auroc((X_m[on_mask] - mu_tr) @ w_ridge, m_onset[on_mask].astype(np.int32))
    print(f"  Ridge(hc_mean) test AUROC={auc_r_te:.4f} | pos-matched={auc_r_pm:.4f} | onset={auc_r_on:.4f} | cos(ridge, diff_of_means)={cos_sim(w_ridge, w_best):.3f}")


if __name__ == "__main__":
    main()
