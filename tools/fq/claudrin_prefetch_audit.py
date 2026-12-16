#!/usr/bin/env python3
"""Claudrin Red-Pen Audit: Leakage-Free Cross-Layer Routing Predictability & Transfer.

Implements all 4 requirements strictly:
  1. Targets: L22, L26, and L39 (predicting from L-9, L-4, L-1, plus t-1 same-layer)
     against matched-budget static frequency cache baselines (Recall@8, @16, @32).
  2. Leakage-free block definitions: Curveball-Z 5-block clustering fit STRICTLY on the
     first 70% training split only (never touching test tokens).
  3. Cluster-bootstrap 95% CIs strictly by TURN (B=2000), never by token.
  4. Bidirectional zero-shot cross-session transfer between two completely different sessions:
       - Session A: conv_geometry_84turns (42 assistant turns, 2884 reply tokens)
       - Session B: swappo_26120721-1qC4 (25 think+reply spans, 1572 tokens)
"""
import collections
import json
import sys
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

sys.path.insert(0, "/home/anon/bonsai/tools/fq")
from fq_extract import curveball_cofiring

BONSAI = "/home/anon/bonsai"


def load_session(extract_dir: str, probe_dir: str, sid: str, cluster_key: str):
    with open(f"{extract_dir}/coords.json") as f:
        coords = json.load(f)
    with open(f"{extract_dir}/spans.json") as f:
        spans = json.load(f)
    T = len(coords)
    topk = np.fromfile(f"{probe_dir}/{sid}.moe_topk.i32", dtype=np.int32).reshape(T, 40, 8)

    # Map every token to a cluster ID (turn_id for conv_geometry, span_id for swappo)
    tok_to_span = np.full(T, -1, dtype=np.int32)
    for sp in spans:
        tok_to_span[sp["tok_start"] : sp["tok_end"]] = sp["span_id"]

    gen_idx = np.array([i for i, c in enumerate(coords) if c["segment_type"] in ("think", "reply")], dtype=np.int32)
    if cluster_key == "turn_id":
        clusters = np.array([coords[i]["turn_id"] for i in gen_idx], dtype=np.int32)
    else:
        clusters = np.array([tok_to_span[i] for i in gen_idx], dtype=np.int32)

    return {"sid": sid, "topk": topk, "gen_idx": gen_idx, "clusters": clusters, "T": T}


def fit_blocks_train_only(topk_train: np.ndarray, n_blocks: int = 5, n_perm: int = 120, seed: int = 42):
    """Fit Curveball-Z 5-block expert partition STRICTLY on training tokens."""
    cf = curveball_cofiring(topk_train, n_expert=256, n_perm=n_perm, seed=seed)
    act = cf["active_order"]
    if len(act) < n_blocks:
        return {}, act
    Z_sub = np.clip(cf["Z"][np.ix_(act, act)], -6.0, 6.0)
    sim = np.nan_to_num(np.corrcoef(Z_sub), nan=0.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    cl = fcluster(linkage(squareform(dist, checks=False), method="average"), t=n_blocks, criterion="maxclust")
    return {int(e): int(c) - 1 for e, c in zip(act, cl)}, act


def assign_token_blocks(topk_layer: np.ndarray, exp_to_blk: dict):
    N = topk_layer.shape[0]
    blks = np.full(N, -1, dtype=np.int32)
    pur = np.zeros(N, dtype=np.float32)
    for i in range(N):
        cnt = collections.Counter(exp_to_blk[int(e)] for e in topk_layer[i] if int(e) in exp_to_blk)
        if cnt:
            b, c = cnt.most_common(1)[0]
            blks[i] = b
            pur[i] = c / 8.0
    return blks, pur


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, B: int = 2000, seed: int = 42):
    """Turn-clustered bootstrap 95% CI (resampling whole turns with replacement)."""
    uniq = np.unique(clusters)
    n_cl = len(uniq)
    # Pre-group sums and counts per cluster for fast vectorized bootstrap
    sums = np.array([values[clusters == c].sum() for c in uniq], dtype=np.float64)
    cnts = np.array([(clusters == c).sum() for c in uniq], dtype=np.float64)
    point = float(sums.sum() / max(cnts.sum(), 1.0))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(B, n_cl))
    boot = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


def eval_pair(train_sess, test_sess, tr_mask, te_mask, tgt_layer: int, src_layer: int, offset_tok: int = 0, exp_to_blk: dict = None):
    """Train NB block predictor + conditional expert transition matrix on train_sess[tr_mask], evaluate on test_sess[te_mask]."""
    tr_g = train_sess["gen_idx"][tr_mask]
    te_g = test_sess["gen_idx"][te_mask]
    te_cl = test_sess["clusters"][te_mask]

    tr_topk = train_sess["topk"]
    te_topk = test_sess["topk"]

    # 1. Fit expert transition table P(e_tgt | e_src) + train marginal frequency cache
    T_mat = np.zeros((256, 256), dtype=np.float64)
    marg = np.zeros(256, dtype=np.float64)
    for gi in tr_g:
        gs = gi + offset_tok
        if gs < 0 or gs >= train_sess["T"]:
            continue
        es = tr_topk[gs, src_layer]
        et = tr_topk[gi, tgt_layer]
        for a in es:
            T_mat[int(a), et] += 1.0
        marg[et] += 1.0
    P_cond = (T_mat + 1e-3) / (T_mat.sum(axis=1, keepdims=True) + 256e-3)

    # Static cache baselines at matched budgets K=8, 16, 32 (fit on train only!)
    static_sets = {K: set(np.argsort(-marg)[:K].tolist()) for K in (8, 16, 32)}
    # Also compute test-split oracle static cache (for strict upper-bound comparison in transfer)
    marg_te = np.zeros(256, dtype=np.float64)
    for gi in te_g:
        marg_te[te_topk[gi, tgt_layer]] += 1.0
    oracle_sets = {K: set(np.argsort(-marg_te)[:K].tolist()) for K in (8, 16, 32)}

    # 2. Fit NB block predictor on train_sess[tr_mask] using leakage-free exp_to_blk
    y_tr, _ = assign_token_blocks(tr_topk[tr_g, tgt_layer], exp_to_blk)
    y_te, pur_te = assign_token_blocks(te_topk[te_g, tgt_layer], exp_to_blk)

    n_blk = 5
    C_eb = np.ones((256, n_blk), dtype=np.float64)
    pri = np.ones(n_blk, dtype=np.float64)
    for gi, b in zip(tr_g, y_tr):
        gs = gi + offset_tok
        if b < 0 or gs < 0 or gs >= train_sess["T"]:
            continue
        pri[b] += 1.0
        for e in tr_topk[gs, src_layer]:
            C_eb[int(e), b] += 1.0
    log_p_eb = np.log(C_eb / C_eb.sum(axis=0, keepdims=True))
    log_pri = np.log(pri / pri.sum())
    maj_blk = int(np.argmax(pri))

    # Evaluate per-token metrics on test
    M = len(te_g)
    blk_ok1 = np.full(M, np.nan)
    blk_ok2 = np.full(M, np.nan)
    blk_maj = np.full(M, np.nan)
    rec_pred = {K: np.zeros(M) for K in (8, 16, 32)}
    rec_stat = {K: np.zeros(M) for K in (8, 16, 32)}
    rec_orac = {K: np.zeros(M) for K in (8, 16, 32)}

    for idx_i, (gi, b_true) in enumerate(zip(te_g, y_te)):
        gs = gi + offset_tok
        if gs < 0 or gs >= test_sess["T"]:
            continue
        es = te_topk[gs, src_layer]
        true_set = set(int(x) for x in te_topk[gi, tgt_layer])

        if b_true >= 0:
            scores = log_pri + log_p_eb[es].sum(axis=0)
            ord_b = np.argsort(-scores)
            blk_ok1[idx_i] = 1.0 if ord_b[0] == b_true else 0.0
            blk_ok2[idx_i] = 1.0 if b_true in ord_b[:2] else 0.0
            blk_maj[idx_i] = 1.0 if maj_blk == b_true else 0.0

        sc = P_cond[es].sum(axis=0)
        ord_e = np.argsort(-sc)
        for K in (8, 16, 32):
            rec_pred[K][idx_i] = len(true_set & set(ord_e[:K].tolist())) / 8.0
            rec_stat[K][idx_i] = len(true_set & static_sets[K]) / 8.0
            rec_orac[K][idx_i] = len(true_set & oracle_sets[K]) / 8.0

    vb = np.isfinite(blk_ok1)
    out = {
        "n_test_tokens": int(M),
        "n_test_turns": int(len(np.unique(te_cl))),
        "test_blk_assigned": int(vb.sum()),
        "test_blk_purity": round(float(pur_te[vb].mean()), 3) if vb.any() else None,
        "blk_maj": cluster_bootstrap_ci(blk_maj[vb], te_cl[vb], seed=11) if vb.any() else None,
        "blk_top1": cluster_bootstrap_ci(blk_ok1[vb], te_cl[vb], seed=12) if vb.any() else None,
        "blk_top2": cluster_bootstrap_ci(blk_ok2[vb], te_cl[vb], seed=13) if vb.any() else None,
    }
    for K in (8, 16, 32):
        out[f"r{K}_pred"]  = cluster_bootstrap_ci(rec_pred[K], te_cl, seed=20 + K)
        out[f"r{K}_stat"]  = cluster_bootstrap_ci(rec_stat[K], te_cl, seed=30 + K)
        out[f"r{K}_delta"] = cluster_bootstrap_ci(rec_pred[K] - rec_stat[K], te_cl, seed=40 + K)
        out[f"r{K}_orac"]  = cluster_bootstrap_ci(rec_orac[K], te_cl, seed=50 + K)
    return out


def fmt_ci(t):
    if t is None:
        return "n/a"
    return f"{100*t[0]:5.1f}% [{100*t[1]:4.1f}, {100*t[2]:4.1f}]"


def fmt_d(t):
    return f"{100*t[0]:+5.1f}pp [{100*t[1]:+4.1f}, {100*t[2]:+4.1f}]"


def main():
    sessA = load_session(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", "conv_geometry_84turns", "turn_id")
    sessB = load_session(f"{BONSAI}/data/fq_pilot_1qC4/extract", f"{BONSAI}/data/fq_pilot_1qC4/probe_iq2", "swappo_26120721-1qC4", "span_id")

    # Temporal 70/30 split strictly by TURN on Session A (first 29 turns train, last 13 turns test)
    turnsA = np.unique(sessA["clusters"])
    cutA = turnsA[int(0.7 * len(turnsA))]
    trA = sessA["clusters"] < cutA
    teA = sessA["clusters"] >= cutA

    print(f"Session A (conv_geometry_84turns): train={trA.sum()} toks ({len(np.unique(sessA['clusters'][trA]))} turns), test={teA.sum()} toks ({len(np.unique(sessA['clusters'][teA]))} turns)")
    print(f"Session B (swappo_26120721-1qC4) : total={len(sessB['gen_idx'])} toks ({len(np.unique(sessB['clusters']))} spans)")

    for tgt in [22, 26, 39]:
        print(f"\n================ TARGET LAYER L{tgt} ================")
        # Fit Curveball-Z 5-block partition STRICTLY on Session A's first 70% turns!
        blk_map_A70, act_A70 = fit_blocks_train_only(sessA["topk"][sessA["gen_idx"][trA], tgt], n_blocks=5, n_perm=120, seed=42 + tgt)
        blk_map_Afull, _     = fit_blocks_train_only(sessA["topk"][sessA["gen_idx"], tgt], n_blocks=5, n_perm=120, seed=142 + tgt)
        blk_map_Bfull, _     = fit_blocks_train_only(sessB["topk"][sessB["gen_idx"], tgt], n_blocks=5, n_perm=120, seed=242 + tgt)

        configs = [
            (tgt, -1, f"Prev tok L{tgt}(t-1)"),
            (tgt - 9, 0, f"Same tok L{tgt-9} (ΔL=9)"),
            (tgt - 4, 0, f"Same tok L{tgt-4} (ΔL=4)"),
            (tgt - 1, 0, f"Same tok L{tgt-1} (ΔL=1)"),
        ]

        print(f"--- Within-Session A (leakage-free 70/30 turn split, n_test={teA.sum()} toks / {len(np.unique(sessA['clusters'][teA]))} turns) ---")
        for src, off, tag in configs:
            r = eval_pair(sessA, sessA, trA, teA, tgt, src, off, blk_map_A70)
            print(f"  {tag:22s} | Blk1={fmt_ci(r['blk_top1'])} (maj {100*r['blk_maj'][0]:.1f}%) | "
                  f"R@8={fmt_ci(r['r8_pred'])} (Δ {fmt_d(r['r8_delta'])}) | "
                  f"R@16={fmt_ci(r['r16_pred'])} (Δ {fmt_d(r['r16_delta'])}) | "
                  f"R@32={fmt_ci(r['r32_pred'])} (Δ {fmt_d(r['r32_delta'])})")

        allA = np.ones(len(sessA["gen_idx"]), dtype=bool)
        allB = np.ones(len(sessB["gen_idx"]), dtype=bool)

        print(f"--- Cross-Session Transfer A -> B (train 100% Conv, zero-shot test Swappo, n={allB.sum()} toks / {len(np.unique(sessB['clusters']))} spans) ---")
        for src, off, tag in configs:
            r = eval_pair(sessA, sessB, allA, allB, tgt, src, off, blk_map_Afull)
            print(f"  {tag:22s} | Blk1={fmt_ci(r['blk_top1'])} (maj {100*r['blk_maj'][0]:.1f}%) | "
                  f"R@16={fmt_ci(r['r16_pred'])} vs statA {100*r['r16_stat'][0]:.1f}% (Δ {fmt_d(r['r16_delta'])}) [oracleB {100*r['r16_orac'][0]:.1f}%] | "
                  f"R@32={fmt_ci(r['r32_pred'])} (Δ {fmt_d(r['r32_delta'])})")

        print(f"--- Cross-Session Transfer B -> A (train 100% Swappo, zero-shot test Conv, n={allA.sum()} toks / {len(np.unique(sessA['clusters']))} turns) ---")
        for src, off, tag in configs:
            r = eval_pair(sessB, sessA, allB, allA, tgt, src, off, blk_map_Bfull)
            print(f"  {tag:22s} | Blk1={fmt_ci(r['blk_top1'])} (maj {100*r['blk_maj'][0]:.1f}%) | "
                  f"R@16={fmt_ci(r['r16_pred'])} vs statB {100*r['r16_stat'][0]:.1f}% (Δ {fmt_d(r['r16_delta'])}) [oracleA {100*r['r16_orac'][0]:.1f}%] | "
                  f"R@32={fmt_ci(r['r32_pred'])} (Δ {fmt_d(r['r32_delta'])})")


if __name__ == "__main__":
    main()
