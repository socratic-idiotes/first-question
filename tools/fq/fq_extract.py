#!/usr/bin/env python3
"""First Question (v0.1) — Multi-Surface Alignment, Null Models & Cross-Quant Mirror.

Takes a session bundle (from fq_capture.py) + qwen4-route-probe shards and computes:
  - Surface A (4-Organ Computational): router entropy, margin_8_9, JS novelty, turnover,
    negative-space suppression (bot10_rel), shared-expert gate, 4-stream HC coherence,
    QSA sparse indexer nonlocal reach + internal pointer matrix, and Curveball-null
    expert co-firing (Presence / Unexpected Absence / Fog).
  - Surface B (Independent Semantic): CPU nomic-embed-text-v1.5 embeddings, All-but-the-Top
    + CSLS anisotropy removal, TF-IDF lexical residualization, strictly causal hubness &
    bridge-selectivity, and retrospective residual recurrence (Three-Tone Lens).
  - Surface C (Expressive): exact full-vocab surprisal & entropy, punctuation & cadence,
    lexical novelty, n-gram repetition, neutral hesitation counters.
  - Cross-surface lag correlations with circular time-shift nulls (B=500), plus Mantel test
    between external semantic recurrence and internal QSA sparse-indexer pointers.
  - Optional Cross-Quant Mirror (The Brewer's Own Stock Test): IQ2_XS vs Q4_K_M survival
    of organ tracks, positive coalitions, and unexpected-absence dark corridors.
"""
import argparse
import collections
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

BONSAI = "/home/anon/bonsai"
EMBED_BIN = f"{BONSAI}/bin/prebuilt/llama-embedding"
EMBED_MODEL = f"{BONSAI}/models/nomic-embed-text-v1.5.Q8_0.gguf"
LD_EMBED = f"{BONSAI}/bin/prebuilt:/home/anon/bio-dome/lib/python3.14/site-packages/nvidia/cu13/lib"

HES_RE = re.compile(r"\b(hmm+|wait|actually|hold on)\b", re.I)
WORD_RE = re.compile(r"[A-Za-z0-9_']+")
KEY_LAYERS = [3, 11, 17, 22, 26, 30, 36, 39]


# ---------------------------------------------------------------------------
# 1. Load probe shards & build shared token / span coordinates
# ---------------------------------------------------------------------------

def load_probe_shards(probe_dir: str, sid: str):
    base = f"{probe_dir}/{sid}"
    with open(f"{base}.meta.json") as f:
        meta = json.load(f)
    T = meta["n_cap"]
    L = meta["n_layers"]
    E = meta["n_expert"]
    n_fa = len(meta["full_attn_layers"])

    shards = {"meta": meta}
    logits_p = f"{base}.moe_logits.f16"
    if os.path.exists(logits_p):
        shards["moe_logits"] = np.fromfile(logits_p, dtype=np.float16).reshape(T, L, E)
    shards["moe_topk"]    = np.fromfile(f"{base}.moe_topk.i32", dtype=np.int32).reshape(T, L, 8)
    shards["moe_stats"]   = np.fromfile(f"{base}.moe_stats.f32", dtype=np.float32).reshape(T, L, 6)
    shards["shexp_gate"]  = np.fromfile(f"{base}.shexp_gate.f32", dtype=np.float32).reshape(T, L)
    shards["hc_summary"]  = np.fromfile(f"{base}.hc_summary.f32", dtype=np.float32).reshape(T, L, 10)
    shards["vocab_stats"] = np.fromfile(f"{base}.vocab_stats.f32", dtype=np.float32).reshape(T, 4)
    if meta.get("tap_indexer", False) and os.path.exists(f"{base}.idx_topk.i32"):
        shards["idx_topk"]  = np.fromfile(f"{base}.idx_topk.i32", dtype=np.int32).reshape(T, n_fa, 16)
        shards["idx_topv"]  = np.fromfile(f"{base}.idx_topv.f32", dtype=np.float32).reshape(T, n_fa, 16)
        shards["idx_stats"] = np.fromfile(f"{base}.idx_stats.f32", dtype=np.float32).reshape(T, n_fa, 4)
    return shards


def assign_token_segments(tokens: list, segments: list, full_text: str = None):
    """Map every captured token to its segment_type, role, and turn_id by exact UTF-8 byte overlap.

    Note: qwen4-route-probe.cpp accumulates piece.size() (UTF-8 bytes), whereas Python segments.json
    records Unicode codepoint offsets. When full_text is available, we convert codepoint offsets to
    exact UTF-8 byte offsets so multi-byte characters (em-dashes, curly quotes, emoji) never drift.
    """
    if full_text is not None:
        # Build codepoint-index -> utf8-byte-offset lookup table
        cp_to_byte = [0] * (len(full_text) + 1)
        b = 0
        for idx, ch in enumerate(full_text):
            cp_to_byte[idx] = b
            b += len(ch.encode("utf-8"))
        cp_to_byte[len(full_text)] = b
        max_cp = len(full_text)
        adj_segments = []
        for s in segments:
            cs = min(max(int(s["char_start"]), 0), max_cp)
            ce = min(max(int(s["char_end"]), 0), max_cp)
            adj_segments.append({**s, "byte_start": cp_to_byte[cs], "byte_end": cp_to_byte[ce]})
    else:
        adj_segments = [{**s, "byte_start": s["char_start"], "byte_end": s["char_end"]} for s in segments]

    coords = []
    seg_idx = 0
    n_seg = len(adj_segments)
    for tk in tokens:
        c0 = tk["char_start"]
        c1 = tk["char_end"]
        mid = (c0 + c1) * 0.5
        while seg_idx + 1 < n_seg and adj_segments[seg_idx]["byte_end"] <= c0:
            seg_idx += 1
        seg = adj_segments[seg_idx] if seg_idx < n_seg else {"turn_id": 0, "role": "unknown", "segment_type": "unknown", "label": ""}
        if seg_idx + 1 < n_seg and mid >= seg["byte_end"]:
            seg = adj_segments[seg_idx + 1]
        # Also mark raw ChatML special control tokens explicitly as meta
        piece = tk.get("piece", "")
        seg_type = "meta" if piece in ("<|im_start|>", "<|im_end|>", "<think>", "</think>") else seg["segment_type"]
        coords.append({
            **tk,
            "turn_id": seg["turn_id"],
            "role": seg["role"],
            "segment_type": seg_type,
            "label": seg.get("label", ""),
        })
    return coords


def build_spans(coords: list, target_tokens: int = 48, min_tokens: int = 16, max_tokens: int = 84, by_turn: bool = False):
    """Segment non-meta tokens into coherent spans aligned to turns or sentence/newline boundaries.

    Never crosses segment_type or turn_id boundaries.
    """
    spans = []
    n = len(coords)
    i = 0
    span_id = 0
    while i < n:
        if coords[i]["segment_type"] == "meta":
            i += 1
            continue
        seg_type = coords[i]["segment_type"]
        turn_id  = coords[i]["turn_id"]
        role     = coords[i]["role"]
        label    = coords[i].get("label", "")
        start = i
        best_break = None
        j = i
        while j < n and coords[j]["segment_type"] == seg_type and coords[j]["turn_id"] == turn_id:
            if not by_turn:
                length = j - start + 1
                piece = coords[j]["piece"]
                is_boundary = ("\n" in piece) or any(ch in piece for ch in ".!?")
                if length >= min_tokens and is_boundary:
                    if length >= target_tokens:
                        best_break = j + 1
                        break
                    best_break = j + 1
                if length >= max_tokens:
                    best_break = j + 1
                    break
            j += 1
        end = best_break if (best_break is not None and best_break > start) else j
        if end <= start:
            end = min(start + 1, n)
        text = "".join(coords[k]["piece"] for k in range(start, end))
        if text.strip():
            spans.append({
                "span_id": span_id,
                "tok_start": start,
                "tok_end": end,
                "global_pos_start": coords[start]["global_pos"],
                "global_pos_end": coords[end - 1]["global_pos"] + 1,
                "char_start": coords[start]["char_start"],
                "char_end": coords[end - 1]["char_end"],
                "turn_id": turn_id,
                "role": role,
                "segment_type": seg_type,
                "label": label,
                "n_tokens": end - start,
                "text": text,
            })
            span_id += 1
        i = end
    return spans


# ---------------------------------------------------------------------------
# 2. Surface A: 4-Organ Computational + Curveball Null Co-Firing
# ---------------------------------------------------------------------------

def compute_causal_router_js_and_turnover(shards):
    """Strictly causal JS divergence against expanding prefix mean + step turnover."""
    moe_topk = shards["moe_topk"]  # [T, L, 8]
    T, L, K = moe_topk.shape

    # Turnover: 1 - Jaccard(S_l(t), S_l(t-1)), averaged over L
    turnover = np.full(T, np.nan, dtype=np.float32)
    for t in range(1, T):
        a = moe_topk[t - 1]  # [L, 8]
        b = moe_topk[t]      # [L, 8]
        # Vectorized intersection count per layer
        inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
        jacc = inter / (2.0 * K - inter)
        turnover[t] = float(np.mean(1.0 - jacc))

    # Causal JS divergence using full 256-way softmax from moe_logits.f16
    js_novelty = np.full(T, np.nan, dtype=np.float32)
    if "moe_logits" in shards:
        logits_f16 = shards["moe_logits"]  # [T, L, E]
        E = logits_f16.shape[2]
        prefix_sum = np.zeros((L, E), dtype=np.float64)
        eps = 1e-12
        for t in range(T):
            z = logits_f16[t].astype(np.float32)
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            if t >= 4:
                q = prefix_sum / float(t)
                m = 0.5 * (p + q)
                kl_pm = np.sum(p * np.log((p + eps) / (m + eps)), axis=1)
                kl_qm = np.sum(q * np.log((q + eps) / (m + eps)), axis=1)
                js_novelty[t] = float(np.mean(0.5 * (kl_pm + kl_qm)))
            prefix_sum += p
    return js_novelty, turnover


def compute_qsa_pointer_matrix(shards, spans):
    """Map QSA sparse-indexer top-16 pooled blocks into a span-to-span pointer matrix Q[a, b]."""
    S = len(spans)
    Q = np.zeros((S, S), dtype=np.float32)
    if "idx_topk" not in shards or S == 0:
        return Q

    idx_topk = shards["idx_topk"]  # [T, n_fa, 16]
    idx_topv = shards["idx_topv"]  # [T, n_fa, 16]
    max_gpos = max(sp["global_pos_end"] for sp in spans) + 16
    pos_to_span = np.full(max_gpos, -1, dtype=np.int32)
    for sp in spans:
        pos_to_span[sp["global_pos_start"] : sp["global_pos_end"]] = sp["span_id"]

    for sp in spans:
        a = sp["span_id"]
        t0, t1 = sp["tok_start"], sp["tok_end"]
        acc = np.zeros(S, dtype=np.float64)
        total_w = 0.0
        for t in range(t0, t1):
            pools = idx_topk[t]  # [n_fa, 16]
            vals  = idx_topv[t]
            for fa in range(pools.shape[0]):
                valid = (pools[fa] >= 0) & np.isfinite(vals[fa])
                if not np.any(valid):
                    continue
                pv = pools[fa, valid]
                vv = vals[fa, valid]
                vv = vv - vv.max()
                w = np.exp(vv)
                w /= (w.sum() + 1e-12)
                for p_idx, wt in zip(pv, w):
                    center_pos = int(p_idx) * 4 + 2
                    if 0 <= center_pos < max_gpos:
                        b = pos_to_span[center_pos]
                        if 0 <= b < a:
                            acc[b] += float(wt)
                total_w += 1.0
        if total_w > 0:
            Q[a] = (acc / total_w).astype(np.float32)
    return Q


def curveball_cofiring(topk_layer: np.ndarray, n_expert: int = 256, n_perm: int = 200, seed: int = 42):
    """Strona Curveball bipartite swap null preserving fixed k=8/token AND exact expert marginals.

    topk_layer: [N_tok, 8] int32
    Returns dict with raw C, null_mean, null_std, z_mat, pmi_smooth, cond_lift,
    active_ids (ordered by hierarchical clustering on Z), three_tone_class (+1/0/-1), fog_mask.
    """
    rng = np.random.default_rng(seed)
    N, K = topk_layer.shape

    # Build sparse binary incidence matrix [N, E]
    M = np.zeros((N, n_expert), dtype=np.int8)
    rows_idx = np.repeat(np.arange(N), K)
    M[rows_idx, topk_layer.ravel()] = 1

    C_raw = (M.astype(np.float32).T @ M.astype(np.float32))
    np.fill_diagonal(C_raw, 0.0)
    marg = M.sum(axis=0).astype(np.float64)

    # Curveball swap algorithm on list of sets (fast in Python for N ~ 500..4000, K=8)
    sets = [set(int(x) for x in topk_layer[r]) for r in range(N)]
    n_swaps_burn = max(N * 6, 4000)
    n_swaps_step = max(N * 2, 1200)

    def do_swaps(n_iter):
        idx_a = rng.integers(0, N, size=n_iter)
        idx_b = rng.integers(0, N, size=n_iter)
        for a, b in zip(idx_a, idx_b):
            if a == b:
                continue
            sa = sets[a]
            sb = sets[b]
            da = sa - sb
            if not da:
                continue
            db = sb - sa
            if not db:
                continue
            # Uniformly trade items preserving sizes |sa|=|sb|=K and exact column marginals
            pool = list(da) + list(db)
            rng.shuffle(pool)
            na = len(da)
            common = sa & sb
            sets[a] = common | set(pool[:na])
            sets[b] = common | set(pool[na:])

    do_swaps(n_swaps_burn)

    # Accumulate Welford / sum & sum_sq over n_perm draws
    sum_c  = np.zeros((n_expert, n_expert), dtype=np.float64)
    sum_c2 = np.zeros((n_expert, n_expert), dtype=np.float64)
    M_cur  = np.zeros((N, n_expert), dtype=np.float32)

    for _ in range(n_perm):
        do_swaps(n_swaps_step)
        M_cur.fill(0.0)
        for r, s in enumerate(sets):
            for e in s:
                M_cur[r, e] = 1.0
        C_p = M_cur.T @ M_cur
        np.fill_diagonal(C_p, 0.0)
        sum_c  += C_p
        sum_c2 += C_p * C_p

    mu  = sum_c / float(n_perm)
    var = np.maximum(sum_c2 / float(n_perm) - mu * mu, 0.0)
    sd  = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(sd > 1e-6, (C_raw - mu) / sd, 0.0)
    np.fill_diagonal(Z, 0.0)

    # Laplace-smoothed PMI (alpha=1) and asymmetric conditional lift P(j|i) - P(j)
    alpha = 1.0
    p_i  = (marg + alpha) / (N + 2.0 * alpha)
    p_ij = (C_raw + alpha) / (N + 2.0 * alpha)
    pmi  = np.log(p_ij / (p_i[:, None] * p_i[None, :] + 1e-12))
    np.fill_diagonal(pmi, 0.0)

    p_j_given_i = np.where(marg[:, None] > 0, C_raw / np.maximum(marg[:, None], 1.0), 0.0)
    cond_lift = p_j_given_i - (marg[None, :] / max(N, 1))
    np.fill_diagonal(cond_lift, 0.0)

    # Three-Tone classification
    fog_thresh = 2.5
    fog_mask = mu < fog_thresh
    three_tone = np.zeros((n_expert, n_expert), dtype=np.int8)
    three_tone[(Z > 2.0) & (~fog_mask)] = 1     # Presence
    three_tone[(Z < -2.0) & (~fog_mask)] = -1   # Unexpected Absence
    np.fill_diagonal(three_tone, 0)

    # Pick top active experts (for compact visualization & spectral/hierarchical ordering)
    active = np.where(marg >= max(5, int(0.015 * N)))[0]
    if len(active) > 96:
        active = active[np.argsort(-marg[active])[:96]]
    if len(active) >= 4:
        Z_sub = np.clip(Z[np.ix_(active, active)], -6.0, 6.0)
        # Similarity -> distance for clustering
        sim = np.corrcoef(Z_sub)
        sim = np.nan_to_num(sim, nan=0.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        dist = 0.5 * (dist + dist.T)
        try:
            order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
            active = active[order]
        except Exception:
            pass

    return {
        "n_tokens": int(N),
        "marginals": marg.astype(np.float32),
        "C_raw": C_raw.astype(np.float32),
        "null_mean": mu.astype(np.float32),
        "null_std": sd.astype(np.float32),
        "Z": Z.astype(np.float32),
        "pmi": pmi.astype(np.float32),
        "cond_lift": cond_lift.astype(np.float32),
        "fog_mask": fog_mask,
        "three_tone": three_tone,
        "active_order": active.astype(np.int32),
        "n_presence_pairs": int(np.sum(np.triu(three_tone == 1, 1))),
        "n_absence_pairs": int(np.sum(np.triu(three_tone == -1, 1))),
        "n_judgable_pairs": int(np.sum(np.triu(~fog_mask, 1))),
    }


# ---------------------------------------------------------------------------
# 3. Surface B: Independent Semantic Embeddings + Anisotropy / Lexical Controls
# ---------------------------------------------------------------------------

def embed_spans_cpu(spans: list):
    """Run nomic-embed-text-v1.5 on CPU (-ngl 0, 0 MiB VRAM) in one batched process."""
    sep = "<|FQ_SEP|>"
    docs = []
    for sp in spans:
        # Clean whitespace and truncate gracefully to fit 512-tok embed context
        clean = " ".join(sp["text"].split())[:1400]
        docs.append(f"search_document: {clean}")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(sep.join(docs))
        tmp_path = tf.name

    try:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = LD_EMBED
        cmd = [
            EMBED_BIN,
            "-m", EMBED_MODEL,
            "-ngl", "0",
            "-t", "6",
            "-c", "2048",
            "-b", "2048",
            "-ub", "2048",
            "--pooling", "mean",
            "--embd-normalize", "2",
            "--embd-output-format", "json",
            "--embd-separator", sep,
            "-f", tmp_path,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"llama-embedding failed ({res.returncode}): {res.stderr[-1000:]}")
        # Find JSON object in stdout
        s_idx = res.stdout.find("{")
        if s_idx < 0:
            raise RuntimeError(f"No JSON in llama-embedding stdout: {res.stdout[:300]}")
        obj = json.loads(res.stdout[s_idx:])
        data = sorted(obj["data"], key=lambda x: x["index"])
        E = np.array([d["embedding"] for d in data], dtype=np.float32)
        assert E.shape[0] == len(spans), f"Expected {len(spans)} embeddings, got {E.shape[0]}"
        return E
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def tfidf_lexical_similarity(texts: list):
    """Word + char 4-gram TF-IDF cosine matrix to separate lexical repetition from semantics."""
    S = len(texts)
    vocab = {}
    doc_tf = []
    df = collections.Counter()

    for txt in texts:
        low = txt.lower()
        words = WORD_RE.findall(low)
        grams = list(words)
        # Add word bigrams + char 4-grams
        grams.extend(f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1))
        compact = re.sub(r"\s+", " ", low)
        grams.extend(f"c:{compact[i:i+4]}" for i in range(0, max(0, len(compact) - 3), 2))
        cnt = collections.Counter(grams)
        doc_tf.append(cnt)
        for g in cnt:
            df[g] += 1

    for i, g in enumerate(df):
        vocab[g] = i
    V = len(vocab)
    if V == 0 or S == 0:
        return np.eye(S, dtype=np.float32)

    X = np.zeros((S, V), dtype=np.float32)
    for r, cnt in enumerate(doc_tf):
        for g, c in cnt.items():
            idf = math.log((S + 1.0) / (df[g] + 1.0)) + 1.0
            X[r, vocab[g]] = (1.0 + math.log(c)) * idf
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X /= np.maximum(norms, 1e-8)
    L = X @ X.T
    return np.clip(L, 0.0, 1.0).astype(np.float32)


def compute_semantic_surface(spans: list, E_raw: np.ndarray):
    """Anisotropy removal (All-but-the-Top + CSLS), lexical control, causal selectivity & residual darkness."""
    S = len(spans)
    E_norm = E_raw / np.maximum(np.linalg.norm(E_raw, axis=1, keepdims=True), 1e-8)
    S_raw = (E_norm @ E_norm.T).astype(np.float32)

    # All-but-the-Top: center + remove top-2 principal components (retrospective anisotropy correction)
    E_c = E_norm - E_norm.mean(axis=0, keepdims=True)
    if S > 6:
        _, _, Vt = np.linalg.svd(E_c, full_matrices=False)
        top_pc = Vt[:2]
        E_abt = E_c - (E_c @ top_pc.T) @ top_pc
    else:
        E_abt = E_c
    E_abt /= np.maximum(np.linalg.norm(E_abt, axis=1, keepdims=True), 1e-8)
    S_abt = (E_abt @ E_abt.T).astype(np.float32)

    # CSLS hubness normalization: 2*cos(a,b) - r_k(a) - r_k(b)
    k_csls = min(5, max(1, S - 1))
    S_no_diag = S_abt.copy()
    np.fill_diagonal(S_no_diag, -2.0)
    r_k = np.sort(S_no_diag, axis=1)[:, -k_csls:].mean(axis=1)
    S_csls = (2.0 * S_abt - r_k[:, None] - r_k[None, :]).astype(np.float32)
    np.fill_diagonal(S_csls, 1.0)

    # Lexical TF-IDF control
    L_lex = tfidf_lexical_similarity([sp["text"] for sp in spans])
    mask_off = ~np.eye(S, dtype=bool)
    # Regress S_csls on L_lex over off-diagonal entries
    x_lex = L_lex[mask_off]
    y_sem = S_csls[mask_off]
    A_lex = np.column_stack([np.ones_like(x_lex), x_lex])
    beta_lex, _, _, _ = np.linalg.lstsq(A_lex, y_sem, rcond=None)
    S_nolex = (S_csls - (beta_lex[0] + beta_lex[1] * L_lex)).astype(np.float32)
    np.fill_diagonal(S_nolex, 0.0)

    # Strictly CAUSAL (prefix-only, b < a - delta_local) semantic tracks using raw centered-prefix embeddings
    # To remain strictly causal, compute prefix-centered cosine at each step a using ONLY [0..a]
    delta_local = 2
    causal_hubness = np.full(S, np.nan, dtype=np.float32)
    causal_selectivity = np.full(S, np.nan, dtype=np.float32)
    causal_bridge_span = np.full(S, np.nan, dtype=np.float32)

    for a in range(delta_local + 3, S):
        # Prefix-only centering (strictly causal!)
        pref = E_norm[: a + 1]
        mu_p = pref.mean(axis=0, keepdims=True)
        pc = pref - mu_p
        pc /= np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-8)
        sims = pc[: a - delta_local] @ pc[a]  # [a - delta_local]
        # Subtract simple lexical overlap on prefix too
        lex_p = L_lex[a, : a - delta_local]
        if len(sims) >= 5 and np.std(lex_p) > 1e-6:
            slope = np.cov(lex_p, sims)[0, 1] / (np.var(lex_p) + 1e-8)
            sims_adj = sims - slope * (lex_p - lex_p.mean())
        else:
            sims_adj = sims

        causal_hubness[a] = float(np.mean(sims_adj))
        r_top = min(3, len(sims_adj))
        top_idx = np.argsort(-sims_adj)[:r_top]
        sel = float(np.mean(sims_adj[top_idx]) - np.median(sims_adj))
        causal_selectivity[a] = sel
        if r_top >= 2:
            # Bridge span: how previously separated were the top-r matched islands?
            sub_sim = pc[top_idx] @ pc[top_idx].T
            iu = np.triu_indices(r_top, 1)
            island_sep = float(1.0 - np.mean(sub_sim[iu]))
            causal_bridge_span[a] = max(0.0, sel) * max(0.0, island_sep)
        else:
            causal_bridge_span[a] = max(0.0, sel)

    # Retrospective residual recurrence R_ab: regress out log(|a-b|), same_segment, length product
    segs = [sp["segment_type"] for sp in spans]
    lens = np.array([math.log(max(sp["n_tokens"], 1)) for sp in spans], dtype=np.float32)
    ii, jj = np.where(mask_off)
    lag_feat = np.log(np.abs(ii - jj).astype(np.float32))
    same_seg = np.array([1.0 if segs[a] == segs[b] else 0.0 for a, b in zip(ii, jj)], dtype=np.float32)
    len_feat = lens[ii] + lens[jj]
    X_des = np.column_stack([np.ones_like(lag_feat), lag_feat, same_seg, len_feat, L_lex[ii, jj]])
    y_tgt = S_csls[ii, jj]
    beta_r, _, _, _ = np.linalg.lstsq(X_des, y_tgt, rcond=None)
    y_hat = X_des @ beta_r

    S_expected = np.zeros((S, S), dtype=np.float32)
    S_expected[ii, jj] = y_hat
    R_resid = np.zeros((S, S), dtype=np.float32)
    R_resid[ii, jj] = y_tgt - y_hat
    r_sd = float(np.std(R_resid[mask_off])) + 1e-8
    Z_sem = (R_resid / r_sd).astype(np.float32)
    np.fill_diagonal(Z_sem, 0.0)

    # Three-Tone classification for semantic recurrence:
    # Fog = expected affinity is in the bottom quartile (pairs we didn't expect to connect anyway)
    exp_q25 = float(np.percentile(y_hat, 25))
    sem_fog = S_expected < exp_q25
    np.fill_diagonal(sem_fog, False)
    sem_three_tone = np.zeros((S, S), dtype=np.int8)
    sem_three_tone[(Z_sem > 1.75) & (~sem_fog)] = 1
    sem_three_tone[(Z_sem < -1.75) & (~sem_fog)] = -1
    np.fill_diagonal(sem_three_tone, 0)

    return {
        "S_raw": S_raw,
        "S_csls": S_csls,
        "L_lex": L_lex,
        "S_nolex": S_nolex,
        "S_expected": S_expected,
        "Z_sem": Z_sem,
        "sem_fog": sem_fog,
        "sem_three_tone": sem_three_tone,
        "causal_sem_hubness": causal_hubness,
        "causal_sem_selectivity": causal_selectivity,
        "causal_sem_bridge_span": causal_bridge_span,
    }


# ---------------------------------------------------------------------------
# 4. Surface C: Uninterpreted Expressive Features
# ---------------------------------------------------------------------------

def compute_expressive_surface(spans: list, vocab_stats: np.ndarray):
    """Per-span uninterpreted expressive tracks (strictly causal lexical novelty)."""
    S = len(spans)
    out = {
        "causal_vocab_surprisal": np.full(S, np.nan, dtype=np.float32),
        "causal_vocab_entropy":   np.full(S, np.nan, dtype=np.float32),
        "causal_vocab_margin12":  np.full(S, np.nan, dtype=np.float32),
        "causal_punct_emdash":    np.zeros(S, dtype=np.float32),
        "causal_punct_question":  np.zeros(S, dtype=np.float32),
        "causal_punct_colon":     np.zeros(S, dtype=np.float32),
        "causal_newline_rate":    np.zeros(S, dtype=np.float32),
        "causal_lexical_novelty": np.zeros(S, dtype=np.float32),
        "causal_ngram_repeat":    np.zeros(S, dtype=np.float32),
        "causal_hesitation_rate": np.zeros(S, dtype=np.float32),
    }
    seen_words = set()
    seen_3grams = set()

    for a, sp in enumerate(spans):
        t0, t1 = sp["tok_start"], sp["tok_end"]
        # vocab_stats[t] predicts token t+1; so token t's surprisal is -vocab_stats[t-1, 0]
        s_start = max(0, t0 - 1)
        s_end   = max(s_start + 1, t1 - 1)
        vs = vocab_stats[s_start:s_end]
        if len(vs) > 0:
            surp = -vs[:, 0]
            if np.any(np.isfinite(surp)):
                out["causal_vocab_surprisal"][a] = float(np.nanmean(surp))
            if np.any(np.isfinite(vs[:, 1])):
                out["causal_vocab_entropy"][a] = float(np.nanmean(vs[:, 1]))
            if np.any(np.isfinite(vs[:, 2])):
                out["causal_vocab_margin12"][a] = float(np.nanmean(vs[:, 2]))

        txt = sp["text"]
        n_tok = max(sp["n_tokens"], 1)
        out["causal_punct_emdash"][a]   = (txt.count("—") + txt.count("--")) / n_tok
        out["causal_punct_question"][a] = txt.count("?") / n_tok
        out["causal_punct_colon"][a]    = txt.count(":") / n_tok
        out["causal_newline_rate"][a]   = txt.count("\n") / n_tok
        out["causal_hesitation_rate"][a] = len(HES_RE.findall(txt)) / n_tok

        words = [w.lower() for w in WORD_RE.findall(txt)]
        if words:
            nov = sum(1 for w in words if w not in seen_words) / len(words)
            out["causal_lexical_novelty"][a] = float(nov)
            seen_words.update(words)
        if len(words) >= 3:
            trigrams = [tuple(words[k : k + 3]) for k in range(len(words) - 2)]
            rep = sum(1 for g in trigrams if g in seen_3grams) / len(trigrams)
            out["causal_ngram_repeat"][a] = float(rep)
            seen_3grams.update(trigrams)
    return out


# ---------------------------------------------------------------------------
# 5. Cross-Surface Circular-Shift Null & Mantel Matrix Test
# ---------------------------------------------------------------------------

def circular_shift_corr(x: np.ndarray, y: np.ndarray, lag: int = 0, n_perm: int = 500, seed: int = 42):
    """Pearson r between x[t] and y[t + lag] with circular time-shift empirical p-value."""
    n = len(x)
    if lag > 0:
        xs, ys = x[:-lag], y[lag:]
    elif lag < 0:
        xs, ys = x[-lag:], y[:lag]
    else:
        xs, ys = x, y
    valid = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[valid], ys[valid]
    m = len(xs)
    if m < 10 or np.std(xs) < 1e-8 or np.std(ys) < 1e-8:
        return {"r": float("nan"), "p_circ": float("nan"), "n": int(m)}

    xc = (xs - xs.mean()) / xs.std()
    yc = (ys - ys.mean()) / ys.std()
    r_obs = float(np.dot(xc, yc) / m)

    rng = np.random.default_rng(seed + abs(lag) * 17)
    min_shift = max(3, m // 10)
    shifts = rng.integers(min_shift, max(min_shift + 1, m - min_shift), size=n_perm)
    exceed = 0
    for sh in shifts:
        r_p = float(np.dot(xc, np.roll(yc, int(sh))) / m)
        if abs(r_p) >= abs(r_obs):
            exceed += 1
    p_val = (exceed + 1.0) / (n_perm + 1.0)
    return {"r": round(r_obs, 4), "p_circ": round(p_val, 4), "n": int(m)}


def mantel_lower_tri(A: np.ndarray, B: np.ndarray, min_lag: int = 3, n_perm: int = 500, seed: int = 42):
    """Mantel test between lower-triangular (causal b < a - min_lag) entries of two SxS matrices."""
    S = A.shape[0]
    ii, jj = np.where(np.tril(np.ones((S, S), dtype=bool), k=-min_lag))
    a_v = A[ii, jj].astype(np.float64)
    b_v = B[ii, jj].astype(np.float64)
    valid = np.isfinite(a_v) & np.isfinite(b_v)
    if valid.sum() < 20 or np.std(a_v[valid]) < 1e-10 or np.std(b_v[valid]) < 1e-10:
        return {"r": float("nan"), "p_mantel": float("nan"), "n_pairs": int(valid.sum())}
    r_obs = float(np.corrcoef(a_v[valid], b_v[valid])[0, 1])

    # Permute within each row a (over past spans b < a - min_lag) to preserve causal lag structure!
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        B_perm = B.copy()
        for a in range(min_lag + 1, S):
            row = B_perm[a, : a - min_lag].copy()
            rng.shuffle(row)
            B_perm[a, : a - min_lag] = row
        bp_v = B_perm[ii, jj]
        r_p = float(np.corrcoef(a_v[valid], bp_v[valid])[0, 1])
        if abs(r_p) >= abs(r_obs):
            exceed += 1
    p_val = (exceed + 1.0) / (n_perm + 1.0)
    return {"r": round(r_obs, 4), "p_mantel": round(p_val, 4), "n_pairs": int(valid.sum())}


# ---------------------------------------------------------------------------
# 6. Cross-Quant Mirror (The Brewer's Own Stock Test)
# ---------------------------------------------------------------------------

def run_cross_quant_mirror(iq2_shards, q4_shards, iq2_cofiring: dict, gen_mask: np.ndarray):
    """Compare IQ2_XS vs Q4_K_M on exact token-aligned slice."""
    T = min(iq2_shards["meta"]["n_cap"], q4_shards["meta"]["n_cap"])
    L = iq2_shards["meta"]["n_layers"]

    # Layer-wise top-8 Jaccard
    jacc_by_layer = []
    t_iq = iq2_shards["moe_topk"][:T]
    t_q4 = q4_shards["moe_topk"][:T]
    for l in range(L):
        a = t_iq[:, l, :]
        b = t_q4[:, l, :]
        inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
        jacc_by_layer.append(float(np.mean(inter / (16.0 - inter))))

    def corr(x, y):
        xf = x[:T].astype(np.float64).ravel()
        yf = y[:T].astype(np.float64).ravel()
        v = np.isfinite(xf) & np.isfinite(yf)
        if v.sum() < 10:
            return float("nan")
        return float(np.corrcoef(xf[v], yf[v])[0, 1])

    organ_corrs = {
        "moe_logits":        round(corr(iq2_shards["moe_logits"], q4_shards["moe_logits"]), 4) if ("moe_logits" in iq2_shards and "moe_logits" in q4_shards) else None,
        "router_entropy":    round(corr(iq2_shards["moe_stats"][:, :, 0], q4_shards["moe_stats"][:, :, 0]), 4),
        "router_margin89":   round(corr(iq2_shards["moe_stats"][:, :, 1], q4_shards["moe_stats"][:, :, 1]), 4),
        "neg_suppression":   round(corr(iq2_shards["moe_stats"][:, :, 4], q4_shards["moe_stats"][:, :, 4]), 4),
        "shared_exp_gate":   round(corr(iq2_shards["shexp_gate"], q4_shards["shexp_gate"]), 4),
        "hc_coherence":      round(corr(iq2_shards["hc_summary"][:, :, 4:], q4_shards["hc_summary"][:, :, 4:]), 4),
        "vocab_entropy":     round(corr(iq2_shards["vocab_stats"][:, 1], q4_shards["vocab_stats"][:, 1]), 4),
        "vocab_surprisal":   round(corr(-iq2_shards["vocab_stats"][:, 0], -q4_shards["vocab_stats"][:, 0]), 4),
    }
    if "idx_stats" in iq2_shards and "idx_stats" in q4_shards:
        organ_corrs["qsa_nonlocal"] = round(corr(iq2_shards["idx_stats"][:, :, 3], q4_shards["idx_stats"][:, :, 3]), 4)

    # Brewer's Own Stock Test: Do IQ2 Curveball-Z positive coalitions & unexpected-absence cells survive in Q4?
    gm = gen_mask[:T]
    survival = {}
    for l_str, iq2_cf in iq2_cofiring.items():
        il = int(l_str)
        q4_cf = curveball_cofiring(t_q4[gm, il], n_perm=150, seed=100 + il)
        Z_iq = iq2_cf["Z"]
        Z_q4 = q4_cf["Z"]
        iu = np.triu_indices(256, 1)
        judgable = (~iq2_cf["fog_mask"][iu]) & (~q4_cf["fog_mask"][iu])
        r_z = float(np.corrcoef(Z_iq[iu][judgable], Z_q4[iu][judgable])[0, 1]) if judgable.sum() > 20 else float("nan")

        pos_mask = (iq2_cf["three_tone"][iu] == 1)
        neg_mask = (iq2_cf["three_tone"][iu] == -1)
        pos_surv = float(np.mean(Z_q4[iu][pos_mask] > 1.5)) if pos_mask.sum() > 0 else float("nan")
        neg_surv = float(np.mean(Z_q4[iu][neg_mask] < -1.5)) if neg_mask.sum() > 0 else float("nan")
        pos_sign = float(np.mean(Z_q4[iu][pos_mask] > 0.0)) if pos_mask.sum() > 0 else float("nan")
        neg_sign = float(np.mean(Z_q4[iu][neg_mask] < 0.0)) if neg_mask.sum() > 0 else float("nan")

        survival[l_str] = {
            "z_corr_nonfog": round(r_z, 4),
            "n_judgable": int(judgable.sum()),
            "iq2_pos_pairs": int(pos_mask.sum()),
            "pos_survival_z15": round(pos_surv, 4) if math.isfinite(pos_surv) else None,
            "pos_sign_agree": round(pos_sign, 4) if math.isfinite(pos_sign) else None,
            "iq2_neg_pairs": int(neg_mask.sum()),
            "neg_survival_z15": round(neg_surv, 4) if math.isfinite(neg_surv) else None,
            "neg_sign_agree": round(neg_sign, 4) if math.isfinite(neg_sign) else None,
        }

    return {
        "n_tokens_compared": int(T),
        "mean_top8_jaccard": round(float(np.mean(jacc_by_layer)), 4),
        "jacc_by_layer": [round(x, 4) for x in jacc_by_layer],
        "organ_corrs": organ_corrs,
        "cofiring_survival": survival,
    }


# ---------------------------------------------------------------------------
# Main extraction pipeline
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="First Question multi-surface extractor")
    ap.add_argument("--session-dir", required=True, help="Session dir from fq_capture.py")
    ap.add_argument("--probe-dir", required=True, help="Probe output dir from qwen4-route-probe")
    ap.add_argument("--out-dir", required=True, help="Output directory for aligned surfaces")
    ap.add_argument("--mirror-probe-dir", default=None, help="Optional Q4_K_M probe dir for Cross-Quant Mirror")
    ap.add_argument("--mirror-id", default=None, help="Optional session ID in mirror probe dir")
    ap.add_argument("--cofiring-perms", type=int, default=200)
    ap.add_argument("--target-span-tokens", type=int, default=48)
    ap.add_argument("--by-turn", action="store_true", help="Align spans 1:1 with conversational turns instead of ~48-tok chunks")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(f"{args.session_dir}/manifest.json") as f:
        manifest = json.load(f)
    with open(f"{args.session_dir}/segments.json") as f:
        segments = json.load(f)

    sid = manifest["session_id"]
    print(f"[fq_extract] Loading probe shards for '{sid}'...")
    shards = load_probe_shards(args.probe_dir, sid)
    meta = shards["meta"]
    T = meta["n_cap"]

    full_text = None
    ft_path = f"{args.session_dir}/full_text.txt"
    if os.path.exists(ft_path):
        with open(ft_path, encoding="utf-8") as f:
            full_text = f.read()

    coords = assign_token_segments(meta["tokens"], segments, full_text=full_text)
    spans = build_spans(coords, target_tokens=args.target_span_tokens, by_turn=args.by_turn)
    S = len(spans)
    print(f"[fq_extract] Aligned {T} tokens into {S} spans (seg counts: {dict(collections.Counter(sp['segment_type'] for sp in spans))})")

    # --- Surface A: Token-level causal tracks ---
    print("[fq_extract] Computing Surface A (4-Organ Computational)...")
    js_novelty, turnover = compute_causal_router_js_and_turnover(shards)
    moe_stats  = shards["moe_stats"]   # [T, L, 6]
    shexp_gate = shards["shexp_gate"]  # [T, L]
    hc_sum     = shards["hc_summary"]  # [T, L, 10]
    idx_stats  = shards.get("idx_stats")

    tok_tracks = {
        "causal_router_entropy":         moe_stats[:, :, 0].mean(axis=1),
        "causal_router_margin89":        moe_stats[:, :, 1].mean(axis=1),
        "causal_router_topk_mass":       moe_stats[:, :, 3].mean(axis=1),
        "causal_router_neg_suppression": moe_stats[:, :, 4].mean(axis=1),
        "causal_router_novelty_js":      js_novelty,
        "causal_coalition_turnover":     turnover,
        "causal_shexp_gate":             shexp_gate.mean(axis=1),
        "causal_hc_coherence_mid":       hc_sum[:, 20:29, 4:].mean(axis=(1, 2)),
        "causal_hc_coherence_all":       hc_sum[:, :, 4:].mean(axis=(1, 2)),
        "causal_hc_norm":                hc_sum[:, :, :4].mean(axis=(1, 2)),
        "causal_qsa_nonlocal":           np.nanmean(idx_stats[:, :, 3], axis=1) if idx_stats is not None else np.full(T, np.nan, dtype=np.float32),
    }

    # Aggregate Surface A onto span coordinates
    span_tracks = {}
    for k, arr in tok_tracks.items():
        v = np.full(S, np.nan, dtype=np.float32)
        for sp in spans:
            sl = arr[sp["tok_start"] : sp["tok_end"]]
            if np.any(np.isfinite(sl)):
                v[sp["span_id"]] = float(np.nanmean(sl))
        span_tracks[k] = v

    # Internal QSA pointer matrix Q[a, b]
    Q_qsa = compute_qsa_pointer_matrix(shards, spans)

    # Retrospective Curveball-null expert co-firing on non-meta tokens
    non_meta_mask = np.array([c["segment_type"] != "meta" for c in coords], dtype=bool)
    gen_mask = np.array([c["segment_type"] in ("think", "reply") for c in coords], dtype=bool)
    cf_mask = gen_mask if gen_mask.sum() >= 200 else non_meta_mask
    cf_scope = "think+reply" if gen_mask.sum() >= 200 else "all_non_meta"
    print(f"[fq_extract] Running Curveball null ({args.cofiring_perms} perms) across {len(KEY_LAYERS)} layers on {cf_mask.sum()} '{cf_scope}' tokens...")

    cofiring_results = {}
    cofiring_npz = {}
    for il in KEY_LAYERS:
        cf = curveball_cofiring(shards["moe_topk"][cf_mask, il], n_perm=args.cofiring_perms, seed=42 + il)
        cofiring_results[str(il)] = cf
        cofiring_npz[f"L{il}_C_raw"]        = cf["C_raw"]
        cofiring_npz[f"L{il}_null_mean"]    = cf["null_mean"]
        cofiring_npz[f"L{il}_Z"]            = cf["Z"]
        cofiring_npz[f"L{il}_pmi"]          = cf["pmi"]
        cofiring_npz[f"L{il}_fog_mask"]     = cf["fog_mask"]
        cofiring_npz[f"L{il}_three_tone"]   = cf["three_tone"]
        cofiring_npz[f"L{il}_active_order"] = cf["active_order"]
        cofiring_npz[f"L{il}_marginals"]    = cf["marginals"]
        print(f"  L{il:2d}: judgable={cf['n_judgable_pairs']:5d} | Presence(Z>2)={cf['n_presence_pairs']:4d} | UnexpectedAbsence(Z<-2)={cf['n_absence_pairs']:4d}")

    # --- Surface B: Independent Semantic ---
    print(f"[fq_extract] Embedding {S} spans on CPU via nomic-embed-text-v1.5 (0 MiB VRAM)...")
    E_raw = embed_spans_cpu(spans)
    sem = compute_semantic_surface(spans, E_raw)
    span_tracks["causal_sem_hubness"]     = sem["causal_sem_hubness"]
    span_tracks["causal_sem_selectivity"] = sem["causal_sem_selectivity"]
    span_tracks["causal_sem_bridge_span"] = sem["causal_sem_bridge_span"]

    # --- Surface C: Expressive ---
    print("[fq_extract] Computing Surface C (Expressive)...")
    expr = compute_expressive_surface(spans, shards["vocab_stats"])
    span_tracks.update(expr)

    # --- Cross-Surface Lag Correlations & Circular-Shift Null ---
    print("[fq_extract] Running circular-shift null cross-surface lag tests & QSA-vs-Semantic Mantel test...")
    pairs = [
        ("causal_sem_bridge_span", "causal_router_margin89"),
        ("causal_sem_bridge_span", "causal_router_entropy"),
        ("causal_sem_bridge_span", "causal_shexp_gate"),
        ("causal_sem_bridge_span", "causal_hc_coherence_mid"),
        ("causal_sem_bridge_span", "causal_qsa_nonlocal"),
        ("causal_sem_bridge_span", "causal_router_neg_suppression"),
        ("causal_sem_hubness",     "causal_shexp_gate"),
        ("causal_sem_hubness",     "causal_router_entropy"),
        ("causal_hc_coherence_mid","causal_router_margin89"),
        ("causal_hc_coherence_mid","causal_shexp_gate"),
        ("causal_vocab_surprisal", "causal_router_novelty_js"),
        ("causal_vocab_surprisal", "causal_coalition_turnover"),
        ("causal_vocab_entropy",   "causal_router_entropy"),
        ("causal_punct_emdash",    "causal_vocab_entropy"),
    ]
    cross_surface = []
    for k1, k2 in pairs:
        lags = {}
        for lag in [-2, -1, 0, 1, 2]:
            lags[str(lag)] = circular_shift_corr(span_tracks[k1], span_tracks[k2], lag=lag, n_perm=500, seed=77)
        best_lag = min(lags.keys(), key=lambda lg: lags[lg]["p_circ"] if math.isfinite(lags[lg]["p_circ"]) else 2.0)
        cross_surface.append({
            "x": k1, "y": k2,
            "lag0": lags["0"],
            "best_lag": int(best_lag),
            "best": lags[best_lag],
            "all_lags": lags,
        })

    mantel_qsa_sem = mantel_lower_tri(sem["S_nolex"], Q_qsa, min_lag=3, n_perm=500, seed=99)
    print(f"  Mantel (External Lexical-Residualized Semantic vs Internal QSA Indexer): r={mantel_qsa_sem['r']} p={mantel_qsa_sem['p_mantel']} (n={mantel_qsa_sem['n_pairs']})")

    # --- Blind Attention-Directing Ledger (Excursions + Unexpected Absences + Unremarkable Controls) ---
    def zscore(v):
        vf = v.astype(np.float64)
        m = np.nanmean(vf)
        sd = np.nanstd(vf) + 1e-8
        return (vf - m) / sd

    # Positive excursion score: sharp routing + selective nonlocal bridging + low autopilot
    z_bridge = np.nan_to_num(zscore(span_tracks["causal_sem_bridge_span"]), nan=0.0)
    z_margin = np.nan_to_num(zscore(span_tracks["causal_router_margin89"]), nan=0.0)
    z_novjs  = np.nan_to_num(zscore(span_tracks["causal_router_novelty_js"]), nan=0.0)
    z_hc     = np.nan_to_num(zscore(span_tracks["causal_hc_coherence_mid"]), nan=0.0)
    z_sh     = np.nan_to_num(zscore(span_tracks["causal_shexp_gate"]), nan=0.0)
    z_negsup = np.nan_to_num(zscore(span_tracks["causal_router_neg_suppression"]), nan=0.0)

    # Unexpected semantic silence per span: count/intensity of unexpected dark cells in past row
    sem_dark_score = np.zeros(S, dtype=np.float32)
    for a in range(4, S):
        row_z = sem["Z_sem"][a, : a - 2]
        row_f = sem["sem_fog"][a, : a - 2]
        judg = ~row_f
        if np.any(judg):
            sem_dark_score[a] = float(-np.mean(np.minimum(row_z[judg], 0.0)))
    z_semdark = np.nan_to_num(zscore(sem_dark_score), nan=0.0)

    pos_composite = (z_bridge + z_margin + z_novjs - 0.5 * z_sh) / 3.5
    abs_composite = (z_semdark - z_negsup - z_sh) / 3.0  # more negative bot10_rel = stronger suppression

    # Eligible spans: skip very first 5 prefix spans so causal baselines are warmed up
    elig = [a for a in range(5, S)]
    pos_sorted = sorted(elig, key=lambda a: -pos_composite[a])
    abs_sorted = sorted(elig, key=lambda a: -abs_composite[a])

    top_pos = pos_sorted[:6]
    top_abs = [a for a in abs_sorted if a not in top_pos][:6]
    # Unremarkable controls: middle band of |pos_composite| + |abs_composite|
    rng_ctrl = np.random.default_rng(2026)
    neutral_pool = [a for a in elig if a not in top_pos and a not in top_abs and abs(pos_composite[a]) < 0.7 and abs(abs_composite[a]) < 0.7]
    if len(neutral_pool) < 6:
        neutral_pool = [a for a in elig if a not in top_pos and a not in top_abs]
    ctrl_spans = sorted(rng_ctrl.choice(neutral_pool, size=min(6, len(neutral_pool)), replace=False).tolist())

    def summarize_span(a, tag):
        sp = spans[a]
        return {
            "category": tag,
            "span_id": a,
            "label": sp.get("label", ""),
            "segment_type": sp["segment_type"],
            "tok_range": [sp["tok_start"], sp["tok_end"]],
            "pos_score": round(float(pos_composite[a]), 3),
            "abs_score": round(float(abs_composite[a]), 3),
            "router_entropy": round(float(span_tracks["causal_router_entropy"][a]), 3),
            "router_margin89": round(float(span_tracks["causal_router_margin89"][a]), 4),
            "shexp_gate": round(float(span_tracks["causal_shexp_gate"][a]), 3),
            "hc_coherence_mid": round(float(span_tracks["causal_hc_coherence_mid"][a]), 3),
            "qsa_nonlocal": round(float(span_tracks["causal_qsa_nonlocal"][a]), 3) if math.isfinite(span_tracks["causal_qsa_nonlocal"][a]) else None,
            "sem_bridge_span": round(float(span_tracks["causal_sem_bridge_span"][a]), 4) if math.isfinite(span_tracks["causal_sem_bridge_span"][a]) else None,
            "vocab_surprisal": round(float(span_tracks["causal_vocab_surprisal"][a]), 3) if math.isfinite(span_tracks["causal_vocab_surprisal"][a]) else None,
            "excerpt": " ".join(sp["text"].split())[:260],
        }

    ledger = (
        [summarize_span(a, "positive_excursion") for a in top_pos]
        + [summarize_span(a, "unexpected_absence") for a in top_abs]
        + [summarize_span(a, "unremarkable_control") for a in ctrl_spans]
    )

    # --- Optional Cross-Quant Mirror ---
    mirror_summary = None
    if args.mirror_probe_dir:
        msid = args.mirror_id or sid
        print(f"[fq_extract] Running Cross-Quant Mirror (The Brewer's Own Stock Test) against {args.mirror_probe_dir}/{msid}...")
        q4_shards = load_probe_shards(args.mirror_probe_dir, msid)
        mirror_summary = run_cross_quant_mirror(shards, q4_shards, cofiring_results, cf_mask)
        print(f"  Mean top-8 Jaccard (IQ2 vs Q4): {mirror_summary['mean_top8_jaccard']}")
        print(f"  Organ corrs: {mirror_summary['organ_corrs']}")

    # --- Persist raw + aligned artifacts ---
    np.savez_compressed(
        f"{args.out_dir}/surfaces.npz",
        **{f"tok_{k}": v for k, v in tok_tracks.items()},
        **{f"span_{k}": v for k, v in span_tracks.items()},
        Q_qsa=Q_qsa,
        S_raw=sem["S_raw"],
        S_csls=sem["S_csls"],
        L_lex=sem["L_lex"],
        S_nolex=sem["S_nolex"],
        S_expected=sem["S_expected"],
        Z_sem=sem["Z_sem"],
        sem_fog=sem["sem_fog"],
        sem_three_tone=sem["sem_three_tone"],
        pos_composite=pos_composite.astype(np.float32),
        abs_composite=abs_composite.astype(np.float32),
        **cofiring_npz,
    )

    summary = {
        "session_id": sid,
        "manifest": manifest,
        "probe_meta_summary": {k: v for k, v in meta.items() if k != "tokens"},
        "n_tokens": T,
        "n_spans": S,
        "cofiring_scope": cf_scope,
        "cofiring_n_tokens": int(cf_mask.sum()),
        "cofiring_layers": {
            l_str: {
                "n_judgable_pairs": cf["n_judgable_pairs"],
                "n_presence_pairs": cf["n_presence_pairs"],
                "n_absence_pairs": cf["n_absence_pairs"],
            }
            for l_str, cf in cofiring_results.items()
        },
        "cross_surface_lags": cross_surface,
        "mantel_qsa_vs_semantic": mantel_qsa_sem,
        "blind_ledger": ledger,
        "cross_quant_mirror": mirror_summary,
    }
    with open(f"{args.out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(f"{args.out_dir}/spans.json", "w") as f:
        json.dump(spans, f, indent=2)
    with open(f"{args.out_dir}/coords.json", "w") as f:
        json.dump(coords, f)

    print(f"[fq_extract] Done! Wrote surfaces.npz, summary.json, spans.json, coords.json -> {args.out_dir}")


if __name__ == "__main__":
    main()
