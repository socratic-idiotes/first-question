#!/usr/bin/env python3
"""Experiment 0 Analysis & Three-Tone Lens Renderer:
  Part 1: Cross-Domain Disagreement Microscope across 5 radically different authors
          (Faraday, Maxwell, Plato/Socrates, Machiavelli, Jung — 60 length-matched passages).
          Tests Surface (nomic + TF-IDF + grammar/style controls) vs. Qwen4 Keyhole
          (Track A P2, Track B P3, and Within-Passage 4-Organ Trajectory Arc).
  Part 2: Within-Conversation Transition / Potency Geometry across 5 score_5 crown-jewel
          conversations (84 turns): compares internal routing inflection spikes against
          surface nomic turn-to-turn novelty, z-scored within each conversation.
"""
import json
import math
import os
import re
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_exp0_janus"
PROBE_DIR = f"{OUT_DIR}/probe_iq2"

TRACK_A_LAYERS = [14, 18, 22, 26]        # P2: SSM-3 (domain-stable lexical/structural track)
TRACK_B_LAYERS = [15, 19, 23, 27]        # P3: Full-Attn (domain-sensitive contextual/relational track)
SPIRAL_LAYERS  = [22, 26, 30, 36, 38]    # Verified HC spiral anchors
ALL_KEYHOLE    = sorted(TRACK_A_LAYERS + TRACK_B_LAYERS)


def load_probe(sid: str):
    meta = json.load(open(f"{PROBE_DIR}/{sid}.meta.json"))
    toks = meta["tokens"]
    T = len(toks)
    tk = np.fromfile(f"{PROBE_DIR}/{sid}.moe_topk.i32", dtype=np.int32).reshape(T, 40, 8)
    sh = np.fromfile(f"{PROBE_DIR}/{sid}.shexp_gate.f32", dtype=np.float32).reshape(T, 40)
    hc = np.fromfile(f"{PROBE_DIR}/{sid}.hc_summary.f32", dtype=np.float32).reshape(T, 40, 10)[:, :, 4:].mean(axis=2)
    ms = np.fromfile(f"{PROBE_DIR}/{sid}.moe_stats.f32", dtype=np.float32).reshape(T, 40, 6)
    vs = np.fromfile(f"{PROBE_DIR}/{sid}.vocab_stats.f32", dtype=np.float32).reshape(T, 4)

    # Compute per-token routing velocity (1 - Jaccard(t, t-1)) across all 40 layers
    prev = np.maximum(np.arange(T) - 1, 0)
    vel = np.zeros((T, 40), dtype=np.float32)
    for l in range(40):
        a, b = tk[:, l, :], tk[prev, l, :]
        inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
        vel[:, l] = 1.0 - inter / (16.0 - inter)
    return toks, tk, sh, hc, ms, vs, vel


def expert_hist_vec(tk_slice: np.ndarray, layers: list) -> np.ndarray:
    """Hellinger-transformed (sqrt) per-layer 256-expert usage histogram, L2-normalized per layer."""
    parts = []
    for l in layers:
        cnt = np.bincount(tk_slice[:, l, :].ravel(), minlength=256).astype(np.float64)
        p = cnt / max(cnt.sum(), 1.0)
        h = np.sqrt(p)  # Hellinger embedding -> cosine == Bhattacharyya coefficient!
        nrm = np.linalg.norm(h)
        parts.append(h / max(nrm, 1e-12))
    v = np.concatenate(parts)
    return v / max(np.linalg.norm(v), 1e-12)


def trajectory_arc_vec(sh: np.ndarray, hc: np.ndarray, ms: np.ndarray, vel: np.ndarray, start: int, end: int) -> np.ndarray:
    """Within-passage temporal shape vector (Opening -> Middle -> Closing), invariant to static passage baseline!"""
    n = end - start
    if n < 12:
        return np.zeros(24, dtype=np.float64)
    # Build 8 compact physical organ channels per token
    c0 = sh[start:end, TRACK_A_LAYERS].mean(axis=1)      # Track A shared-expert gate
    c1 = sh[start:end, TRACK_B_LAYERS].mean(axis=1)      # Track B shared-expert gate
    c2 = hc[start:end, SPIRAL_LAYERS].mean(axis=1)       # HC spiral-anchor norm
    c3 = hc[start:end, 39]                               # Final-layer L39 norm
    c4 = vel[start:end, TRACK_A_LAYERS].mean(axis=1)     # Track A routing velocity
    c5 = vel[start:end, TRACK_B_LAYERS].mean(axis=1)     # Track B routing velocity
    c6 = ms[start:end, TRACK_B_LAYERS, 0].mean(axis=1)   # Track B router entropy
    c7 = vel[start:end, 19]                              # L19 discontinuity velocity
    M = np.vstack([c0, c1, c2, c3, c4, c5, c6, c7]).T    # (n, 8)
    # Z-score EACH channel WITHIN the passage so static author/topic offsets vanish!
    mu = M.mean(axis=0, keepdims=True)
    sd = M.std(axis=0, keepdims=True) + 1e-6
    Mz = (M - mu) / sd
    # Partition into 3 thirds: Opening, Middle, Closing -> (3, 8) -> 24-d shape arc!
    t1 = n // 3
    t2 = (2 * n) // 3
    arc = np.concatenate([
        Mz[:t1].mean(axis=0),
        Mz[t1:t2].mean(axis=0),
        Mz[t2:].mean(axis=0),
    ])
    return arc / max(np.linalg.norm(arc), 1e-12)


def compute_tfidf_sim(texts: list) -> np.ndarray:
    docs = [re.findall(r"[a-z]{3,}", t.lower()) for t in texts]
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    vocab = {w: i for i, w in enumerate(sorted(df.keys()))}
    N = len(docs)
    X = np.zeros((N, len(vocab)), dtype=np.float64)
    for r, d in enumerate(docs):
        c = Counter(d)
        for w, cnt in c.items():
            X[r, vocab[w]] = (1.0 + math.log(cnt)) * math.log((N + 1.0) / (df[w] + 1.0))
    nrms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    Xn = X / nrms
    return Xn @ Xn.T


def residualize(y: np.ndarray, X_cov: np.ndarray) -> tuple:
    """OLS residualize y on covariates X_cov (with intercept); returns (resid_z, r2, coefs)."""
    A = np.column_stack([np.ones(len(y)), X_cov])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    res = y - yhat
    r2 = 1.0 - np.var(res) / max(np.var(y), 1e-12)
    z = (res - res.mean()) / (res.std() + 1e-12)
    return z, float(r2), coef.tolist()


def analyze_passages():
    passages = json.load(open(f"{OUT_DIR}/passages_meta.json"))
    nom = np.load(f"{OUT_DIR}/nomic_embeddings.npz", allow_pickle=True)
    p_nomic = nom["passage_vecs"].astype(np.float64)
    N = len(passages)
    authors = [p["author"] for p in passages]

    V_trackA = []
    V_trackB = []
    V_l19    = []
    V_arc    = []
    V_organ_stat = []
    tok_counts = []

    for p in passages:
        toks, tk, sh, hc, ms, vs, vel = load_probe(p["id"])
        T = len(toks)
        tok_counts.append(T)
        s0 = min(8, T // 10)  # skip initial BOS/warm-up transient
        V_trackA.append(expert_hist_vec(tk[s0:], TRACK_A_LAYERS))
        V_trackB.append(expert_hist_vec(tk[s0:], TRACK_B_LAYERS))
        V_l19.append(expert_hist_vec(tk[s0:], [19]))
        V_arc.append(trajectory_arc_vec(sh, hc, ms, vel, s0, T))
        # Also 4-organ passage summary (shexp, hc_nrm, vel, router_ent across Keyhole layers)
        ostat = np.concatenate([
            sh[s0:, ALL_KEYHOLE].mean(axis=0),
            hc[s0:, ALL_KEYHOLE].mean(axis=0),
            vel[s0:, ALL_KEYHOLE].mean(axis=0),
            ms[s0:, ALL_KEYHOLE, 0].mean(axis=0),
        ])
        V_organ_stat.append(ostat)

    V_trackA = np.vstack(V_trackA)
    V_trackB = np.vstack(V_trackB)
    V_l19    = np.vstack(V_l19)
    V_arc    = np.vstack(V_arc)
    V_organ_stat = np.vstack(V_organ_stat)
    # Z-score organ stats across corpus before cosine
    V_oz = (V_organ_stat - V_organ_stat.mean(axis=0)) / (V_organ_stat.std(axis=0) + 1e-8)
    V_oz = V_oz / (np.linalg.norm(V_oz, axis=1, keepdims=True) + 1e-12)

    S_nomic  = p_nomic @ p_nomic.T
    S_tfidf  = compute_tfidf_sim([p["text"] for p in passages])
    S_trackA = V_trackA @ V_trackA.T
    S_trackB = V_trackB @ V_trackB.T
    S_l19    = V_l19 @ V_l19.T
    S_arc    = V_arc @ V_arc.T
    S_organ  = V_oz @ V_oz.T

    # Surface style/grammar proximity control
    ctrl_keys = ["n_words", "mean_sent_len", "qmark_per_100w", "comma_per_100w",
                 "colon_semi_per_100w", "first_person_rate", "second_person_rate", "mean_word_len"]
    C = np.array([[p["surface_ctrl"][k] for k in ctrl_keys] for p in passages], dtype=np.float64)
    Cz = (C - C.mean(axis=0)) / (C.std(axis=0) + 1e-8)
    D_style = np.sqrt(((Cz[:, None, :] - Cz[None, :, :]) ** 2).sum(axis=2))
    S_style = -D_style  # higher = more similar surface punctuation/length/pronoun style

    # Build pair index lists
    iu, ju = np.triu_indices(N, k=1)
    same_auth = np.array([authors[i] == authors[j] for i, j in zip(iu, ju)])
    is_fm     = np.array([{authors[i], authors[j]} == {"faraday", "maxwell"} for i, j in zip(iu, ju)])
    cross_all = ~same_auth
    cross_rad = (~same_auth) & (~is_fm)  # radically different domains (no Faraday<->Maxwell!)

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    # Positive Control Check: Author-Pair Mean Matrices
    auth_list = ["faraday", "maxwell", "socrates", "machiavelli", "jung"]
    pair_means = {}
    for a1 in auth_list:
        for a2 in auth_list:
            if a1 > a2:
                continue
            m = np.array([({authors[i], authors[j]} == {a1, a2}) if a1 != a2 else (authors[i] == a1 and authors[j] == a1)
                          for i, j in zip(iu, ju)])
            pair_means[f"{a1}__{a2}"] = {
                "nomic": round(float(S_nomic[iu[m], ju[m]].mean()), 4),
                "tfidf": round(float(S_tfidf[iu[m], ju[m]].mean()), 4),
                "trackA": round(float(S_trackA[iu[m], ju[m]].mean()), 4),
                "trackB": round(float(S_trackB[iu[m], ju[m]].mean()), 4),
                "organ": round(float(S_organ[iu[m], ju[m]].mean()), 4),
                "arc": round(float(S_arc[iu[m], ju[m]].mean()), 4),
            }

    # Correlation audit across radically different domains (cross_rad)
    n_rad = S_nomic[iu[cross_rad], ju[cross_rad]]
    t_rad = S_tfidf[iu[cross_rad], ju[cross_rad]]
    s_rad = S_style[iu[cross_rad], ju[cross_rad]]
    a_rad = S_trackA[iu[cross_rad], ju[cross_rad]]
    b_rad = S_trackB[iu[cross_rad], ju[cross_rad]]
    o_rad = S_organ[iu[cross_rad], ju[cross_rad]]
    r_rad = S_arc[iu[cross_rad], ju[cross_rad]]

    cov_rad = np.column_stack([n_rad, t_rad, s_rad])
    z_trackA_res, r2_A, _ = residualize(a_rad, cov_rad)
    z_trackB_res, r2_B, _ = residualize(b_rad, cov_rad)
    z_organ_res,  r2_O, _ = residualize(o_rad, cov_rad)
    z_arc_res,    r2_R, _ = residualize(r_rad, cov_rad)

    # Also test: does Track B share variance with Track A beyond surface controls?
    r_AB_resid = corr(z_trackA_res, z_trackB_res)
    # Composite Disagreement Score on radically cross-domain pairs:
    # High residualized Track B + residualized Organ + residualized Arc, strictly controlled for nomic/tfidf/style!
    # Wait: keep Track B residual and Arc residual SEPARATE too so we can inspect BOTH cleanly!
    # Check Track B excess over Track A: z(Track B) - z(Track A)
    z_B_over_A, r2_BA, _ = residualize(b_rad, np.column_stack([n_rad, t_rad, s_rad, a_rad]))

    # Extract top pairs from the 3 diagnostic quadrants (radically cross-domain only!)
    rad_idx = np.where(cross_rad)[0]
    med_nomic = float(np.median(n_rad))

    # Quadrant 1: Low Surface (nomic < median, tfidf < 0.08) + High Residualized Track B
    q_lowS_highB = []
    for loc_k, gi in enumerate(rad_idx):
        if n_rad[loc_k] <= med_nomic and t_rad[loc_k] <= 0.12:
            i, j = int(iu[gi]), int(ju[gi])
            q_lowS_highB.append({
                "i": i, "j": j, "id_i": passages[i]["id"], "id_j": passages[j]["id"],
                "authors": f"{authors[i]} <-> {authors[j]}",
                "nomic": round(float(n_rad[loc_k]), 4),
                "tfidf": round(float(t_rad[loc_k]), 4),
                "trackA": round(float(a_rad[loc_k]), 4),
                "trackB": round(float(b_rad[loc_k]), 4),
                "arc": round(float(r_rad[loc_k]), 4),
                "z_trackB_resid": round(float(z_trackB_res[loc_k]), 3),
                "z_B_over_A": round(float(z_B_over_A[loc_k]), 3),
                "z_arc_resid": round(float(z_arc_res[loc_k]), 3),
                "snip_i": passages[i]["text"][:260],
                "snip_j": passages[j]["text"][:260],
            })
    q_lowS_highB.sort(key=lambda x: x["z_trackB_resid"], reverse=True)
    # Diversify so we don't repeat the exact same passage 5 times
    def pick_diverse(rows, k=6):
        out, used = [], Counter()
        for r in rows:
            if used[r["id_i"]] < 2 and used[r["id_j"]] < 2:
                out.append(r)
                used[r["id_i"]] += 1
                used[r["id_j"]] += 1
            if len(out) >= k:
                break
        return out

    top_lowS_highB = pick_diverse(q_lowS_highB, 6)

    q_lowS_highArc = sorted(q_lowS_highB, key=lambda x: x["z_arc_resid"], reverse=True)
    top_lowS_highArc = pick_diverse(q_lowS_highArc, 5)

    # Quadrant 2: High Surface (top 15% nomic in cross_rad) + LOW Residualized Track B (same words/topic, different computational move!)
    p85_nomic = float(np.percentile(n_rad, 85))
    q_highS_lowB = []
    for loc_k, gi in enumerate(rad_idx):
        if n_rad[loc_k] >= p85_nomic:
            i, j = int(iu[gi]), int(ju[gi])
            q_highS_lowB.append({
                "i": i, "j": j, "id_i": passages[i]["id"], "id_j": passages[j]["id"],
                "authors": f"{authors[i]} <-> {authors[j]}",
                "nomic": round(float(n_rad[loc_k]), 4),
                "tfidf": round(float(t_rad[loc_k]), 4),
                "trackA": round(float(a_rad[loc_k]), 4),
                "trackB": round(float(b_rad[loc_k]), 4),
                "z_trackB_resid": round(float(z_trackB_res[loc_k]), 3),
                "snip_i": passages[i]["text"][:260],
                "snip_j": passages[j]["text"][:260],
            })
    q_highS_lowB.sort(key=lambda x: x["z_trackB_resid"])
    top_highS_lowB = pick_diverse(q_highS_lowB, 4)

    # Random low-surface control pairs (seeded)
    rng = np.random.default_rng(42)
    rand_pool = [r for r in q_lowS_highB if abs(r["z_trackB_resid"]) < 0.5]
    rand_ctrl = [rand_pool[k] for k in rng.choice(len(rand_pool), size=min(4, len(rand_pool)), replace=False)]

    # Author classification test (Linear probe / nearest-centroid leave-one-out):
    # Does Track A know AUTHOR better than Track B / Arc, or vice versa?
    def loo_author_acc(V):
        correct = 0
        for i in range(N):
            # nearest centroid excluding i
            best_a, best_s = None, -1e9
            for a in auth_list:
                idx = [k for k in range(N) if k != i and authors[k] == a]
                c = V[idx].mean(axis=0)
                c = c / max(np.linalg.norm(c), 1e-12)
                sc = float(V[i] @ c)
                if sc > best_s:
                    best_s, best_a = sc, a
            if best_a == authors[i]:
                correct += 1
        return round(correct / N, 4)

    part1 = {
        "n_passages": N,
        "n_pairs_cross_rad": int(cross_rad.sum()),
        "positive_control_faraday_maxwell": pair_means["faraday__maxwell"],
        "author_pair_means": pair_means,
        "loo_author_id_acc": {
            "nomic": loo_author_acc(p_nomic),
            "trackA_P2": loo_author_acc(V_trackA),
            "trackB_P3": loo_author_acc(V_trackB),
            "organ_stat": loo_author_acc(V_oz),
            "trajectory_arc": loo_author_acc(V_arc),
        },
        "cross_rad_correlations": {
            "nomic_vs_trackA": round(corr(n_rad, a_rad), 4),
            "nomic_vs_trackB": round(corr(n_rad, b_rad), 4),
            "nomic_vs_organ":  round(corr(n_rad, o_rad), 4),
            "nomic_vs_arc":    round(corr(n_rad, r_rad), 4),
            "style_vs_trackA": round(corr(s_rad, a_rad), 4),
            "style_vs_trackB": round(corr(s_rad, b_rad), 4),
            "style_vs_arc":    round(corr(s_rad, r_rad), 4),
            "tfidf_vs_trackA": round(corr(t_rad, a_rad), 4),
            "tfidf_vs_trackB": round(corr(t_rad, b_rad), 4),
            "trackA_vs_trackB_raw": round(corr(a_rad, b_rad), 4),
            "trackA_vs_trackB_after_surface_ctrl": round(r_AB_resid, 4),
        },
        "variance_explained_by_surface_ctrl_R2": {
            "trackA_R2": round(r2_A, 4),
            "trackB_R2": round(r2_B, 4),
            "organ_R2":  round(r2_O, 4),
            "arc_R2":    round(r2_R, 4),
            "trackB_given_surface_and_trackA_R2": round(r2_BA, 4),
        },
        "top_lowS_highTrackB": top_lowS_highB,
        "top_lowS_highArc": top_lowS_highArc,
        "top_highS_lowTrackB": top_highS_lowB,
        "random_lowS_ctrl": rand_ctrl,
    }
    arrays = {
        "n_rad": n_rad, "t_rad": t_rad, "s_rad": s_rad,
        "a_rad": a_rad, "b_rad": b_rad, "r_rad": r_rad,
        "z_trackB_res": z_trackB_res, "z_arc_res": z_arc_res,
        "S_nomic": S_nomic, "S_trackA": S_trackA, "S_trackB": S_trackB, "S_arc": S_arc,
        "is_fm": is_fm, "same_auth": same_auth, "iu": iu, "ju": ju,
    }
    return part1, arrays


def analyze_crown_jewels():
    convos_meta = json.load(open(f"{OUT_DIR}/convos_meta.json"))
    nom = np.load(f"{OUT_DIR}/nomic_embeddings.npz", allow_pickle=True)
    t_keys = list(nom["turn_keys"])
    t_vecs = nom["turn_vecs"].astype(np.float64)
    tvec_map = {k: t_vecs[i] for i, k in enumerate(t_keys)}

    convo_results = []
    all_surf_nov = []
    all_comp_nov = []
    all_role_match = []

    for cm in convos_meta:
        cid = cm["id"]
        toks, tk, sh, hc, ms, vs, vel = load_probe(cid)
        T = len(toks)
        c_starts = np.array([t["char_start"] for t in toks])

        # Exclude Turn 0/1 warm-up artifact (require turn_idx >= 2!) AND track same-role shift (t vs t-2)
        prev_by_role = {}
        turn_rows = []
        prev_n = None
        prev_A = None
        prev_B = None
        prev_hc = None
        prev_sh = None

        for t in cm["turns"]:
            ti = t["turn_idx"]
            m = (c_starts >= t["char_start"]) & (c_starts < t["char_end"])
            idx = np.where(m)[0]
            if len(idx) < 4:
                continue
            vA = expert_hist_vec(tk[idx], TRACK_A_LAYERS)
            vB = expert_hist_vec(tk[idx], TRACK_B_LAYERS)
            vN = tvec_map[f"{cid}_t{ti:02d}"]
            m_hc = float(hc[idx][:, SPIRAL_LAYERS].mean())
            m_sh = float(sh[idx][:, TRACK_B_LAYERS].mean())
            m_velB = float(vel[idx][:, TRACK_B_LAYERS].mean())
            m_l19 = float(vel[idx, 19].mean())

            role = t["role"]
            if ti >= 2 and role in prev_by_role and prev_n is not None:
                pN_same, pA_same, pB_same = prev_by_role[role]
                # Compare same-role shift (user->user or assistant->assistant) so user/assistant style NEVER confounds!
                surf_jump = float(1.0 - np.dot(vN, pN_same))
                jump_A    = float(1.0 - np.dot(vA, pA_same))
                jump_B    = float(1.0 - np.dot(vB, pB_same))
                d_hc      = float(m_hc - prev_hc)
                d_sh      = float(m_sh - prev_sh)
                turn_rows.append({
                    "turn_idx": ti,
                    "role": role,
                    "n_tok": int(len(idx)),
                    "surf_jump": surf_jump,
                    "jump_A": jump_A,
                    "jump_B": jump_B,
                    "d_hc": d_hc,
                    "d_sh": d_sh,
                    "velB": m_velB,
                    "vel_l19": m_l19,
                    "preview": t["preview"],
                })
            prev_by_role[role] = (vN, vA, vB)
            prev_n, prev_A, prev_B, prev_hc, prev_sh = vN, vA, vB, m_hc, m_sh

        # Within-conversation z-scores (separate by role to avoid user-vs-assistant style artifact!)
        for role_grp in ["user", "assistant"]:
            sub = [r for r in turn_rows if r["role"] == role_grp]
            if len(sub) < 3:
                continue
            for col in ["surf_jump", "jump_A", "jump_B", "vel_l19"]:
                vals = np.array([r[col] for r in sub], dtype=np.float64)
                mu, sd = vals.mean(), vals.std() + 1e-8
                for r, v in zip(sub, vals):
                    r[f"z_{col}"] = round(float((v - mu) / sd), 3)
            for r in sub:
                # Internal inflection excess over surface novelty (same role!)
                r["z_excess_B_over_surf"] = round(float(r["z_jump_B"] - r["z_surf_jump"]), 3)
                all_surf_nov.append(r["z_surf_jump"])
                all_comp_nov.append(r["z_jump_B"])
                all_role_match.append(role_grp)

        # Pick top internal-inflection turn (high z_jump_B, low/mod z_surf_jump) and top surface-jump turn
        scored = [r for r in turn_rows if "z_excess_B_over_surf" in r]
        top_inflect = sorted(scored, key=lambda r: r["z_excess_B_over_surf"], reverse=True)[:2]
        top_both    = sorted(scored, key=lambda r: r["z_jump_B"] + r["z_surf_jump"], reverse=True)[:1]
        convo_results.append({
            "id": cid,
            "n_scored_transitions": len(scored),
            "corr_surf_vs_jumpB_within": round(float(np.corrcoef(
                [r["z_surf_jump"] for r in scored], [r["z_jump_B"] for r in scored]
            )[0, 1]), 4) if len(scored) >= 3 else 0.0,
            "corr_surf_vs_jumpA_within": round(float(np.corrcoef(
                [r["z_surf_jump"] for r in scored], [r["z_jump_A"] for r in scored]
            )[0, 1]), 4) if len(scored) >= 3 else 0.0,
            "top_hidden_inflections": top_inflect,
            "top_joint_inflection": top_both,
            "turns": scored,
        })

    part2 = {
        "n_convos": len(convo_results),
        "n_role_controlled_transitions": len(all_surf_nov),
        "pooled_within_role_corr_surf_vs_jumpB": round(float(np.corrcoef(all_surf_nov, all_comp_nov)[0, 1]), 4),
        "convos": convo_results,
    }
    return part2


def render_panel(part1: dict, arrays: dict, part2: dict):
    plt.rcParams.update({
        "figure.facecolor": "#0B0F17", "axes.facecolor": "#121826",
        "axes.edgecolor": "#2A3447", "axes.labelcolor": "#E5E9F0",
        "text.color": "#E5E9F0", "xtick.color": "#A3B1C6", "ytick.color": "#A3B1C6",
        "grid.color": "#1E2638", "font.size": 9.2,
    })
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.7), gridspec_kw={"width_ratios": [1.15, 1.05, 1.25]})
    fig.suptitle(
        "Experiment 0: Cross-Domain Disagreement Microscope (5 Authors) & Within-Conversation Routing Transitions (5 Crown Jewels)",
        fontsize=12.0, fontweight="bold", color="#F8FAFC", y=0.97
    )

    # Panel A: The Disagreement Quadrant (Surface nomic vs Keyhole Track B across all 1,770 pairs!)
    ax = axes[0]
    S_nom = arrays["S_nomic"]
    S_tB  = arrays["S_trackB"]
    iu, ju = arrays["iu"], arrays["ju"]
    same_a = arrays["same_auth"]
    is_fm  = arrays["is_fm"]
    rad    = (~same_a) & (~is_fm)

    ax.scatter(S_nom[iu[rad], ju[rad]], S_tB[iu[rad], ju[rad]], s=11, alpha=0.40, color="#64748B", label=f"Radically cross-domain ({rad.sum()})")
    ax.scatter(S_nom[iu[is_fm], ju[is_fm]], S_tB[iu[is_fm], ju[is_fm]], s=18, alpha=0.72, color="#38BDF8", label=f"Faraday <-> Maxwell ({is_fm.sum()})")
    ax.scatter(S_nom[iu[same_a], ju[same_a]], S_tB[iu[same_a], ju[same_a]], s=16, alpha=0.65, color="#A855F7", label=f"Same author ({same_a.sum()})")

    # Highlight Top Low-Surface + High-TrackB & High-Surface + Low-TrackB
    for p in part1["top_lowS_highTrackB"][:5]:
        ax.scatter([p["nomic"]], [p["trackB"]], s=55, color="#10B981", edgecolor="#F8FAFC", lw=0.9, zorder=6)
    for p in part1["top_highS_lowTrackB"][:3]:
        ax.scatter([p["nomic"]], [p["trackB"]], s=55, color="#F43F5E", edgecolor="#F8FAFC", lw=0.9, zorder=6)

    med_x = float(np.median(arrays["n_rad"]))
    med_y = float(np.median(arrays["b_rad"]))
    ax.axvline(med_x, color="#94A3B8", ls="--", lw=0.9, alpha=0.6)
    ax.axhline(med_y, color="#94A3B8", ls="--", lw=0.9, alpha=0.6)
    ax.text(0.03, 0.96, "LOW Surface + HIGH Keyhole\n(Candidate Analogies)", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.6, color="#6EE7B7", fontweight="bold")
    ax.text(0.97, 0.04, "HIGH Surface + LOW Keyhole\n(Surface Lookalikes)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.6, color="#FDA4AF", fontweight="bold")
    ax.set_xlabel("Surface Semantic Similarity (nomic-embed-text cosine)")
    ax.set_ylabel("Computational Similarity (Qwen4 Track B P3 Hellinger)")
    ax.set_title("A. Disagreement Quadrant (60 Passages, 5 Authors)", fontweight="bold", pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.2)
    ax.grid(alpha=0.35)

    # Panel B: Controls & Independence Audit (What does Keyhole know BEYOND nomic + TF-IDF + grammar/style?)
    ax = axes[1]
    c = part1["cross_rad_correlations"]
    r2 = part1["variance_explained_by_surface_ctrl_R2"]
    loo = part1["loo_author_id_acc"]
    metrics = ["Track A\n(P2 SSM-3)", "Track B\n(P3 Attn)", "4-Organ\nSummary", "Temporal\nArc (Shape)"]
    surf_r2 = [100 * r2["trackA_R2"], 100 * r2["trackB_R2"], 100 * r2["organ_R2"], 100 * r2["arc_R2"]]
    indep   = [100 - v for v in surf_r2]
    x = np.arange(len(metrics))
    ax.bar(x, surf_r2, width=0.52, color="#475569", label="% Variance explained by\nnomic + TF-IDF + style", edgecolor="#0B0F17")
    ax.bar(x, indep, bottom=surf_r2, width=0.52, color=["#38BDF8", "#10B981", "#F59E0B", "#EC4899"],
           alpha=0.85, label="% Independent of surface\n& grammar controls", edgecolor="#0B0F17")
    for i, (sr, ind) in enumerate(zip(surf_r2, indep)):
        ax.text(i, sr / 2 if sr > 12 else sr + 3, f"{sr:.1f}%", ha="center", va="center", fontsize=7.8, color="#F8FAFC", fontweight="bold")
        ax.text(i, sr + ind / 2, f"{ind:.1f}%\nindep.", ha="center", va="center", fontsize=7.8, color="#0B0F17", fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.0)
    ax.set_ylabel("Cross-Domain Pairwise Variance (%)")
    ax.set_title("B. Surface-Control & Independence Audit", fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=6.9)
    ax.text(0.5, -0.17,
            f"LOO Author-ID Acc: nomic={100*loo['nomic']:.0f}% | TrackA={100*loo['trackA_P2']:.0f}% | TrackB={100*loo['trackB_P3']:.0f}% | Arc={100*loo['trajectory_arc']:.0f}% (chance=20%)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.3, color="#CBD5E1")
    ax.grid(axis="y", alpha=0.35)

    # Panel C: Within-Conversation Transition Trajectory (Crown Jewel #1 + Pooled Role-Controlled Scatter)
    ax = axes[2]
    # Plot turn-by-turn z_surf_jump vs z_jump_B for the longest/richest crown jewel (cj_00)
    cj = part2["convos"][0]
    ts = cj["turns"]
    t_idx = [r["turn_idx"] for r in ts]
    z_s = [r["z_surf_jump"] for r in ts]
    z_b = [r["z_jump_B"] for r in ts]
    ax.plot(t_idx, z_s, "-o", color="#94A3B8", lw=1.6, ms=4.5, label="Surface jump (nomic, role-z)")
    ax.plot(t_idx, z_b, "-s", color="#10B981", lw=2.0, ms=5.0, label="Track B routing jump (role-z)")
    ax.fill_between(t_idx, z_s, z_b, where=[b > s for b, s in zip(z_b, z_s)], color="#10B981", alpha=0.18, interpolate=True)
    ax.axhline(0, color="#475569", ls=":", lw=1.0)
    # Mark top hidden inflection
    if cj["top_hidden_inflections"]:
        hi = cj["top_hidden_inflections"][0]
        ax.annotate(f"Hidden inflection\nTurn {hi['turn_idx']} ({hi['role']})\nΔz={hi['z_excess_B_over_surf']:+.2f}",
                    xy=(hi["turn_idx"], hi["z_jump_B"]),
                    xytext=(hi["turn_idx"] + 4.2, hi["z_jump_B"] - 0.15),
                    ha="left", va="center", fontsize=7.4, color="#6EE7B7", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#6EE7B7", lw=1.1))
    ax.set_xlabel(f"Turn Index inside {cj['id']} (score_5 crown jewel)")
    ax.set_ylabel("Within-Role Transition Z-Score")
    ax.set_title(f"C. Within-Conversation Transitions (Pooled r={part2['pooled_within_role_corr_surf_vs_jumpB']:.2f})", fontweight="bold", pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor="#0B0F17", edgecolor="#2A3447", fontsize=7.5)
    ax.grid(alpha=0.35)

    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    out_png = f"{OUT_DIR}/panel_exp0_disagreement_microscope.png"
    plt.savefig(out_png, dpi=165)
    print(f"[render] Saved Experiment 0 panel -> {out_png}")


def main():
    part1, arrays = analyze_passages()
    part2 = analyze_crown_jewels()
    summary = {"part1_cross_author": part1, "part2_crown_jewel_transitions": part2}
    with open(f"{OUT_DIR}/exp0_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ PART 1: CROSS-AUTHOR DISAGREEMENT MICROSCOPE (60 PASSAGES) ================")
    print("  Positive Control (Faraday <-> Maxwell):", part1["positive_control_faraday_maxwell"])
    print("  LOO Author-ID Accuracy (chance=0.20):", part1["loo_author_id_acc"])
    print("  Radically Cross-Domain Correlations (N=1,296 pairs, excl Faraday<->Maxwell):")
    for k, v in part1["cross_rad_correlations"].items():
        print(f"    {k:38s}: r = {v:+.4f}")
    print("  Variance Explained by Surface+TF-IDF+Style Controls (R^2):")
    for k, v in part1["variance_explained_by_surface_ctrl_R2"].items():
        print(f"    {k:38s}: R2 = {v:.4f}")

    print("\n--- TOP 5 LOW-SURFACE + HIGH-TRACK-B CROSS-DOMAIN PAIRS (RESIDUALIZED!) ---")
    for k, p in enumerate(part1["top_lowS_highTrackB"][:5], 1):
        print(f"  [{k}] {p['id_i']} <-> {p['id_j']} | nomic={p['nomic']:.3f} tfidf={p['tfidf']:.3f} | tA={p['trackA']:.3f} tB={p['trackB']:.3f} (z_B_res={p['z_trackB_resid']:+.2f}, z_B>A={p['z_B_over_A']:+.2f})")
        print(f"      A: {p['snip_i'][:180]!r}")
        print(f"      B: {p['snip_j'][:180]!r}")

    print("\n--- TOP 3 HIGH-SURFACE + LOW-TRACK-B PAIRS (SURFACE LOOKALIKES!) ---")
    for k, p in enumerate(part1["top_highS_lowTrackB"][:3], 1):
        print(f"  [{k}] {p['id_i']} <-> {p['id_j']} | nomic={p['nomic']:.3f} | tB={p['trackB']:.3f} (z_B_res={p['z_trackB_resid']:+.2f})")
        print(f"      A: {p['snip_i'][:160]!r}")
        print(f"      B: {p['snip_j'][:160]!r}")

    print("\n--- TOP 3 LOW-SURFACE + HIGH-TRAJECTORY-ARC PAIRS (PURE TEMPORAL SHAPE!) ---")
    for k, p in enumerate(part1["top_lowS_highArc"][:3], 1):
        print(f"  [{k}] {p['id_i']} <-> {p['id_j']} | nomic={p['nomic']:.3f} | arc={p['arc']:.3f} (z_arc_res={p['z_arc_resid']:+.2f})")
        print(f"      A: {p['snip_i'][:160]!r}")
        print(f"      B: {p['snip_j'][:160]!r}")

    print("\n================ PART 2: WITHIN-CONVERSATION TRANSITIONS (5 SCORE_5 CROWN JEWELS) ================")
    print(f"  Role-controlled transitions: {part2['n_role_controlled_transitions']} | Pooled r(surf_jump, TrackB_jump) = {part2['pooled_within_role_corr_surf_vs_jumpB']:+.4f}")
    for c in part2["convos"]:
        print(f"\n  [{c['id']}] n_trans={c['n_scored_transitions']} | r(surf,tA)={c['corr_surf_vs_jumpA_within']:+.3f} | r(surf,tB)={c['corr_surf_vs_jumpB_within']:+.3f}")
        for h in c["top_hidden_inflections"][:1]:
            print(f"    HIDDEN INFLECTION t{h['turn_idx']:02d} ({h['role']:9s}): z_surf={h['z_surf_jump']:+.2f}, z_tB={h['z_jump_B']:+.2f} (excess={h['z_excess_B_over_surf']:+.2f}) | {h['preview'][:125]!r}")

    render_panel(part1, arrays, part2)


if __name__ == "__main__":
    main()
