#!/usr/bin/env python3
"""Live test of Qwen4's Turn-2 hypotheses on our 158 blind-rated windows:
  1. Unquantized continuous 256-d moe_logits.f16 angular distance vs quantized moe_topk.i32 Jaccard
     (on ALL repeated tokens AND specifically deictic/function anchors).
  2. Whitening control on Mid(L8-16) - Late(L25-35) controlling for nomic_ctx2 & Qwen4_Hidden topic jump.
  3. Exploratory heterogeneity split of Stance>=2 blind rationales:
     Concession/Reversal vs Reframing vs Pushback/Challenge (checking for opposite-sign cancellation!).
"""
import json
import re
import numpy as np
from scipy import stats

OUT = "/home/anon/bonsai/data/fq_bob_replication_24"
PDIR = f"{OUT}/probe_iq2"
DEICTICS = {"that", "it", "this", "the", "i", "you", "we", "not", "but", "what", "there", "here", "thing"}


def main():
    ws = json.load(open(f"{OUT}/prereg_verdict.json"))["windows"]
    metas = {c["id"]: c for c in json.load(open(f"{OUT}/convos_meta.json"))}
    nom = np.load(f"{OUT}/nomic_embeddings.npz", allow_pickle=True)
    Vn = nom["turn_vecs"].astype(np.float64)
    k2i = {k: i for i, k in enumerate(nom["turn_keys"])}

    ys = np.array([w["stance_mean"] for w in ws])
    yt = np.array([w["topic_mean"]  for w in ws])
    yd = ys - yt
    s2 = []
    for w in ws:
        cid, ti = w["convo_id"], w["turn_idx"]
        m = Vn[[k2i[f"{cid}_t{ti-1:02d}"], k2i[f"{cid}_t{ti-2:02d}"]]].mean(axis=0)
        m /= max(np.linalg.norm(m), 1e-12)
        s2.append(1.0 - float(np.dot(Vn[k2i[w["uid"]]], m)))
    s2 = np.array(s2)

    # Check continuous 256-d moe_logits.f16 angular shift on repeated tokens (mid L8-16 vs late L25-35)!
    # Use mmap so reading 40 layers x 256 f16 is fast and low-RAM!
    cache = {}
    def get_data(cid):
        if cid not in cache:
            mp = json.load(open(f"{PDIR}/{cid}.meta.json"))
            toks = mp["tokens"]; T = len(toks)
            lg = np.memmap(f"{PDIR}/{cid}.moe_logits.f16", dtype=np.float16, mode="r", shape=(T, 40, 256))
            cs = np.array([t["char_start"] for t in toks])
            pcs = [t["piece"].strip().lower() for t in toks]
            cache[cid] = (lg, cs, pcs)
        return cache[cid]

    ang_all = np.zeros((len(ws), 40), dtype=np.float64)
    ang_dei = np.full((len(ws), 40), np.nan, dtype=np.float64)

    for wi, w in enumerate(ws):
        cid, ti = w["convo_id"], w["turn_idx"]
        lg, cs, pcs = get_data(cid)
        tmap = {t["turn_idx"]: t for t in metas[cid]["turns"]}
        idx_cur = np.where((cs >= tmap[ti]["char_start"]) & (cs < tmap[ti]["char_end"]))[0]
        idx_pri = np.concatenate([
            np.where((cs >= tmap[p]["char_start"]) & (cs < tmap[p]["char_end"]))[0]
            for p in (ti - 2, ti - 1) if p in tmap
        ])
        pri_p, cur_p = {}, {}
        for i in idx_pri:
            if pcs[i].isalpha():
                pri_p.setdefault(pcs[i], []).append(i)
        for i in idx_cur:
            if pcs[i].isalpha():
                cur_p.setdefault(pcs[i], []).append(i)
        shared = sorted(set(pri_p) & set(cur_p))
        shared_dei = [p for p in shared if p in DEICTICS]

        # Vectorized continuous angular distance across all 40 layers for shared tokens!
        p_idx = np.array([pri_p[p][-1] for p in shared])
        c_idx = np.array([cur_p[p][0]  for p in shared])
        A = lg[p_idx].astype(np.float32)  # (S, 40, 256)
        B = lg[c_idx].astype(np.float32)
        # Center logits per token/layer (softmax-invariant angular direction!)
        A = A - A.mean(axis=2, keepdims=True)
        B = B - B.mean(axis=2, keepdims=True)
        An = np.linalg.norm(A, axis=2) + 1e-8
        Bn = np.linalg.norm(B, axis=2) + 1e-8
        cos_mat = (A * B).sum(axis=2) / (An * Bn)  # (S, 40)
        dist_mat = 1.0 - cos_mat
        ang_all[wi] = dist_mat.mean(axis=0)
        if shared_dei:
            dmask = np.array([p in DEICTICS for p in shared])
            ang_dei[wi] = dist_mat[dmask].mean(axis=0)

    print("=== 1. UNQUANTIZED CONTINUOUS 256-D ROUTER LOGIT ANGLE (REPEATED TOKENS, N=158) ===")
    for name, mat in [("CONT_ANG_ALL", ang_all), ("CONT_ANG_DEICTIC", ang_dei)]:
        for bname, sl in [("L08-16 mid ", slice(8, 17)), ("L15-23 attn", slice(15, 24)), ("L25-35 late", slice(25, 36))]:
            v = mat[:, sl].mean(axis=1)
            m = ~np.isnan(v)
            rs, ps = stats.pearsonr(v[m], ys[m])
            rt, pt = stats.pearsonr(v[m], yt[m])
            rd, pd = stats.pearsonr(v[m], yd[m])
            # Whitened against nomic ctx2 + Q4H z_jump
            X = np.column_stack([np.ones(m.sum()), s2[m], np.array([w["z_QWEN4_HIDDEN"] for w in ws])[m]])
            rx = v[m] - X @ np.linalg.lstsq(X, v[m], rcond=None)[0]
            ry = ys[m] - X @ np.linalg.lstsq(X, ys[m], rcond=None)[0]
            rw, pw = stats.pearsonr(rx, ry)
            print(f"  {name:16s} {bname} | Stance r={rs:+.3f}(p={ps:.4f}) | Topic r={rt:+.3f}(p={pt:.4f}) | S-T r={rd:+.3f}(p={pd:.4f}) | Stance|white r={rw:+.3f}(p={pw:.4f})")

    # 2. Whitening control on Mid(L8-16) - Late(L25-35) continuous angle!
    Az = (ang_all - ang_all.mean(axis=0)) / (ang_all.std(axis=0) + 1e-8)
    ml = Az[:, 8:17].mean(axis=1) - Az[:, 25:36].mean(axis=1)
    rs, ps = stats.pearsonr(ml, ys); rt, pt = stats.pearsonr(ml, yt); rd, pd = stats.pearsonr(ml, yd)
    X = np.column_stack([np.ones(len(ws)), s2, np.array([w["z_QWEN4_HIDDEN"] for w in ws])])
    rml = ml - X @ np.linalg.lstsq(X, ml, rcond=None)[0]
    ryt = yt - X @ np.linalg.lstsq(X, yt, rcond=None)[0]
    rys = ys - X @ np.linalg.lstsq(X, ys, rcond=None)[0]
    print(f"\n=== 2. CONTINUOUS MID(L8-16) - LATE(L25-35) & WHITENING CONTROL ===")
    print(f"  Raw     : Stance r={rs:+.3f}(p={ps:.4f}) | Topic r={rt:+.3f}(p={pt:.4f}) | S-T r={rd:+.3f}(p={pd:.4f})")
    print(f"  Whitened: Stance r={stats.pearsonr(rml, rys)[0]:+.3f}(p={stats.pearsonr(rml, rys)[1]:.4f}) | Topic r={stats.pearsonr(rml, ryt)[0]:+.3f}(p={stats.pearsonr(rml, ryt)[1]:.4f})")

    # 3. Exploratory heterogeneity split of Stance >= 2 windows (Concession vs Reframing vs Pushback)
    RE_CONC = re.compile(r"conced|revers|admit|overturn|abandon|flip", re.I)
    RE_REFR = re.compile(r"refram|reinterpret|lens|metaphor|elevat|synthesiz", re.I)
    RE_PUSH = re.compile(r"reject|push|challeng|confront|dismiss|resist|disrupt", re.I)
    sub_labels = []
    for w in ws:
        if w["stance_mean"] < 1.5:
            sub_labels.append("LOW_STANCE")
            continue
        txt = (w["b1_rat"] + " " + w["b2_rat"])
        if RE_CONC.search(txt):
            sub_labels.append("CONCESSION")
        elif RE_PUSH.search(txt):
            sub_labels.append("PUSHBACK")
        elif RE_REFR.search(txt):
            sub_labels.append("REFRAMING")
        else:
            sub_labels.append("OTHER_HIGH")

    print("\n=== 3. EXPLORATORY STANCE HETEROGENEITY SPLIT (MEAN Z-SCORED CONTINUOUS ANGLE BY BAND) ===")
    v_mid  = Az[:, 8:17].mean(axis=1)
    v_attn = Az[:, 15:24].mean(axis=1)
    v_late = Az[:, 25:36].mean(axis=1)
    for grp in ["LOW_STANCE", "CONCESSION", "REFRAMING", "PUSHBACK", "OTHER_HIGH"]:
        idx = [i for i, g in enumerate(sub_labels) if g == grp]
        if not idx:
            continue
        print(f"  {grp:12s} (n={len(idx):2d}) | L08-16={v_mid[idx].mean():+.3f} | L15-23={v_attn[idx].mean():+.3f} | L25-35={v_late[idx].mean():+.3f} | Mid-Late={(v_mid[idx]-v_late[idx]).mean():+.3f}")


if __name__ == "__main__":
    main()
