#!/usr/bin/env python3
"""Check deconfounded early-onset lead time, stream-pair divergence, and held-out trajectories for s1/s2/hc_mean."""
import json
import os
import re
import numpy as np

DATASET_PATH = "/tmp/qwen4_probe_dataset.json"
PROBE_DIR = "/tmp/qwen4_probe_out"
HES_RE = re.compile(r"\b(hmm|wait)\b", re.I)
HES_TOK_RE = re.compile(r"(hmm|wait|hold|actually|—|--)", re.I)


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


def main():
    with open(DATASET_PATH) as f:
        ds_list = json.load(f)

    traces = []
    for d in ds_list:
        tid = d["id"]
        meta = json.load(open(os.path.join(PROBE_DIR, f"{tid}.meta.json")))
        ns, nl, nst, ne = meta["n_samples"], meta["n_layers"], meta["n_streams"], meta["n_embd"]
        hc = np.fromfile(os.path.join(PROBE_DIR, f"{tid}.hc.f32"), dtype=np.float32).reshape(ns, nl, nst, ne)
        rtxt = d["reasoning_slice"]
        for s in meta["samples"]:
            c0 = s["char_start"]
            s["back_hes"] = len(HES_RE.findall(rtxt[max(0, c0 - 1000) : c0]))
            s["back_hes_2k"] = len(HES_RE.findall(rtxt[max(0, c0 - 2000) : c0]))
            s["fwd_hes"] = len(HES_RE.findall(rtxt[c0 : min(len(rtxt), c0 + 1000)]))
            near = rtxt[max(0, c0 - 24) : min(len(rtxt), c0 + 8)]
            s["is_hes_tok"] = bool(HES_TOK_RE.search(s["piece"])) or bool(HES_RE.search(near))
        traces.append({"id": tid, "kind": d["kind"], "split": d["split"], "meta": meta, "hc": hc})

    all_hc = np.concatenate([t["hc"] for t in traces], axis=0)
    kind_arr = np.array([t["kind"] for t in traces for _ in t["meta"]["samples"]])
    split_arr = np.array([t["split"] for t in traces for _ in t["meta"]["samples"]])
    tok_pos = np.array([s["reason_tok_idx"] for t in traces for s in t["meta"]["samples"]])
    back_hes = np.array([s["back_hes"] for t in traces for s in t["meta"]["samples"]])
    fwd_hes = np.array([s["fwd_hes"] for t in traces for s in t["meta"]["samples"]])
    non_hes = np.array([not s["is_hes_tok"] for t in traces for s in t["meta"]["samples"]])

    m_tr_lo = non_hes & (kind_arr == "spiral") & (split_arr == "train") & (back_hes <= 6)
    m_tr_hi = non_hes & (kind_arr == "spiral") & (split_arr == "train") & (back_hes >= 15)
    m_te_lo = non_hes & (kind_arr == "spiral") & (split_arr == "test") & (back_hes <= 6)
    m_te_hi = non_hes & (kind_arr == "spiral") & (split_arr == "test") & (back_hes >= 15)
    m_all_cln = non_hes & (kind_arr == "clean") & (back_hes <= 2)
    m_cln_early = m_all_cln & (tok_pos < 600)
    m_cln_late = m_all_cln & (tok_pos > 1500)

    # Pre-onset buckets on HELD-OUT test spirals only vs ALL clean traces:
    m_te_onset = non_hes & (kind_arr == "spiral") & (split_arr == "test") & (back_hes <= 3) & (fwd_hes >= 6)
    m_te_ramp = non_hes & (kind_arr == "spiral") & (split_arr == "test") & (back_hes >= 4) & (back_hes <= 9)

    def fit_deconf(X):
        w = X[m_tr_hi].mean(0) - X[m_tr_lo].mean(0)
        wp = X[m_cln_late].mean(0) - X[m_cln_early].mean(0)
        wp /= np.linalg.norm(wp) + 1e-12
        w = w - np.dot(w, wp) * wp
        return w / (np.linalg.norm(w) + 1e-12)

    print(f"Held-out TEST spiral counts: pre-onset(back<=3,fwd>=6)={m_te_onset.sum()}, ramp(4..9)={m_te_ramp.sum()}, deep(>=15)={m_te_hi.sum()}, all_clean={m_all_cln.sum()}")
    print("\n=== DECONFOUNDED EARLY-ONSET & RAMP AUROC (vs ALL 6 UNSEEN CLEAN TRACES) ===")
    print(f"{'Probe':18s} | {'preOn(<=3)':>10s} | {'ramp(4-9)':>10s} | {'deep(>=15)':>10s} | {'te_Wi':>7s} | {'posCk':>6s}")

    probes = [
        ("L19 s2 (QSA)", all_hc[:, 19, 2, :]),
        ("L22 s1 (GDN)", all_hc[:, 22, 1, :]),
        ("L23 mean (QSA)", all_hc[:, 23].mean(1)),
        ("L27 s1 (QSA)", all_hc[:, 27, 1, :]),
        ("L27 mean (QSA)", all_hc[:, 27].mean(1)),
        ("L36 s2 (GDN)", all_hc[:, 36, 2, :]),
        ("L37 s2 (GDN)", all_hc[:, 37, 2, :]),
        ("L38 s2 (GDN)", all_hc[:, 38, 2, :]),
        ("L38 mean (GDN)", all_hc[:, 38].mean(1)),
    ]

    # Also build a multi-layer surgical ensemble: average standardized score of L27 s1 + L36 s2 + L38 s2!
    ens_scores = np.zeros(len(all_hc), dtype=np.float64)
    w_s2_36 = None
    for name, X in probes:
        w = fit_deconf(X)
        if name == "L36 s2 (GDN)":
            w_s2_36 = w
        sc = X @ w
        a_on = auroc(sc[m_te_onset | m_all_cln], m_te_onset[m_te_onset | m_all_cln].astype(np.int32))
        a_rm = auroc(sc[m_te_ramp | m_all_cln], m_te_ramp[m_te_ramp | m_all_cln].astype(np.int32))
        a_dp = auroc(sc[m_te_hi | m_all_cln], m_te_hi[m_te_hi | m_all_cln].astype(np.int32))
        a_wi = auroc(sc[m_te_hi | m_te_lo], m_te_hi[m_te_hi | m_te_lo].astype(np.int32))
        a_pc = auroc(sc[m_cln_late | m_cln_early], m_cln_late[m_cln_late | m_cln_early].astype(np.int32))
        print(f"{name:18s} | {a_on:10.3f} | {a_rm:10.3f} | {a_dp:10.3f} | {a_wi:7.3f} | {a_pc:6.3f}")
        if name in ("L27 s1 (QSA)", "L36 s2 (GDN)", "L38 s2 (GDN)"):
            mu, sd = sc[m_tr_lo].mean(), sc[m_tr_lo].std() + 1e-12
            ens_scores += (sc - mu) / sd

    ens_scores /= 3.0
    a_on = auroc(ens_scores[m_te_onset | m_all_cln], m_te_onset[m_te_onset | m_all_cln].astype(np.int32))
    a_rm = auroc(ens_scores[m_te_ramp | m_all_cln], m_te_ramp[m_te_ramp | m_all_cln].astype(np.int32))
    a_dp = auroc(ens_scores[m_te_hi | m_all_cln], m_te_hi[m_te_hi | m_all_cln].astype(np.int32))
    a_wi = auroc(ens_scores[m_te_hi | m_te_lo], m_te_hi[m_te_hi | m_te_lo].astype(np.int32))
    a_pc = auroc(ens_scores[m_cln_late | m_cln_early], m_cln_late[m_cln_late | m_cln_early].astype(np.int32))
    print("-" * 74)
    print(f"{'ENS(s1@27+s2@36,38)':18s} | {a_on:10.3f} | {a_rm:10.3f} | {a_dp:10.3f} | {a_wi:7.3f} | {a_pc:6.3f}")

    # Pairwise stream cosine shift (spiral - clean) at key layers
    print("\n=== PAIRWISE INTER-STREAM COSINE SHIFT (DEEP_SPIRAL - CLEAN, ALL TEST TOKENS) ===")
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    print(f"{'L':>2s} | " + " ".join(f"s{a}-s{b:>1d}  " for a, b in pairs))
    for il in [6, 14, 19, 23, 27, 31, 36, 38, 39]:
        def pair_cos(mask):
            sub = all_hc[mask, il]
            u = sub / (np.linalg.norm(sub, axis=-1, keepdims=True) + 1e-12)
            g = np.einsum("msd,mtd->mst", u, u).mean(0)
            return [g[a, b] for a, b in pairs]
        c_cln = pair_cos(m_all_cln)
        c_spl = pair_cos(m_te_hi)
        diffs = [s - c for s, c in zip(c_spl, c_cln)]
        print(f"{il:2d} | " + " ".join(f"{d:+6.3f} " for d in diffs))

    # Print DECONFOUNDED L36 s2 trajectory for the 3 held-out test spirals!
    print("\n=== DECONFOUNDED TRAJECTORY AT L36 STREAM s2 (z-score vs clean baseline) ===")
    X36 = all_hc[:, 36, 2, :]
    sc_cln = X36[m_all_cln] @ w_s2_36
    mu0, sd0 = sc_cln.mean(), sc_cln.std() + 1e-12
    for t in traces:
        if t["kind"] == "spiral" and t["split"] == "test":
            z = (t["hc"][:, 36, 2, :] @ w_s2_36 - mu0) / sd0
            bh = np.array([s["back_hes"] for s in t["meta"]["samples"]])
            fh = np.array([s["fwd_hes"] for s in t["meta"]["samples"]])
            cs = np.array([s["char_start"] for s in t["meta"]["samples"]])
            nh = np.array([not s["is_hes_tok"] for s in t["meta"]["samples"]])
            print(f"\nTrace {t['id']} (HELD-OUT TEST SPIRAL):")
            for idx in np.array_split(np.arange(len(z)), 10):
                idx_nh = idx[nh[idx]]
                if len(idx_nh) == 0:
                    continue
                zm = z[idx_nh].mean()
                bar = "#" * int(max(0, min(28, round((zm + 1.5) * 6))))
                print(f"  ch {cs[idx[0]]:5d}-{cs[idx[-1]]:5d} | back={bh[idx_nh].mean():4.1f} fwd={fh[idx_nh].mean():4.1f} | z={zm:+5.2f} | {bar}")


if __name__ == "__main__":
    main()
