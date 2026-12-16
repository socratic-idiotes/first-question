#!/usr/bin/env python3
"""Stage 1 Causal Intervention: L19 (Local Discontinuity) vs. L23 (Matched Control Full-Attn).

Tests 4 causal interventions against unmodified AD-IQ2_XS (BASE) and full AD-Q4_K_M (Q4_FULL)
on Session A's held-out tail (pos 5509..7081; 944 exact A_te reply tokens):
  1. SHUF_L19 : Deranged router rows on blk.19.ffn_gate_inp.weight (exact distribution-matched random top-8!)
  2. SHUF_L23 : Identical derangement on blk.23.ffn_gate_inp.weight (matched control Full-Attn!)
  3. Q4_L19   : Full Q4 tensor swap on blk.19.* (+243 MiB from AD-Q4_K_M)
  4. Q4_L23   : Full Q4 tensor swap on blk.23.* (+243 MiB from AD-Q4_K_M)

Measures per arm (with turn-clustered paired CIs for L19 vs L23):
  - Sanity at intervened layer (Jaccard vs BASE, router entropy, margin)
  - Downstream routing Jaccard vs BASE at matched offsets dL = +1,+2,+3,+4,+7,+8,+12,+16 and L39
  - Downstream shared-expert gate & HC stream coherence shift at matched offsets
  - Output next-token NLL (surprisal) delta, perplexity ratio, vocab entropy & rank shift
  - Downstream cross-layer routing predictability (Pass 2 Cond R@16-norm, frozen A_tr predictor)
    including direct checks on L18->L26, L18->L39, L22->L30, L22->L39, and mean downstream S_ij!
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, "/home/anon/bonsai/tools")
sys.path.insert(0, "/home/anon/bonsai/tools/fq")
import spec5_layer_swap as s5
from four_beat_audit import load_bundle
from bidir_3pass_audit import L, E, build_binary_M, make_turn_folds, fit_baselines, predict_baselines
from scaffold_transfer_eval import get_1560

BONSAI = "/home/anon/bonsai"
INT_DIR = f"{BONSAI}/data/fq_l19_intervention"
TMP_GGUF = f"{INT_DIR}/tmp_arm_model.gguf"
PROBE_BIN = f"{BONSAI}/tools/qwen4-route-probe"
CAP_START = 5509


def make_derangement(n: int = 256, seed: int = 42) -> np.ndarray:
    """Deterministic permutation with ZERO fixed points (perm[i] != i for all i)."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def build_patched_gguf(splicer: s5.GGUFSplicer, out_path: str, q4_swap_names: list[str] = None, raw_overrides: dict[str, bytes] = None):
    """Build temporary GGUF from AD-IQ2_XS base with optional Q4 tensor swaps and/or raw-byte overrides."""
    t0 = time.time()
    swap_set = set(q4_swap_names or [])
    raw_overrides = raw_overrides or {}
    plan = []
    rel_off = 0
    align = splicer.alignment

    for t in splicer.iq2_tensors:
        nm = t["name"]
        if nm in raw_overrides:
            buf = raw_overrides[nm]
            assert len(buf) == t["n_bytes"], f"Override size mismatch on {nm}"
            plan.append((nm, t["shape"], t["type_id"], rel_off, None, 0, len(buf), buf))
            end = rel_off + len(buf)
        elif nm in swap_set:
            src = splicer.q4_map[nm]
            assert src["shape"] == t["shape"]
            plan.append((nm, src["shape"], src["type_id"], rel_off, src["src_path"], src["abs_offset"], src["n_bytes"], None))
            end = rel_off + src["n_bytes"]
        else:
            plan.append((nm, t["shape"], t["type_id"], rel_off, t["src_path"], t["abs_offset"], t["n_bytes"], None))
            end = rel_off + t["n_bytes"]
        rem = end % align
        rel_off = end + (align - rem if rem else 0)

    ti_chunks = []
    for nm, shape, type_id, r_off, _, _, _, _ in plan:
        nb = nm.encode("utf-8")
        ti_chunks.append(struct.pack("<Q", len(nb)))
        ti_chunks.append(nb)
        ti_chunks.append(struct.pack("<I", len(shape)))
        for d in shape:
            ti_chunks.append(struct.pack("<Q", d))
        ti_chunks.append(struct.pack("<IQ", type_id, r_off))
    ti_bytes = b"".join(ti_chunks)

    src_files = {s5.MODEL_IQ2: open(s5.MODEL_IQ2, "rb")}
    for sp in s5.MODEL_Q4_SHARDS:
        src_files[sp] = open(sp, "rb")

    try:
        with open(out_path, "wb") as out:
            f_iq2 = src_files[s5.MODEL_IQ2]
            f_iq2.seek(0)
            rem_hdr = splicer.header_kv_end
            while rem_hdr > 0:
                chunk = f_iq2.read(min(rem_hdr, 16 * 1024 * 1024))
                out.write(chunk)
                rem_hdr -= len(chunk)
            out.write(ti_bytes)
            cur_pos = out.tell()
            pad = (align - (cur_pos % align)) % align
            if pad:
                out.write(b"\x00" * pad)
            BUF = 64 * 1024 * 1024
            for _, _, _, _, sp, abs_off, n_b, raw_buf in plan:
                if raw_buf is not None:
                    out.write(raw_buf)
                else:
                    sf = src_files[sp]
                    sf.seek(abs_off)
                    rem = n_b
                    while rem > 0:
                        data = sf.read(min(rem, BUF))
                        out.write(data)
                        rem -= len(data)
                pos = out.tell()
                pad = (align - (pos % align)) % align
                if pad:
                    out.write(b"\x00" * pad)
    finally:
        for f in src_files.values():
            f.close()
    return round(time.time() - t0, 2)


def run_route_probe(model_path: str, probe_in: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        PROBE_BIN,
        "--probe-in", probe_in,
        "--probe-out", out_dir,
        "--capture-chunk", "64",
        "--no-logits",  # skip huge F16 logits file (we only need topk, moe_stats, shexp, hc, vocab!)
        "--no-indexer",
        "-m", model_path,
        "-ngl", "99",
        "-ncmoe", "40",
        "--moe-cache-mib", "1600",
        "--moe-cache-cpu-share", "0.0",
        "-lm", "mmap",
        "-lzm", "on",
        "-ot", r"(per_layer_token_embd\.weight|token_embd\.weight)=CPU",
        "-c", "8192",
        "-b", "512",
        "-ub", "512",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-fa", "on",
        "-t", "8",
    ]
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["QWEN4_HC_CLAMP"] = ""
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        # Fallback if --no-logits / --no-indexer aren't CLI flags in qwen4-route-probe
        if "unknown" in p.stderr.lower() or "invalid" in p.stderr.lower() or "unrecognized" in p.stderr.lower():
            cmd2 = [c for c in cmd if c not in ("--no-logits", "--no-indexer")]
            t0 = time.time()
            p = subprocess.run(cmd2, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"route-probe failed ({p.returncode}):\nSTDOUT:{p.stdout[-1000:]}\nSTDERR:{p.stderr[-1000:]}")
    return round(time.time() - t0, 2)


def load_arm_tail(probe_dir: str, sid: str, full_len: int, cap_start: int):
    """Load tail arrays aligned to [cap_start .. full_len)."""
    n_cap = full_len - cap_start
    topk = np.fromfile(f"{probe_dir}/{sid}.moe_topk.i32", dtype=np.int32).reshape(-1, 40, 8)
    mstat = np.fromfile(f"{probe_dir}/{sid}.moe_stats.f32", dtype=np.float32).reshape(-1, 40, 6)
    shexp = np.fromfile(f"{probe_dir}/{sid}.shexp_gate.f32", dtype=np.float32).reshape(-1, 40)
    hc = np.fromfile(f"{probe_dir}/{sid}.hc_summary.f32", dtype=np.float32).reshape(-1, 40, 10)
    vstat = np.fromfile(f"{probe_dir}/{sid}.vocab_stats.f32", dtype=np.float32).reshape(-1, 4)
    if topk.shape[0] == full_len:
        topk, mstat, shexp, hc, vstat = topk[cap_start:], mstat[cap_start:], shexp[cap_start:], hc[cap_start:], vstat[cap_start:]
    assert topk.shape[0] == n_cap, f"Expected {n_cap}, got {topk.shape[0]}"
    return {"topk": topk, "mstat": mstat, "shexp": shexp, "hc_coh": hc[:, :, 4:].mean(axis=2), "vstat": vstat}


def top8_jaccard_per_layer(tk_a: np.ndarray, tk_b: np.ndarray) -> np.ndarray:
    """[N, 40, 8] vs [N, 40, 8] -> [40] mean Jaccard."""
    out = np.zeros(L, dtype=np.float64)
    for l in range(L):
        a, b = tk_a[:, l, :], tk_b[:, l, :]
        inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
        out[l] = float(np.mean(inter / (16.0 - inter)))
    return out


def paired_turn_bootstrap(diff_tok: np.ndarray, clusters: np.ndarray, B: int = 2000, seed: int = 42):
    uniq = np.unique(clusters)
    n_cl = len(uniq)
    sums = np.array([diff_tok[clusters == c].sum() for c in uniq], dtype=np.float64)
    cnts = np.array([(clusters == c).sum() for c in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.zeros(B)
    for b in range(B):
        idx = rng.integers(0, n_cl, size=n_cl)
        boots[b] = sums[idx].sum() / max(cnts[idx].sum(), 1.0)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p2 = float(2.0 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
    return {"mean": round(float(diff_tok.mean()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "p2": round(p2, 4)}


def main():
    t0 = time.time()
    os.makedirs(INT_DIR, exist_ok=True)
    sid = "conv_geometry_84turns"

    # Build tail-only probe_input.json (capture_start = 5509 -> 1,572 captured tokens = 944 A_te reply tokens!)
    orig_in = json.load(open(f"{BONSAI}/data/fq_downloads_conv/session/probe_input.json"))
    tail_in = dict(orig_in)
    tail_in["capture_start"] = CAP_START
    tail_in_path = f"{INT_DIR}/probe_input_Ate.json"
    json.dump(tail_in, open(tail_in_path, "w"))

    # Load Session A metadata & split indices
    A_iq2 = load_bundle(f"{BONSAI}/data/fq_downloads_conv/extract", f"{BONSAI}/data/fq_downloads_conv/probe_iq2", sid, "turn_id")
    full_T = A_iq2["T"]
    A_gen = np.array([i for i, s in enumerate(A_iq2["seg_types"]) if s in ("think", "reply")], dtype=np.int32)
    A_turns = np.unique(A_iq2["clusters"][A_gen])
    cut_turn = A_turns[int(0.7 * len(A_turns))]
    A_tr = A_gen[A_iq2["clusters"][A_gen] < cut_turn]
    A_te = A_gen[A_iq2["clusters"][A_gen] >= cut_turn]
    te_local = A_te - CAP_START
    te_clusters = A_iq2["clusters"][A_te]
    assert np.all(te_local >= 0)
    print(f"[stage1] Session A: full_T={full_T}, CAP_START={CAP_START}, A_te={len(A_te)} reply toks across {len(np.unique(te_clusters))} turns")

    # Prepare derangement for router shuffling (IDENTICAL permutation for L19 and L23!)
    perm = make_derangement(256, seed=42)
    splicer = s5.GGUFSplicer()
    t_map = {t["name"]: t for t in splicer.iq2_tensors}

    def get_shuf_router_bytes(layer: int) -> bytes:
        ti = t_map[f"blk.{layer}.ffn_gate_inp.weight"]
        with open(ti["src_path"], "rb") as f:
            f.seek(ti["abs_offset"])
            arr = np.frombuffer(f.read(ti["n_bytes"]), dtype=np.float32).reshape(256, 2048).copy()
        return arr[perm, :].astype(np.float32).tobytes()

    arms_cfg = [
        ("SHUF_L19", 19, "shuf", [], {f"blk.19.ffn_gate_inp.weight": get_shuf_router_bytes(19)}),
        ("SHUF_L23", 23, "shuf", [], {f"blk.23.ffn_gate_inp.weight": get_shuf_router_bytes(23)}),
        ("Q4_L19",   19, "q4",   splicer.select_tensors("all_layer", [19]), {}),
        ("Q4_L23",   23, "q4",   splicer.select_tensors("all_layer", [23]), {}),
    ]

    # Run qwen4-route-probe for each of the 4 intervention arms (skip if already cached!)
    for name, layer, kind, swap_names, raw_ov in arms_cfg:
        out_dir = f"{INT_DIR}/probe_{name}"
        if os.path.exists(f"{out_dir}/{sid}.moe_topk.i32"):
            print(f"  [{name}] Cached probe found in {out_dir}, skipping replay.")
            continue
        print(f"\n  [{name}] Splicing temporary GGUF ({len(swap_names)} Q4 tensors, {len(raw_ov)} raw overrides)...")
        dt_sp = build_patched_gguf(splicer, TMP_GGUF, q4_swap_names=swap_names, raw_overrides=raw_ov)
        print(f"  [{name}] Built GGUF in {dt_sp}s -> running qwen4-route-probe on A_te tail...")
        dt_pr = run_route_probe(TMP_GGUF, tail_in_path, out_dir)
        print(f"  [{name}] Probe finished in {dt_pr}s -> removing temp GGUF")
        if os.path.exists(TMP_GGUF):
            os.remove(TMP_GGUF)

    # Load matched-chunk BASE_5509, Q4_FULL, and all 4 intervention arms on exact A_te tokens
    base_dir = f"{INT_DIR}/probe_BASE_5509" if os.path.exists(f"{INT_DIR}/probe_BASE_5509/{sid}.moe_topk.i32") else f"{BONSAI}/data/fq_downloads_conv/probe_iq2"
    arms_data = {
        "BASE":    load_arm_tail(base_dir, sid, full_T, CAP_START),
        "Q4_FULL": load_arm_tail(f"{BONSAI}/data/fq_downloads_conv/probe_q4",  sid, full_T, CAP_START),
    }
    for name, *_ in arms_cfg:
        arms_data[name] = load_arm_tail(f"{INT_DIR}/probe_{name}", sid, full_T, CAP_START)

    # Fit frozen Pass 2 routing predictor STRICTLY on clean BASE A_tr (zero leakage!)
    print("\n[stage1] Fitting frozen A_tr Pass 2 predictor to measure downstream routing predictability...")
    M_tr = build_binary_M(A_iq2["topk"][A_tr])
    g_tr, tid_tr, cl_tr = A_iq2["g_ling"][A_tr], A_iq2["tok_ids"][A_tr], A_iq2["clusters"][A_tr]
    g_te, tid_te = A_iq2["g_ling"][A_te], A_iq2["tok_ids"][A_te]
    folds = make_turn_folds(cl_tr, 3)
    P_tg_oof = np.zeros((L, len(A_tr), E), dtype=np.float32)
    for f in range(3):
        tr_m, va_m = (folds != f), (folds == f)
        mod_f = fit_baselines(M_tr[:, tr_m, :], g_tr[tr_m], tid_tr[tr_m], beta_tok=4.0)
        P_va, _ = predict_baselines(mod_f, g_tr[va_m], tid_tr[va_m])
        P_tg_oof[:, va_m, :] = P_va
    mod_full = fit_baselines(M_tr, g_tr, tid_tr, beta_tok=4.0)
    _, Q_tg_te = predict_baselines(mod_full, g_te, tid_te)
    p0_full = mod_full["p0"]
    log_Qtg_te = np.log(np.maximum(Q_tg_te, 1e-12))

    # Precompute all 1,560 W_cond matrices once!
    ii_f, jj_f, ii_b, jj_b, ii, jj, _ = get_1560()
    W_all = []
    for i, j in zip(ii, jj):
        O = M_tr[i].T @ M_tr[j]
        Etg = M_tr[i].T @ P_tg_oof[j]
        p0_j = p0_full[j][None, :]
        W_all.append(np.log((O + 4.0 * p0_j) / (Etg + 4.0 * p0_j)).astype(np.float32))

    def eval_pass2_matrix(tk_te: np.ndarray) -> np.ndarray:
        M_te = build_binary_M(tk_te)
        N = tk_te.shape[0]
        rows = np.arange(N)[:, None]
        rb = np.zeros(L, dtype=np.float64)
        for j in range(L):
            top_tg = np.argpartition(-Q_tg_te[j], 15, axis=1)[:, :16]
            rb[j] = float((M_te[j][rows, top_tg].sum(axis=1) / 8.0).mean())
        S = np.full((L, L), np.nan, dtype=np.float32)
        for idx_p, (i, j) in enumerate(zip(ii, jj)):
            ev = (M_te[i] @ W_all[idx_p]) / 8.0
            z = log_Qtg_te[j] + 1.5 * ev
            top_idx = np.argpartition(-z, 15, axis=1)[:, :16]
            rc = float((M_te[j][rows, top_idx].sum(axis=1) / 8.0).mean())
            S[i, j] = float((rc - rb[j]) / max(1.0 - rb[j], 1e-6))
        return S

    base_te = {k: v[te_local] for k, v in arms_data["BASE"].items()}
    q4_te   = {k: v[te_local] for k, v in arms_data["Q4_FULL"].items()}
    S_mats = {}
    for aname in ("BASE", "Q4_FULL", "SHUF_L19", "SHUF_L23", "Q4_L19", "Q4_L23"):
        S_mats[aname] = eval_pass2_matrix(arms_data[aname]["topk"][te_local])

    # Compute comprehensive metrics per arm!
    # vocab_stats cols: [next_logp (natural log!), vocab_H, margin12, next_rank]
    # Note: next_logp is for token t predicting token t+1; drop last token if NaN/0
    valid_v = np.isfinite(base_te["vstat"][:, 0]) & (base_te["vstat"][:, 0] < 0)
    nll_base = -base_te["vstat"][valid_v, 0] / math.log(2.0)  # bits!
    nll_q4   = -q4_te["vstat"][valid_v, 0] / math.log(2.0)

    arm_reports = {}
    print("\n================ STAGE 1 RESULTS (944 HELD-OUT A_te REPLY TOKENS) ================")
    for name, l_int, kind, _, _ in arms_cfg:
        ad = {k: v[te_local] for k, v in arms_data[name].items()}
        jacc_vs_base = top8_jaccard_per_layer(ad["topk"], base_te["topk"])
        jacc_vs_q4   = top8_jaccard_per_layer(ad["topk"], q4_te["topk"])
        sh_mae = np.abs(ad["shexp"] - base_te["shexp"]).mean(axis=0)
        hc_mae = np.abs(ad["hc_coh"] - base_te["hc_coh"]).mean(axis=0)

        # Verify zero causal leakage upstream of l_int!
        upstream_min_jacc = float(jacc_vs_base[:l_int].min())

        # Matched relative offsets downstream: dL = +1, +2, +3, +4, +7, +8, +12, +16
        offsets = {}
        for d in (0, 1, 2, 3, 4, 7, 8, 12, 16):
            if l_int + d < L:
                offsets[f"+{d}"] = {
                    "layer": l_int + d,
                    "jacc_vs_base": round(float(jacc_vs_base[l_int + d]), 4),
                    "jacc_vs_q4":   round(float(jacc_vs_q4[l_int + d]), 4),
                    "shexp_mae":    round(float(sh_mae[l_int + d]), 5),
                    "hc_coh_mae":   round(float(hc_mae[l_int + d]), 5),
                }

        # Mean downstream Jaccard over matched window [+1 .. +16] (identical 16-layer span for L19 & L23!)
        ds_win_jacc_base = float(jacc_vs_base[l_int + 1 : l_int + 17].mean())
        ds_win_jacc_q4   = float(jacc_vs_q4[l_int + 1 : l_int + 17].mean())
        ds_win_sh_mae    = float(sh_mae[l_int + 1 : l_int + 17].mean())
        ds_win_hc_mae    = float(hc_mae[l_int + 1 : l_int + 17].mean())

        # Output next-token NLL delta (bits) vs BASE & vs Q4
        nll_arm = -ad["vstat"][valid_v, 0] / math.log(2.0)
        dnll_vs_base = nll_arm - nll_base  # positive = worse (higher surprisal)
        nll_boot = paired_turn_bootstrap(dnll_vs_base, te_clusters[valid_v], B=2000, seed=42)
        dH_vocab = float((ad["vstat"][valid_v, 1] - base_te["vstat"][valid_v, 1]).mean())
        rank_base = base_te["vstat"][valid_v, 3]
        rank_arm  = ad["vstat"][valid_v, 3]
        top1_base = float(np.mean(rank_base == 0))
        top1_arm  = float(np.mean(rank_arm == 0))

        # Downstream cross-layer routing predictability shifts (S_arm - S_base)
        dS = S_mats[name] - S_mats["BASE"]
        # Pairs crossing the intervened layer (i < l_int < j)
        cross_vals = [dS[i, j] for i in range(l_int) for j in range(l_int + 1, L)]
        # Pairs strictly downstream (l_int < i < j)
        post_vals  = [dS[i, j] for i in range(l_int + 1, L) for j in range(i + 1, L)]
        # Pairs in matched [+1..+16] downstream window
        post16_vals = [dS[i, j] for i in range(l_int + 1, l_int + 17) for j in range(i + 1, l_int + 17)]

        key_corridors = {}
        for (a, b) in [(18, 26), (26, 18), (18, 39), (22, 30), (30, 22), (22, 39), (l_int - 1, l_int + 7), (l_int - 1, l_int + 1)]:
            key_corridors[f"L{a:02d}->L{b:02d}"] = {
                "base": round(float(S_mats["BASE"][a, b]), 4),
                "arm":  round(float(S_mats[name][a, b]), 4),
                "delta": round(float(dS[a, b]), 4),
            }

        arm_reports[name] = {
            "layer": l_int, "kind": kind,
            "upstream_min_jacc": round(upstream_min_jacc, 6),
            "at_layer_jacc_vs_base": round(float(jacc_vs_base[l_int]), 4),
            "at_layer_tokH": round(float(ad["mstat"][:, l_int, 0].mean()), 4),
            "base_at_layer_tokH": round(float(base_te["mstat"][:, l_int, 0].mean()), 4),
            "ds_window_16_jacc_vs_base": round(ds_win_jacc_base, 4),
            "ds_window_16_jacc_vs_q4":   round(ds_win_jacc_q4, 4),
            "ds_window_16_shexp_mae":    round(ds_win_sh_mae, 5),
            "ds_window_16_hc_coh_mae":   round(ds_win_hc_mae, 5),
            "L39_jacc_vs_base": round(float(jacc_vs_base[39]), 4),
            "offsets": offsets,
            "nll_bits_base": round(float(nll_base.mean()), 4),
            "nll_bits_arm":  round(float(nll_arm.mean()), 4),
            "dnll_bits_vs_base": nll_boot,
            "top1_acc_base": round(top1_base, 4),
            "top1_acc_arm":  round(top1_arm, 4),
            "vocab_H_delta": round(dH_vocab, 4),
            "mean_dS_crossing": round(float(np.mean(cross_vals)), 5),
            "mean_dS_downstream_all": round(float(np.mean(post_vals)), 5),
            "mean_dS_downstream_16win": round(float(np.mean(post16_vals)), 5),
            "key_corridors": key_corridors,
            "jacc_by_layer": np.round(jacc_vs_base, 4).tolist(),
        }

        print(f"\n  [{name}] (L{l_int}, upstream_min_jacc={upstream_min_jacc:.4f}, at-L Jacc={jacc_vs_base[l_int]:.4f}, TokH={ad['mstat'][:,l_int,0].mean():.3f} vs {base_te['mstat'][:,l_int,0].mean():.3f})")
        print(f"    Matched [+1..+16] downstream: Jacc vs BASE={ds_win_jacc_base:.4f} (L+1={jacc_vs_base[l_int+1]:.4f}, L+4={jacc_vs_base[l_int+4]:.4f}, L+7={jacc_vs_base[l_int+7]:.4f}, L39={jacc_vs_base[39]:.4f})")
        print(f"    Matched [+1..+16] organs MAE: shexp={ds_win_sh_mae:.5f}, hc_coh={ds_win_hc_mae:.5f}")
        print(f"    Output Next-Token NLL: {nll_base.mean():.4f} -> {nll_arm.mean():.4f} bits (delta={nll_boot['mean']:+.4f}, CI={nll_boot['ci95']}, p={nll_boot['p2']}) | Top-1: {top1_base:.3f}->{top1_arm:.3f}")
        print(f"    Downstream Pass 2 dS: crossing={np.mean(cross_vals):+.4f} | post-all={np.mean(post_vals):+.4f} | post-16win={np.mean(post16_vals):+.4f}")
        print(f"    Corridors: L18->L26={S_mats[name][18,26]:.4f} (Δ={dS[18,26]:+.4f}) | L26->L18={S_mats[name][26,18]:.4f} (Δ={dS[26,18]:+.4f}) | L22->L30={S_mats[name][22,30]:.4f} (Δ={dS[22,30]:+.4f})")

    # Direct head-to-head paired turn-clustered bootstrap: SHUF_L19 vs SHUF_L23, and Q4_L19 vs Q4_L23!
    def h2h(a1, a2):
        n1 = -arms_data[a1]["vstat"][te_local][valid_v, 0] / math.log(2.0)
        n2 = -arms_data[a2]["vstat"][te_local][valid_v, 0] / math.log(2.0)
        nll_diff = paired_turn_bootstrap(n1 - n2, te_clusters[valid_v], B=2000, seed=99)
        # Per-token matched [+1..+16] downstream Jaccard diff
        l1 = arm_reports[a1]["layer"]
        l2 = arm_reports[a2]["layer"]
        def tok_ds_jacc(aname, l0):
            tk = arms_data[aname]["topk"][te_local]
            bt = base_te["topk"]
            acc = np.zeros(len(te_local), dtype=np.float64)
            for d in range(1, 17):
                a, b = tk[:, l0 + d, :], bt[:, l0 + d, :]
                inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
                acc += inter / (16.0 - inter)
            return acc / 16.0
        j1 = tok_ds_jacc(a1, l1)
        j2 = tok_ds_jacc(a2, l2)
        jacc_diff = paired_turn_bootstrap(j1 - j2, te_clusters, B=2000, seed=100)
        return {"nll_diff_a1_minus_a2": nll_diff, "ds16_jacc_diff_a1_minus_a2": jacc_diff}

    head_to_head = {
        "SHUF_L19_vs_SHUF_L23": h2h("SHUF_L19", "SHUF_L23"),
        "Q4_L19_vs_Q4_L23":     h2h("Q4_L19",   "Q4_L23"),
    }
    print("\n================ HEAD-TO-HEAD PAIRED COMPARISONS (L19 vs L23) ================")
    for k, v in head_to_head.items():
        print(f"  {k}:")
        print(f"    ΔNLL (bits, + = L19 worse): {v['nll_diff_a1_minus_a2']}")
        print(f"    ΔDS16-Jaccard (- = L19 disrupts MORE): {v['ds16_jacc_diff_a1_minus_a2']}")

    np.savez_compressed(f"{INT_DIR}/stage1_matrices.npz", **{f"S_{k}": v for k, v in S_mats.items()})
    with open(f"{INT_DIR}/stage1_probe_summary.json", "w") as f:
        json.dump({
            "protocol": "l19_vs_l23_stage1_v1",
            "elapsed_s": round(time.time() - t0, 2),
            "q4_full_nll_bits": round(float(nll_q4.mean()), 4),
            "base_nll_bits": round(float(nll_base.mean()), 4),
            "arms": arm_reports,
            "head_to_head": head_to_head,
        }, f, indent=2)
    print(f"\n[stage1] Complete in {round(time.time() - t0, 2)}s -> {INT_DIR}/stage1_probe_summary.json")


if __name__ == "__main__":
    main()
