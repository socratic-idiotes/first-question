#!/usr/bin/env python3
"""Create orthogonal random-vector placebo stats/vectors and 8 placebo trials."""
import json
import os
import re
import numpy as np

DATASET_PATH = "/tmp/qwen4_probe_dataset.json"
PROBE_DIR = "/tmp/qwen4_probe_out"
REAL_JSON = "/tmp/qwen4_hc_vectors.json"
OUT_BIN = "/tmp/qwen4_hc_vectors_placebo.bin"
OUT_JSON = "/tmp/qwen4_hc_vectors_placebo.json"
TRIALS_OUT = "/tmp/hc_steer_placebo_trials.json"

HES_RE = re.compile(r"\b(hmm|wait)\b", re.I)
HES_TOK_RE = re.compile(r"(hmm|wait|hold|actually|—|--)", re.I)


def main():
    real_meta = json.load(open(REAL_JSON))
    nl, nst, ne = real_meta["n_layers"], real_meta["n_streams"], real_meta["n_embd"]
    real_vecs = np.fromfile(real_meta["bin_path"], dtype=np.float32).reshape(nl, nst, ne)

    # Load clean activations so rand_clamp gets true calibrated mu_clean & sd_clean for w_rand
    ds_list = json.load(open(DATASET_PATH))
    ds_map = {d["id"]: d for d in ds_list}
    clean_hcs = []
    for d in ds_list:
        if d["kind"] != "clean":
            continue
        tid = d["id"]
        meta = json.load(open(os.path.join(PROBE_DIR, f"{tid}.meta.json")))
        hc = np.fromfile(os.path.join(PROBE_DIR, f"{tid}.hc.f32"), dtype=np.float32).reshape(
            meta["n_samples"], nl, nst, ne
        )
        rtxt = d["reasoning_slice"]
        keep = []
        for idx, s in enumerate(meta["samples"]):
            c0 = s["char_start"]
            bh = len(HES_RE.findall(rtxt[max(0, c0 - 1000) : c0]))
            near = rtxt[max(0, c0 - 24) : min(len(rtxt), c0 + 8)]
            is_h = bool(HES_TOK_RE.search(s["piece"])) or bool(HES_RE.search(near))
            if not is_h and bh <= 2:
                keep.append(idx)
        clean_hcs.append(hc[keep])
    X_cln = np.concatenate(clean_hcs, axis=0)  # [M, 40, 4, 2048]

    rng = np.random.default_rng(2026)
    rand_vecs = np.zeros_like(real_vecs)
    rand_stats = []
    for il in range(nl):
        lstats = []
        for s in range(nst):
            w_real = real_vecs[il, s].astype(np.float64)
            w_r = rng.standard_normal(ne)
            # Orthogonalize strictly against w_real
            w_r = w_r - np.dot(w_r, w_real) * w_real
            w_r /= np.linalg.norm(w_r) + 1e-12
            rand_vecs[il, s] = w_r.astype(np.float32)

            p = X_cln[:, il, s, :].astype(np.float64) @ w_r
            rs_real = real_meta["stats"][il][s]
            lstats.append({
                "mu_clean": float(p.mean()),
                "sd_clean": float(p.std() + 1e-12),
                "mu_spiral": float(p.mean() + rs_real["delta"]),
                # Keep EXACT same delta magnitude as real spiral vector for matched open-loop kick!
                "delta": float(rs_real["delta"]),
                "norm_clean": float(rs_real["norm_clean"]),
            })
        rand_stats.append(lstats)

    rand_vecs.tofile(OUT_BIN)
    with open(OUT_JSON, "w") as f:
        json.dump(
            {"n_layers": nl, "n_streams": nst, "n_embd": ne, "bin_path": OUT_BIN, "stats": rand_stats},
            f,
            indent=2,
        )

    targets_s1s2 = [
        {"layer": 22, "stream": 1, "weight": 1.0},
        {"layer": 26, "stream": 1, "weight": 1.0},
        {"layer": 30, "stream": 1, "weight": 1.0},
        {"layer": 36, "stream": 2, "weight": 1.0},
        {"layer": 38, "stream": 2, "weight": 1.0},
    ]

    cases = [
        ("26120607-mSMS", 42),
        ("26120607-mSMS", 137),
        ("26120607-Kfxe", 137),
        ("26120607-Kfxe", 999),
    ]
    trials = []
    for tid, seed in cases:
        d = ds_map[tid]
        prompt = d["prompt_prefix"] + d["reasoning_slice"][:5000]
        short = tid.split("-")[1]
        # 1) Same closed-loop clamp rule on random orthogonal vector
        trials.append({
            "name": f"{short}_s{seed}_rand_clamp",
            "prompt": prompt,
            "max_tokens": 500,
            "seed": seed,
            "temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            "mode": "clamp", "gain": 1.5, "tau": 0.25, "only_in_think": True,
            "targets": targets_s1s2,
        })
        # 2) Matched-norm open-loop kick along random orthogonal vector on every thinking token
        trials.append({
            "name": f"{short}_s{seed}_rand_open",
            "prompt": prompt,
            "max_tokens": 500,
            "seed": seed,
            "temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            "mode": "open", "gain": 0.7, "tau": 0.25, "only_in_think": True,
            "targets": targets_s1s2,
        })

    with open(TRIALS_OUT, "w") as f:
        json.dump(trials, f, indent=2)
    print(f"Wrote placebo vectors -> {OUT_JSON} and {len(trials)} trials -> {TRIALS_OUT}")


if __name__ == "__main__":
    main()
