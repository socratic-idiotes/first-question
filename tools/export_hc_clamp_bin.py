#!/usr/bin/env python3
"""Export the verified 5-anchor deconfounded Qwen4 4-stream HC clamp table
to a compact binary file (/home/anon/bonsai/config/qwen4_hc_clamp.bin)
for native pure-GPU closed-loop clamping in llama.cpp qwen4exp.cpp.
"""
import json
import os
import struct
import numpy as np

VEC_BIN = "/tmp/qwen4_hc_vectors.bin"
VEC_JSON = "/tmp/qwen4_hc_vectors.json"
OUT_BIN = "/home/anon/bonsai/config/qwen4_hc_clamp.bin"

# Verified causal targets (7/7 active-spiral wins, 0 regressions, placebo-controlled):
#   s1 mid-trunk: L22, L26, L30
#   s2 late-trunk: L36, L38
#   s0, s3: completely untouched
TARGETS = [
    (22, 1, 1.0),
    (26, 1, 1.0),
    (30, 1, 1.0),
    (36, 2, 1.0),
    (38, 2, 1.0),
]

DEFAULT_GAIN = 1.5
DEFAULT_TAU = 0.25
DEFAULT_MAX_DELTA_MULT = 1.5


def main():
    with open(VEC_JSON) as f:
        meta = json.load(f)

    n_layers = int(meta["n_layers"])
    n_hc = int(meta["n_streams"])
    n_embd = int(meta["n_embd"])
    stats = meta["stats"]

    vecs = np.fromfile(VEC_BIN, dtype=np.float32).reshape(n_layers, n_hc, n_embd)
    os.makedirs(os.path.dirname(OUT_BIN), exist_ok=True)

    with open(OUT_BIN, "wb") as out:
        # Header: 4s 4I 3f = 32 bytes
        out.write(struct.pack(
            "<4s4I3f",
            b"Q4HC",
            1,
            n_embd,
            n_hc,
            len(TARGETS),
            DEFAULT_GAIN,
            DEFAULT_TAU,
            DEFAULT_MAX_DELTA_MULT,
        ))
        for layer, stream, weight in TARGETS:
            key = f"L{layer}_s{stream}"
            st = stats[layer][stream]
            w = vecs[layer, stream].astype(np.float32)
            norm = float(np.linalg.norm(w))
            assert abs(norm - 1.0) < 1e-4, f"{key} norm={norm}"
            w = w / norm
            mu_clean = float(st["mu_clean"])
            sd_clean = float(st["sd_clean"])
            delta = float(st["delta"])
            out.write(struct.pack(
                "<2i4f",
                layer,
                stream,
                mu_clean,
                sd_clean,
                delta,
                float(weight),
            ))
            out.write(w.tobytes())
            cap = mu_clean + DEFAULT_TAU * sd_clean
            max_shift = DEFAULT_MAX_DELTA_MULT * abs(delta)
            print(
                f"  L{layer:02d} s{stream}: mu_cln={mu_clean:7.3f} sd_cln={sd_clean:6.3f} "
                f"cap={cap:7.3f} delta={delta:+7.3f} max_shift={max_shift:6.3f} ||w||={np.linalg.norm(w):.6f}"
            )

    sz = os.path.getsize(OUT_BIN)
    print(f"Wrote {OUT_BIN} ({sz} bytes, {len(TARGETS)} anchors)")


if __name__ == "__main__":
    main()
