#!/usr/bin/env python3
"""Verify live LLAMA_MOE_CACHE_TRACE (MCT1) vs offline qwen4-route-probe replay fidelity.

Tests both --capture-chunk 1 (exact autoregressive) and --capture-chunk 64 (batched)
against live --no-mtp --no-hc-clamp generation on Qwen4-35B-A3B.
"""
import json
import os
import signal
import struct
import subprocess
import sys
import time
import urllib.request
import numpy as np

BONSAI = "/home/anon/bonsai"
SERVER_BIN = f"{BONSAI}/bin/upstream/llama-server"
PROBE_BIN  = f"{BONSAI}/tools/qwen4-route-probe"
MODEL      = f"{BONSAI}/models/Qwen4-35-A3-Uncensored.gguf"
PORT       = 18491
BASE_URL   = f"http://127.0.0.1:{PORT}"
TMP_DIR    = "/tmp/fq_fidelity"


def parse_mct1(path: str):
    """Parse llama-moe-cache.cpp MCT1 trace file into list of (layer, n_used, ids[n_tok, n_used])."""
    records = []
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"MCT1", f"Bad magic: {magic!r}"
        n_layer, n_used, n_group = struct.unpack("<III", f.read(12))
        for _ in range(n_group):
            dev, n_exp, g_nlayers = struct.unpack("<III", f.read(12))
            f.read(4 * g_nlayers)
            f.read(16)  # split, split_sum
            f.read(24)  # group_host_bytes, dev_host_bytes, alignment
            (n_tensors,) = struct.unpack("<I", f.read(4))
            f.read(8 * n_tensors)
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            il, nu, n_ids = struct.unpack("<iii", hdr)
            raw = f.read(4 * n_ids)
            if len(raw) < 4 * n_ids:
                break
            arr = np.frombuffer(raw, dtype=np.int32).reshape(-1, nu).copy()
            records.append((il, nu, arr))
    return n_layer, n_used, records


def main():
    os.makedirs(TMP_DIR, exist_ok=True)
    mct_path = f"{TMP_DIR}/live.mct1"
    log_path = f"{TMP_DIR}/server.log"
    if os.path.exists(mct_path):
        os.remove(mct_path)

    cmd = [
        SERVER_BIN,
        "-m", MODEL,
        "-ngl", "99",
        "-ncmoe", "40",
        "--moe-cache-mib", "1600",
        "--moe-cache-cpu-share", "0.75",
        "-lm", "mmap",
        "-lzm", "on",
        "-ot", r"(per_layer_token_embd\.weight|token_embd\.weight)=CPU",
        "-c", "4096",
        "-b", "512",
        "-ub", "512",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-fa", "on",
        "-t", "8",
        "-np", "1",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(PORT),
    ]
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["QWEN4_HC_CLAMP"] = ""
    env["LLAMA_MOE_CACHE_TRACE"] = mct_path

    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        deadline = time.time() + 120
        while time.time() < deadline:
            if proc.poll() is not None:
                log_f.close()
                raise RuntimeError(f"llama-server exited early ({proc.returncode}); check {log_path}")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server startup timeout")

        prompt = "Explain in two short sentences why a finish carpenter reads the grain before planing a board."
        # Tokenize prompt via /tokenize so we have exact token IDs
        req_tok = urllib.request.Request(
            f"{BASE_URL}/tokenize",
            data=json.dumps({"content": prompt, "add_special": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_tok, timeout=30) as r:
            prompt_tokens = json.loads(r.read())["tokens"]

        # Run deterministic completion with return_tokens=true
        req_cmp = urllib.request.Request(
            f"{BASE_URL}/completion",
            data=json.dumps({
                "prompt": prompt_tokens,
                "n_predict": 64,
                "temperature": 0.0,
                "return_tokens": True,
                "cache_prompt": False,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_cmp, timeout=120) as r:
            resp = json.loads(r.read())
        gen_tokens = resp["tokens"]
        print(f"[live] prompt_tokens={len(prompt_tokens)} gen_tokens={len(gen_tokens)}")
        print(f"[live] text: {resp.get('content','')[:160]!r}")
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()

    # Parse MCT1 records
    n_layer, n_used, recs = parse_mct1(mct_path)
    # Group consecutive 40-layer sweeps of n_tokens==1 (decode steps)
    # Note: prompt length may be <=32, so prompt prefill might also be in MCT1!
    # Keep only single-token decode steps (arr.shape[0] == 1) so prefill batch-size
    # differences across MoE cache groups do not misalign layers.
    per_layer = {il: [] for il in range(40)}
    for il, nu, arr in recs:
        if 0 <= il < 40 and arr.shape[0] == 1:
            per_layer[il].append(arr[0])
    counts = sorted(set(len(v) for v in per_layer.values()))
    print(f"[mct1] total_records={len(recs)} layers=0..39 decode_only_counts={counts}")

    all_tokens = prompt_tokens + gen_tokens
    n_prompt = len(prompt_tokens)
    n_gen = len(gen_tokens)
    # Wait: the last decode step is either gen[n_gen-2] or gen[n_gen-1]; align by count
    min_c = min(counts)
    live_decode = np.stack([np.stack(per_layer[il][:min_c], axis=0) for il in range(40)], axis=1)
    # Trim to at most n_gen tokens starting at n_prompt (note: llama-server may do 1 warmup or n_gen-1 decode evals)
    if min_c > n_gen:
        # e.g. 1 extra token at start; take the last n_gen - 1 or check alignment
        live_decode = live_decode[-n_gen:]
    n_dec = min(live_decode.shape[0], n_gen)
    live_decode = live_decode[:n_dec]
    print(f"[mct1] aligned decode steps n_dec={n_dec} (starting at global_pos={n_prompt})")

    probe_in = f"{TMP_DIR}/session.json"
    with open(probe_in, "w") as f:
        json.dump({
            "id": "fidelity",
            "token_ids": all_tokens,
            "capture_start": n_prompt,
            "capture_end": n_prompt + n_dec,
        }, f)

    for chunk in [1, 64]:
        out_dir = f"{TMP_DIR}/probe_c{chunk}"
        t0 = time.time()
        pcmd = [
            PROBE_BIN,
            "--probe-in", probe_in,
            "--probe-out", out_dir,
            "--capture-chunk", str(chunk),
            "-m", MODEL,
            "-ngl", "99",
            "-ncmoe", "40",
            "--moe-cache-mib", "1600",
            "--moe-cache-cpu-share", "0.75",
            "-lm", "mmap",
            "-lzm", "on",
            "-ot", r"(per_layer_token_embd\.weight|token_embd\.weight)=CPU",
            "-c", "4096",
            "-b", "512",
            "-ub", "512",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-fa", "on",
            "-t", "8",
        ]
        penv = os.environ.copy()
        penv.pop("LD_LIBRARY_PATH", None)
        penv["QWEN4_HC_CLAMP"] = ""
        res = subprocess.run(pcmd, env=penv, capture_output=True, text=True)
        dt = time.time() - t0
        if res.returncode != 0:
            print(f"[probe c={chunk}] FAILED rc={res.returncode}\n{res.stderr[-1500:]}")
            sys.exit(1)

        replay_topk = np.fromfile(f"{out_dir}/fidelity.moe_topk.i32", dtype=np.int32).reshape(n_dec, 40, 8)
        moe_stats   = np.fromfile(f"{out_dir}/fidelity.moe_stats.f32", dtype=np.float32).reshape(n_dec, 40, 6)
        shexp       = np.fromfile(f"{out_dir}/fidelity.shexp_gate.f32", dtype=np.float32).reshape(n_dec, 40)
        hc_sum      = np.fromfile(f"{out_dir}/fidelity.hc_summary.f32", dtype=np.float32).reshape(n_dec, 40, 10)
        idx_stats   = np.fromfile(f"{out_dir}/fidelity.idx_stats.f32", dtype=np.float32).reshape(n_dec, 10, 4)
        voc_stats   = np.fromfile(f"{out_dir}/fidelity.vocab_stats.f32", dtype=np.float32).reshape(n_dec, 4)

        jaccards = []
        exact_sets = 0
        total_cells = n_dec * 40
        for t in range(n_dec):
            for l in range(40):
                s_live = set(int(x) for x in live_decode[t, l])
                s_rep  = set(int(x) for x in replay_topk[t, l])
                inter = len(s_live & s_rep)
                union = len(s_live | s_rep)
                jaccards.append(inter / union)
                if s_live == s_rep:
                    exact_sets += 1

        print(f"\n=== Replay Fidelity (capture_chunk={chunk}, elapsed={dt:.2f}s) ===")
        print(f"  Mean Top-8 Jaccard vs Live MCT1 : {np.mean(jaccards):.6f} (min={np.min(jaccards):.4f})")
        print(f"  Exact 8/8 Set Match             : {exact_sets}/{total_cells} ({100.0*exact_sets/total_cells:.2f}%)")
        print(f"  MoE entropy mean / margin89 med : {np.mean(moe_stats[:,:,0]):.3f} nats / {np.median(moe_stats[:,:,1]):.4f}")
        print(f"  Shared expert gate mean (min/max): {np.mean(shexp):.3f} ({np.min(shexp):.3f}..{np.max(shexp):.3f})")
        print(f"  HC mean stream norm / |cos|     : {np.mean(hc_sum[:,:,:4]):.2f} / {np.mean(np.abs(hc_sum[:,:,4:])):.3f}")
        print(f"  QSA indexer valid pools / nl_m  : {np.nanmean(idx_stats[:,:,0]):.1f} / {np.nanmean(idx_stats[:,:,3]):.3f}")
        print(f"  Vocab entropy mean / rank0 rate : {np.nanmean(voc_stats[:,1]):.3f} nats / {np.nanmean(voc_stats[:-1,3]==0)*100:.1f}%")


if __name__ == "__main__":
    main()
