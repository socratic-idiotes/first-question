#!/usr/bin/env python3
"""Extract exact 2048-d mean-pooled Qwen4 hidden states per turn via llama-server --embeddings --pooling mean.
Runs strictly AFTER qwen4-route-probe finishes so VRAM is 100% dedicated. Frozen IQ2_XS GGUF, HC clamp OFF.
"""
import json
import os
import subprocess
import time
import urllib.request
import numpy as np

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_bob_replication_24"
SERVER_BIN = f"{BONSAI}/bin/upstream/llama-server"
MODEL_IQ2 = f"{BONSAI}/models/Qwen4-35-A3-Uncensored.gguf"
PORT = 18492
BASE_URL = f"http://127.0.0.1:{PORT}"


def start_embed_server(log_path: str):
    cmd = [
        SERVER_BIN,
        "-m", MODEL_IQ2,
        "--embeddings",
        "--pooling", "mean",
        "-ngl", "99",
        "-ncmoe", "40",
        "--moe-cache-mib", "1200",
        "--moe-cache-cpu-share", "0.5",
        "-lm", "mmap",
        "-lzm", "on",
        "-ot", r"(per_layer_token_embd\.weight|token_embd\.weight)=CPU",
        "-c", "2048",
        "-b", "2048",
        "-ub", "2048",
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
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Embed server crashed! See {log_path}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                d = json.loads(r.read().decode())
                if d.get("status") == "ok":
                    return proc, log_f
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    log_f.close()
    raise RuntimeError("Embed server timed out")


def main():
    out_npz = f"{OUT_DIR}/qwen4_hidden_embeddings.npz"
    if os.path.exists(out_npz):
        print(f"[q4hid] {out_npz} already exists -> skipping.", flush=True)
        return

    metas = json.load(open(f"{OUT_DIR}/convos_meta.json"))
    raws = {r["id"]: r["text"] for r in json.load(open(f"{OUT_DIR}/probe_input_24.json"))}

    turn_texts, turn_keys = [], []
    for cm in metas:
        full_txt = raws[cm["id"]]
        for t in cm["turns"]:
            turn_texts.append(full_txt[t["char_start"]:t["char_end"]][:6000])
            turn_keys.append(f"{cm['id']}_t{t['turn_idx']:02d}")

    print(f"[q4hid] Starting Qwen4 --embeddings --pooling mean server on :{PORT} for {len(turn_texts)} turns...", flush=True)
    proc, log_f = start_embed_server(f"{OUT_DIR}/qwen4_embed_server.log")
    t0 = time.time()
    try:
        vecs = []
        for i, txt in enumerate(turn_texts, 1):
            req = urllib.request.Request(
                f"{BASE_URL}/v1/embeddings",
                data=json.dumps({"model": "qwen4", "input": txt}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode())
            v = np.array(d["data"][0]["embedding"], dtype=np.float32)
            vecs.append(v / max(np.linalg.norm(v), 1e-9))
            if i % 50 == 0 or i == len(turn_texts):
                print(f"  [q4hid] {i}/{len(turn_texts)} turns embedded ({time.time()-t0:.1f}s)", flush=True)
        arr = np.vstack(vecs)
        np.savez(out_npz, turn_keys=np.array(turn_keys), turn_vecs=arr)
        print(f"[q4hid] Saved exact 2048-d mean-pooled Qwen4 hidden states {arr.shape} in {time.time()-t0:.1f}s -> {out_npz}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
