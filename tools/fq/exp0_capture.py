#!/usr/bin/env python3
"""Experiment 0 Capture:
  1. Single Qwen4-35B-A3B qwen4-route-probe pass (HC clamp OFF, frozen IQ2_XS weights)
     over all 60 cross-author passages + 5 multi-turn score_5 crown-jewel conversations.
  2. Compute matched 768-d nomic-embed-text embeddings (via Ollama) for all 60 passages
     and all 84 individual turns of the 5 crown-jewel conversations.
"""
import json
import os
import subprocess
import time
import urllib.request
import numpy as np

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_exp0_janus"
PROBE_BIN = f"{BONSAI}/tools/qwen4-route-probe"
MODEL_IQ2 = f"{BONSAI}/models/Qwen4-35-A3-Uncensored.gguf"


def run_probe():
    p_pass = json.load(open(f"{OUT_DIR}/probe_input_passages.json"))
    p_conv = json.load(open(f"{OUT_DIR}/probe_input_convos.json"))
    all_in = p_pass + p_conv
    in_path = f"{OUT_DIR}/probe_input_all65.json"
    with open(in_path, "w") as f:
        json.dump(all_in, f)

    probe_out = f"{OUT_DIR}/probe_iq2"
    os.makedirs(probe_out, exist_ok=True)
    # Skip if all 65 meta.json files already exist
    have = sum(1 for x in all_in if os.path.exists(f"{probe_out}/{x['id']}.meta.json"))
    if have == len(all_in):
        print(f"[capture] All {have}/65 probes already present -> skipping GPU probe.", flush=True)
        return

    cmd = [
        PROBE_BIN,
        "--probe-in", in_path,
        "--probe-out", probe_out,
        "--capture-chunk", "64",
        "-m", MODEL_IQ2,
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
    print(f"[capture] Running qwen4-route-probe on {len(all_in)} items (60 passages + 5 crown jewels)...", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        print("STDERR TAIL:", p.stderr[-1500:], flush=True)
        raise RuntimeError(f"qwen4-route-probe exited {p.returncode}")
    print(f"[capture] qwen4-route-probe finished in {dt:.1f}s!", flush=True)


def ollama_embed(texts: list, model: str = "nomic-embed-text") -> np.ndarray:
    """Embed texts via Ollama /api/embed (matching janus/scripts/rebuild_embeddings.py)."""
    host = "http://127.0.0.1:11434"
    def _tags(h):
        try:
            with urllib.request.urlopen(f"{h}/api/tags", timeout=3) as r:
                return json.loads(r.read().decode())
        except Exception:
            return None

    started_proc = None
    env = os.environ.copy()
    if _tags(host) is None:
        host = "http://127.0.0.1:11435"
        env["OLLAMA_HOST"] = "127.0.0.1:11435"
        print("[embed] Starting temporary ollama serve on :11435 for nomic-embed-text...", flush=True)
        started_proc = subprocess.Popen(
            ["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
        for _ in range(30):
            time.sleep(0.5)
            if _tags(host) is not None:
                break
        else:
            raise RuntimeError("Could not reach temporary Ollama on :11435")

    try:
        tags = _tags(host) or {}
        have_models = [m.get("name", "") for m in tags.get("models", [])]
        if not any(model in m for m in have_models):
            print(f"[embed] Pulling {model} (274 MB)...", flush=True)
            subprocess.run(["ollama", "pull", model], env=env, check=True)

        vecs = []
        bs = 16
        for i in range(0, len(texts), bs):
            batch = texts[i:i + bs]
            payload = json.dumps({"model": model, "input": batch}).encode("utf-8")
            req = urllib.request.Request(
                f"{host}/api/embed",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            for emb in d["embeddings"]:
                v = np.array(emb, dtype=np.float32)
                vecs.append(v / max(np.linalg.norm(v), 1e-9))
        return np.vstack(vecs)
    finally:
        if started_proc is not None:
            started_proc.terminate()
            try:
                started_proc.wait(timeout=5)
            except Exception:
                started_proc.kill()


def capture_nomic():
    out_npz = f"{OUT_DIR}/nomic_embeddings.npz"
    if os.path.exists(out_npz):
        print(f"[embed] {out_npz} already exists -> skipping.", flush=True)
        return
    passages = json.load(open(f"{OUT_DIR}/passages_meta.json"))
    convos_raw = json.load(open(f"{OUT_DIR}/probe_input_convos.json"))
    convos_meta = json.load(open(f"{OUT_DIR}/convos_meta.json"))
    raw_map = {c["id"]: c["text"] for c in convos_raw}

    t0 = time.time()
    print(f"[embed] Embedding {len(passages)} cross-author passages with nomic-embed-text...", flush=True)
    p_vecs = ollama_embed([p["text"] for p in passages])

    turn_texts = []
    turn_keys = []
    for cm in convos_meta:
        full_txt = raw_map[cm["id"]]
        for t in cm["turns"]:
            turn_texts.append(full_txt[t["char_start"]:t["char_end"]])
            turn_keys.append(f"{cm['id']}_t{t['turn_idx']:02d}")
    print(f"[embed] Embedding {len(turn_texts)} crown-jewel turns with nomic-embed-text...", flush=True)
    t_vecs = ollama_embed(turn_texts)

    np.savez(
        out_npz,
        passage_ids=np.array([p["id"] for p in passages]),
        passage_vecs=p_vecs,
        turn_keys=np.array(turn_keys),
        turn_vecs=t_vecs,
    )
    print(f"[embed] Saved nomic embeddings ({p_vecs.shape}, {t_vecs.shape}) in {time.time()-t0:.1f}s -> {out_npz}", flush=True)


def main():
    run_probe()
    capture_nomic()


if __name__ == "__main__":
    main()
