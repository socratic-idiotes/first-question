#!/usr/bin/env python3
"""Operation: Bob & Bob — Frozen-Methodology Replication Across 24 Strictly Unseen Conversations.

Methodology STRICTLY FROZEN from pilot (zero layer/metric/rubric changes):
  - Track B layers: [15, 19, 23, 27] (P3 Full-Attn), Hellinger-transformed 256-expert usage histogram
  - Surface baseline: nomic-embed-text 768-d cosine jump
  - Transitions: strictly turn_idx >= 2, strictly same-role (t vs t-2), z-scored within role per conversation
  - Sampling: 24 strictly unseen multi-turn conversations from ~/sft-data/sft_ready_all.jsonl
    (explicitly excluding all 5 pilot conversations AND Domain C sft_ex_0147!)
  - Statistical unit: EACH CONVERSATION (N = 24 independent units), with 3 within-conversation matched windows:
      1. TRACK_B_ONLY : argmax(z_jump_B - z_surf_jump)
      2. NOMIC_ONLY   : argmax(z_surf_jump - z_jump_B)
      3. LOW_CTRL     : argmin(z_jump_B + z_surf_jump)
"""
import hashlib
import json
import os
import subprocess
import time
import urllib.request
import numpy as np

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_bob_replication_24"
PROBE_DIR = f"{OUT_DIR}/probe_iq2"
PROBE_BIN = f"{BONSAI}/tools/qwen4-route-probe"
MODEL_IQ2 = f"{BONSAI}/models/Qwen4-35-A3-Uncensored.gguf"
SFT_ALL = "/home/anon/sft-data/sft_ready_all.jsonl"
N_CONVOS = 24


def load_excluded_hashes() -> set:
    """Hash the opening turn of all 5 pilot conversations + Domain C sft_ex_0147 to guarantee ZERO overlap!"""
    excl = set()
    # 5 pilot conversations
    p_conv = json.load(open(f"{BONSAI}/data/fq_exp0_janus/convos_meta.json"))
    for c in p_conv:
        excl.add(c["turns"][0]["preview"][:80].strip())
    # Domain C sft_ex_0147
    kc = f"{BONSAI}/data/fq_keyhole_C/session/turns_meta.json"
    if os.path.exists(kc):
        km = json.load(open(kc))
        if isinstance(km, list) and km:
            excl.add((km[0].get("preview") or km[0].get("text") or "")[:80].strip())
    return excl


def select_24_unseen():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta_path = f"{OUT_DIR}/convos_meta.json"
    raw_path  = f"{OUT_DIR}/probe_input_24.json"
    if os.path.exists(meta_path) and os.path.exists(raw_path):
        print(f"[select] Reusing existing 24 unseen conversations -> {meta_path}", flush=True)
        return json.load(open(meta_path)), json.load(open(raw_path))

    excl_prefixes = load_excluded_hashes()
    cands = []
    seen_fp = set()
    with open(SFT_ALL) as f:
        for idx, line in enumerate(f):
            if idx == 147:  # Domain C sft_ex_0147
                continue
            obj = json.loads(line)
            msgs = obj.get("messages") or obj.get("conversations") or []
            turns = []
            for m in msgs:
                role = m.get("role") or m.get("from") or "user"
                content = (m.get("content") or m.get("value") or "").strip()
                if role == "system" or not content:
                    continue
                turns.append({"role": role, "content": content})
            # Need >= 10 turns so each role has >= 4 transitions (turn_idx >= 2) for clean z-scoring!
            if not (10 <= len(turns) <= 18):
                continue
            total_chars = sum(len(t["content"]) for t in turns)
            # Keep compact (7K-14.5K chars -> ~2K-3.7K tokens each, well inside 8K ctx & fast capture!)
            if not (7000 <= total_chars <= 14500):
                continue
            # Check strict role alternation / sufficient turns per role (>=4 each)
            n_u = sum(1 for t in turns if t["role"] == "user")
            n_a = sum(1 for t in turns if t["role"] == "assistant")
            if n_u < 5 or n_a < 5:
                continue
            fp = turns[0]["content"][:80].replace("\n", " ").strip()
            if fp in excl_prefixes or fp in seen_fp:
                continue
            seen_fp.add(fp)
            cands.append((idx, total_chars, turns))

    print(f"[select] Found {len(cands)} strictly unseen multi-turn candidates (10-18 turns, 7K-14.5K chars)", flush=True)
    if len(cands) < N_CONVOS:
        raise RuntimeError(f"Only found {len(cands)} unseen candidates (need {N_CONVOS})")

    # Evenly spaced across the entire shuffled/full SFT dataset for maximum topic diversity
    picks = np.linspace(0, len(cands) - 1, N_CONVOS).round().astype(int)
    metas, raws = [], []
    tot_chars_all = 0
    for k, pi in enumerate(picks):
        src_idx, total_chars, turns = cands[pi]
        tot_chars_all += total_chars
        buf = ""
        turn_spans = []
        for ti, t in enumerate(turns):
            header = f"<|im_start|>{t['role']}\n"
            c_start = len(buf) + len(header)
            chunk = f"{header}{t['content']}<|im_end|>\n"
            c_end = len(buf) + len(header) + len(t["content"])
            buf += chunk
            turn_spans.append({
                "turn_idx": ti,
                "role": t["role"],
                "char_start": c_start,
                "char_end": c_end,
                "n_chars": len(t["content"]),
                "preview": t["content"][:160].replace("\n", " "),
            })
        cid = f"rep_{k:02d}_ex{src_idx:04d}"
        metas.append({
            "id": cid, "src_line": src_idx, "n_turns": len(turns),
            "total_chars": len(buf), "turns": turn_spans,
        })
        raws.append({"id": cid, "text": buf})

    with open(meta_path, "w") as f:
        json.dump(metas, f, indent=2)
    with open(raw_path, "w") as f:
        json.dump(raws, f)
    print(f"[select] Selected {len(metas)} strictly unseen conversations | total_chars={tot_chars_all:,} (~{tot_chars_all//4:,} tok)", flush=True)
    return metas, raws


def run_probe(raws):
    os.makedirs(PROBE_DIR, exist_ok=True)
    have = sum(1 for x in raws if os.path.exists(f"{PROBE_DIR}/{x['id']}.meta.json"))
    if have == len(raws):
        print(f"[probe] All {have}/{len(raws)} probes already present -> skipping GPU probe.", flush=True)
        return
    cmd = [
        PROBE_BIN,
        "--probe-in", f"{OUT_DIR}/probe_input_24.json",
        "--probe-out", PROBE_DIR,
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
    print(f"[probe] Running frozen Qwen4 qwen4-route-probe on {len(raws)} unseen conversations...", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        print("STDERR TAIL:", p.stderr[-1500:], flush=True)
        raise RuntimeError(f"qwen4-route-probe exited {p.returncode}")
    print(f"[probe] Finished all {len(raws)} unseen conversations in {dt:.1f}s!", flush=True)


def run_nomic(metas, raws):
    out_npz = f"{OUT_DIR}/nomic_embeddings.npz"
    if os.path.exists(out_npz):
        print(f"[embed] {out_npz} already exists -> skipping.", flush=True)
        return
    raw_map = {r["id"]: r["text"] for r in raws}
    turn_texts, turn_keys = [], []
    for cm in metas:
        full_txt = raw_map[cm["id"]]
        for t in cm["turns"]:
            turn_texts.append(full_txt[t["char_start"]:t["char_end"]])
            turn_keys.append(f"{cm['id']}_t{t['turn_idx']:02d}")

    host = "http://127.0.0.1:11435"
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11435"
    proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        for _ in range(30):
            time.sleep(0.5)
            try:
                urllib.request.urlopen(f"{host}/api/tags", timeout=2)
                break
            except Exception:
                pass
        t0 = time.time()
        print(f"[embed] Embedding {len(turn_texts)} turns across {len(metas)} unseen conversations with nomic-embed-text...", flush=True)
        vecs = []
        bs = 16
        for i in range(0, len(turn_texts), bs):
            batch = turn_texts[i:i + bs]
            req = urllib.request.Request(
                f"{host}/api/embed",
                data=json.dumps({"model": "nomic-embed-text", "input": batch}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            for emb in d["embeddings"]:
                v = np.array(emb, dtype=np.float32)
                vecs.append(v / max(np.linalg.norm(v), 1e-9))
        arr = np.vstack(vecs)
        np.savez(out_npz, turn_keys=np.array(turn_keys), turn_vecs=arr)
        print(f"[embed] Saved {arr.shape} in {time.time()-t0:.1f}s -> {out_npz}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main():
    metas, raws = select_24_unseen()
    run_probe(raws)
    run_nomic(metas, raws)
    print(f"[rep] Step 1 capture complete -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
