#!/usr/bin/env python3
"""Reproducible llama-server benchmark harness for Ternary-Bonsai-2.5-27B tuning."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error


PROMPTS = [
    (
        "code_short",
        "Write a concise Python function implementing binary search with type hints and handle edge cases. Be direct, no preamble.",
        256,
    ),
    (
        "math_reason",
        "A train leaves Station A at 9:00 AM traveling at 72 km/h. Another train leaves Station B (300 km away) at 9:30 AM traveling toward Station A at 88 km/h. At what exact time do they meet, and how far from Station A? Show concise steps.",
        256,
    ),
]

LONG_PREFILL_TEXT = (
    "The quick brown fox jumps over the lazy dog while analyzing hybrid state-space "
    "and transformer memory hierarchies on Ada Lovelace GPUs with ternary weights. "
) * 140  # ~2.5k tokens


def get_vram_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def wait_healthy(port, proc, timeout=90):
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, f"server exited rc={proc.returncode}"
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True, f"ready in {time.time()-t0:.1f}s"
        except Exception:
            pass
        time.sleep(0.5)
    return False, "timeout"


def post_chat(port, content, max_tokens, reasoning=False):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = {
        "model": "bonsai",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": reasoning},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.time() - t0
    timings = data.get("timings", {})
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "").strip().replace("\n", " ")[:120]
    return {
        "wall_s": round(dt, 2),
        "prompt_n": timings.get("prompt_n", 0),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "pred_n": timings.get("predicted_n", 0),
        "pred_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_acc": timings.get("draft_n_accepted", 0),
        "snippet": text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--label", required=True)
    ap.add_argument("--long-prefill", action="store_true")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    extra = args.extra
    if extra and extra[0] == "--":
        extra = extra[1:]

    env = os.environ.copy()
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = [
        args.bin,
        "-m", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--no-warmup",
        "--jinja",
    ] + extra

    log_path = f"/tmp/bonsai_srv_{args.label.replace(' ', '_').replace('/', '_')}.log"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            ok, info = wait_healthy(args.port, proc)
            if not ok:
                print(f"[{args.label}] FAILED TO START: {info}")
                with open(log_path) as rf:
                    lines = [l.strip() for l in rf if any(w in l.lower() for w in ("out of memory", "error", "failed", "offloaded", "buffer size"))]
                for l in lines[-8:]:
                    print("  ", l)
                sys.exit(1)

            vram = get_vram_used_mib()
            results = []
            try:
                for name, prompt, mt in PROMPTS:
                    res = post_chat(args.port, prompt, mt, reasoning=False)
                    results.append((name, res))

                long_res = None
                if args.long_prefill:
                    long_res = post_chat(
                        args.port,
                        LONG_PREFILL_TEXT + "\nIn one sentence, what GPU architecture was mentioned above?",
                        32,
                        reasoning=False,
                    )
            except Exception as e:
                print(f"[{args.label}] CRASHED DURING INFERENCE (VRAM={vram} MiB): {e}")
                time.sleep(0.5)
                with open(log_path) as rf:
                    lines = [l.strip() for l in rf if any(w in l.lower() for w in ("out of memory", "cuda error", "error", "failed", "abort", "cuda"))]
                for l in lines[-6:]:
                    print("  ", l)
                sys.exit(1)

            avg_gen = sum(r["pred_tps"] for _, r in results) / len(results)
            tot_draft = sum(r["draft_n"] for _, r in results)
            tot_acc = sum(r["draft_acc"] for _, r in results)
            acc_pct = (100.0 * tot_acc / tot_draft) if tot_draft else 0.0

            print(f"[{args.label}] {info} | VRAM={vram} MiB | avg_gen={avg_gen:.2f} tok/s | draft={tot_acc}/{tot_draft} ({acc_pct:.1f}%)")
            for name, r in results:
                print(f"  {name:12s}: pp={r['prompt_tps']:7.2f} t/s ({r['prompt_n']:4d} tok) | tg={r['pred_tps']:6.2f} t/s ({r['pred_n']:3d} tok) | draft={r['draft_acc']}/{r['draft_n']} | '{r['snippet']}'")
            if long_res:
                print(f"  {'prefill_2.5k':12s}: pp={long_res['prompt_tps']:7.2f} t/s ({long_res['prompt_n']:4d} tok) | tg={long_res['pred_tps']:6.2f} t/s ({long_res['pred_n']:3d} tok) | '{long_res['snippet']}'")
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
