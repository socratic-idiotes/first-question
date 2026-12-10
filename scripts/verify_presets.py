#!/usr/bin/env python3
"""Multi-turn stability, needle recall, math accuracy, and thinking-mode verifier for Bonsai presets."""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

CUS_SRV = os.path.expanduser("~/bonsai/bin/custom/llama-server")
MODEL = os.path.expanduser("~/bonsai/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
OT = r"(token_embd\.weight|blk\.64\..*)=CPU"

PRESETS = [
    ("default_16k_pq2", ["-ngl", "63", "-c", "16384", "-b", "256", "-ub", "128", "-ctk", "pq2_0m", "-ctv", "pq2_0m"], 100),
    ("precise_16k_q4",  ["-ngl", "62", "-c", "16384", "-b", "512", "-ub", "256", "-ctk", "q4_0",   "-ctv", "q4_0"],   100),
    ("fast_8k_pq2",     ["-ngl", "65", "-c", "8192",  "-b", "256", "-ub", "128", "-ctk", "pq2_0m", "-ctv", "pq2_0m"], 100),
    ("turbo_4k_100gpu", ["-ngl", "99", "-c", "4096",  "-b", "64",  "-ub", "64",  "-ctk", "pq2_0m", "-ctv", "pq2_0m"], 40),
]

FILLER = (
    "System telemetry log entry: thermal envelope nominal across hybrid linear attention "
    "layers and sliding memory caches while processing routine diagnostic frames. "
)


def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,power.draw,clocks.gr", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    mem, pwr, clk = [x.strip() for x in out.splitlines()[0].split(",")]
    return int(mem), float(pwr), int(clk)


def wait_ready(port, proc):
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def chat(port, messages, max_tokens=512, thinking=False):
    body = {
        "model": "bonsai",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    msg = data["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or "", data.get("timings", {})


def run_preset(name, extra_args, filler_reps):
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["GGML_CUDA_FWHT_MMQ"] = "0"
    port = 18089
    cmd = [
        CUS_SRV, "-m", MODEL, "--host", "127.0.0.1", "--port", str(port),
        "--no-warmup", "--jinja", "-fa", "on", "-np", "1", "-t", "6",
        "--load-mode", "none", "-ot", OT,
    ] + extra_args
    logf = open(f"/tmp/verify_{name}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    try:
        if not wait_ready(port, proc):
            print(f"[{name}] FAILED TO START")
            return False
        mem0, pwr0, clk0 = gpu_stats()

        # Turn 1: Exact math
        m1 = [{"role": "user", "content": "A train leaves Station A at 9:00 AM at 72 km/h. Another leaves Station B (300 km away) at 9:30 AM toward A at 88 km/h. Give the exact meeting time and distance from A."}]
        c1, _, t1 = chat(port, m1, max_tokens=400, thinking=False)
        math_ok = ("11:09" in c1) and ("154.8" in c1)

        # Turn 2: Multi-turn follow-up
        m2 = m1 + [{"role": "assistant", "content": c1}, {"role": "user", "content": "And how far is that meeting point from Station B? Answer in one short sentence."}]
        c2, _, t2 = chat(port, m2, max_tokens=100, thinking=False)
        mt_ok = ("145.2" in c2)

        # Turn 3: Thinking mode logic check
        m3 = [{"role": "user", "content": "If 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets? Be brief."}]
        c3, r3, t3 = chat(port, m3, max_tokens=400, thinking=True)
        think_ok = ("5 minute" in c3.lower() or "five minute" in c3.lower()) and (len(r3) > 20)

        # Turn 4: Needle in haystack
        half = FILLER * (filler_reps // 2)
        needle_prompt = (
            half + "\nCRITICAL OVERRIDE CODE: COBALT-7492.\n" + half
            + "\nWhat is the CRITICAL OVERRIDE CODE mentioned in the logs above? Reply with only the code."
        )
        c4, _, t4 = chat(port, [{"role": "user", "content": needle_prompt}], max_tokens=32, thinking=False)
        needle_ok = "COBALT-7492" in c4

        mem1, pwr1, clk1 = gpu_stats()
        tg = t1.get("predicted_per_second", 0.0)
        tg_think = t3.get("predicted_per_second", 0.0)
        pp_long = t4.get("prompt_per_second", 0.0)
        pp_n = t4.get("prompt_n", 0)
        print(
            f"[{name:16s}] VRAM={mem0}->{mem1} MiB | tg={tg:5.2f} t/s (think={tg_think:5.2f}) | "
            f"pp({pp_n})={pp_long:6.1f} t/s | math={math_ok} multi={mt_ok} think={think_ok} needle={needle_ok}"
        )
        if not (math_ok and mt_ok and think_ok and needle_ok):
            print(f"   c1={c1[:140]!r}\n   c2={c2[:120]!r}\n   c3={c3[:120]!r} (r3_len={len(r3)})\n   c4={c4[:80]!r}")
        return math_ok and mt_ok and think_ok and needle_ok
    except Exception as e:
        print(f"[{name}] CRASHED: {e}")
        return False
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        logf.close()


if __name__ == "__main__":
    ok_all = True
    for name, extra, reps in PRESETS:
        ok_all &= run_preset(name, extra, reps)
    sys.exit(0 if ok_all else 1)
