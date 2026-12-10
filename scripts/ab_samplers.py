#!/usr/bin/env python3
"""A/B benchmark harness for Qwen4-35B-A3B anti-loop sampling profiles via llama-swappo / llama-server."""
import argparse
import collections
import json
import re
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434/v1/chat/completions"
ACT_DB = "/home/anon/bonsai/data/swappo.db"
CAP_DB = "/home/anon/bonsai/data/swappo_captures.db"

PROFILES = {
    "baseline": {
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 40,
        "min_p": 0.05,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 64,
        "dry_multiplier": 0.0,
    },
    "qwen_pres": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 512,
        "dry_multiplier": 0.0,
    },
    "dry_only": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 64,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": 512,
    },
    "combo_balanced": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.0,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 512,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": 512,
    },
    "qwen_pres_wide": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 1024,
        "dry_multiplier": 0.0,
    },
    "qwen_pres_safe_dry": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.2,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 512,
        "dry_multiplier": 0.5,
        "dry_base": 1.75,
        "dry_allowed_length": 4,
        "dry_penalty_last_n": 512,
    },
    "freq_anti_loop": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.0,
        "frequency_penalty": 0.35,
        "repeat_penalty": 1.0,
        "repeat_last_n": 512,
        "dry_multiplier": 0.0,
    },
    "combo_strong": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "frequency_penalty": 0.15,
        "repeat_penalty": 1.0,
        "repeat_last_n": 1024,
        "dry_multiplier": 1.0,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": 1024,
    },
}

SYNTHETIC_PROMPTS = [
    (
        "competing_bug",
        [
            {
                "role": "user",
                "content": (
                    "We upgraded Pydantic from 2.11.10 to 2.14.4 in a script that imports both "
                    "`pydantic_v1` (via a custom alias/shim) and `pydantic` v2. At class definition time, "
                    "`class UserV2(BaseModel)` crashes inside `complete_model_class` -> `generate_schema(cls)` -> "
                    "`match_type(UserV2)` with `PydanticSchemaGenerationError: Unable to generate pydantic-core "
                    "schema for <class '__main__.UserV2'>`. You do NOT have the source of `demo.py` yet.\n\n"
                    "There are two competing explanations:\n"
                    "1. `UserV2` actually inherited from a shadowed/stale `BaseModel` or metaclass from the shim, "
                    "so `isinstance`/`issubclass` checks in v2's `GenerateSchema` fail to recognize it.\n"
                    "2. A field annotation inside `UserV2` triggers a recursive resolution bug in 2.14.4 that "
                    "misattributes the schema error to `UserV2` itself.\n\n"
                    "Evaluate both hypotheses rigorously, decide which hypothesis is more consistent with "
                    "`match_type(UserV2)` specifically failing on the class object itself, and give a crisp "
                    "3-step diagnostic plan to confirm it in under 60 seconds."
                ),
            }
        ],
    ),
    (
        "competing_logic",
        [
            {
                "role": "user",
                "content": (
                    "A distributed cache uses write-through to Redis and an in-process LRU with a 60s TTL. "
                    "After a deploy, 2% of requests return values that are 3 minutes stale, even though Redis "
                    "holds the fresh value and the process has only been up for 10 minutes. Two engineers argue:\n"
                    "- Engineer A: Clock skew or monotonic-vs-wall-clock bug in the LRU TTL check.\n"
                    "- Engineer B: A background singleflight/stampede refresher is pinning old entries or "
                    "re-inserting a pre-deploy read after a slow DB fallback.\n\n"
                    "Weigh both mechanisms carefully (including whether wall-clock skew on a single host can "
                    "produce 2% stale reads), commit to a ranked diagnosis, and state the single fastest "
                    "instrumentation check that decisively separates A from B."
                ),
            }
        ],
    ),
    (
        "control_code",
        [
            {
                "role": "user",
                "content": (
                    "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                    "that merges overlapping or adjacent closed integer intervals (e.g. `(1, 3)` and `(4, 5)` merge to `(1, 5)`), "
                    "handles unsorted/empty input, and includes 4 concise `assert` tests. Return only clean code and a 1-line complexity note."
                ),
            }
        ],
    ),
]


def decompress_capture(blob: bytes) -> bytes:
    return subprocess.check_output(["zstd", "-dc"], input=blob, stderr=subprocess.DEVNULL)


def extract_req_json_from_capture(cid: str) -> dict:
    c = sqlite3.connect(CAP_DB)
    row = c.execute("SELECT data FROM captures WHERE id = ?", (cid,)).fetchone()
    if not row:
        raise SystemExit(f"Capture id {cid!r} not found in {CAP_DB}")
    raw = decompress_capture(row[0]).decode("utf-8", "replace")
    marker = "req_body"
    idx = raw.find(marker)
    if idx == -1:
        raise SystemExit(f"No req_body found in capture {cid}")
    brace = raw.find("{", idx)
    if brace == -1:
        raise SystemExit(f"No JSON object after req_body in capture {cid}")
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(raw, brace)
    return obj


def analyze_text(text: str) -> dict:
    if not text:
        return {
            "chars": 0,
            "hmm": 0,
            "wait": 0,
            "hedges": 0,
            "peak_1k": 0,
            "max_3gram": 0,
        }
    hmm = len(re.findall(r"\bhmm\b", text, re.I))
    wait = len(re.findall(r"\bwait\b", text, re.I))
    hedges = len(re.findall(r"\b(hmm|wait|hold on|actually)\b", text, re.I))

    # Sliding 1000-char window peak for (hmm + wait)
    peak_1k = 0
    step = 200
    if len(text) <= 1000:
        peak_1k = hmm + wait
    else:
        for i in range(0, len(text) - 999, step):
            w = text[i : i + 1000]
            cnt = len(re.findall(r"\b(hmm|wait)\b", w, re.I))
            if cnt > peak_1k:
                peak_1k = cnt

    words = re.findall(r"[a-zA-Z0-9_']+", text.lower())
    if len(words) >= 3:
        c3 = collections.Counter(zip(words, words[1:], words[2:]))
        max_3gram = c3.most_common(1)[0][1]
    else:
        max_3gram = 0

    return {
        "chars": len(text),
        "hmm": hmm,
        "wait": wait,
        "hedges": hedges,
        "peak_1k": peak_1k,
        "max_3gram": max_3gram,
    }


def list_spirals(limit: int = 20):
    c_act = sqlite3.connect(ACT_DB)
    c_cap = sqlite3.connect(CAP_DB)
    act_map = {
        r[0]: r[1:]
        for r in c_act.execute(
            "SELECT capture_id, model_id, input_tokens, output_tokens FROM activity WHERE capture_id IS NOT NULL"
        )
    }
    rows = []
    for cid, blob in c_cap.execute("SELECT id, data FROM captures ORDER BY rowid DESC"):
        info = act_map.get(cid)
        if not info or not str(info[0]).startswith("qwen4"):
            continue
        try:
            raw = decompress_capture(blob).decode("latin1")
        except Exception:
            continue
        resp_idx = raw.find("resp_body")
        resp_part = raw[resp_idx:] if resp_idx != -1 else ""
        chunks = re.findall(r'"reasoning_content"\s*:\s*"((?:\\.|[^"\\])*)"', resp_part)
        if not chunks:
            continue
        parts = []
        for ch in chunks:
            try:
                parts.append(json.loads('"' + ch + '"'))
            except Exception:
                parts.append(ch)
        rtxt = "".join(parts)
        st = analyze_text(rtxt)
        if st["hmm"] + st["wait"] >= 15:
            rows.append((cid, info[0], info[1] or 0, info[2] or 0, st))

    print(f"{'capture_id':15s} {'model':12s} {'in_tok':>7s} {'out_tok':>7s} {'hmm':>5s} {'wait':>5s} {'peak1k':>6s} {'rchars':>7s}")
    for cid, m, it, ot, st in rows[:limit]:
        print(
            f"{cid:15s} {m:12s} {it:7d} {ot:7d} {st['hmm']:5d} {st['wait']:5d} {st['peak_1k']:6d} {st['chars']:7d}"
        )


def post_completion(url: str, payload: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    choice = data["choices"][0]
    msg = choice.get("message", {})
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "wall_s": round(dt, 2),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
        "tg_tps": round(timings.get("predicted_per_second", 0.0), 1),
        "reasoning": reasoning,
        "content": content,
        "tool_calls": tool_calls,
        "rstats": analyze_text(reasoning),
        "cstats": analyze_text(content),
    }


def main():
    ap = argparse.ArgumentParser(description="A/B test sampling profiles on Qwen4")
    ap.add_argument("--list-spirals", action="store_true", help="List captured spiral runs and exit")
    ap.add_argument("--capture", default="", help="Replay a specific capture_id from swappo_captures.db")
    ap.add_argument("--strip-prior-thinking", action="store_true", help="When replaying --capture, strip prior reasoning_content fields")
    ap.add_argument("--model", default="qwen4", help="Model name in llama-swappo (default: qwen4)")
    ap.add_argument("--url", default=DEFAULT_URL, help="OpenAI chat completions endpoint")
    ap.add_argument("--profiles", default="baseline,qwen_pres,dry_only,combo_balanced", help="Comma-separated profile names")
    ap.add_argument("--only-task", default="", help="Run only matching synthetic task name")
    ap.add_argument("--max-tokens", type=int, default=2048, help="max_tokens per generation")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for apples-to-apples comparison")
    ap.add_argument("--out", default="/tmp/ab_samplers_results.json", help="Path to write full JSON results")
    args = ap.parse_args()

    if args.list_spirals:
        list_spirals()
        return

    profile_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for p in profile_names:
        if p not in PROFILES:
            raise SystemExit(f"Unknown profile {p!r}. Choose from: {', '.join(PROFILES)}")

    tasks = []
    if args.capture:
        req_obj = extract_req_json_from_capture(args.capture)
        msgs = req_obj.get("messages", [])
        if args.strip_prior_thinking:
            cleaned = []
            for m in msgs:
                m2 = dict(m)
                m2.pop("reasoning_content", None)
                m2.pop("reasoning", None)
                cleaned.append(m2)
            msgs = cleaned
        base_extra = {}
        if "tools" in req_obj:
            base_extra["tools"] = req_obj["tools"]
        tasks.append((f"cap_{args.capture}", msgs, base_extra))
    else:
        for name, msgs in SYNTHETIC_PROMPTS:
            if args.only_task and name != args.only_task:
                continue
            tasks.append((name, msgs, {}))

    results = []
    print(f"Endpoint : {args.url}")
    print(f"Model    : {args.model}")
    print(f"Profiles : {', '.join(profile_names)}")
    print(f"Seed     : {args.seed} | max_tokens: {args.max_tokens}\n")

    hdr = f"{'task':16s} {'profile':15s} {'fin':6s} {'out':>5s} {'hmm':>4s} {'wait':>4s} {'pk1k':>4s} {'3gr':>3s} {'r_ch':>6s} {'c_ch':>5s} {'tc':>2s} {'sec':>5s}"
    print(hdr)
    print("-" * len(hdr))

    for task_name, msgs, base_extra in tasks:
        for pname in profile_names:
            payload = {
                "model": args.model,
                "messages": msgs,
                "stream": False,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                **base_extra,
                **PROFILES[pname],
            }
            try:
                res = post_completion(args.url, payload)
            except Exception as e:
                print(f"{task_name:16s} {pname:15s} ERROR: {e}")
                continue
            rs = res["rstats"]
            fin = (res["finish_reason"] or "?")[:6]
            print(
                f"{task_name:16s} {pname:15s} {fin:6s} {res['completion_tokens']:5d} "
                f"{rs['hmm']:4d} {rs['wait']:4d} {rs['peak_1k']:4d} {rs['max_3gram']:3d} "
                f"{rs['chars']:6d} {res['cstats']['chars']:5d} {len(res['tool_calls']):2d} {res['wall_s']:5.1f}",
                flush=True,
            )
            results.append(
                {
                    "task": task_name,
                    "profile": pname,
                    "params": PROFILES[pname],
                    **res,
                }
            )

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full traces to {args.out}")


if __name__ == "__main__":
    main()
