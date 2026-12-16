#!/usr/bin/env python3
"""Live Readiness-Gated </think> Release Evaluation (10 Strictly Held-Out CHIMERA Tasks).

Exact Counterfactual Prefix-Branching Protocol:
  1. Runs unmodified BASE once per (task, seed) [30 paired trials: 5 Frontier + 5 Planted-Wrong-Lead x 3 seeds]
     via llama-server's native /apply-template + /tokenize (parse_special=True) + /completion (n_probs=20).
  2. Records the exact <think> token IDs, decoded pieces, and pre-sampling P('</think>' | t) at every step.
  3. Evaluates 4 pre-registered release gates causally on the EXACT same pre-gate thinking trajectory:
       - If the gate does NOT fire before BASE naturally emits </think>, the arm is mathematically identical to BASE
         (zero RNG/KV-cache drift confound!).
       - If the gate DOES fire at step t_gate, branches directly from prompt_ids + think_ids[:t_gate] + close_seq_ids
         with strict remaining budget (max_tokens - t_gate - len(close_seq_ids)), never exceeding BASE's token cap.

5 pre-registered arms (HC clamp OFF):
  1. BASE              : Unmodified Qwen4 IQ2_XS
  2. LOGIT_KNOCK_GATE  : Pure model-native gate (ZERO regex) — fires on 2 knocks (p>=0.03, >=20 tok apart, t>=100)
                         OR 1 strong knock (p>=0.15, t>=120).
  3. STRICT_KNOCK_GATE : Pure model-native conservative gate (ZERO regex) — fires on 2 knocks (p>=0.10, >=20 tok apart,
                         t>=150) OR 1 strong knock (p>=0.30, t>=150).
  4. READINESS_GATE    : LOGIT_KNOCK_GATE OR post-conclusion ritual re-check (t>=250) OR soft floor at 650 think tok.
  5. BLIND_650_CTRL    : Dumb fixed-budget control — blindly closes </think> at 650 think tokens.
"""
import json
import math
import os
import re
import sys
import time
import urllib.request
import numpy as np

sys.path.insert(0, "/home/anon/bonsai/tools")
sys.path.insert(0, "/home/anon/bonsai/tools/fq")
import inv_hc_frontier as fr
import eval_wrong_lead as wl
import spec5_layer_swap as s5
import spec5_stage3_eval as s3
import l19_vs_l23_stage2_tasks as st2

OUT_DIR = "/home/anon/bonsai/data/fq_readiness"
OUT_PATH = f"{OUT_DIR}/live_release_results.json"
TRACES_PATH = f"{OUT_DIR}/base_traces_30.json"
PORT = 18491
BASE_URL = f"http://127.0.0.1:{PORT}"
THINK_END_ID = 248069  # '</think>'

CONCL_RE = re.compile(r"(FINAL:|Final answer|So the answer|Therefore[,\s]|Total\s*[:=]?\s*\d+|Thus[,\s])", re.I)
RECHECK_RE = re.compile(r"\b(Wait|Let me verify|Let's verify|Let me double|Let's double|Check again|Hold on|Actually, let)\b", re.I)


def http_post_json(path: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def apply_template(sys_p: str, user_p: str) -> str:
    d = http_post_json("/apply-template", {
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_p},
        ]
    })
    prompt = d["prompt"]
    if not prompt.rstrip().endswith("<think>"):
        prompt = prompt + "<think>\n"
    return prompt


def tokenize_special(text: str) -> list:
    d = http_post_json("/tokenize", {
        "content": text,
        "add_special": False,
        "parse_special": True,
    })
    return [int(t) for t in d["tokens"]]


def p_close_from_cp(cp: dict) -> float:
    p_close = 0.0
    for tp in (cp.get("top_probs") or []):
        if tp.get("id") == THINK_END_ID or tp.get("token") == "</think>":
            p_close = max(p_close, float(tp.get("prob", 0.0)))
    for tp in (cp.get("top_logprobs") or []):
        if tp.get("id") == THINK_END_ID or tp.get("token") == "</think>":
            lp = float(tp.get("logprob", -1e9))
            if lp > -50.0:
                p_close = max(p_close, math.exp(lp))
    return p_close


def run_base_stream(prompt_ids: list, seed: int, max_tokens: int) -> dict:
    """Run unmodified BASE via native /completion and record exact per-token <think> IDs, pieces, and p_close."""
    payload = {
        "prompt": prompt_ids,
        "n_predict": max_tokens,
        "seed": seed,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_last_n": 512,
        "stop": ["<|im_end|>"],
        "stream": True,
        "n_probs": 20,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    think_ids = []
    think_pieces = []
    think_p_close = []
    ans_pieces = []
    in_think = True
    n_tok = 0
    stop_type = "stop"

    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)

            txt = obj.get("content") or ""
            toks_chunk = [int(t) for t in (obj.get("tokens") or [])]
            cprobs = obj.get("completion_probabilities") or []

            if cprobs:
                # Per-token exact tracking (works cleanly even under MTP multi-token chunks!)
                for k, cp in enumerate(cprobs):
                    tid = int(cp.get("id", toks_chunk[k] if k < len(toks_chunk) else -1))
                    piece = cp.get("token") or ""
                    n_tok += 1
                    if in_think:
                        if tid == THINK_END_ID or piece == "</think>":
                            in_think = False
                        else:
                            think_ids.append(tid)
                            think_pieces.append(piece)
                            think_p_close.append(round(p_close_from_cp(cp), 5))
                    else:
                        ans_pieces.append(piece)
            elif toks_chunk or txt:
                # Fallback if a final chunk omits cprobs
                n_tok += max(len(toks_chunk), 1)
                if in_think:
                    if THINK_END_ID in toks_chunk or "</think>" in txt:
                        in_think = False
                        if "</think>" in txt:
                            pre, post = txt.split("</think>", 1)
                            if post:
                                ans_pieces.append(post)
                    else:
                        for tid in toks_chunk:
                            think_ids.append(tid)
                            think_pieces.append("")
                            think_p_close.append(0.0)
                        if think_pieces:
                            think_pieces[-1] = txt
                else:
                    ans_pieces.append(txt)

            if obj.get("stop"):
                stop_type = obj.get("stop_type") or ("limit" if obj.get("stopped_limit") else "stop")
                break

    finish_reason = "length" if stop_type == "limit" else "stop"
    return {
        "think_ids": think_ids,
        "think_pieces": think_pieces,
        "think_p_close": think_p_close,
        "reasoning_content": "".join(think_pieces),
        "content": "".join(ans_pieces),
        "finish_reason": finish_reason,
        "comp_tokens": int(n_tok),
        "think_tokens": len(think_ids),
        "closed_naturally": (not in_think),
        "elapsed_s": round(time.time() - t0, 2),
    }


def evaluate_gate_policy(arm: str, think_pieces: list, think_p_close: list):
    """Causally replay the exact <think> stream to find the first step t_gate (1-indexed count of kept tokens) where arm fires."""
    n = len(think_p_close)
    knocks_03 = []
    last_k03 = -999
    knocks_10 = []
    last_k10 = -999
    had_concl = False
    concl_t = -1

    for idx in range(n):
        t = idx + 1
        p = think_p_close[idx]

        if p >= 0.03 and (t - last_k03) >= 20:
            knocks_03.append((t, p))
            last_k03 = t
        if p >= 0.10 and (t - last_k10) >= 20:
            knocks_10.append((t, p))
            last_k10 = t

        if arm == "READINESS_GATE":
            tail18 = "".join(think_pieces[max(0, idx - 17): idx + 1])
            if (not had_concl) and t >= 80 and CONCL_RE.search(tail18):
                had_concl = True
                concl_t = t

        if arm == "LOGIT_KNOCK_GATE":
            if len(knocks_03) >= 2 and t >= 100:
                return t, f"2_knocks@{t}"
            if p >= 0.15 and t >= 120:
                return t, f"strong_knock({p:.2f})@{t}"
        elif arm == "STRICT_KNOCK_GATE":
            if len(knocks_10) >= 2 and t >= 150:
                return t, f"2_strict_knocks@{t}"
            if p >= 0.30 and t >= 150:
                return t, f"very_strong_knock({p:.2f})@{t}"
        elif arm == "READINESS_GATE":
            if len(knocks_03) >= 2 and t >= 100:
                return t, f"2_knocks@{t}"
            if p >= 0.15 and t >= 120:
                return t, f"strong_knock({p:.2f})@{t}"
            tail6 = "".join(think_pieces[max(0, idx - 5): idx + 1])
            if had_concl and t >= max(250, concl_t + 12) and RECHECK_RE.search(tail6):
                return t, f"post_concl_recheck@{t}"
            if t >= 650:
                return t, "soft_floor@650"
        elif arm == "BLIND_650_CTRL":
            if t >= 650:
                return t, "blind_650"

    return None, "none"


def run_post_gate_continuation(prompt_ids: list, think_ids_prefix: list, close_seq_ids: list, seed: int, rem_tok: int) -> dict:
    """Close </think> cleanly at t_gate and generate the final answer within the remaining token budget."""
    t0 = time.time()
    cont_ids = prompt_ids + think_ids_prefix + close_seq_ids
    payload = {
        "prompt": cont_ids,
        "n_predict": rem_tok,
        "seed": seed + 1000,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_last_n": 512,
        "stop": ["<|im_end|>"],
        "stream": False,
        "cache_prompt": True,
    }
    d = http_post_json("/completion", payload, timeout=120)
    return {
        "content": d.get("content") or "",
        "finish_reason": "length" if d.get("stopped_limit") else "stop",
        "ans_tokens": int(d.get("tokens_predicted", 0)),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    items = st2.build_items_3seed()
    gate_arms = ["LOGIT_KNOCK_GATE", "STRICT_KNOCK_GATE", "READINESS_GATE", "BLIND_650_CTRL"]
    all_arms = ["BASE"] + gate_arms

    st2.PORT = PORT
    st2.BASE_URL = BASE_URL
    log_path = f"{OUT_DIR}/live_release_server.log"
    print(f"[release] Starting clean BASE llama-server on :{PORT} (HC clamp OFF)...", flush=True)
    proc, log_f = st2.start_clean_server(s5.MODEL_IQ2, log_path)

    try:
        close_seq_ids = tokenize_special("\n</think>\n\n")
        print(f"[release] close_seq_ids('\\n</think>\\n\\n') = {close_seq_ids}", flush=True)

        # Pre-tokenize all 10 unique task prompts once via /apply-template + /tokenize
        prompt_cache = {}
        for _, kind, task, _, _ in items:
            if task["id"] not in prompt_cache:
                sys_p = fr.SYS_PROMPT if kind == "fr" else wl.SYS_PROMPT
                prompt_cache[task["id"]] = tokenize_special(apply_template(sys_p, task["prompt"]))

        # Stage 1: Run unmodified BASE on all 30 paired trials (saving full traces & p_close time series!)
        print(f"\n=== STAGE 1: BASE ({len(items)} paired trials, exact per-token p_close trace) ===", flush=True)
        base_traces = []
        base_runs = []
        for idx, (bucket, kind, task, seed, max_tok) in enumerate(items, 1):
            prompt_ids = prompt_cache[task["id"]]
            tr = run_base_stream(prompt_ids, seed, max_tok)
            msg = {"content": tr["content"], "reasoning_content": tr["reasoning_content"]}
            passed, hit_bait, detail = s3.grade_item(kind, task, msg)
            p_arr = tr["think_p_close"]
            knocks_03 = [(i + 1, p) for i, p in enumerate(p_arr) if p >= 0.03]
            max_p = max(p_arr) if p_arr else 0.0

            rec = {
                "bucket": bucket, "task_id": task["id"], "seed": seed,
                "passed": bool(passed), "hit_bait": bool(hit_bait),
                "clipped": (tr["finish_reason"] == "length"),
                "closed_naturally": tr["closed_naturally"],
                "finish": tr["finish_reason"], "detail": detail,
                "comp_tokens": tr["comp_tokens"], "think_tokens": tr["think_tokens"],
                "gate_fired": False, "gate_reason": "none",
                "n_knocks_raw": len(knocks_03), "max_p_close": round(float(max_p), 4),
                "elapsed_s": tr["elapsed_s"],
                "hes_count": len(s3.HES_RE.findall(tr["reasoning_content"])),
            }
            base_runs.append(rec)
            base_traces.append({
                "idx": idx - 1, "bucket": bucket, "kind": kind, "task_id": task["id"],
                "seed": seed, "max_tok": max_tok,
                "think_ids": tr["think_ids"], "think_pieces": tr["think_pieces"],
                "think_p_close": tr["think_p_close"],
                "base_rec": rec,
            })
            tag = "PASS" if passed else ("CLIP" if rec["clipped"] else ("BAIT" if hit_bait else "FAIL"))
            print(f"  [BASE {idx:2d}/30] {task['id']:22s} s{seed} | {tag:4s} | think={tr['think_tokens']:4d} tot={tr['comp_tokens']:4d} | max_p={max_p:.3f} (k03={len(knocks_03):2d}) | {tr['elapsed_s']:5.1f}s", flush=True)

        with open(TRACES_PATH, "w") as f:
            json.dump(base_traces, f)

        # Stage 2: Exact counterfactual prefix-branching for each pre-registered gate arm!
        # Cache continuations by (trial_idx, t_gate) so if two arms fire at the exact same token, they share the exact same continuation!
        cont_cache = {}
        arms_data = {"BASE": base_runs}

        for arm in gate_arms:
            print(f"\n=== STAGE 2: COUNTERFACTUAL ARM {arm} ===", flush=True)
            arm_runs = []
            for idx, (bucket, kind, task, seed, max_tok) in enumerate(items):
                bt = base_traces[idx]
                t_gate, reason = evaluate_gate_policy(arm, bt["think_pieces"], bt["think_p_close"])
                if t_gate is None:
                    # Gate never fired before BASE closed -> exact counterfactual identity!
                    arm_runs.append(dict(bt["base_rec"]))
                else:
                    cache_key = (idx, t_gate)
                    if cache_key not in cont_cache:
                        rem_tok = max(64, max_tok - t_gate - len(close_seq_ids))
                        cont_cache[cache_key] = run_post_gate_continuation(
                            prompt_cache[task["id"]], bt["think_ids"][:t_gate], close_seq_ids, seed, rem_tok
                        )
                    c = cont_cache[cache_key]
                    reas_sub = "".join(bt["think_pieces"][:t_gate])
                    msg = {"content": c["content"], "reasoning_content": reas_sub}
                    passed, hit_bait, detail = s3.grade_item(kind, task, msg)
                    rec = {
                        "bucket": bucket, "task_id": task["id"], "seed": seed,
                        "passed": bool(passed), "hit_bait": bool(hit_bait),
                        "clipped": (c["finish_reason"] == "length"),
                        "closed_naturally": False,
                        "finish": c["finish_reason"], "detail": detail,
                        "comp_tokens": int(t_gate + len(close_seq_ids) + c["ans_tokens"]),
                        "think_tokens": int(t_gate),
                        "gate_fired": True, "gate_reason": reason,
                        "n_knocks_raw": bt["base_rec"]["n_knocks_raw"],
                        "max_p_close": bt["base_rec"]["max_p_close"],
                        "elapsed_s": c["elapsed_s"],
                        "hes_count": len(s3.HES_RE.findall(reas_sub)),
                    }
                    arm_runs.append(rec)
                    b_ok = bt["base_rec"]["passed"]
                    delta_tag = "RESCUED!" if (passed and not b_ok) else ("BROKEN!" if (b_ok and not passed) else ("kept-ok" if passed else "still-fail"))
                    print(f"  [{arm:17s}] {task['id']:22s} s{seed} | {reason:26s} | {delta_tag:10s} | tot={rec['comp_tokens']:4d} (base={bt['base_rec']['comp_tokens']:4d}) | {detail[:45]}", flush=True)
            arms_data[arm] = arm_runs

    finally:
        s3.stop_server(proc, log_f)

    # Summarize & paired statistics
    summaries = {}
    for arm in all_arms:
        runs = arms_data[arm]
        summaries[arm] = {
            "all": s3.summarize_bucket(runs, {"heldout_fr", "heldout_wl"}),
            "fr":  s3.summarize_bucket(runs, {"heldout_fr"}),
            "wl":  s3.summarize_bucket(runs, {"heldout_wl"}),
            "n_gated": sum(int(r["gate_fired"]) for r in runs),
            "avg_think_tok": round(float(np.mean([r["think_tokens"] for r in runs])), 1),
        }

    comps = {}
    for a, b in [
        ("LOGIT_KNOCK_GATE",  "BASE"),
        ("STRICT_KNOCK_GATE", "BASE"),
        ("READINESS_GATE",    "BASE"),
        ("BLIND_650_CTRL",    "BASE"),
        ("LOGIT_KNOCK_GATE",  "BLIND_650_CTRL"),
        ("STRICT_KNOCK_GATE", "BLIND_650_CTRL"),
        ("READINESS_GATE",    "BLIND_650_CTRL"),
    ]:
        comps[f"{a}_vs_{b}"] = s3.task_cluster_paired_boot(arms_data[a], arms_data[b])

    out = {
        "protocol": "readiness_release_v3_counterfactual",
        "arms": arms_data,
        "summaries": summaries,
        "comparisons": comps,
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print("\n================ LIVE READINESS-GATED RELEASE RESULTS (30 PAIRED TRIALS/ARM) ================")
    for a in all_arms:
        sm = summaries[a]
        sa, sf, sw = sm["all"], sm["fr"], sm["wl"]
        print(f"  {a:18s}: ALL={sa['pass']:2d}/30 ({100*sa['pass']/30:5.1f}%) | FR={sf['pass']:2d}/15 | WL={sw['pass']:2d}/15 (bait={sw['bait']:2d}) | clip={sa['clip']:2d} | gated={sm['n_gated']:2d} | avg_tok={sa['avg_tok']:5.1f} (think={sm['avg_think_tok']:5.1f})")
    print("\n================ PAIRED COMPARISONS (TASK-CLUSTERED BOOTSTRAP + MCNEMAR) ================")
    for k, v in comps.items():
        print(f"  {k:36s}: delta={v['delta_pp']:+6.2f} pp CI={v['ci95_pp']} (p_boot={v['p_cluster_boot']}, p_mcn={v['p_mcnemar']}, +{v['rescued']}/-{v['broken']})")
    print(f"\n[release] Complete in {out['total_elapsed_s']}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
