#!/usr/bin/env python3
"""Stage 2 Causal Intervention: Live 10-Task Held-Out Accuracy (L19 vs. Control L23).

Runs 5 matched arms on CHIMERA's 10 strictly held-out reasoning/logic/wrong-lead tasks
x 3 seeds [11, 22, 33] = 30 paired live runs/arm (150 runs total), with HC clamp OFF
so L22/26/30 clamping cannot confound L19 vs L23:
  1. BASE     : unmodified AD-IQ2_XS
  2. SHUF_L19 : deranged router rows on blk.19.ffn_gate_inp.weight
  3. SHUF_L23 : identical derangement on blk.23.ffn_gate_inp.weight
  4. Q4_L19   : full Q4 tensor swap on blk.19.*
  5. Q4_L23   : full Q4 tensor swap on blk.23.*
"""
import json
import os
import subprocess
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
import l19_vs_l23_stage1_probe as st1

INT_DIR = st1.INT_DIR
OUT_PATH = f"{INT_DIR}/stage2_live_tasks_results.json"
TMP_GGUF = f"{INT_DIR}/tmp_stage2_arm.gguf"
PORT = 18489
BASE_URL = f"http://127.0.0.1:{PORT}"
SEEDS = [11, 22, 33]


def build_items_3seed():
    fr_map = {t["id"]: t for t in fr.TASKS}
    wl_map = {t["id"]: t for t in wl.TASKS}
    items = []
    for tid in s3.HELDOUT_FRONTIER:
        for sd in SEEDS:
            items.append(("heldout_fr", "fr", fr_map[tid], sd, 900))
    for tid in s3.HELDOUT_WL:
        for sd in SEEDS:
            items.append(("heldout_wl", "wl", wl_map[tid], sd, 1000))
    return items


def start_clean_server(model_path: str, log_path: str):
    cmd = [
        s5.SERVER_BIN,
        "-m", model_path,
        "-ngl", "99",
        "-ncmoe", "40",
        "--moe-cache-mib", "2000",
        "--moe-cache-cpu-share", "0.75",
        "-lm", "mmap",
        "-lzm", "on",
        "-ot", r"(per_layer_token_embd\.weight|token_embd\.weight)=CPU",
        "-c", "8192",
        "-b", "1024",
        "-ub", "512",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-fa", "on",
        "-t", "8",
        "--jinja",
        "--temp", "0.6",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.0",
        "--presence-penalty", "1.5",
        "--repeat-last-n", "512",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "-np", "1",
        "--no-warmup",
        "--alias", "qwen4",
        "--host", "127.0.0.1",
        "--port", str(PORT),
    ]
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["QWEN4_HC_CLAMP"] = ""  # OFF so L22/26/30 clamp never confounds L19 vs L23!
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"llama-server exited ({proc.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, log_f
        except Exception:
            time.sleep(0.5)
    s3.stop_server(proc, log_f)
    raise RuntimeError(f"llama-server health timeout; see {log_path}")


def call_chat_local(sys_prompt: str, prompt: str, seed: int, max_tokens: int):
    payload = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "seed": seed,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_last_n": 512,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data, time.time() - t0


def main():
    t0 = time.time()
    os.makedirs(INT_DIR, exist_ok=True)
    items = build_items_3seed()
    splicer = s5.GGUFSplicer()
    t_map = {t["name"]: t for t in splicer.iq2_tensors}
    perm = st1.make_derangement(256, seed=42)

    def get_shuf_bytes(layer: int) -> bytes:
        ti = t_map[f"blk.{layer}.ffn_gate_inp.weight"]
        with open(ti["src_path"], "rb") as f:
            f.seek(ti["abs_offset"])
            arr = np.frombuffer(f.read(ti["n_bytes"]), dtype=np.float32).reshape(256, 2048).copy()
        return arr[perm, :].astype(np.float32).tobytes()

    arms = [
        ("BASE",     [], {}),
        ("SHUF_L19", [], {"blk.19.ffn_gate_inp.weight": get_shuf_bytes(19)}),
        ("SHUF_L23", [], {"blk.23.ffn_gate_inp.weight": get_shuf_bytes(23)}),
        ("Q4_L19",   splicer.select_tensors("all_layer", [19]), {}),
        ("Q4_L23",   splicer.select_tensors("all_layer", [23]), {}),
    ]

    state = json.load(open(OUT_PATH)) if os.path.exists(OUT_PATH) else {"protocol": "l19_vs_l23_stage2_v1", "arms": {}, "summaries": {}}

    for arm_name, q4_swaps, raw_ov in arms:
        if arm_name in state["arms"] and len(state["arms"][arm_name]) == len(items):
            print(f"[stage2] Skipping completed arm {arm_name}", flush=True)
            continue

        print(f"\n--- [stage2] STARTING ARM: {arm_name} ({len(items)} live runs) ---", flush=True)
        if not q4_swaps and not raw_ov:
            model_path = s5.MODEL_IQ2
        else:
            dt_sp = st1.build_patched_gguf(splicer, TMP_GGUF, q4_swap_names=q4_swaps, raw_overrides=raw_ov)
            print(f"  Built temp GGUF in {dt_sp}s", flush=True)
            model_path = TMP_GGUF

        log_path = f"{INT_DIR}/stage2_{arm_name.lower()}.log"
        proc, log_f = start_clean_server(model_path, log_path)
        arm_runs = []
        try:
            call_chat_local("Be brief.", "Reply READY.", 999, 16)
            for idx, (bucket, kind, task, seed, max_tok) in enumerate(items, 1):
                sys_p = fr.SYS_PROMPT if kind == "fr" else wl.SYS_PROMPT
                resp, dt = call_chat_local(sys_p, task["prompt"], seed, max_tok)
                ch = resp["choices"][0]
                msg = ch["message"]
                passed, hit_bait, detail = s3.grade_item(kind, task, msg)
                fin = ch.get("finish_reason")
                ctok = (resp.get("usage") or {}).get("completion_tokens", 0)
                tim = resp.get("timings") or {}
                dec_tps = float(tim.get("predicted_per_second", -1.0))
                reas = msg.get("reasoning_content") or ""
                arm_runs.append({
                    "bucket": bucket, "task_id": task["id"], "seed": seed,
                    "passed": bool(passed), "hit_bait": bool(hit_bait),
                    "clipped": (fin == "length"), "finish": fin, "detail": detail,
                    "comp_tokens": int(ctok), "decode_tok_s": round(dec_tps, 2),
                    "elapsed_s": round(dt, 2), "hes_count": len(s3.HES_RE.findall(reas)),
                })
                if idx % 10 == 0 or idx == len(items):
                    p_so_far = sum(int(r["passed"]) for r in arm_runs)
                    print(f"  [{arm_name}] {idx}/{len(items)} done | pass={p_so_far}/{idx} ({100*p_so_far/idx:.1f}%) | avg_tok={np.mean([r['comp_tokens'] for r in arm_runs]):.0f}", flush=True)
        finally:
            s3.stop_server(proc, log_f)
            if os.path.exists(TMP_GGUF):
                os.remove(TMP_GGUF)

        state["arms"][arm_name] = arm_runs
        state["summaries"][arm_name] = {
            "all": s3.summarize_bucket(arm_runs, {"heldout_fr", "heldout_wl"}),
            "fr":  s3.summarize_bucket(arm_runs, {"heldout_fr"}),
            "wl":  s3.summarize_bucket(arm_runs, {"heldout_wl"}),
        }
        with open(OUT_PATH, "w") as f:
            json.dump(state, f, indent=2)

    # Paired comparisons
    comps = {}
    for a, b in [
        ("SHUF_L19", "BASE"),
        ("SHUF_L23", "BASE"),
        ("SHUF_L19", "SHUF_L23"),
        ("Q4_L19",   "BASE"),
        ("Q4_L23",   "BASE"),
        ("Q4_L19",   "Q4_L23"),
    ]:
        comps[f"{a}_vs_{b}"] = s3.task_cluster_paired_boot(state["arms"][a], state["arms"][b])
    state["comparisons"] = comps
    state["total_elapsed_s"] = round(time.time() - t0, 2)
    with open(OUT_PATH, "w") as f:
        json.dump(state, f, indent=2)

    print("\n================ STAGE 2 LIVE TASK ACCURACY SUMMARY ================")
    for aname in ("BASE", "SHUF_L19", "SHUF_L23", "Q4_L19", "Q4_L23"):
        sm = state["summaries"][aname]["all"]
        print(f"  {aname:10s}: pass={sm['pass']:2d}/{sm['n']} ({100*sm['pass']/sm['n']:5.1f}%) | clip={sm['clip']:2d} | bait={sm['bait']:2d} | avg_tok={sm['avg_tok']:5.1f} | hes={sm['hes']:3d}")
    print("\n================ PAIRED COMPARISONS (TASK-CLUSTERED BOOTSTRAP + MCNEMAR) ================")
    for k, v in comps.items():
        print(f"  {k:22s}: delta={v['delta_pp']:+6.2f} pp CI={v['ci95_pp']} (p_boot={v['p_cluster_boot']}, p_mcn={v['p_mcnemar']}, +{v['rescued']}/-{v['broken']})")
    print(f"\n[stage2] Complete in {state['total_elapsed_s']}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
