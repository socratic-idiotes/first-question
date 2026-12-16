#!/usr/bin/env python3
"""Live End-to-End Verification of qwen4_release_proxy.py against real Qwen4 llama-server."""
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/home/anon/bonsai/tools")
sys.path.insert(0, "/home/anon/bonsai/tools/fq")
import inv_hc_frontier as fr
import spec5_layer_swap as s5
import spec5_stage3_eval as s3
import l19_vs_l23_stage2_tasks as st2

UPSTREAM_PORT = 18493
PROXY_PORT = 18494


def main():
    st2.PORT = UPSTREAM_PORT
    st2.BASE_URL = f"http://127.0.0.1:{UPSTREAM_PORT}"
    log_path = "/home/anon/bonsai/data/fq_readiness/proxy_e2e_server.log"
    print(f"[e2e] Starting real Qwen4 llama-server on :{UPSTREAM_PORT}...", flush=True)
    srv_proc, srv_log = st2.start_clean_server(s5.MODEL_IQ2, log_path)
    proxy_proc = subprocess.Popen(
        ["/usr/bin/python3", "/home/anon/bonsai/tools/qwen4_release_proxy.py",
         "--upstream", f"http://127.0.0.1:{UPSTREAM_PORT}", "--port", str(PROXY_PORT)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    time.sleep(1.5)

    try:
        # 1. Verify /v1/models passthrough
        with urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/v1/models", timeout=10) as r:
            models = json.loads(r.read().decode())
        assert models.get("data"), f"Unexpected /v1/models response: {models}"
        print(f"[e2e] 1/3 GET /v1/models passthrough OK ({len(models['data'])} model(s))", flush=True)

        # 2. Non-streaming POST /v1/chat/completions on ls_calendar_shift (known BASE clip -> should rescue!)
        cal = [t for t in fr.TASKS if t["id"] == "ls_calendar_shift"][0]
        req_body = {
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": fr.SYS_PROMPT},
                {"role": "user", "content": cal["prompt"]},
            ],
            "max_tokens": 900, "seed": 11,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
            "stream": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode())
        msg = d["choices"][0]["message"]
        gate = d["x_release_gate"]
        ok_cal, _, det_cal = s3.grade_item("fr", cal, msg)
        print(f"[e2e] 2/3 Non-stream ls_calendar_shift: passed={ok_cal} | gate={gate} | ans={msg['content'][:90]!r} | {det_cal}", flush=True)
        assert len(msg["content"]) > 0, "Empty content on non-streaming proxy response!"

        # 3. Streaming POST /v1/chat/completions on pc_rbac_deny (verify SSE reasoning_content + content + [DONE])
        rbac = [t for t in fr.TASKS if t["id"] == "pc_rbac_deny"][0]
        req_body2 = {
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": fr.SYS_PROMPT},
                {"role": "user", "content": rbac["prompt"]},
            ],
            "max_tokens": 900, "seed": 11,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
            "stream": True,
        }
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions",
            data=json.dumps(req_body2).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        reas_s, ans_s, n_chunks, seen_done, gate2 = [], [], 0, False, None
        with urllib.request.urlopen(req2, timeout=180) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    seen_done = True
                    break
                ch = json.loads(ds)
                n_chunks += 1
                delta = ch["choices"][0]["delta"]
                if "reasoning_content" in delta:
                    reas_s.append(delta["reasoning_content"])
                if "content" in delta:
                    ans_s.append(delta["content"])
                if "x_release_gate" in ch:
                    gate2 = ch["x_release_gate"]
        msg2 = {"reasoning_content": "".join(reas_s), "content": "".join(ans_s)}
        ok_rb, _, det_rb = s3.grade_item("fr", rbac, msg2)
        print(f"[e2e] 3/3 Stream pc_rbac_deny: passed={ok_rb} | chunks={n_chunks} | done={seen_done} | gate={gate2} | ans={msg2['content'][:90]!r} | {det_rb}", flush=True)
        assert seen_done and len(msg2["content"]) > 0 and ok_rb, "Streaming proxy check failed!"

        # 4. Exercise live gate_fired=True streaming continuation path (force soft_floor at 200 tok on ls_calendar_shift!)
        req_body3 = dict(req_body, stream=True, release_floor_tokens=200)
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions",
            data=json.dumps(req_body3).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        reas3, ans3, chunks3, done3, gate3 = [], [], 0, False, None
        with urllib.request.urlopen(req3, timeout=180) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    done3 = True
                    break
                ch = json.loads(ds)
                chunks3 += 1
                delta = ch["choices"][0]["delta"]
                if "reasoning_content" in delta:
                    reas3.append(delta["reasoning_content"])
                if "content" in delta:
                    ans3.append(delta["content"])
                if "x_release_gate" in ch:
                    gate3 = ch["x_release_gate"]
        ans3_txt = "".join(ans3)
        print(f"[e2e] 4/4 Stream FORCED GATE-FIRE: chunks={chunks3} | done={done3} | gate={gate3} | ans_len={len(ans3_txt)}c | ans={ans3_txt[:100]!r}", flush=True)
        assert done3 and gate3 and gate3["gate_fired"] and len(ans3_txt) > 10, "Gate-fire continuation path failed!"
        print("\n[e2e] ALL 4 LIVE END-TO-END CHECKS PASSED (including live gate_fired=True SSE continuation)!", flush=True)
    finally:
        proxy_proc.terminate()
        try:
            proxy_proc.wait(timeout=5)
        except Exception:
            proxy_proc.kill()
        s3.stop_server(srv_proc, srv_log)


if __name__ == "__main__":
    main()
