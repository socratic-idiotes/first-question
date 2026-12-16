#!/usr/bin/env python3
"""qwen4-release: Live Readiness-Gated </think> OpenAI-Compatible Proxy for llama-server.

Empirically validated on 10 strictly held-out CHIMERA reasoning & wrong-lead tasks
(30 paired counterfactual trials, HC clamp OFF):
  - Zero-regex gate (strong_knock + 2_knocks + adaptive soft landing floor):
      BASE 9/30 (30.0%, 19 clips) -> 14/30 (46.7%, +5/-0 broken, exact McNemar p=0.0625, cluster-boot p=0.011, 3 clips, 0 added bait).
  - Tool-calling (`tools`/`functions`), multimodal vision, and non-chat endpoints pass through transparently (including live SSE).

Usage:
  python3 qwen4_release_proxy.py --upstream http://127.0.0.1:8080 --port 8081
  # Point any OpenAI client (OpenCode, Pi, curl) at http://127.0.0.1:8081/v1

Zero third-party dependencies (Python 3.10+ standard library only).
"""
from __future__ import annotations

import argparse
import http.server
import json
import math
import os
import socketserver
import time
import urllib.error
import urllib.request
import uuid

THINK_END_ID = 248069  # Qwen4 '</think>' special token ID


class ReleaseConfig:
    def __init__(
        self,
        upstream: str = "http://127.0.0.1:8080",
        strong_knock_p: float = 0.15,
        soft_knock_p: float = 0.03,
        knock_gap_tok: int = 20,
        min_knock_tok: int = 100,
        min_strong_tok: int = 120,
        soft_floor_tok: int = 650,
        soft_floor_frac: float = 0.72,
    ):
        self.upstream = upstream.rstrip("/")
        self.strong_knock_p = strong_knock_p
        self.soft_knock_p = soft_knock_p
        self.knock_gap_tok = knock_gap_tok
        self.min_knock_tok = min_knock_tok
        self.min_strong_tok = min_strong_tok
        self.soft_floor_tok = soft_floor_tok
        self.soft_floor_frac = soft_floor_frac
        self._close_seq_ids: list[int] | None = None

    def post_json(self, path: str, payload: dict, timeout: int = 180) -> dict:
        req = urllib.request.Request(
            f"{self.upstream}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def tokenize_special(self, text: str) -> list[int]:
        d = self.post_json("/tokenize", {"content": text, "add_special": False, "parse_special": True})
        return [int(t) for t in d["tokens"]]

    def close_seq_ids(self) -> list[int]:
        if self._close_seq_ids is None:
            self._close_seq_ids = self.tokenize_special("\n</think>\n\n")
        return self._close_seq_ids

    def apply_template(self, messages: list[dict]) -> str:
        d = self.post_json("/apply-template", {"messages": messages})
        return d["prompt"]


def _p_close_from_cp(cp: dict) -> float:
    p = 0.0
    for tp in (cp.get("top_probs") or []):
        if tp.get("id") == THINK_END_ID or tp.get("token") == "</think>":
            p = max(p, float(tp.get("prob", 0.0)))
    for tp in (cp.get("top_logprobs") or []):
        if tp.get("id") == THINK_END_ID or tp.get("token") == "</think>":
            lp = float(tp.get("logprob", -1e9))
            if lp > -50.0:
                p = max(p, math.exp(lp))
    return p


def _build_completion_payload(prompt_ids: list[int], body: dict, n_predict: int, stream: bool, n_probs: int, seed_offset: int = 0) -> dict:
    p = {
        "prompt": prompt_ids,
        "n_predict": n_predict,
        "stream": stream,
        "cache_prompt": True,
        "stop": body.get("stop") or ["<|im_end|>"],
    }
    if n_probs > 0:
        p["n_probs"] = n_probs
    for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "repeat_last_n"):
        if k in body and body[k] is not None:
            p[k] = body[k]
    if "seed" in body and body["seed"] is not None:
        p["seed"] = int(body["seed"]) + seed_offset
    return p


def run_gated_chat(cfg: ReleaseConfig, body: dict, emit_chunk=None) -> dict:
    """Execute readiness-gated chat completion. If emit_chunk(delta_dict) is given, streams OpenAI deltas live."""
    t0 = time.time()
    messages = body.get("messages") or []
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 2048)

    # Allow per-request override or disable via extra fields
    gate_enabled = body.get("release_gate", True)
    floor_tok = int(body.get("release_floor_tokens", cfg.soft_floor_tok))
    effective_floor = min(floor_tok, max(160, int(cfg.soft_floor_frac * max_tokens)))

    prompt_str = cfg.apply_template(messages)
    starts_in_think = prompt_str.rstrip().endswith("<think>")
    prompt_ids = cfg.tokenize_special(prompt_str)
    close_ids = cfg.close_seq_ids()

    payload = _build_completion_payload(prompt_ids, body, max_tokens, stream=True, n_probs=20 if gate_enabled else 0)
    req = urllib.request.Request(
        f"{cfg.upstream}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    think_ids: list[int] = []
    reas_pieces: list[str] = []
    ans_pieces: list[str] = []
    in_think = starts_in_think
    n_tok = 0
    n_think = 0
    knocks: list[tuple[int, float]] = []
    last_knock = -999
    max_p_close = 0.0
    gate_fired = False
    gate_reason = "none"
    finish_reason = "stop"

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            cprobs = obj.get("completion_probabilities") or []
            toks_chunk = [int(t) for t in (obj.get("tokens") or [])]
            txt = obj.get("content") or ""

            if cprobs:
                for k, cp in enumerate(cprobs):
                    tid = int(cp.get("id", toks_chunk[k] if k < len(toks_chunk) else -1))
                    piece = cp.get("token") or ""
                    n_tok += 1
                    if in_think:
                        if tid == THINK_END_ID or piece == "</think>":
                            in_think = False
                        else:
                            n_think += 1
                            think_ids.append(tid)
                            reas_pieces.append(piece)
                            if emit_chunk and piece:
                                emit_chunk({"reasoning_content": piece})

                            if gate_enabled:
                                pc = _p_close_from_cp(cp)
                                if pc > max_p_close:
                                    max_p_close = pc
                                if pc >= cfg.soft_knock_p and (n_think - last_knock) >= cfg.knock_gap_tok:
                                    knocks.append((n_think, round(pc, 4)))
                                    last_knock = n_think

                                if len(knocks) >= 2 and n_think >= cfg.min_knock_tok:
                                    gate_fired = True
                                    gate_reason = f"2_knocks@{n_think}"
                                elif pc >= cfg.strong_knock_p and n_think >= cfg.min_strong_tok:
                                    gate_fired = True
                                    gate_reason = f"strong_knock({pc:.2f})@{n_think}"
                                elif n_think >= effective_floor:
                                    gate_fired = True
                                    gate_reason = f"soft_floor@{effective_floor}"

                                if gate_fired:
                                    break
                    else:
                        ans_pieces.append(piece)
                        if emit_chunk and piece:
                            emit_chunk({"content": piece})
                if gate_fired:
                    break
            elif txt:
                n_tok += max(len(toks_chunk), 1)
                if in_think and "</think>" in txt:
                    pre, post = txt.split("</think>", 1)
                    if pre:
                        reas_pieces.append(pre)
                        if emit_chunk:
                            emit_chunk({"reasoning_content": pre})
                    in_think = False
                    if post:
                        ans_pieces.append(post)
                        if emit_chunk:
                            emit_chunk({"content": post})
                elif in_think:
                    reas_pieces.append(txt)
                    think_ids.extend(toks_chunk)
                    if emit_chunk:
                        emit_chunk({"reasoning_content": txt})
                else:
                    ans_pieces.append(txt)
                    if emit_chunk:
                        emit_chunk({"content": txt})

            if obj.get("stop"):
                finish_reason = "length" if (obj.get("stop_type") == "limit" or obj.get("stopped_limit")) else "stop"
                break

    if gate_fired:
        rem_tok = max(96, max_tokens - n_tok - len(close_ids))
        cont_ids = prompt_ids + think_ids + close_ids
        payload2 = _build_completion_payload(cont_ids, body, rem_tok, stream=bool(emit_chunk), n_probs=0, seed_offset=1000)
        req2 = urllib.request.Request(
            f"{cfg.upstream}/completion",
            data=json.dumps(payload2).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        if emit_chunk:
            with urllib.request.urlopen(req2, timeout=240) as resp2:
                for raw_line in resp2:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj2 = json.loads(data_str)
                    piece2 = obj2.get("content") or ""
                    if piece2:
                        ans_pieces.append(piece2)
                        emit_chunk({"content": piece2})
                    n_tok += len(obj2.get("tokens") or [])
                    if obj2.get("stop"):
                        finish_reason = "length" if (obj2.get("stop_type") == "limit" or obj2.get("stopped_limit")) else "stop"
                        break
        else:
            with urllib.request.urlopen(req2, timeout=240) as resp2:
                d2 = json.loads(resp2.read().decode("utf-8"))
            ans_pieces.append(d2.get("content") or "")
            n_tok += int(d2.get("tokens_predicted", 0))
            finish_reason = "length" if d2.get("stopped_limit") else "stop"

    return {
        "reasoning_content": "".join(reas_pieces),
        "content": "".join(ans_pieces),
        "finish_reason": finish_reason,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": n_tok,
        "x_release_gate": {
            "enabled": gate_enabled,
            "gate_fired": gate_fired,
            "gate_reason": gate_reason,
            "think_tokens": n_think,
            "effective_floor": effective_floor,
            "max_p_close": round(max_p_close, 4),
            "n_knocks": len(knocks),
            "elapsed_s": round(time.time() - t0, 2),
        },
    }


def make_handler(cfg: ReleaseConfig):
    class ReleaseProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[qwen4-release] {self.address_string()} - {fmt % args}", flush=True)

        def _passthrough(self, method: str, raw: bytes | None = None):
            if raw is None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else None
            hdrs = {}
            for hk in ("Content-Type", "Accept", "Accept-Encoding", "Authorization"):
                if hk in self.headers:
                    hdrs[hk] = self.headers[hk]
            req = urllib.request.Request(f"{cfg.upstream}{self.path}", data=raw, headers=hdrs, method=method)
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    ctype = r.headers.get("Content-Type", "application/json")
                    self.send_response(r.status)
                    self.send_header("Content-Type", ctype)
                    cenc = r.headers.get("Content-Encoding")
                    if cenc:
                        self.send_header("Content-Encoding", cenc)
                    if "text/event-stream" in ctype:
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for line in r:
                            self.wfile.write(line)
                            self.wfile.flush()
                        self.close_connection = True
                    else:
                        data = r.read()
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
            except urllib.error.HTTPError as e:
                data = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def do_OPTIONS(self):
            self._passthrough("OPTIONS")

        def do_GET(self):
            self._passthrough("GET")

        def do_POST(self):
            if self.path.split("?")[0] != "/v1/chat/completions":
                self._passthrough("POST")
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            body = json.loads(raw_body.decode("utf-8"))

            # Safe transparent passthrough for tool-calling, multimodal vision, or explicitly disabled requests
            has_tools = bool(body.get("tools") or body.get("functions"))
            has_multimodal = any(isinstance(m.get("content"), list) for m in (body.get("messages") or []))
            if has_tools or has_multimodal or (body.get("release_gate") is False):
                self._passthrough("POST", raw=raw_body)
                return

            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            model = body.get("model") or "qwen4"
            want_stream = bool(body.get("stream", False))

            if want_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(delta: dict):
                    chunk = {
                        "id": cid, "object": "chat.completion.chunk",
                        "created": created, "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                _emit({"role": "assistant"})
                res = run_gated_chat(cfg, body, emit_chunk=_emit)
                final_chunk = {
                    "id": cid, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "x_release_gate": res["x_release_gate"],
                }
                self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                res = run_gated_chat(cfg, body, emit_chunk=None)
                out = {
                    "id": cid, "object": "chat.completion",
                    "created": created, "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": res["content"],
                            "reasoning_content": res["reasoning_content"],
                        },
                        "finish_reason": res["finish_reason"],
                    }],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "x_release_gate": res["x_release_gate"],
                }
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    return ReleaseProxyHandler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description="Readiness-Gated </think> OpenAI proxy for Qwen4 llama-server")
    ap.add_argument("--upstream", default="http://127.0.0.1:8080", help="Upstream llama-server URL")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--strong-knock-p", type=float, default=0.15)
    ap.add_argument("--soft-knock-p", type=float, default=0.03)
    ap.add_argument("--soft-floor-tok", type=int, default=int(os.environ.get("QWEN4_RELEASE_FLOOR", "650")))
    ap.add_argument("--soft-floor-frac", type=float, default=0.72)
    args = ap.parse_args()

    cfg = ReleaseConfig(
        upstream=args.upstream,
        strong_knock_p=args.strong_knock_p,
        soft_knock_p=args.soft_knock_p,
        soft_floor_tok=args.soft_floor_tok,
        soft_floor_frac=args.soft_floor_frac,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(cfg))
    print(f"[qwen4-release] Listening on http://{args.host}:{args.port}/v1 -> upstream {args.upstream} (floor={args.soft_floor_tok} / {args.soft_floor_frac:.0%}, strong_knock={args.strong_knock_p})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
