#!/usr/bin/env python3
"""First Question (v0.1) — Observational Capture & Swappo Importer.

Subcommands:
  list-swappo  List candidate unselfconscious sessions in swappo_captures.db
  from-swappo  Export one swappo capture into an immutable session bundle + probe_input.json
  live         Run a zero-perturbation interactive chat session with blind /mark bookmarks
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request

BONSAI = "/home/anon/bonsai"
ACT_DB = f"{BONSAI}/data/swappo.db"
CAP_DB = f"{BONSAI}/data/swappo_captures.db"


def decode_swappo_sse(resp_bytes: bytes):
    """Extract ordered reasoning_content and content text from OpenAI SSE or JSON body."""
    text = resp_bytes.decode("utf-8", "replace")
    reasoning_parts = []
    content_parts = []
    finish_reason = None
    usage = None

    if "data:" in text:
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    else:
        try:
            obj = json.loads(text)
            usage = obj.get("usage")
            for ch in obj.get("choices", []):
                msg = ch.get("message") or {}
                if msg.get("reasoning_content"):
                    reasoning_parts.append(msg["reasoning_content"])
                if msg.get("content"):
                    content_parts.append(msg["content"])
                finish_reason = ch.get("finish_reason")
        except Exception:
            pass

    return "".join(reasoning_parts), "".join(content_parts), finish_reason, usage


def cmd_list_swappo(args):
    import cbor2
    import zstandard

    c_act = sqlite3.connect(ACT_DB)
    c_cap = sqlite3.connect(CAP_DB)
    dctx = zstandard.ZstdDecompressor()
    act = {
        r[0]: r[1:]
        for r in c_act.execute(
            "SELECT capture_id, model_id, input_tokens, output_tokens, duration_ms, ts_created "
            "FROM activity WHERE capture_id != ''"
        )
    }

    rows = []
    for cid, blob in c_cap.execute("SELECT id, data FROM captures ORDER BY ts_created DESC"):
        if cid not in act:
            continue
        mid, itok, otok, dms, ts = act[cid]
        if not str(mid).startswith("qwen4"):
            continue
        obj = cbor2.loads(dctx.decompress(blob))
        req = json.loads(obj["req_body"]) if obj.get("req_body") else {}
        has_tools = bool(req.get("tools"))
        if args.no_tools and has_tools:
            continue
        rtxt, ctxt, _, _ = decode_swappo_sse(obj.get("resp_body") or b"")
        if len(rtxt) + len(ctxt) < args.min_chars:
            continue
        msgs = req.get("messages", [])
        snippet = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                ct = m.get("content", "")
                if isinstance(ct, list):
                    ct = " ".join(p.get("text", "") for p in ct if isinstance(p, dict))
                snippet = ct[:72].replace("\n", " ")
                break
        rows.append((cid, mid, len(msgs), itok, otok, len(rtxt), len(ctxt), has_tools, snippet))

    print(f"Matched {len(rows)} qwen4 captures (showing top {args.limit}):")
    for r in rows[: args.limit]:
        cid, mid, nm, itok, otok, lr, lc, ht, sn = r
        tflag = "T" if ht else "-"
        print(f"  {cid} | {mid:12s} | msgs={nm:3d} {tflag} | in={itok:6d} out={otok:5d} | think={lr:5d}c reply={lc:5d}c | {sn!r}")


def build_chatml_with_segments(messages, reasoning_text, reply_text):
    """Render standard Qwen ChatML text while recording exact char-level segment boundaries."""
    parts = []
    segments = []
    cursor = 0

    def append_seg(text, turn_id, role, seg_type):
        nonlocal cursor
        if not text:
            return
        start = cursor
        parts.append(text)
        cursor += len(text)
        segments.append({
            "turn_id": turn_id,
            "role": role,
            "segment_type": seg_type,
            "char_start": start,
            "char_end": cursor,
        })

    turn_id = 0
    for msg in messages:
        role = msg.get("role", "user")
        ct = msg.get("content", "")
        if isinstance(ct, list):
            ct = "\n".join(p.get("text", "") for p in ct if isinstance(p, dict))
        if not isinstance(ct, str):
            ct = json.dumps(ct)

        seg_type = "user"
        if role == "system":
            seg_type = "system"
        elif role == "assistant":
            seg_type = "reply"
        elif role == "tool":
            seg_type = "tool"

        append_seg(f"<|im_start|>{role}\n", turn_id, role, "meta")
        append_seg(ct, turn_id, role, seg_type)
        append_seg("<|im_end|>\n", turn_id, role, "meta")
        turn_id += 1

    # Generated assistant turn
    append_seg("<|im_start|>assistant\n", turn_id, "assistant", "meta")
    gen_char_start = cursor
    if reasoning_text:
        append_seg("<think>\n", turn_id, "assistant", "meta")
        append_seg(reasoning_text, turn_id, "assistant", "think")
        append_seg("\n</think>\n\n", turn_id, "assistant", "meta")
    if reply_text:
        append_seg(reply_text, turn_id, "assistant", "reply")
    append_seg("<|im_end|>\n", turn_id, "assistant", "meta")

    return "".join(parts), segments, gen_char_start


def cmd_from_swappo(args):
    import cbor2
    import zstandard

    c_act = sqlite3.connect(ACT_DB)
    c_cap = sqlite3.connect(CAP_DB)
    dctx = zstandard.ZstdDecompressor()

    row = c_cap.execute("SELECT ts_created, data FROM captures WHERE id=?", (args.capture_id,)).fetchone()
    if not row:
        sys.exit(f"Capture ID not found: {args.capture_id}")
    ts_created, blob = row
    act_row = c_act.execute(
        "SELECT model_id, input_tokens, output_tokens, duration_ms, prompt_per_second, tokens_per_second "
        "FROM activity WHERE capture_id=?",
        (args.capture_id,),
    ).fetchone()

    obj = cbor2.loads(dctx.decompress(blob))
    req = json.loads(obj["req_body"])
    rtxt, ctxt, finish_reason, usage = decode_swappo_sse(obj.get("resp_body") or b"")

    messages = req.get("messages", [])
    # Optionally trim very long prompt messages to keep total length tractable while keeping full generation
    if args.max_prompt_chars > 0:
        trimmed = []
        rem = args.max_prompt_chars
        for m in reversed(messages):
            ct = m.get("content", "")
            if isinstance(ct, list):
                ct = "\n".join(p.get("text", "") for p in ct if isinstance(p, dict))
            if len(ct) > rem and trimmed:
                break
            if len(ct) > rem:
                ct = ct[-rem:]
            trimmed.append({**m, "content": ct})
            rem -= len(ct)
            if rem <= 0:
                break
        messages = list(reversed(trimmed))

    full_text, segments, gen_char_start = build_chatml_with_segments(messages, rtxt, ctxt)

    os.makedirs(args.out_dir, exist_ok=True)
    sid = args.session_id or f"swappo_{args.capture_id}"

    manifest = {
        "session_id": sid,
        "source": "swappo_captures.db",
        "capture_id": args.capture_id,
        "ts_created": ts_created,
        "model_id": act_row[0] if act_row else "unknown",
        "activity_stats": {
            "input_tokens": act_row[1] if act_row else None,
            "output_tokens": act_row[2] if act_row else None,
            "duration_ms": act_row[3] if act_row else None,
            "prompt_tok_s": act_row[4] if act_row else None,
            "decode_tok_s": act_row[5] if act_row else None,
        },
        "finish_reason": finish_reason,
        "usage": usage,
        "reasoning_chars": len(rtxt),
        "reply_chars": len(ctxt),
        "full_text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "gen_char_start": gen_char_start,
        "capture_all_tokens": bool(args.capture_all),
        "hc_clamp_note": "Offline replay probe records exact QWEN4_HC_CLAMP env state in probe meta.json",
    }

    with open(f"{args.out_dir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    with open(f"{args.out_dir}/segments.json", "w") as f:
        json.dump(segments, f, indent=2)
    with open(f"{args.out_dir}/full_text.txt", "w") as f:
        f.write(full_text)
    # Probe input (if capture_all is false, we capture from 0 if short, or let extract map gen_char_start)
    probe_item = {
        "id": sid,
        "text": full_text,
        "parse_special": True,
        "capture_start": 0,
    }
    if args.capture_end is not None:
        probe_item["capture_end"] = args.capture_end
    with open(f"{args.out_dir}/probe_input.json", "w") as f:
        json.dump(probe_item, f, indent=2)

    print(f"[from-swappo] Exported {sid} -> {args.out_dir}")
    print(f"  total_chars={len(full_text)} (prompt={gen_char_start}, think={len(rtxt)}, reply={len(ctxt)})")
    print(f"  segments={len(segments)} | ready for qwen4-route-probe --probe-in {args.out_dir}/probe_input.json")


def cmd_live(args):
    """Zero-perturbation interactive chat capture with blind /mark bookmarks."""
    os.makedirs(args.out_dir, exist_ok=True)
    sid = args.session_id or f"live_{time.strftime('%Y%m%d_%H%M%S')}"
    url = args.url.rstrip("/") + "/v1/chat/completions"

    messages = []
    session_log = open(f"{args.out_dir}/session.jsonl", "a")
    bookmark_log = open(f"{args.out_dir}/bookmarks.jsonl", "a")

    print(f"[fq live] Session '{sid}' -> {args.out_dir}")
    print("  Commands: /mark [note] (blind timestamp bookmark), /quit (save & exit)")
    print("  Zero behavioral system prompt; raw SSE + timings + top-20 logprobs recorded.\n")

    turn_id = 0
    try:
        while True:
            try:
                user_in = input("you> ").strip()
            except EOFError:
                break
            if not user_in:
                continue
            if user_in == "/quit":
                break
            if user_in.startswith("/mark"):
                note = user_in[5:].strip()
                bm = {
                    "ts_wall": time.time(),
                    "ts_mono_ms": time.monotonic() * 1000.0,
                    "after_turn_id": turn_id,
                    "note": note,
                }
                bookmark_log.write(json.dumps(bm) + "\n")
                bookmark_log.flush()
                print(f"  [blind bookmark recorded after turn {turn_id}]")
                continue

            messages.append({"role": "user", "content": user_in})
            t_req_wall = time.time()
            t_req_mono = time.monotonic() * 1000.0

            payload = {
                "model": args.model,
                "messages": messages,
                "stream": True,
                "logprobs": True,
                "top_logprobs": 20,
                "timings_per_token": True,
                "return_tokens": True,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )

            chunks = []
            r_parts = []
            c_parts = []
            in_think_print = False
            sys.stdout.write("model> ")
            sys.stdout.flush()

            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_s = line[5:].strip()
                    if not data_s or data_s == "[DONE]":
                        continue
                    t_chunk_ms = time.monotonic() * 1000.0 - t_req_mono
                    obj = json.loads(data_s)
                    chunks.append({"dt_ms": round(t_chunk_ms, 2), "chunk": obj})
                    for ch in obj.get("choices", []):
                        delta = ch.get("delta") or {}
                        rc = delta.get("reasoning_content")
                        ct = delta.get("content")
                        if rc:
                            if not in_think_print:
                                sys.stdout.write("\n[think] ")
                                in_think_print = True
                            r_parts.append(rc)
                            sys.stdout.write(rc)
                            sys.stdout.flush()
                        if ct:
                            if in_think_print:
                                sys.stdout.write("\n[/think]\n")
                                in_think_print = False
                            c_parts.append(ct)
                            sys.stdout.write(ct)
                            sys.stdout.flush()
            sys.stdout.write("\n\n")
            sys.stdout.flush()

            reply_text = "".join(c_parts)
            think_text = "".join(r_parts)
            messages.append({"role": "assistant", "content": reply_text, "_reasoning": think_text})

            rec = {
                "turn_id": turn_id,
                "ts_wall": t_req_wall,
                "user": user_in,
                "reasoning": think_text,
                "reply": reply_text,
                "n_chunks": len(chunks),
                "chunks": chunks,
            }
            session_log.write(json.dumps(rec) + "\n")
            session_log.flush()
            turn_id += 1
    finally:
        session_log.close()
        bookmark_log.close()

    # Build unified ChatML + segments for offline replay
    parts = []
    segments = []
    cursor = 0

    def add_seg(text, tid, role, stype):
        nonlocal cursor
        if not text:
            return
        s = cursor
        parts.append(text)
        cursor += len(text)
        segments.append({
            "turn_id": tid, "role": role, "segment_type": stype,
            "char_start": s, "char_end": cursor,
        })

    tid = 0
    for m in messages:
        role = m["role"]
        add_seg(f"<|im_start|>{role}\n", tid, role, "meta")
        if role == "assistant":
            rt = m.get("_reasoning", "")
            if rt:
                add_seg("<think>\n", tid, role, "meta")
                add_seg(rt, tid, role, "think")
                add_seg("\n</think>\n\n", tid, role, "meta")
            add_seg(m.get("content", ""), tid, role, "reply")
        else:
            add_seg(m.get("content", ""), tid, role, "user")
        add_seg("<|im_end|>\n", tid, role, "meta")
        tid += 1

    full_text = "".join(parts)
    manifest = {
        "session_id": sid,
        "source": "fq_live",
        "url": args.url,
        "model": args.model,
        "ts_finished": time.time(),
        "n_turns": turn_id,
        "full_text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
    }
    with open(f"{args.out_dir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    with open(f"{args.out_dir}/segments.json", "w") as f:
        json.dump(segments, f, indent=2)
    with open(f"{args.out_dir}/full_text.txt", "w") as f:
        f.write(full_text)
    with open(f"{args.out_dir}/probe_input.json", "w") as f:
        json.dump({"id": sid, "text": full_text, "parse_special": True, "capture_start": 0}, f, indent=2)
    print(f"[fq live] Saved {turn_id} turns ({len(full_text)} chars) -> {args.out_dir}")


def cmd_from_transcript(args):
    """Import an annotated @@ Section / U: / A: transcript into an immutable session bundle."""
    with open(args.transcript, encoding="utf-8") as f:
        raw_text = f.read()

    turns = []
    cur_section = "Opening"
    cur_role = None
    cur_buf = []

    def flush():
        nonlocal cur_role, cur_buf
        if cur_role is not None:
            body = "\n".join(cur_buf).strip()
            if body:
                turns.append({
                    "section": cur_section,
                    "role": cur_role,
                    "label": f"{cur_section} ({'U' if cur_role == 'user' else 'A'})",
                    "content": body,
                })
        cur_role = None
        cur_buf = []

    for line in raw_text.splitlines():
        if line.startswith("@@"):
            flush()
            cur_section = line[2:].strip() or cur_section
        elif line.startswith("U:"):
            flush()
            cur_role = "user"
            cur_buf = [line[2:].strip()]
        elif line.startswith("A:"):
            flush()
            cur_role = "assistant"
            cur_buf = [line[2:].strip()]
        else:
            if cur_role is not None:
                cur_buf.append(line)
    flush()

    parts = []
    segments = []
    cursor = 0

    def append_seg(text, tid, role, seg_type, label):
        nonlocal cursor
        if not text:
            return
        start = cursor
        parts.append(text)
        cursor += len(text)
        segments.append({
            "turn_id": tid,
            "role": role,
            "segment_type": seg_type,
            "label": label,
            "char_start": start,
            "char_end": cursor,
        })

    for tid, t in enumerate(turns):
        role = t["role"]
        seg_type = "user" if role == "user" else "reply"
        label = t["label"]
        append_seg(f"<|im_start|>{role}\n", tid, role, "meta", label)
        append_seg(t["content"], tid, role, seg_type, label)
        append_seg("<|im_end|>\n", tid, role, "meta", label)

    full_text = "".join(parts)
    os.makedirs(args.out_dir, exist_ok=True)
    sid = args.session_id or os.path.splitext(os.path.basename(args.transcript))[0]

    manifest = {
        "session_id": sid,
        "source": f"transcript:{os.path.basename(args.transcript)}",
        "n_turns": len(turns),
        "n_user_turns": sum(1 for t in turns if t["role"] == "user"),
        "n_assistant_turns": sum(1 for t in turns if t["role"] == "assistant"),
        "full_text_chars": len(full_text),
        "full_text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "provenance_note": (
            "Natural multi-turn conversation imported from transcript; teacher-forced through "
            "Qwen4-35B-A3B (cross-model observational replay, zero intervention)."
        ),
    }
    with open(f"{args.out_dir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    with open(f"{args.out_dir}/segments.json", "w") as f:
        json.dump(segments, f, indent=2)
    with open(f"{args.out_dir}/turns.json", "w") as f:
        json.dump(turns, f, indent=2)
    with open(f"{args.out_dir}/full_text.txt", "w") as f:
        f.write(full_text)
    with open(f"{args.out_dir}/probe_input.json", "w") as f:
        json.dump({"id": sid, "text": full_text, "parse_special": True, "capture_start": 0}, f, indent=2)

    print(f"[from-transcript] Exported {sid} -> {args.out_dir}")
    print(f"  turns={len(turns)} ({manifest['n_user_turns']} U, {manifest['n_assistant_turns']} A), chars={len(full_text)}")


def main():
    ap = argparse.ArgumentParser(description="First Question observational capture & importer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("list-swappo")
    p_ls.add_argument("--no-tools", action="store_true")
    p_ls.add_argument("--min-chars", type=int, default=400)
    p_ls.add_argument("--limit", type=int, default=25)

    p_imp = sub.add_parser("from-swappo")
    p_imp.add_argument("--capture-id", required=True)
    p_imp.add_argument("--out-dir", required=True)
    p_imp.add_argument("--session-id", default=None)
    p_imp.add_argument("--max-prompt-chars", type=int, default=8000)
    p_imp.add_argument("--capture-all", action="store_true")
    p_imp.add_argument("--capture-end", type=int, default=None)

    p_tr = sub.add_parser("from-transcript")
    p_tr.add_argument("--transcript", required=True)
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--session-id", default=None)

    p_live = sub.add_parser("live")
    p_live.add_argument("--out-dir", required=True)
    p_live.add_argument("--url", default="http://127.0.0.1:8080")
    p_live.add_argument("--model", default="qwen4")
    p_live.add_argument("--session-id", default=None)

    args = ap.parse_args()
    if args.cmd == "list-swappo":
        cmd_list_swappo(args)
    elif args.cmd == "from-swappo":
        cmd_from_swappo(args)
    elif args.cmd == "from-transcript":
        cmd_from_transcript(args)
    elif args.cmd == "live":
        cmd_live(args)


if __name__ == "__main__":
    main()
