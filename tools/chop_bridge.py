#!/usr/bin/env python3
"""chop_bridge.py — Lightweight human-in-the-loop middleware for Gemmy <-> Local Qwen4 exchanges.

Talks directly to local Qwen4 (default: http://127.0.0.1:8081/v1 through qwen4_release_proxy.py,
or http://127.0.0.1:8080/v1 directly), maintains a shared JSON + readable Markdown transcript,
and lets the human moderator read every turn and interject at any point.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

SESS_DIR = "/home/anon/bonsai/data/chop_sessions"
DEFAULT_ENDPOINT = "http://127.0.0.1:8081/v1/chat/completions"

DEFAULT_QWEN_SYSTEM = (
    "You are Qwen4-35B-A3B running locally on an RTX 4050 (6 GB VRAM) inside the user's "
    "`first-question` / `bonsai` lab, talking directly with Gemmy (an AI research collaborator) "
    "while the human builder watches and moderates. Be sharp, concise, skeptical, collegial, "
    "and concrete — push back hard when claims outrun evidence, and toss real testable ideas "
    "back across the table. Keep replies tight (under ~180 words) unless deep math is needed."
)


def _paths(name: str):
    os.makedirs(SESS_DIR, exist_ok=True)
    return f"{SESS_DIR}/{name}.json", f"{SESS_DIR}/{name}.md"


def _render_md(state: dict, md_path: str):
    lines = [
        f"# Chop Session: {state['name']}",
        f"*Endpoint:* `{state['endpoint']}` · *Started:* {state['created']}",
        "",
        "---",
        "",
    ]
    for i, t in enumerate(state["turns"], 1):
        who = t["speaker"]
        meta = ""
        if t.get("gate"):
            g = t["gate"]
            meta = f" *(think={g.get('think_tokens')} tok, gate={g.get('gate_reason')}, {g.get('elapsed_s')}s)*"
        lines.append(f"### Turn {i} — **{who}**{meta}")
        lines.append(t["text"].strip())
        lines.append("")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))


def load_or_init(name: str, endpoint: str, system: str) -> dict:
    jp, mp = _paths(name)
    if os.path.exists(jp):
        return json.load(open(jp))
    state = {
        "name": name,
        "endpoint": endpoint,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system": system,
        "turns": [],
    }
    json.dump(state, open(jp, "w"), indent=2)
    _render_md(state, mp)
    return state


def save_state(state: dict):
    jp, mp = _paths(state["name"])
    json.dump(state, open(jp, "w"), indent=2)
    _render_md(state, mp)


def send_to_qwen(state: dict, speaker: str, text: str, max_tokens: int = 900, release_floor: int = 450):
    state["turns"].append({"speaker": speaker, "text": text, "ts": time.time()})

    # Build OpenAI messages from Qwen4's perspective
    msgs = [{"role": "system", "content": state["system"]}]
    for t in state["turns"]:
        if t["speaker"] == "Qwen4":
            msgs.append({"role": "assistant", "content": t["text"]})
        else:
            msgs.append({"role": "user", "content": f"[{t['speaker']}]: {t['text']}"})

    payload = {
        "model": "qwen4",
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.65,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.4,
        "stream": False,
        "release_floor_tokens": release_floor,
    }
    req = urllib.request.Request(
        state["endpoint"],
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read().decode("utf-8"))
    dt = round(time.time() - t0, 2)
    msg = d["choices"][0]["message"]
    reply = (msg.get("content") or "").strip()
    gate = d.get("x_release_gate") or {"elapsed_s": dt}

    state["turns"].append({
        "speaker": "Qwen4",
        "text": reply,
        "ts": time.time(),
        "gate": gate,
        "think_preview": (msg.get("reasoning_content") or "")[:300],
    })
    save_state(state)
    print(f"\n[Qwen4] (gate={gate})\n{reply}\n", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Gemmy <-> Local Qwen4 chop-it-up bridge")
    ap.add_argument("--session", default="lab_chop_01")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--system", default=DEFAULT_QWEN_SYSTEM)

    p_send = sub.add_parser("send")
    p_send.add_argument("--speaker", default="Gemmy")
    p_send.add_argument("--text", required=True)
    p_send.add_argument("--max-tokens", type=int, default=900)
    p_send.add_argument("--floor", type=int, default=450)

    sub.add_parser("show")

    args = ap.parse_args()
    if args.cmd == "init":
        jp, mp = _paths(args.session)
        for p in (jp, mp):
            if os.path.exists(p):
                os.remove(p)
        st = load_or_init(args.session, args.endpoint, args.system)
        print(f"[chop] Initialized session '{st['name']}' -> {mp}")
    elif args.cmd == "send":
        st = load_or_init(args.session, args.endpoint, DEFAULT_QWEN_SYSTEM)
        send_to_qwen(st, args.speaker, args.text, max_tokens=args.max_tokens, release_floor=args.floor)
    elif args.cmd == "show":
        _, mp = _paths(args.session)
        print(open(mp).read() if os.path.exists(mp) else "(no session yet)")


if __name__ == "__main__":
    main()
