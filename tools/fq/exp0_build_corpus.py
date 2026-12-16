#!/usr/bin/env python3
"""Experiment 0 Corpus Builder:
  Part 1: 5 radically different public-domain authors (Faraday, Maxwell, Socrates/Plato, Machiavelli, Jung)
          x 12 length-matched passages (170-230 words each) = 60 clean passages.
  Part 2: 5 multi-turn score_5 crown-jewel conversations from ~/sft-data/sft_ready_score5.jsonl
          with exact per-turn character boundaries for within-conversation transition analysis.
"""
import json
import os
import re
import urllib.request
import numpy as np

OUT_DIR = "/home/anon/bonsai/data/fq_exp0_janus"
BOOKS_DIR = f"{OUT_DIR}/books"
SFT_SCORE5 = "/home/anon/sft-data/sft_ready_score5.jsonl"

BOOKS = [
    ("faraday",     14986, "Faraday — Experimental Researches in Electricity (Vol. 1)"),
    ("maxwell",      4908, "Maxwell — Five of Maxwell's Papers"),
    ("socrates",     1643, "Plato/Socrates — Meno (trans. Jowett)"),
    ("machiavelli",  1232, "Machiavelli — The Prince"),
    ("jung",        65903, "Jung — Psychology of the Unconscious (1916)"),
]

N_PER_AUTHOR = 12
MIN_WORDS = 165
MAX_WORDS = 235


def fetch_book(author: str, book_id: int) -> str:
    os.makedirs(BOOKS_DIR, exist_ok=True)
    path = f"{BOOKS_DIR}/{author}_{book_id}.txt"
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return open(path, encoding="utf-8", errors="replace").read()
    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) first-question-research/1.0"}
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=25) as r:
                raw = r.read().decode("utf-8", errors="replace")
            if len(raw) > 10000:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(raw)
                return raw
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to download {author} (#{book_id}): {last_err}")


def strip_gutenberg(raw: str) -> str:
    m_start = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw, re.I)
    m_end = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw, re.I)
    s = m_start.end() if m_start else int(len(raw) * 0.05)
    e = m_end.start() if m_end else int(len(raw) * 0.95)
    body = raw[s:e].replace("\r\n", "\n")
    # Skip front matter (first 15% of body for books with long introductions, 10% for Meno)
    return body


def is_clean_paragraph(p: str) -> bool:
    p = p.strip()
    if len(p) < 120:
        return False
    # Reject tables, chapter headers, footnotes, TOC, heavy bracketed editorial notes, illustration captions
    if re.search(r"(CHAPTER|CONTENTS|ILLUSTRATION|FOOTNOTE|INTRODUCTION|PREFACE|INDEX|TRANSCRIBER|PLATE\s+[IVX]|FIG\.\s*\d+|GUTENBERG)", p, re.I):
        return False
    if p.count("[") > 3 or p.count("_") > 12 or p.count("|") > 2:
        return False
    words = p.split()
    if len(words) < 25:
        return False
    # Reject mostly uppercase or heavy numeric/formula tables
    upper_ratio = sum(1 for c in p if c.isupper()) / max(1, sum(1 for c in p if c.isalpha()))
    digit_ratio = sum(1 for c in p if c.isdigit()) / max(1, len(p))
    if upper_ratio > 0.18 or digit_ratio > 0.08:
        return False
    return True


def extract_passages(author: str, raw: str, n_want: int = N_PER_AUTHOR) -> list:
    body = strip_gutenberg(raw)
    # Skip preface/intro (especially Jowett's huge intro to Meno and Hinkle's intro to Jung!)
    if author == "socrates":
        m = re.search(r"MENO\.\s+Can you tell me, Socrates", body)
        if m:
            body = body[m.start():]
        else:
            body = body[int(len(body) * 0.55):]
    elif author == "jung":
        body = body[int(len(body) * 0.14): int(len(body) * 0.88)]
    elif author == "faraday":
        body = body[int(len(body) * 0.10): int(len(body) * 0.90)]
    elif author == "maxwell":
        body = body[int(len(body) * 0.12): int(len(body) * 0.90)]
    elif author == "machiavelli":
        m = re.search(r"All states, all powers", body)
        if m:
            body = body[m.start(): int(len(body) * 0.95)]
        else:
            body = body[int(len(body) * 0.25): int(len(body) * 0.95)]

    raw_paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body)]
    paras = [p for p in raw_paras if is_clean_paragraph(p)]

    # Build candidate windows of 1-4 consecutive clean paragraphs landing in [MIN_WORDS, MAX_WORDS]
    cands = []
    i = 0
    while i < len(paras):
        acc = []
        wc = 0
        j = i
        while j < len(paras) and wc < MIN_WORDS:
            w_add = len(paras[j].split())
            if wc > 0 and wc + w_add > MAX_WORDS:
                break
            acc.append(paras[j])
            wc += w_add
            j += 1
        if MIN_WORDS <= wc <= MAX_WORDS:
            txt = "\n\n".join(acc)
            cands.append((i, wc, txt))
            i = j + 1
        else:
            # If single paragraph > MAX_WORDS, cleanly trim on sentence boundary inside [MIN_WORDS, MAX_WORDS]
            if len(paras[i].split()) > MAX_WORDS:
                sents = re.split(r"(?<=[.!?])\s+", paras[i])
                s_acc, swc = [], 0
                for s in sents:
                    sw = len(s.split())
                    if swc + sw > MAX_WORDS:
                        break
                    s_acc.append(s)
                    swc += sw
                if MIN_WORDS <= swc <= MAX_WORDS:
                    cands.append((i, swc, " ".join(s_acc)))
            i += 1

    if len(cands) < n_want:
        raise RuntimeError(f"{author}: only found {len(cands)} clean passages (wanted {n_want})")

    # Evenly spaced across the entire book for maximal thematic diversity
    idxs = np.linspace(0, len(cands) - 1, n_want).round().astype(int)
    out = []
    for k, ci in enumerate(idxs):
        _, wc, txt = cands[ci]
        out.append({
            "id": f"{author}_{k:02d}",
            "author": author,
            "idx": k,
            "word_count": wc,
            "text": txt,
            "surface_ctrl": surface_controls(txt),
        })
    return out


def surface_controls(txt: str) -> dict:
    words = re.findall(r"[A-Za-z']+", txt)
    n_w = max(len(words), 1)
    sents = [s.strip() for s in re.split(r"[.!?]+", txt) if len(s.strip().split()) >= 2]
    n_s = max(len(sents), 1)
    fp = sum(1 for w in words if w.lower() in {"i", "me", "my", "myself", "we", "us", "our"})
    sp = sum(1 for w in words if w.lower() in {"you", "your", "thou", "thee", "thy"})
    return {
        "n_words": n_w,
        "n_chars": len(txt),
        "mean_sent_len": round(n_w / n_s, 3),
        "qmark_per_100w": round(100.0 * txt.count("?") / n_w, 3),
        "comma_per_100w": round(100.0 * txt.count(",") / n_w, 3),
        "colon_semi_per_100w": round(100.0 * (txt.count(":") + txt.count(";")) / n_w, 3),
        "first_person_rate": round(fp / n_w, 4),
        "second_person_rate": round(sp / n_w, 4),
        "mean_word_len": round(sum(len(w) for w in words) / n_w, 3),
    }


def select_crown_jewels(n_convos: int = 5) -> list:
    """Pick 5 diverse multi-turn score_5 conversations (8-20 turns, 2000-5500 approx tokens)."""
    cands = []
    with open(SFT_SCORE5) as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            msgs = obj.get("messages") or obj.get("conversations") or []
            # Normalize role/content
            turns = []
            for m in msgs:
                role = m.get("role") or m.get("from") or "user"
                content = (m.get("content") or m.get("value") or "").strip()
                if role == "system" or not content:
                    continue
                turns.append({"role": role, "content": content})
            if not (8 <= len(turns) <= 22):
                continue
            total_chars = sum(len(t["content"]) for t in turns)
            if not (9000 <= total_chars <= 22000):
                continue
            cands.append((idx, total_chars, turns))

    print(f"[sft] Found {len(cands)} multi-turn score_5 candidates (8-22 turns, 9K-22K chars)")
    if len(cands) < n_convos:
        raise RuntimeError(f"Only {len(cands)} score_5 candidates matched filter")
    picks = np.linspace(0, len(cands) - 1, n_convos).round().astype(int)
    out = []
    for k, pi in enumerate(picks):
        src_idx, total_chars, turns = cands[pi]
        # Format cleanly with exact character offsets per turn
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
        out.append({
            "id": f"cj_{k:02d}_ex{src_idx:04d}",
            "src_line": src_idx,
            "n_turns": len(turns),
            "total_chars": len(buf),
            "text": buf,
            "turns": turn_spans,
        })
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_passages = []
    for author, bid, title in BOOKS:
        print(f"[fetch] {title} (#{bid})...", flush=True)
        raw = fetch_book(author, bid)
        ps = extract_passages(author, raw, N_PER_AUTHOR)
        wcs = [p["word_count"] for p in ps]
        print(f"  -> extracted {len(ps)} passages | words min={min(wcs)} med={int(np.median(wcs))} max={max(wcs)}", flush=True)
        all_passages.extend(ps)

    with open(f"{OUT_DIR}/passages_meta.json", "w") as f:
        json.dump(all_passages, f, indent=2)
    with open(f"{OUT_DIR}/probe_input_passages.json", "w") as f:
        json.dump([{"id": p["id"], "text": p["text"]} for p in all_passages], f)

    convos = select_crown_jewels(5)
    for c in convos:
        print(f"  [cj] {c['id']} | {c['n_turns']:2d} turns | {c['total_chars']:5d} chars | t0={c['turns'][0]['preview'][:65]!r}")
    with open(f"{OUT_DIR}/convos_meta.json", "w") as f:
        json.dump([{k: v for k, v in c.items() if k != "text"} for c in convos], f, indent=2)
    with open(f"{OUT_DIR}/probe_input_convos.json", "w") as f:
        json.dump([{"id": c["id"], "text": c["text"]} for c in convos], f)

    print(f"\n[exp0] Built {len(all_passages)} cross-author passages + {len(convos)} score_5 crown jewels -> {OUT_DIR}")


if __name__ == "__main__":
    main()
