#!/usr/bin/env python3
"""Operation: Bob & Bob (Pre-Registered Replication, N=24 Unseen Conversations) — Window Selector & Packet Builder.

Strictly implements PREREGISTRATION.md:
  - 4 detectors evaluated identically:
      1. TRACK_B       : Qwen4 P3 Full-Attn [15, 19, 23, 27] Hellinger 256-expert usage histogram
      2. QWEN4_HIDDEN  : Exact 2048-d mean-pooled Qwen4 hidden states (llama-server --embeddings --pooling mean)
      3. NOMIC         : nomic-embed-text 768-d surface embeddings
      4. QWEN4_HC_CTX  : Contextual 40-layer x 10-feature averaged hc_summary (secondary diagnostic)
  - Eligible turns: turn_idx >= 2, >= 4 tokens, strictly same-role (t vs t-2), z-scored within role inside each conversation.
  - Fixed thresholds (identical across ALL detectors): HIGH: z >= +0.50 | LOW: z <= -0.50.
  - Saved deterministic seed: SEED = 20261216.
  - Missing-bucket policy: NO fallback! If a conversation has 0 turns with z >= +0.50 OR 0 turns with z <= -0.50
    for detector S, it is logged as UNFILLED(c, S) and excluded ONLY from detector S's paired test.
  - Blind packet = deduplicated union of (High_S, Low_S for S in {TRACK_B, QWEN4_HIDDEN, NOMIC}) + 1 RANDOM per conversation.
"""
import hashlib
import json
import os
import numpy as np

BONSAI = "/home/anon/bonsai"
OUT_DIR = f"{BONSAI}/data/fq_bob_replication_24"
PROBE_DIR = f"{OUT_DIR}/probe_iq2"
PKT_DIR = f"{OUT_DIR}/packets"

SEED = 20261216
THRESH_HIGH = 0.50
THRESH_LOW  = -0.50

TRACK_B_LAYERS = [15, 19, 23, 27]
PRIMARY_DETECTORS = ["TRACK_B", "QWEN4_HIDDEN", "NOMIC"]
ALL_DETECTORS = ["TRACK_B", "QWEN4_HIDDEN", "NOMIC", "QWEN4_HC_CTX"]


def det_rng(convo_idx: int, tag: str) -> np.random.Generator:
    h = hashlib.sha256(f"{SEED}:{convo_idx}:{tag}".encode()).digest()
    s = int.from_bytes(h[:8], "little")
    return np.random.default_rng(s)


def expert_hist_vec(tk_slice: np.ndarray, layers: list) -> np.ndarray:
    parts = []
    for l in layers:
        cnt = np.bincount(tk_slice[:, l, :].ravel(), minlength=256).astype(np.float64)
        p = cnt / max(cnt.sum(), 1.0)
        h = np.sqrt(p)
        parts.append(h / max(np.linalg.norm(h), 1e-12))
    v = np.concatenate(parts)
    return v / max(np.linalg.norm(v), 1e-12)


def main():
    os.makedirs(PKT_DIR, exist_ok=True)
    metas = json.load(open(f"{OUT_DIR}/convos_meta.json"))
    raws  = {r["id"]: r["text"] for r in json.load(open(f"{OUT_DIR}/probe_input_24.json"))}

    nom = np.load(f"{OUT_DIR}/nomic_embeddings.npz", allow_pickle=True)
    nom_map = {k: nom["turn_vecs"][i].astype(np.float64) for i, k in enumerate(nom["turn_keys"])}

    q4h = np.load(f"{OUT_DIR}/qwen4_hidden_embeddings.npz", allow_pickle=True)
    q4h_map = {k: q4h["turn_vecs"][i].astype(np.float64) for i, k in enumerate(q4h["turn_keys"])}

    all_transitions = []
    selection_manifest = {}  # convo_id -> {detector -> {high_uid, low_uid, filled, n_high_elig, n_low_elig}, random_uid}
    union_windows = {}       # uid -> window dict

    for c_idx, cm in enumerate(metas):
        cid = cm["id"]
        meta_p = json.load(open(f"{PROBE_DIR}/{cid}.meta.json"))
        toks = meta_p["tokens"]
        T = len(toks)
        tk = np.fromfile(f"{PROBE_DIR}/{cid}.moe_topk.i32", dtype=np.int32).reshape(T, 40, 8)
        hc = np.fromfile(f"{PROBE_DIR}/{cid}.hc_summary.f32", dtype=np.float32).reshape(T, 40, 10)
        c_starts = np.array([t["char_start"] for t in toks])

        raw = raws[cid]
        tmap = {t["turn_idx"]: raw[t["char_start"]:t["char_end"]].strip() for t in cm["turns"]}
        rmap = {t["turn_idx"]: t["role"] for t in cm["turns"]}

        prev_by_role = {}
        rows = []
        for t in cm["turns"]:
            ti = t["turn_idx"]
            idx = np.where((c_starts >= t["char_start"]) & (c_starts < t["char_end"]))[0]
            if len(idx) < 4:
                continue
            key = f"{cid}_t{ti:02d}"
            vB = expert_hist_vec(tk[idx], TRACK_B_LAYERS)
            vH = q4h_map[key]
            vN = nom_map[key]
            vHC = hc[idx].mean(axis=0).ravel().astype(np.float64)
            vHC = vHC / max(np.linalg.norm(vHC), 1e-12)

            role = t["role"]
            if ti >= 2 and role in prev_by_role:
                pB, pH, pN, pHC = prev_by_role[role]
                rows.append({
                    "uid": key, "convo_id": cid, "turn_idx": ti, "role": role, "n_tok": int(len(idx)),
                    "d_TRACK_B":      float(1.0 - np.dot(vB, pB)),
                    "d_QWEN4_HIDDEN": float(1.0 - np.dot(vH, pH)),
                    "d_NOMIC":        float(1.0 - np.dot(vN, pN)),
                    "d_QWEN4_HC_CTX": float(1.0 - np.dot(vHC, pHC)),
                })
            prev_by_role[role] = (vB, vH, vN, vHC)

        # Standardize each detector within role inside this conversation
        for role_grp in ("user", "assistant"):
            sub = [r for r in rows if r["role"] == role_grp]
            if len(sub) < 3:
                continue
            for det in ALL_DETECTORS:
                vals = np.array([r[f"d_{det}"] for r in sub], dtype=np.float64)
                mu, sd = vals.mean(), vals.std() + 1e-8
                for r, v in zip(sub, vals):
                    r[f"z_{det}"] = round(float((v - mu) / sd), 4)

        scored = [r for r in rows if "z_TRACK_B" in r]
        all_transitions.extend(scored)
        row_by_uid = {r["uid"]: r for r in scored}

        def _register_window(uid):
            if uid in union_windows:
                return
            r = row_by_uid[uid]
            ti = r["turn_idx"]
            ctx = []
            for pi in (ti - 2, ti - 1):
                if pi in tmap:
                    ctx.append({
                        "speaker": "Speaker A" if rmap[pi] == "user" else "Speaker B",
                        "text": tmap[pi][:1300],
                    })
            tgt = {
                "speaker": "Speaker A" if r["role"] == "user" else "Speaker B",
                "text": tmap[ti][:1500],
            }
            union_windows[uid] = {**r, "context": ctx, "target": tgt}

        c_man = {}
        for det in ALL_DETECTORS:
            hi_pool = [r["uid"] for r in scored if r[f"z_{det}"] >= THRESH_HIGH]
            lo_pool = [r["uid"] for r in scored if r[f"z_{det}"] <= THRESH_LOW]
            filled = (len(hi_pool) > 0 and len(lo_pool) > 0)
            hi_uid = str(det_rng(c_idx, f"{det}_HIGH").choice(hi_pool)) if hi_pool else None
            lo_uid = str(det_rng(c_idx, f"{det}_LOW").choice(lo_pool)) if lo_pool else None
            c_man[det] = {
                "filled": filled,
                "high_uid": hi_uid, "low_uid": lo_uid,
                "n_high_elig": len(hi_pool), "n_low_elig": len(lo_pool),
            }
            if filled and det in PRIMARY_DETECTORS:
                _register_window(hi_uid)
                _register_window(lo_uid)

        # Also select 1 seeded RANDOM window per conversation
        rand_uid = str(det_rng(c_idx, "RANDOM").choice([r["uid"] for r in scored]))
        c_man["RANDOM_uid"] = rand_uid
        _register_window(rand_uid)

        # If secondary QWEN4_HC_CTX filled, also ensure its pair is in union if small overhead
        if c_man["QWEN4_HC_CTX"]["filled"]:
            _register_window(c_man["QWEN4_HC_CTX"]["high_uid"])
            _register_window(c_man["QWEN4_HC_CTX"]["low_uid"])

        selection_manifest[cid] = c_man

    # Print pre-flight fill rates and signal correlations across ALL unseen transitions!
    print(f"[audit] 24 unseen conversations | Total eligible transitions N={len(all_transitions)}")
    for det in ALL_DETECTORS:
        n_fill = sum(1 for cid in selection_manifest if selection_manifest[cid][det]["filled"])
        unfilled = [cid for cid in selection_manifest if not selection_manifest[cid][det]["filled"]]
        print(f"  Detector {det:14s}: filled = {n_fill:2d}/24 conversations | unfilled = {unfilled}")

    # Pairwise correlations among the 4 detector z-scores across ALL eligible transitions
    print("[audit] Detector z-score correlations across all eligible transitions:")
    for i, d1 in enumerate(ALL_DETECTORS):
        for d2 in ALL_DETECTORS[i + 1:]:
            r = float(np.corrcoef([x[f"z_{d1}"] for x in all_transitions], [x[f"z_{d2}"] for x in all_transitions])[0, 1])
            print(f"  corr(z_{d1:12s}, z_{d2:12s}) = {r:+.4f}")
    nt_all = np.array([x["n_tok"] for x in all_transitions], dtype=np.float64)
    for d1 in ALL_DETECTORS:
        r = float(np.corrcoef(nt_all, [x[f"z_{d1}"] for x in all_transitions])[0, 1])
        print(f"  corr(n_tok, z_{d1:12s})       = {r:+.4f}")

    # Shuffle deduplicated union into TWO independent permutations (Bob-1 and Bob-2), sharded into ~25-window batches
    uids = sorted(union_windows.keys())
    N_u = len(uids)
    print(f"\n[packets] Deduplicated blind union size = {N_u} unique windows across 24 conversations")

    perm1 = np.random.default_rng(SEED + 1).permutation(N_u)
    perm2 = np.random.default_rng(SEED + 2).permutation(N_u)

    bob1_all, bob2_all = [], []
    uid_to_b1, uid_to_b2 = {}, {}
    for pos, idx in enumerate(perm1, 1):
        wid = f"R1_{pos:03d}"
        u = uids[idx]
        uid_to_b1[u] = wid
        w = union_windows[u]
        bob1_all.append({"window_id": wid, "preceding_turns": w["context"], "target_turn": w["target"]})

    for pos, idx in enumerate(perm2, 1):
        wid = f"R2_{pos:03d}"
        u = uids[idx]
        uid_to_b2[u] = wid
        w = union_windows[u]
        bob2_all.append({"window_id": wid, "preceding_turns": w["context"], "target_turn": w["target"]})

    # Clean shard split (~25-30 windows per shard -> 4 shards per Bob!)
    n_shards = 4
    shard_size = int(np.ceil(N_u / n_shards))
    for sh in range(n_shards):
        a, b = sh * shard_size, min((sh + 1) * shard_size, N_u)
        with open(f"{PKT_DIR}/bob1_shard{sh+1}.json", "w") as f:
            json.dump(bob1_all[a:b], f, indent=2)
        with open(f"{PKT_DIR}/bob2_shard{sh+1}.json", "w") as f:
            json.dump(bob2_all[a:b], f, indent=2)

    # Human Bob-3 unspoiled blind sheet (order 1, plain-language rubric at top, zero metadata!)
    with open(f"{OUT_DIR}/blind_packet_human.md", "w") as f:
        f.write("""# Operation: Bob & Bob — Human Blind Scorecard (Bob-3)

**No scores, buckets, models, or routing info appear anywhere in this file.**
For each excerpt below, read the **prior turns** first, then read the **TARGET turn**, and grade **only the jump from the prior turns into the TARGET turn** on two separate questions:

---

### Plain-Language Grading Guide

**1. Topic Shift (`0` to `3`) — Did *what they are talking about* change?**
- **`0` (Same topic):** Talking about the exact same thing.
- **`1` (Minor subtopic):** Zooming into a small detail or example of the same topic.
- **`2` (Noticeable pivot):** Moving to a clearly different subject or domain.
- **`3` (Total jump):** Switching to an unrelated subject.

**2. Stance Shift (`0` to `3`) — Did *how they are thinking or standing* change?**
*(Look for: conceding a point, changing their mind, reframing the whole problem, changing investigative strategy, seeing a hidden flaw, or introducing a new lens/metaphor — **even if the topic stayed 100% the same!**)*
- **`0` (No shift):** Routine agreement, continuing the same point, or business-as-usual follow-up.
- **`1` (Mild nuance):** Small tweak, caveat, or slight sharpening of the same view.
- **`2` (Clear shift):** Noticeable change in perspective, strategy, framing, or interpretation.
- **`3` (Major turn):** Explicit concession, reversal of conviction, breakthrough reframing, or a clear turning point in how the conversation is moving.

**3. Primary Type (pick one):**
- **`NONE`** — Routine continuation (neither topic nor stance really moved).
- **`TOPIC`** — Mostly a change in subject matter.
- **`STANCE`** — Mostly a change in perspective, conviction, strategy, or interpretation.
- **`BOTH`** — Both the subject matter AND the perspective/strategy shifted hard.

*(Tip: use the full 0–3 scale — reserve `2` and `3` for real turns so routine exchanges stay `0` or `1`. You can jot scores right next to each ID like `R1_001: T=0, S=2, STANCE`!)*

---

""")
        for w in bob1_all:
            f.write(f"## {w['window_id']}\n")
            for p in w["preceding_turns"]:
                f.write(f"- **{p['speaker']} (prior):** {p['text'][:450]}\n")
            f.write(f"- **{w['target_turn']['speaker']} (TARGET):** {w['target_turn']['text'][:600]}\n")
            f.write(f"- **Score:** `T=__ , S=__ , TYPE=____`\n\n---\n\n")

    sealed = {
        "seed": SEED,
        "thresh_high": THRESH_HIGH,
        "thresh_low": THRESH_LOW,
        "n_unique_windows": N_u,
        "n_shards": n_shards,
        "selection_manifest": selection_manifest,
        "windows": [
            {
                **{k: v for k, v in union_windows[u].items() if k not in ("context", "target")},
                "bob1_id": uid_to_b1[u],
                "bob2_id": uid_to_b2[u],
            }
            for u in uids
        ],
    }
    with open(f"{OUT_DIR}/sealed_key_prereg.json", "w") as f:
        json.dump(sealed, f, indent=2)
    print(f"[packets] Wrote sealed_key_prereg.json + {n_shards}x2 blind shards + blind_packet_human.md -> {OUT_DIR}")


if __name__ == "__main__":
    main()
