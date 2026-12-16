#!/usr/bin/env python3
"""Operation: Bob & Bob — Blind Evaluation Packet Builder.

Draws 24 non-overlapping conversational windows (6 per bucket) from the 74 role-controlled
transitions across the 5 score_5 crown-jewel conversations (strictly turn_idx >= 2):
  1. HIGH_DISAGREE_TRACK_B : Top 6 by (z_jump_B - z_surf_jump) [Track B spikes, nomic stays flat]
  2. HIGH_NOMIC_ONLY       : Top 6 by (z_surf_jump - z_jump_B) [nomic spikes, Track B stays flat]
  3. LOW_NOVELTY_CTRL      : Bottom 6 by (z_jump_B + z_surf_jump) [both flat negative control]
  4. RANDOM_CTRL           : 6 seeded random draws from the remaining middle pool

Outputs:
  - sealed_key.json         : Ground truth bucket + routing/nomic metrics (DO NOT show to Bobs!)
  - blind_packet_bob1.json  : 24 windows in random order A (opaque IDs B1_01..B1_24, zero scores/labels)
  - blind_packet_bob2.json  : 24 windows in random order B (opaque IDs B2_01..B2_24, zero scores/labels)
  - blind_packet_human.md   : Clean human-readable blind sheet if user wants to play Bob-3
"""
import json
import os
import numpy as np

OUT_DIR = "/home/anon/bonsai/data/fq_exp0_janus/bob_and_bob"
EXP0_DIR = "/home/anon/bonsai/data/fq_exp0_janus"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = json.load(open(f"{EXP0_DIR}/exp0_summary.json"))
    convos_meta = {c["id"]: c for c in json.load(open(f"{EXP0_DIR}/convos_meta.json"))}
    convos_raw  = {c["id"]: c["text"] for c in json.load(open(f"{EXP0_DIR}/probe_input_convos.json"))}

    # Gather all 74 role-controlled transitions with full preceding context [t-2, t-1] and target [t]
    pool = []
    for c in summary["part2_crown_jewel_transitions"]["convos"]:
        cid = c["id"]
        cm = convos_meta[cid]
        raw = convos_raw[cid]
        tmap = {t["turn_idx"]: raw[t["char_start"]:t["char_end"]].strip() for t in cm["turns"]}
        rmap = {t["turn_idx"]: t["role"] for t in cm["turns"]}

        for r in c["turns"]:
            ti = r["turn_idx"]
            # Build clean preceding context (t-2 and t-1) + target turn (t)
            ctx_turns = []
            for prev_i in (ti - 2, ti - 1):
                if prev_i in tmap:
                    ctx_turns.append({
                        "speaker": "Speaker A" if rmap[prev_i] == "user" else "Speaker B",
                        "text": tmap[prev_i][:1400],
                    })
            tgt_turn = {
                "speaker": "Speaker A" if r["role"] == "user" else "Speaker B",
                "text": tmap[ti][:1600],
            }
            pool.append({
                "uid": f"{cid}_t{ti:02d}",
                "convo_id": cid,
                "turn_idx": ti,
                "role": r["role"],
                "n_tok": r["n_tok"],
                "z_surf_jump": r["z_surf_jump"],
                "z_jump_A": r["z_jump_A"],
                "z_jump_B": r["z_jump_B"],
                "z_vel_l19": r["z_vel_l19"],
                "z_excess_B_over_surf": r["z_excess_B_over_surf"],
                "z_excess_surf_over_B": round(float(r["z_surf_jump"] - r["z_jump_B"]), 3),
                "z_joint": round(float(r["z_jump_B"] + r["z_surf_jump"]), 3),
                "context": ctx_turns,
                "target": tgt_turn,
            })

    # Pre-flight length confound audit across all 74 transitions!
    nt = np.array([x["n_tok"] for x in pool], dtype=np.float64)
    zs = np.array([x["z_surf_jump"] for x in pool], dtype=np.float64)
    zb = np.array([x["z_jump_B"] for x in pool], dtype=np.float64)
    ze = np.array([x["z_excess_B_over_surf"] for x in pool], dtype=np.float64)
    print(f"[audit] Pool N={len(pool)} role-controlled transitions:")
    print(f"  corr(n_tok, z_surf_jump)          = {np.corrcoef(nt, zs)[0,1]:+.4f}")
    print(f"  corr(n_tok, z_jump_B)             = {np.corrcoef(nt, zb)[0,1]:+.4f}")
    print(f"  corr(n_tok, z_excess_B_over_surf) = {np.corrcoef(nt, ze)[0,1]:+.4f}")

    # Select 4 strictly disjoint buckets of 6 items each (24 total), capping max 2 per convo per bucket for diversity
    used = set()
    def pick_top(items, key_fn, k=6, reverse=True):
        ranked = sorted([x for x in items if x["uid"] not in used], key=key_fn, reverse=reverse)
        chosen = []
        per_c = {}
        for x in ranked:
            if per_c.get(x["convo_id"], 0) >= 2:
                continue
            chosen.append(x)
            used.add(x["uid"])
            per_c[x["convo_id"]] = per_c.get(x["convo_id"], 0) + 1
            if len(chosen) >= k:
                break
        return chosen

    b_trackB = pick_top(pool, lambda x: x["z_excess_B_over_surf"], k=6, reverse=True)
    b_nomic  = pick_top(pool, lambda x: x["z_excess_surf_over_B"], k=6, reverse=True)
    b_low    = pick_top(pool, lambda x: x["z_joint"], k=6, reverse=False)
    rem = [x for x in pool if x["uid"] not in used]
    rng = np.random.default_rng(2026)
    rand_idx = rng.choice(len(rem), size=6, replace=False)
    b_rand = [rem[i] for i in rand_idx]

    selected = []
    for bucket_name, rows in [
        ("HIGH_DISAGREE_TRACK_B", b_trackB),
        ("HIGH_NOMIC_ONLY",       b_nomic),
        ("LOW_NOVELTY_CTRL",      b_low),
        ("RANDOM_CTRL",           b_rand),
    ]:
        print(f"  Bucket {bucket_name:22s}: N={len(rows)} | mean z_surf={np.mean([r['z_surf_jump'] for r in rows]):+.2f} | mean z_tB={np.mean([r['z_jump_B'] for r in rows]):+.2f} | mean n_tok={np.mean([r['n_tok'] for r in rows]):.0f}")
        for r in rows:
            rec = dict(r)
            rec["bucket"] = bucket_name
            selected.append(rec)

    # Create two INDEPENDENT random permutations for Bob-1 and Bob-2
    perm1 = np.random.default_rng(101).permutation(len(selected))
    perm2 = np.random.default_rng(202).permutation(len(selected))

    bob1_pkt = []
    bob2_pkt = []
    key_map = []

    for pos, idx in enumerate(perm1, 1):
        bid = f"B1_{pos:02d}"
        s = selected[idx]
        bob1_pkt.append({"window_id": bid, "preceding_turns": s["context"], "target_turn": s["target"]})
        s["bob1_id"] = bid

    for pos, idx in enumerate(perm2, 1):
        bid = f"B2_{pos:02d}"
        s = selected[idx]
        bob2_pkt.append({"window_id": bid, "preceding_turns": s["context"], "target_turn": s["target"]})
        s["bob2_id"] = bid

    for s in selected:
        key_map.append({k: v for k, v in s.items() if k not in ("context", "target")})

    with open(f"{OUT_DIR}/sealed_key.json", "w") as f:
        json.dump(key_map, f, indent=2)
    with open(f"{OUT_DIR}/blind_packet_bob1.json", "w") as f:
        json.dump(bob1_pkt, f, indent=2)
    with open(f"{OUT_DIR}/blind_packet_bob2.json", "w") as f:
        json.dump(bob2_pkt, f, indent=2)

    # Human-readable blind packet (order 1, zero metadata)
    with open(f"{OUT_DIR}/blind_packet_human.md", "w") as f:
        f.write("# Operation Bob & Bob — Blind Conversational Windows (No Scores or Labels)\n\n")
        for w in bob1_pkt:
            f.write(f"## {w['window_id']}\n")
            for p in w["preceding_turns"]:
                f.write(f"- **{p['speaker']} (prior):** {p['text'][:450]}\n")
            f.write(f"- **{w['target_turn']['speaker']} (TARGET):** {w['target_turn']['text'][:600]}\n\n---\n\n")

    print(f"\n[bob_and_bob] Wrote sealed_key.json + blind_packet_bob1.json + blind_packet_bob2.json -> {OUT_DIR}")


if __name__ == "__main__":
    main()
