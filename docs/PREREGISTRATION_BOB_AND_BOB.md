# Operation: Bob & Bob — Pre-Registration Protocol (Replication N = 24 Unseen Conversations)

**Timestamp:** 2026-12-16 (written and frozen BEFORE window selection, hidden-state extraction, or any blind rating)
**Data Pool:** 24 strictly unseen multi-turn conversations from `/home/anon/sft-data/sft_ready_all.jsonl` (10–18 turns, 7K–14.5K chars; explicitly excluding all 5 pilot conversations `cj_00..cj_04` and Operation: Keyhole Domain C `sft_ex_0147`).

---

## 1. One Primary Test
- **Independent statistical unit:** Each conversation ($N = 24$ independent units).
- **Primary outcome per conversation $c$ for detector $S$:**
  $$\Delta_S(c) = \overline{\text{Stance}}\big(\text{High}_S(c)\big) - \overline{\text{Stance}}\big(\text{Low}_S(c)\big)$$
  where $\text{Stance}(w) = \tfrac{1}{2}\big(\text{Bob1\_stance}(w) + \text{Bob2\_stance}(w)\big)$ on the 0–3 blind rubric.
- **Primary hypothesis test:** Exact Monte Carlo **paired sign-flip permutation test** (100,000 sign flips) on $\{\Delta_{\text{TRACK\_B}}(c)\}$ (two-sided $p$-value, plus 95% conversation-level bootstrap CI).

---

## 2. Deterministic Window Selection Rule & Missing-Bucket Policy
- **Eligible turns inside conversation $c$:** Strictly `turn_idx >= 2` with at least 4 tokens, compared strictly to the previous **same-role** turn (`t` vs `t-2`: user→user or assistant→assistant) to eliminate opening warm-up and role-switch confounds.
- **Standardization:** Raw turn-to-turn distance $d_S(t) = 1 - \cos(v_S(t), v_S(t-2))$ is z-scored **within each role inside each conversation** (`user` and `assistant` separately; roles with `< 3` transitions excluded).
- **Fixed thresholds (identical across ALL detectors):**
  - `HIGH` bucket for detector $S$: $\{t : z_S(t) \ge +0.50\}$
  - `LOW` bucket for detector $S$: $\{t : z_S(t) \le -0.50\}$
- **Deterministic sampling (`SEED = 20261216`):**
  - For each conversation $c$ and each detector $S \in \{\text{TRACK\_B}, \text{QWEN4\_HIDDEN}, \text{NOMIC}\}$:
    - Deterministically draw `1` window uniformly from `HIGH(c, S)` and `1` window uniformly from `LOW(c, S)` using `np.random.default_rng(20261216)` seeded on `(SEED, convo_idx, detector_name)`.
  - Additionally draw `1` `RANDOM` baseline window per conversation uniformly from all eligible turns in $c$ (same saved seed).
  - The blind evaluation packet is the **deduplicated union** of all windows selected across the 3 detectors + `RANDOM`.
- **Missing-bucket policy (NO silent fallback!):**
  - If a conversation $c$ has **0** eligible turns with $z_S \ge +0.50$ OR **0** eligible turns with $z_S \le -0.50$ for detector $S$, that bucket is recorded as **`UNFILLED(c, S)`**.
  - Conversation $c$ is **excluded ONLY from detector $S$'s paired test** (thresholds are NEVER relaxed or patched post-hoc), and exact fill counts `N_filled / 24` are reported for every detector.

---

## 3. Matched Baselines (Identical Selection Rule & Primary Test)
All three detectors run on the exact same 24 conversations, same eligible transitions, same `±0.50` fixed thresholds, same seeded sampling, same blind ratings, and same sign-flip permutation test:
1. **`TRACK_B` (Primary candidate):** Qwen4-35B-A3B Track B (`P3: Full-Attn`, layers `[15, 19, 23, 27]`) Hellinger-transformed 256-expert usage histogram (`qwen4-route-probe`, frozen IQ2_XS weights, HC clamp OFF).
2. **`QWEN4_HIDDEN` (Primary internal baseline):** Averaged (mean-pooled) 2048-d Qwen4-35B-A3B hidden states per turn (`llama-server --embeddings --pooling mean`, exact same frozen IQ2_XS GGUF, HC clamp OFF). *(Multi-layer 400-d `hc_summary` logged as secondary diagnostic only.)*
3. **`NOMIC` (Surface semantic baseline):** `nomic-embed-text` 768-d embeddings per turn.

---

## 4. Pre-Registered Pass Marks (Decision Criteria)
- **Primary Pass Mark (SESOI + Significance + Reliability):**
  1. Inter-rater reliability between Bob-1 and Bob-2 on `stance_shift`: Pearson **$r \ge 0.70$**.
  2. **Smallest Effect Size of Interest (SESOI):** Conversation-level mean $\Delta_{\text{TRACK\_B}} \ge +0.35$ points (on the 0–3 scale).
  3. **Statistical significance:** Two-sided paired sign-flip permutation **$p < 0.05$** across filled unseen conversations.
  4. **Evaluator consistency:** Both Bob-1 and Bob-2 independently show $\Delta_{\text{TRACK\_B}} > 0$.
- **Margin Over Averaged Qwen4 Hidden States (Practical Value Gate):**
  - On conversations filled by both `TRACK_B` and `QWEN4_HIDDEN`:
    $$\Delta_{\text{TRACK\_B}} - \Delta_{\text{QWEN4\_HIDDEN}} \ge +0.15\text{ stance points}$$
  - **Honest decision rule:**
    - If `TRACK_B` passes Primary Pass Mark **AND** beats `QWEN4_HIDDEN` by $\ge +0.15$ → **PASS (routing-specific instrument earned).**
    - If `TRACK_B` passes Primary Pass Mark **BUT** beats `QWEN4_HIDDEN` by $< +0.15$ → **PARTIAL / SIMPLER BASELINE WINS (use averaged Qwen4 hidden states instead of routing capture).**
    - If `TRACK_B` fails Primary Pass Mark ($\Delta < +0.35$ or $p \ge 0.05$) → **FAIL / NULL REPLICATION.**

---

## 5. Blind Rater Protocol
- **Bob-1 and Bob-2:** Same model (`inherit`), exact same 2-axis rubric (`topic_shift` 0–3, `stance_shift` 0–3, `primary_type`, 1-sentence `rationale`), completely blind to bucket, detector, conversation ID, and hypothesis, running on **two independent random permutations** of the deduplicated window union (sharded into 24-window batches to match pilot cognitive load).
- **Optional Human Bob-3:** Unspoiled `blind_packet_human.md` written before unsealing; if the user opts to serve as Bob-3, key remains sealed until their ratings are recorded.
