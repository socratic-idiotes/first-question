# First Question (v0.1) — An Instrument for What's Unsaid

Observational, zero-perturbation multi-surface instrumentation for `Qwen4-35B-A3B` (`qwen4exp`) on 6 GB VRAM.

## Architecture (Clean Live Capture → Exact Offline 4-Organ Replay → Three-Tone Lens)

1. **`fq_capture.py`** — Zero-perturbation live terminal chat (`live`) with isolated blind `/mark` bookmarks, plus an importer (`from-swappo` / `list-swappo`) for unselfconscious historical sessions in `~/bonsai/data/swappo_captures.db`.
2. **`../qwen4-route-probe`** (`../qwen4-route-probe.cpp`) — Standalone C++ offline teacher-forced replay probe linking `bin/upstream/libllama.so` (zero edits to `llama-server`). Records all four internal computational organs per token:
   - `ffn_moe_logits-<il>` (`[T, 40, 256]` F16 + F32 top-8 IDs + 6 F32 stats: entropy, $\Delta_{8,9}$ margin, spread, top-8 mass, bottom-decile negative-space suppression, max logit)
   - `shared_expert_gate_sigmoid-<il>` (`[T, 40]` F32 — shared-expert autopilot dial)
   - `l_last-<il>` (`[T, 40, 10]` F32 — 4 HC stream norms + 6 pairwise stream cosines)
   - `indexer_score-<il>` (`[T, 10, 16]` top-16 pooled blocks + 4 F32 stats on full-attention layers `L3, 7, ..., 39`)
   - Exact full-vocab `vocab_stats` (`[T, 4]` F32 — chosen logprob, full entropy, top1-top2 margin, rank)
3. **`fq_extract.py`** — Builds a shared token/span coordinate system (`coords.json`, `spans.json`, `surfaces.npz`, `summary.json`) aligning:
   - **Surface A (Computational):** Strictly causal 4-organ tracks + retrospective Strona Curveball fixed-$k$ degree-preserving null co-firing (Presence / Unexpected Absence / Fog) + internal QSA pointer matrix.
   - **Surface B (Independent Semantic):** CPU-only `nomic-embed-text-v1.5` (`-ngl 0`, 0 MiB VRAM), All-but-the-Top + CSLS anisotropy removal, TF-IDF lexical residualization, strictly causal hubness & bridge-span selectivity, and residual recurrence.
   - **Surface C (Expressive):** Exact surprisal, full-vocab entropy, punctuation/cadence, lexical novelty, n-gram repetition, neutral hesitation counters.
   - **Controls:** Circular time-shift nulls ($B=500$) for cross-surface lags, row-permuted Mantel test for QSA vs. lexical-free semantic recurrence, blind attention-directing ledger with matched unremarkable controls, and **Cross-Quant Mirror** (`--mirror-probe-dir`, *The Brewer's Own Stock Test*) comparing `AD-IQ2_XS` vs. `AD-Q4_K_M`.
4. **`fq_render.py`** — Renders a self-contained static `report.html` + PNG panels in the **Three-Tone Lens** palette (Amber Presence / Deep Indigo Unexpected Absence / Neutral Chalk Fog).
5. **`verify_replay_fidelity.py`** — Compares live `LLAMA_MOE_CACHE_TRACE` (`MCT1`) top-8 routing against offline `qwen4-route-probe` replay.

## Quick Runbook

```bash
# 1. Capture a fresh ordinary session (start qwen4 --no-hc-clamp first)
/usr/bin/python3 ~/bonsai/tools/fq/fq_capture.py live --out-dir ~/bonsai/data/fq_session1/session

# Or import an unselfconscious historical capture from swappo_captures.db
/usr/bin/python3 ~/bonsai/tools/fq/fq_capture.py list-swappo --no-tools
/usr/bin/python3 ~/bonsai/tools/fq/fq_capture.py from-swappo --capture-id <ID> --out-dir ~/bonsai/data/fq_session1/session --capture-all

# 2. Replay through IQ2_XS (and optionally Q4_K_M for Cross-Quant Mirror)
QWEN4_HC_CLAMP="" ~/bonsai/tools/qwen4-route-probe \
  --probe-in ~/bonsai/data/fq_session1/session/probe_input.json \
  --probe-out ~/bonsai/data/fq_session1/probe_iq2 \
  --capture-chunk 64 -m ~/bonsai/models/Qwen4-35-A3-Uncensored.gguf \
  -ngl 99 -ncmoe 40 --moe-cache-mib 1600 --moe-cache-cpu-share 0.0 \
  -lm mmap -lzm on -ot '(per_layer_token_embd\.weight|token_embd\.weight)=CPU' \
  -c 6144 -b 512 -ub 512 -ctk q8_0 -ctv q8_0 -fa on -t 8

# 3. Extract aligned surfaces + null controls (+ optional --mirror-probe-dir)
/usr/bin/python3 ~/bonsai/tools/fq/fq_extract.py \
  --session-dir ~/bonsai/data/fq_session1/session \
  --probe-dir ~/bonsai/data/fq_session1/probe_iq2 \
  --out-dir ~/bonsai/data/fq_session1/extract

# 4. Render Three-Tone Lens observatory report
/usr/bin/python3 ~/bonsai/tools/fq/fq_render.py \
  --extract-dir ~/bonsai/data/fq_session1/extract \
  --bookmarks ~/bonsai/data/fq_session1/session/bookmarks.jsonl
```
