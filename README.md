# first-question

*The question that precedes every answer — a play on Asimov and Socrates: the idiot's first question, and the law that comes before all laws.*

Two locally compiled, hardware-tuned LLM stacks for one modest laptop — an **RTX 4050 Laptop (6 GB VRAM)** and a **Ryzen 7 7445HS (Zen 4 AVX-512)** — plus the full provenance record of how they got tuned: every benchmark, every gotcha, every dead end, documented during the sessions that produced them, not after.

- **`qwen4`** — Qwen4-35B-A3B sparse MoE (`qwen4exp`, IQ2_XS ~2.3 bpw, 23 GB GGUF) at **30–48 tok/s** decode, up to **128K context**, anti-loop sampler defaults, and a native pure-GPU 4-stream Hyper-Connection (HC) spiral clamp built into `llama-server`.
- **`bonsai`** — Ternary-Bonsai-2.5-27B dense (`PTQ1_0`, ~1.75 bpw) at **16–25 tok/s** with 2-bit KV cache compression. Stock Ollama/llama.cpp cannot even load this tensor type; it took a custom build against PrismML's fork.
- **`swappo`** — unified Ollama + OpenAI-compatible router that auto-starts and swaps between presets on demand, reachable over LAN/Tailscale.

## Why this repo exists

The models are the easy half. The hard half is the record: which flags actually matter on this hardware, where the VRAM ceiling bites, what regresses under SMT, why MTP speculative decoding loses on 6 GB despite 86% draft acceptance, and how a model's thinking spirals were diagnosed down to five causal `(layer, stream)` anchors and clamped natively without spending a single extra MiB of compute VRAM.

That record lives in [`PROVENANCE.md`](PROVENANCE.md). The plain-English daily guide lives in [`GUIDE.md`](GUIDE.md). Same artifact, two registers — read either one first; they're meant to be read together.

## The HC clamp, in one paragraph

Long-context `ultra` sessions kept producing hesitation spirals (`"hmm — wait — hmm"` loops). Phase 1 A/B-tested eight sampling profiles against captured spiral sessions and clean code controls. Phase 2 probed all 40 layers × 4 residual streams, ran lexical and position confound controls, isolated **5 deconfounded spiral anchors** (`L22 s1`, `L26 s1`, `L30 s1`, `L36 s2`, `L38 s2`), and validated closed-loop clamping causally — 7/7 wins on active-spiral trials, with an orthogonal random-vector placebo control passing (real clamp escaped 3/4; random clamps 0/4). Phase 3 shipped it natively: C API `llama_set_hc_clamp_seq`, pure-GPU closed-loop ops after `l_last` on anchor layers, full CUDA-graph preservation, per-slot reasoning-state tracking safe across MTP2 speculative rollbacks. Result on a 65,976-token session: **−26% tokens, −44% hesitation markers, +0.2 tok/s, 0 extra compute VRAM.**

The source changes apply cleanly to `llama.cpp` @ `a274a39` (tag `b12992`): see [`patches/hc-clamp.patch`](patches/hc-clamp.patch) (9 files, +421/−15).

## Layout

```
PROVENANCE.md            the full record — hardware fingerprint, build config, benchmarks, gotchas
GUIDE.md                 plain-English daily guide — presets, router, troubleshooting
docs/LINEAGE.md          the transition note: claude-at-work → Socratic-Idiot, dated and signed
scripts/                 launchers + benchmark suite (bonsai, qwen4, build_custom.sh, bench_server.py, ...)
tools/                   HC probe/steer/placebo/export tooling + analysis scripts
config/                  qwen4_hc_clamp.bin (QWEN4_HC_CLAMP v1, sha256 5888a6fe...) + llama-swappo.yaml
patches/                 hc-clamp.patch — the native GPU integration, as a diff against upstream
```

Not included (too large / private): the GGUF model files (obtainable from Hugging Face — `prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` and the Qwen4-35B-A3B release), compiled binaries (rebuild via `scripts/build_custom.sh`), and the session-capture databases that fed the spiral analysis.

## Quick start

```bash
swappo          # unified router on :11434 (Ollama + OpenAI APIs), auto-swap presets
qwen4           # daily 32K server on :8080 (~37–48 tok/s)
qwen4 ultra     # 128K context, no MTP (~30–34 tok/s)
bonsai          # 16K ternary server (~16–19 tok/s)
```

## Lineage

Built through August 2026 under the `claude-at-work` account — most visibly [Bubblev2](https://github.com/claude-at-work/Bubblev2), demand-paged dependency isolation for Python, whose journal recorded the same discipline in software-design form. This record begins December 2026 under **Socratic-Idiot**. The transition is acknowledged, not laundered: see [`docs/LINEAGE.md`](docs/LINEAGE.md).

## License

MIT — see [LICENSE](LICENSE). The models, the scripts, the tools, and the record are all here to be used.
