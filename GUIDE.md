# Bonsai & Qwen4 — Plain-English Daily Guide

This workspace hosts two locally compiled, hardware-tuned models for this laptop's **RTX 4050 (6 GB VRAM)** and **Ryzen 7 7445HS (Zen 4 AVX-512)** CPU, plus the unified **`swappo`** router:
- **`qwen4` (`Qwen4-35B-A3B`)** — 35B-A3B sparse MoE (`qwen4exp`, IQ2_XS) running at **30–48 tok/s** with up to **128K context**, anti-loop sampler defaults, and a **native pure-GPU 4-stream Hyper-Connection (HC) spiral clamp** built into `llama-server`.
- **`bonsai` (`Ternary-Bonsai-2.5-27B`)** — 27B dense ternary (`PTQ1_0`, ~1.75 bpw) running at **16–25 tok/s** with 2-bit KV cache compression.
- **`swappo` (`llama-swappo`)** — Unified **Ollama + OpenAI** router on port `11434` that auto-starts and swaps between `qwen4*` and `bonsai*` presets on demand (and stays reachable over LAN/Tailscale).

---

## 0. Qwen4 & Unified Router (`qwen4` / `swappo`)

### Unified Router (Recommended for Phone, Termux, OpenCode, Scripts)
```bash
swappo
```
- Listens on `:11434` (`0.0.0.0` + `[::]`) for both **Ollama** (`/api/tags`, `/api/chat`) and **OpenAI** (`/v1/models`, `/v1/chat/completions`) clients, with a web UI at **http://127.0.0.1:11434/ui**.
- Available profiles in `~/bonsai/config/llama-swappo.yaml`: `qwen4` (`daily`, 32K), `qwen4:fast` (16K), `qwen4:safe` (32K, <5 GiB VRAM), `qwen4:long` (64K), `qwen4:ultra` (128K), `qwen4:vision`, `bonsai` (16K), `bonsai:long` (32K).
- Auto-unloads idle servers after 10 minutes (`globalTTL: 600`) to free VRAM.

### Direct `qwen4` Launcher
```bash
qwen4                    # Daily 32K server (q8_0 KV, MTP2, ~37–48 tok/s) on http://127.0.0.1:8080
qwen4 fast               # 16K ctx, fastest prefill (~41–46 tok/s)
qwen4 safe               # 32K ctx, <5 GiB VRAM headroom
qwen4 long               # 64K ctx, q4_0 KV + MTP2 (~33–43 tok/s)
qwen4 ultra              # 128K ctx, q4_0 KV, No-MTP (~30–34 tok/s)
qwen4 chat               # Interactive terminal chat (llama-cli)
qwen4 launch pi          # Start/reuse server & launch Pi pointed at local/qwen4
qwen4 launch opencode    # Start/reuse server & launch OpenCode pointed at local/qwen4
```
- **Native GPU HC Spiral Clamp (ON by default):** `qwen4` automatically loads `~/bonsai/config/qwen4_hc_clamp.bin` (`QWEN4_HC_CLAMP`), clamping 5 verified `(layer, stream)` spiral anchors (`L22/26/30 s1`, `L36/38 s2`) **only during reasoning decode** with **0 extra compute VRAM** and full CUDA graph reuse (`-26%` wasted tokens / `-44%` hesitation loops on 66K long-context runs).
  - Disable per launch: `qwen4 --no-hc-clamp` or `QWEN4_HC_CLAMP=""` or `QWEN4_HC_CLAMP_GAIN=0`.
  - Live-tune without rebuilding: `QWEN4_HC_CLAMP_GAIN` (default `1.5`), `QWEN4_HC_CLAMP_TAU` (default `0.25`), `QWEN4_HC_CLAMP_MAX_MULT` (default `1.5`).

---

## 1. Bonsai Daily Command (`bonsai`)

Open any terminal and type:

```bash
bonsai
```

Then open **http://127.0.0.1:8080** in your browser. That's it.
Press `Ctrl+C` in the terminal whenever you want to shut it down and free your GPU memory.

Behind the scenes, `bonsai` automatically handles all the messy hardware tuning (GPU layer split, 6-core CPU pinning, Ada Lovelace CUDA kernels, 2-bit KV cache compression, and VRAM spike protection) so you never have to remember a 20-flag command.

---

## 2. Picking a Preset (Only When You Want a Different Feel)

Think of your 6 GB GPU like a desk: **bigger memory (context window) takes more desk space**, which leaves slightly less room for the model's "brain layers" on the GPU. Each preset is a pre-tested balance that won't crash your GPU:

| Command | Context ("Memory") | Typical Speed | Best Used For |
| --- | --- | --- | --- |
| **`bonsai`** *(default)* | **16K tokens** (~12,000 words) | **16–19 tok/s** | Everyday chat, coding, reasoning, multi-turn sessions |
| **`bonsai fast`** | **8K tokens** (~6,000 words) | **19–23 tok/s** | Snappy back-and-forth Q&A, quick debugging, fast edits |
| **`bonsai turbo`** | **4K tokens** (~3,000 words) | **19–25 tok/s** | Maximum speed (**100% on GPU**, zero CPU layers); short bursts only *(very tight VRAM — close heavy GPU apps first)* |
| **`bonsai long`** | **32K tokens** (~24,000 words) | **13–14 tok/s** | Pasting big code files, long logs, or full articles |
| **`bonsai precise`** | **16K tokens** (~12,000 words) | **14–16 tok/s** | Uses 4-bit (`q4_0`) memory cache instead of 2-bit (`pq2_0m`) for extra fidelity on dense technical details |
| **`bonsai chat`** | **8K tokens** | **19–23 tok/s** | Quick chat directly inside your terminal (no browser needed) |

---

## 3. Useful Add-On Switches

You can combine these with any preset:

- **Upload screenshots & images (`--vision`):**
  ```bash
  bonsai --vision
  ```
  Turns on the 629 MB vision module. It runs on your fast Zen 4 CPU, so it uses **0 extra GPU VRAM** and doesn't slow down text generation at all.

- **Skip "Thinking" for instant casual answers (`--no-think`):**
  ```bash
  bonsai fast --no-think
  ```
  By default, Bonsai thinks step-by-step before answering.
  - **Keep thinking ON (default)** for math, logic puzzles, debugging, or multi-step code — ternary models are *much* more accurate when allowed to work things out on a scratchpad.
  - **Use `--no-think`** for brainstorming, summarizing, rewording emails, or casual Q&A where you want immediate output.

- **Use a different port or share on your Wi-Fi (`--port`, `--lan`):**
  ```bash
  bonsai --port 8081
  bonsai --lan          # Reachable from your phone/tablet on the same network
  ```

- **Peek under the hood (`--dry-run`):**
  ```bash
  bonsai fast --dry-run
  ```
  Prints the exact underlying `llama-server` command without running it.

---

## 4. Tweaking From General ↔ Niche Tasks

Anything you put after `--` is passed straight to `llama-server`. These are the only knobs worth reaching for as your task gets more specialized:

### Making answers more exact vs. more creative (`--temp` and `--top-p`)
- **Coding, math, structured JSON, factual extraction (low randomness):**
  ```bash
  bonsai -- --temp 0.2 --top-p 0.85
  ```
- **Creative writing, brainstorming, roleplay (higher variety):**
  ```bash
  bonsai -- --temp 0.85 --top-p 0.95 --repeat-penalty 1.05
  ```
  *(Tip: You can also adjust Temperature directly in the web UI's Settings panel without restarting!)*

### Changing context size manually (`-c` and `-ngl`)
If you ever override `-c` manually, remember the **6 GB trade-off rule**:
- Every extra ~8K of context needs ~65–130 MiB of VRAM, which equals **1 to 2 fewer GPU layers (`-ngl`)**.
- Example: `bonsai daily` uses `-c 16384 -ngl 63`. If you want `-c 24576`, drop `-ngl` to `62`:
  ```bash
  bonsai -- -c 24576 -ngl 62
  ```
- **Never change `-t 6`** (6 physical cores). Using all 12 virtual threads (`-t 12`) actually makes hybrid CPU layers **22% slower** on this Ryzen chip.
- **Never turn on MTP speculative decoding (`--spec-type draft-mtp`) on 6 GB VRAM.** We benchmarked it thoroughly: even at 86% draft accuracy, its extra VRAM footprint kicks 6–8 layers onto the CPU and makes generation **25–45% slower**.

---

## 5. Connecting Other Tools (OpenCode, Open WebUI, Scripts)

Whenever `bonsai` is running, it exposes a standard **OpenAI-compatible API**:
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model name:** `bonsai`
- **API key:** anything (e.g., `local`)

Quick test from another terminal:
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"bonsai","messages":[{"role":"user","content":"Say hello in 5 words."}]}'
```

---

## 6. Quick Troubleshooting

- **Crashes with `CUDA error: out of memory`:**
  This laptop only has 5,821 MiB of CUDA VRAM. If Chrome, a video player, or another AI tool is using 300+ MiB of GPU memory, `turbo` or `fast` may run out of room.
  - **Fix 1:** Drop down one step (e.g., use `bonsai` instead of `bonsai fast`, or run `bonsai -- -ngl 62`).
  - **Fix 2:** Check what's using VRAM with `nvidia-smi`.
- **Speed looks slower (~15–18 tok/s instead of ~20–24 tok/s):**
  Your RTX 4050 Laptop dynamically scales between 40W (warm / battery) and 50W (plugged in / cool). Plugging into AC power gives the top end of the speed range.
- **Termux / remote device gets `tcp i/o timeout` hitting `swappo` over Tailscale:**
  Confirm `swappo` is running (`ss -tlnp | grep 11434`), then test the Tailscale data plane (`tailscale ping --tsmp <peer-ip>`). If control-plane `tailscale ping` replies but `--tsmp` times out (`LastHandshake: 0001-01-01`), restart Tailscale on this machine:
  ```bash
  sudo systemctl restart tailscaled
  ```
- **Full technical logs & benchmarks:**
  See `~/bonsai/PROVENANCE.md` for every hardware detail, custom build flag, HC clamp anchor table, and benchmark table recorded during setup.

---

## 7. Companion Model Ideas (If You Ever Want Something Faster or Lighter)

Ternary-Bonsai-2.5-27B is genuinely usable here at **16–25 tok/s** and packs 27B-class knowledge into 6 GB — something standard 4-bit 27B models (~16 GB) could never do on this laptop.

Still, if you ever want a **native 4-bit companion model** that fits *completely* inside 6 GB VRAM with room to spare (40–70+ tok/s, huge context, and standard Ollama compatibility):
- **Qwen3-8B / Qwen3.5-9B (`Q4_K_M`, ~5.0–5.5 GB):** Best all-around native 6 GB fit — sharp coding/reasoning, full 4-bit precision (fewer arithmetic slips without thinking mode), runs at ~45–60 tok/s entirely on GPU.
- **Qwen2.5-Coder-7B-Instruct (`Q4_K_M`, ~4.7 GB):** Lightning-fast (~60+ tok/s) dedicated coding autocomplete & refactoring with plenty of VRAM left for 32K+ context.
- **Gemma 3 4B (`Q4_K_M` / `Q8_0`, ~3.0–4.5 GB):** Ultra-lightweight multimodal (text + images) model for instant replies on battery power.

Use **Bonsai 27B** when you want deeper world knowledge and stronger step-by-step reasoning; reach for a **7B–9B Q4** model when you want instant speed or massive context windows on battery.
