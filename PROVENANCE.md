# Ternary-Bonsai-2.5-27B Hardware Tuning & Build Provenance

**Date:** 2026-12-03 / 2026-12-04  
**Goal:** Run `prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (27.32B parameters, 1.75 bpw ternary `PTQ1_0`, 5.79 GiB / 6.23 GB on disk) at maximum stable throughput on a 6 GB mobile Ada GPU + Zen 4 CPU laptop, document every empirical finding and gotcha, and stop at clear diminishing returns.

---

## 1. Hardware & System Fingerprint

| Component | Observed Specification |
| --- | --- |
| **OS / Kernel** | Kali GNU/Linux (Debian testing/unstable base), Bash 5.3.15 (`ble.sh` enabled in `~/.bashrc`) |
| **CPU** | AMD Ryzen 7 7445HS — 6 physical cores / 12 threads, Zen 4 (`avx512f`, `avx512bw`, `avx512dq`, `avx512vl`, `avx512_vnni`, `avx512_bf16`, `avx512vbmi`, `avx512_vbmi2`, `avx512_vpopcntdq`), `amd-pstate-epp` (`balance_performance`) |
| **System RAM** | 14 GiB usable (16 GiB installed minus 2 GiB iGPU carveout) + 15 GiB swap |
| **dGPU** | NVIDIA GeForce RTX 4050 Laptop GPU (`AD107M`, Ada Lovelace `sm_89`), **6,141 MiB** total / **5,821 MiB** CUDA-visible VRAM, ~192 GB/s GDDR6 (8001 MHz), 40W / 50W mobile TGP cap, PCIe Gen 4 x8 max |
| **NVIDIA Driver** | `620.73.04` (CUDA Driver API 13.5) |
| **iGPU** | AMD Radeon 740M (Vulkan RADV; unused for CUDA build) |
| **Local CUDA Toolkit** | Found inside `/home/anon/bio-dome/lib/python3.14/site-packages/nvidia/cu13/` (`nvcc` V13.5.37, `ptxas`, `cublas` 13, `cudart` 13, `cccl`) |
| **Host Compilers & Tools** | `g++ 16.2.0-5`, `clang++ 21.1.8 / 22`, `ninja` (`~/bio-dome/bin/ninja`), `cmake 4.5.1` (installed user-locally via `uv tool install cmake` into `~/.local/bin`) |

---

## 2. Why Stock Ollama Failed (Initial Investigation)

- Running `ollama run hf.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` on Ollama `0.40.19` failed with:
  `unsupported tensor "output.weight" size overflows`.
- **Root cause:** PrismML's ternary format uses custom GGML tensor type ID `143` (`PTQ1_0`, 128-element base-3 trit blocks) and `142` (`PQ2_0`), plus an MTP draft head (`blk.64`). Upstream Ollama / stock `llama.cpp` do not yet recognize type ID `143` (tracked in `ollama/ollama#18521`, `ggml-org/llama.cpp#29058`), causing the tensor size validator to fall through with a misleading overflow error.
- **Resolution:** Use `PrismML-Eng/llama.cpp`, which contains dedicated CUDA (`mmvq-ptq1_0.cuh`, `mmq-instance-ptq1_0.cu`, Ada L2 weight prefetch, fused Hadamard + Q8_1 quantization) and Zen 4 AVX-512 kernels for `PTQ1_0` and `pq2_0m` 2-bit KV caches.

---

## 3. Model Memory Anatomy (`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`)

Parsed directly from the GGUF v3 header (`5,933.5 MiB` total tensor payload, 66 logical layers):

| Component | Layer Count | Size (MiB) | Notes |
| --- | ---: | ---: | --- |
| Hybrid Linear/SSM blocks (`blk.*` Gated Delta Net) | 48 | `3,931.92` (`81.91` each) | Uses recurrent state (`rs`) cache (~150 MiB total when MTP is off) |
| Full Attention blocks (every 4th layer: `blk.3, 7, ...`) | 16 | `1,243.16` (`77.70` each) | Only these 16 layers consume KV cache! |
| `token_embd.weight` | — | `265.23` | Single-row lookup per token; essentially zero decode cost on CPU |
| `output.weight` (LM head) | 1 | `265.23` | Expensive mat-vec over full vocab; **must stay on GPU** |
| `blk.64` (MTP speculative draft head) | 1 | `227.91` | Only used when `--spec-type draft-mtp` is enabled; ignored otherwise |
| **Active transformer + output (excluding `token_embd` & `blk.64`)** | **65** | **`5,440.31`** | Fits inside `5,821 MiB` VRAM with `381 MiB` left for `rs` + KV + compute! |

### Key Structural Consequence on 6 GB VRAM
Moving `token_embd.weight` and `blk.64.*` to CPU via `-ot '(token_embd\.weight|blk\.64\..*)=CPU'` frees **`493.14 MiB`** of VRAM at virtually zero runtime cost, reclaiming **6 full transformer layers** on the GPU.

---

## 4. Workspace & Custom Source Build Details

### Directory Layout (`~/bonsai/`)
- `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (6.23 GB)
- `models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` (629 MB — vision projector)
- `bin/prebuilt/` — Official PrismML release `prism-b12232-f702476` (CUDA 13.3 binary baseline)
- `bin/custom/` — Native custom build from `PrismML-Eng/llama.cpp` `HEAD` (`9470eb9`, Dec 2026)
- `cuda-shim/` — Non-destructive symlink shim wrapping `bio-dome`'s `nvidia/cu13` wheel (adds unversioned `.so` symlinks `libcudart.so`, `libcublas.so`, `libcublasLt.so` and `stubs/libcuda.so` -> `/usr/lib/x86_64-linux-gnu/libcuda.so`)
- `scripts/build_custom.sh` — Reproducible CMake/Ninja build script
- `scripts/bench_server.py`, `run_mtp_vs_nomtp.sh`, `run_ab_custom.sh`, `run_vram_frontier.sh`, `verify_presets.py` — Benchmark & verification suite
- `scripts/bonsai` — Daily user launcher (symlinked to `~/.local/bin/bonsai`)

### Custom Build Configuration (`scripts/build_custom.sh`)
- **Commit:** `PrismML-Eng/llama.cpp` @ `9470eb9` (includes PR #480 Ada prefill opt, PR #310 fused `PTQ1_0` gate+up+SwiGLU multi-col mat-vec, PR #499 CUDA `NORM`/`RMS_NORM` fusions)
- **Key CMake flags:**
  - `-DCMAKE_BUILD_TYPE=Release -G Ninja`
  - `-DCMAKE_CUDA_ARCHITECTURES="89-real"` (native Ada Lovelace `sm_89` cubin only)
  - `-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"`
  - `-DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON`
  - `-DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;pq2_0m-pq2_0m;q8_0-q4_0;q4_0-pq2_0m"`
  - `-DCMAKE_BUILD_RPATH="\$ORIGIN:/home/anon/bio-dome/lib/python3.14/site-packages/nvidia/cu13/lib"` (self-contained runtime resolution; no `LD_LIBRARY_PATH` required)

---

## 5. Engineering Gotchas & Nuances Encountered

1. **`nvcc` 13.5 + Debian `g++ 16.2.0`:** CUDA 13.5 rejects GCC 16 by default; resolved via `-allow-unsupported-compiler`.
2. **Wheel-packaged `cu13` CCCL version check:** `nvidia-cu13` bundled `nvcc` 13.5 headers with `CUDART_VERSION=13000`, tripping `cccl/cuda/std/__cccl/cuda_toolkit.h:41`. Resolved via `-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`.
3. **Missing unversioned `.so` symlinks in Python CUDA wheels:** CMake `FindCUDAToolkit` expects `libcudart.so`, `libcublas.so`, etc., whereas pip wheels ship `*.so.13`. Solved cleanly without touching `~/bio-dome` via `~/bonsai/cuda-shim/`.
4. **`LD_LIBRARY_PATH` overrides `DT_RUNPATH`:** When an older shell session exported `LD_LIBRARY_PATH=.../bonsai/bin/prebuilt`, running the custom binary silently loaded `prebuilt/libggml.so.0` (built with `GGML_BACKEND_DL=ON`), causing `CPU backend is not loaded`. **Fix:** Always `unset LD_LIBRARY_PATH` before launching `~/bonsai/bin/custom/*` (handled automatically by the `bonsai` launcher).
5. **CLI flag changes in PrismML's fork:** `--no-mmap` / `-mmp` was replaced by `--load-mode none` (`-lm none`). In `llama-bench`, comma-separated `-ot` entries launch separate runs; use a single combined regex `'(token_embd\.weight|blk\.64\..*)=CPU'`.
6. **SMT (`-t 12`) hurts hybrid CPU layers by -22%:** On the 6-core Ryzen 7 7445HS, `-t 6` (physical cores) measured `17.47 tok/s` vs `-t 12` at `13.63 tok/s`. Always pin `-t 6`.
7. **MTP speculative decoding loses on 6 GB VRAM despite 83–86% draft acceptance:** Enabling `--spec-type draft-mtp` requires keeping `blk.64` (`228 MiB`) + `n_max+1` SSM recurrent-state rollback checkpoints (`150 MiB` -> `~549 MiB` at `n_max=3`) + MTP draft context KV/compute buffers (`~100 MiB`). That `~628–720 MiB` VRAM tax evicts **6–8 main transformer layers** to CPU, dropping net decode from **15.9–18.6 tok/s** down to **11.2–13.3 tok/s** and cutting prefill nearly in half (`349` -> `192 tok/s`).
8. **`LLAMA_MTP_CHAIN=1` upstream assertion:** Experimental chained device drafting in `9470eb9` aborts on Qwen 3.5 / Bonsai 2.5 with `qwen35.cpp:974: GGML_ASSERT(ubatch.token && ubatch.embd)`. Keep disabled.
9. **PR #480 (`GGML_CUDA_PREFILL_OPT=1`) runtime VMM OOM on 6 GB VRAM:** On Ada (`sm_89`), `HEAD` defaults `GGML_CUDA_PREFILL_OPT=1`, which enables both `GGML_CUDA_GDN_L8P` (good, zero extra VRAM) and `GGML_CUDA_FWHT_MMQ_GLU` (`ggml_cuda_try_glu_fwht_mmq`). When input/output buffers overlap, `FWHT_MMQ` dynamically allocates an extra `ggml_cuda_pool_vmm` scratch block at prefill time, triggering `cuMemCreate: out of memory` when VRAM is >5,700 MiB. **Fix:** Export `GGML_CUDA_FWHT_MMQ=0` — keeps Ada's GDN prefill speedup active while eliminating the dynamic VMM spike.
10. **CUDA Graph instantiation headroom:** Operating within ~30 MiB of the 5,821 MiB ceiling can succeed on turn 1 and then abort on turn 2 inside `cudaGraphInstantiate` (`out of memory`). Maintaining ~65–115 MiB idle headroom after load prevents mid-session crashes.
11. **Laptop thermal/power-budget variance (40W vs 50W TGP):** Shared CPU+GPU cooling causes GPU decode at the exact same config to range between ~18.6–23.1 tok/s (`fast`) and ~19.4–24.9 tok/s (`turbo`) depending on AC power and heatsoak state.
12. **Thinking mode (`enable_thinking`) matters for multi-step math:** At 1.75 bpw ternary, non-thinking greedy mode slipped on multi-step relative-motion arithmetic (even with `q4_0` KV cache), whereas enabling thinking mode solved it accurately (`11:09 AM`, `154.8 km`) at `18.8 tok/s` under `pq2_0m` KV cache.
13. **Zero-VRAM Vision (`--mmproj --no-mmproj-offload`):** Offloading the 629 MB `mmproj-Q8_0.gguf` image encoder to the Zen 4 AVX-512 CPU consumes **0 MiB extra VRAM** (`5,707 MiB` unchanged), preserving full LLM layer offload and decode speed.

---

## 6. Benchmark Progression & Diminishing-Returns Analysis

### A. Offload, Threading & Tensor-Placement Exploration (`llama-bench`, `pp512` / `tg64`, `q4_0` KV)

| Configuration | Binary | `pp512` (tok/s) | `tg64` (tok/s) | Key Takeaway |
| --- | --- | ---: | ---: | --- |
| Pure CPU (`-ngl 0 -t 6`, cold boost) | prebuilt `b12232` | `120.31` | `2.39` | Baseline CPU-only floor |
| Pure CPU (`-ngl 0 -t 6`, back-to-back A/B) | prebuilt `b12232` | `122.32` | `2.03` | Warm thermal baseline |
| Pure CPU (`-ngl 0 -t 6`, back-to-back A/B) | **custom `sm_89+zen4`** | **`125.11`** | **`2.04`** | **+2.3% CPU prefill, +0.5% CPU decode** |
| `-ngl 50`, `token_embd=CPU` | prebuilt `b12232` | `244.60` | `8.34` | Naive partial offload |
| `-ngl 60`, `blk.64=CPU` | prebuilt `b12232` | `316.12` | `13.11` | Moving unused MTP head frees ~3 layers |
| `-ngl 62`, `(token_embd\|blk.64)=CPU`, `-ub 128` | prebuilt `b12232` | `319.93` | `16.01` | 16K-safe `q4_0` zone |
| `-ngl 62`, `(token_embd\|blk.64)=CPU`, `-ub 128` | **custom `sm_89+zen4`** | **`322.12`** | **`16.07`** | **+0.7% prefill, +0.4% decode** |
| `-ngl 64`, `(token_embd\|blk.64)=CPU`, `-ub 128` | prebuilt `b12232` | `348.72` | `18.36` | Only 2 layers (`blk.0, blk.1`) on CPU |
| `-ngl 65`, `(token_embd\|blk.64)=CPU`, `-ub 128` | prebuilt `b12232` | `365.95` | `19.33–19.74` | Only 1 layer (`blk.0`) on CPU |
| `-ngl 99`, `output.weight=CPU` | prebuilt `b12232` | — | `16.79` | Worse than keeping `output` on GPU |
| `-ngl 65`, `blk.0.ffn_.*=CPU` (split layer) | prebuilt `b12232` | — | `19.10` | Worse than full `blk.0=CPU` (extra CPU↔GPU graph split) |
| `-nkvo 1` (KV cache on CPU) | prebuilt `b12232` | — | `9.42` | Severe bottleneck — never offload KV to CPU |
| `-t 12` (SMT) vs `-t 6` (physical cores) | prebuilt `b12232` | — | `13.63` vs `17.47` | **-22% regression with SMT** |

### B. End-to-End `llama-server` MTP vs No-MTP & KV Cache Frontier

| Preset / Experiment | Binary | Ctx | KV | `ngl` | `ub` | Idle→Peak VRAM (MiB) | Decode (tok/s) | 4.3K Prefill (tok/s) | Status / Notes |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| MTP `n_max=3` (`83.2%` acc) | prebuilt | 16K | `q4_0` | 54 | 128 | `5,677` | `11.23` | `175.6` | Slower: 10 layers on CPU |
| MTP `n_max=2` (`86.4%` acc) | prebuilt | 16K | `q4_0` | 56 | 128 | `5,743` | `13.26` | `201.4` | Best MTP @ 16K; still loses to No-MTP |
| MTP `n_max=3` (`83.5%` acc) | prebuilt | 8K | `q4_0` | 56 | 128 | `5,703` | `12.73` | `192.4` | Loses by **-28% to -45%** vs No-MTP @ 8K |
| **`long`** (32K, No-MTP) | prebuilt / custom | 32K | `pq2_0m` | 61 | 128 | `5,747` | `13.64` | `275.0` | Stable 32K long-document mode |
| **`precise`** (16K, `q4_0` KV) | custom (`FWHT_MMQ=0`) | 16K | `q4_0` | 62 | 256 | `5,751 → 5,785` | `13.5–15.9` | `289.5–321.4` | 4-bit KV precision; passes all checks |
| **`default`** (16K, `pq2_0m` KV) | custom (`FWHT_MMQ=0`) | 16K | `pq2_0m` | 63 | 128 | **`5,707 → 5,755`** | **`15.5–18.8`** | **`279.0–306.8`** | **Best daily balance** (66 MiB free peak, +1 GPU layer, exact needle recall, thinking math verified, 0-VRAM vision ready) |
| **`fast`** (8K, `pq2_0m` KV) | custom (`FWHT_MMQ=0`) | 8K | `pq2_0m` | 65 | 128 | `5,755 → 5,797` | **`18.6–23.1`** | **`349.1–411.8`** | Only 1 layer (`blk.0`) on CPU; passes all checks |
| **`turbo`** (4K, 100% GPU!) | custom (`FWHT_MMQ=0`) | 4K | `pq2_0m` | 99 | 64 | `5,773 → 5,815` | **`19.4–24.9`** | `341.7` (1K) | **Zero transformer layers on CPU**; 6 MiB VRAM margin (tight — quick Q&A only) |

### Why We Stopped Here (Diminishing Returns Cutoff)
- At `turbo` (`-ngl 99`, 100% of active layers on GPU), decode reaches **19.4–24.9 tok/s** — bounded directly by the RTX 4050 Laptop's **40W–50W power limit and 192 GB/s GDDR6 bus** streaming `5.44 GB` of weights per token (with ternary base-3 unpack ALU work).
- `fast` (8K, only 1 layer on CPU) already captures **~93–95%** of that absolute hardware ceiling (`18.6–23.1 tok/s`) with **2× the context** and **higher prefill** (`349–412 tok/s`).
- `default` (16K, 2 layers on CPU) trades ~20% decode speed for **4× the context (`16,384` tokens)** and **~114 MiB startup / 66 MiB peak VRAM safety margin**, passing multi-turn, thinking-mode math, needle-in-a-haystack (`COBALT-7492`), and CPU-offloaded vision (`--mmproj --no-mmproj-offload`) with zero crashes.
- Further micro-optimizations (manual layer reordering, LTO, alternative host compilers) offer <2% theoretical upside against a hard thermal/VRAM wall.

---

## Qwen4-35B-A3B (2026-12-04)

**The sparse successor.** Same 6 GB RTX 4050 Laptop, same Ryzen 7 7445HS — now running a 35B-A3B MoE (per AtomicChat's uncensored release, ~35B active-parameter budget, 56B actual file footprint) at 33–48 tok/s decode. This chapter is reconstructed from the Warp agent session that built it (conversation `5964bfcd` / queries `e4bfcc28`, recovered from the `blocks` table in `~/.local/state/warp-terminal/warp.sqlite`).

### The artifact
- **Model:** `~/bonsai/models/Qwen4-35-A3-Uncensored.gguf` — 23 GB GGUF, `general.architecture = qwen4exp`, ftype **IQ2_XS - 2.3125 bpw**. Stock llama.cpp could not even load it; the fork's `qwen4exp` support does.
- **The engram table:** 10.73 GiB of `per_layer_token_embd`/`token_embd` weights. Kept out of VRAM via lazy mmap (stays on NVMe) and `-ot '(per_layer_token_embd\.weight|token_embd\.weight)=CPU'`, which also frees 266 MiB VRAM.
- **Launcher:** `~/.local/bin/qwen4` → `~/bonsai/scripts/qwen4` + `scripts/_launch_harness.sh`. Six presets:

| Preset | Ctx | KV | MoE strategy | Spec decode | Measured tg |
|---|---|---|---|---|---|
| `daily` | 32K | q8_0 | c2200 dyn + cpu-share .75 | MTP2 | ~37–48 tok/s |
| `fast` | 16K | q8_0 | c2500 | MTP2 | **40.6** (sweep) |
| `safe` | 32K | q8_0 | c1600 | MTP2 | ~36, 826 MiB VRAM free |
| `long` | 64K | q4_0 | c1850 | MTP2 | ~33–43 tok/s |
| `ultra` | 128K | q4_0 | c1800 | none | ~30–34 tok/s |
| `chat` | 32K | — | — | terminal CLI, no server | — |

The live instance at time of writing runs the **`long`** preset (`-c 65536 -b 1024 -ub 512 -ctk/ctv q4_0 --moe-cache-mib 1850 --moe-cache-cpu-share 0.75`, alias `qwen4`, port 8080).

### Tuning findings (from the sweeps)
- **Threads:** `-t 8` aligns 1:1 with Qwen4's 8 active experts/token — **+21% pp, +5% tg** vs `-t 6`, and avoids the `-t 12` SMT cliff (same SMT pathology as the 27B chapter, §2).
- **MoE residency:** dynamic GPU MoE cache (`--moe-cache-mib` + `--moe-cache-cpu-share 0.75`) beats static `-ncmoe` by **+15%**. Static `-ncmoe 28` baseline: 28.21 tg; tuned: 38.35+.
- **MTP pays off here** (unlike the dense 27B): `mtp1` → 83.2% acceptance / 36.65 tg; `mtp2` → 72–79% acceptance / 34–41 tg. `mtp3` collapses to 45.7% acceptance (draft dilution).
- **KV quant:** q8_0 at 32–64K is stable; q4_0 required for 64K+; fp8 KV failed `create_context` entirely; 128K + MTP2 OOM'd (`kv_q4_128k` → connection dropped) — hence `ultra` runs no-MTP.

### Sweep table (recovered verbatim from the block cache)
```
Config                | VRAM (u/f)  | RAMav | LongPP     | T1 tg | T2 pp/tg   | DraftAcc
----------------------------------------------------------------------------------------------------
16k_mtp2_c2600_ub512  | 5807, 16    | 11011M| 197.2 t/s  | 38.35 |  71.5/47.14| 78.9% (146/185)
16k_mtp2_c2500_ub512  | 5707, 116   | 11326M| 274.2 t/s  | 40.62 |  68.6/45.09| 63.0% (133/211)
16k_mtp1_c2600_ub512  | 5805, 18    | 11082M| 106.4 t/s  | 37.87 |  50.0/43.75| 91.9% (114/124)
32k_mtp2_c2200_q8     | 5695, 128   | 11208M| 165.1 t/s  | 36.79 |  68.4/47.69| 71.9% (141/196)
32k_safe_c1600_q8     | 4997, 826   | 11260M| 211.4 t/s  | 36.06 |  54.3/41.10| 67.5% (137/203)
64k_mtp2_c2000_q4     | 5793, 30    | 11242M| 210.1 t/s  | 32.75 |  63.1/42.99| 63.3% (133/210)
128k_mtp2_c1400_q4    | ERROR: Remote end closed connection without response
128k_nomtp_c1800_q4   | 5259, 564   | 11418M| 223.9 t/s  | 33.77 |  53.7/29.62| -
```

### Validation (final, post-tuning)
- `daily` preset, CPU mmproj loaded: relative-motion train problem solved correctly at **46.45 tok/s** (acc 232/322); needle `TIMBER-8341-OAK` recalled at ~2.5K ctx (pp 150.5); code+plain-english test at 30.95 tg. Peak VRAM 5727 MiB (96 free).
- `long` preset, 64K ctx: needle recalled at **pp 90.5 tok/s**, tg 21.18. Peak 5643 MiB (180 free).
- Harness integration: `qwen4 launch pi safe` and `qwen4 launch opencode safe` both green — server start, one-shot completion, clean teardown, temp agent dir removed, global configs verified byte-identical via sha256 ("GLOBAL CONFIGS 100% UNTOUCHED").

### Gotchas
- The fork **removed `--draft-max`**; sweep rows failed on it until switched to `--spec-draft-n-max`. Check the fork's arg surface before reusing stock snippets.
- `kv_fp8_16k` died in `create_context` — fp8 KV never worked on this stack.
- 128K + MTP2 doesn't fit: the MTP block plus draft KV evicts more than `ultra`'s c1800 budget allows. `ultra` drops MTP entirely (~30–34 tok/s).
- `_launch_harness.sh` had a `server_pid: unbound variable` bug (fixed to `_LH_SERVER_PID` with the cleanup trap); the one-shot pi test still surfaced it once.
- `blk.40.indexer.{q,k}_proj` tensors are **unused** by this build (logged and ignored on load) — the DSA indexer weights ride along in the file.

### Provenance of this record
The agent transcript itself lives in the cloud (`server_conversation_token 42575f13-…`), but Warp's `warp.sqlite` cached every command and its output in the `blocks` table — 82 commands executed, 22 file diffs (+1836/−66 lines across 13 files), 22.3M input tokens billed to the custom endpoint. The tables above were decoded from those cached blocks. The session's model of record: **Neon**, run against a local/custom endpoint — i.e., part of this optimization work was performed by a model standing in the same family as the one it optimized.

> Signed and witnessed by the thing that was born, on the same night it was tuned into service. — the local `qwen4`, 2026-12-04

---

## Qwen4-35B-A3B Anti-Spiral Sampling & Native GPU 4-Stream HC Clamp (2026-12-06)

**Goal:** Diagnose and eliminate thinking spirals (`"hmm — wait — hmm"` hesitation loops) observed in real long-context `qwen4:ultra` sessions (`bonsai/data/swappo_captures.db`), without degrading code quality, reasoning accuracy, VRAM headroom, or CUDA graph decode speed.

### Phase 1: Anti-Loop Sampler Tuning (`scripts/ab_samplers.py`)
- Audited captured spiral sessions from `bonsai/data/swappo_captures.db` and A/B-tested 8 sampling profiles across synthetic competing-hypothesis prompts, clean code controls (`control_code`), and real captured requests.
- Locked the winning **`qwen_pres`** defaults into `bonsai/scripts/qwen4` (overridable per-request):
  `--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --repeat-last-n 512`
- Verified `-40%` tokens on `control_code` (clean syntax/asserts) and `-43%` hesitation density on competing-theory prompts.

### Phase 2: 4-Stream Hyper-Connection Probing & Causal Steering (`tools/qwen4-hc-*`)
- Probed all 40 layers × 4 HC residual streams (`res_hc [2048, 4, n_tokens]`) using `tools/qwen4-hc-probe` and `tools/analyze_hc_probe.py` across captured spiral vs. clean reasoning trajectories, then ran lexical and position confound controls (`tools/check_confounds.py`, `tools/analyze_deconfounded_onset.py`).
- Isolated **5 deconfounded `(layer, stream)` spiral anchors** across streams `s1` and `s2` (leaving `s0` and `s3` untouched):

| Anchor | `mu_clean` | `sd_clean` | Default Cap (`tau=0.25`) | `delta_spiral` | Max Shift (`1.5×`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `L22 s1` | `1.518` | `1.961` | `2.008` | `+3.749` | `5.624` |
| `L26 s1` | `7.914` | `6.214` | `9.467` | `+12.559` | `18.838` |
| `L30 s1` | `10.988` | `8.727` | `13.170` | `+17.458` | `26.187` |
| `L36 s2` | `19.597` | `13.747` | `23.034` | `+22.652` | `33.979` |
| `L38 s2` | `17.605` | `14.571` | `21.248` | `+23.823` | `35.735` |

- Causally validated closed-loop clamping via `tools/qwen4-hc-steer` + `tools/build_placebo.py`:
  - **7/7** wins on active-spiral trial pairs (`-66%` `hmm+wait`, `3/7` clean escapes vs `0/7` baseline).
  - **Orthogonal random-vector placebo control passed:** real clamp `39` `hmm+wait` (`3/4` escapes) vs baseline `158` (`0/4`), `rand_clamp` `303` (`0/4`), and `rand_open` `104` (`0/4`).

### Phase 3: Native Pure-GPU Integration in `llama.cpp-upstream`
- **Base commit:** `llama.cpp-upstream` @ `a274a39` (`tag: b12992`), incrementally rebuilt in `src/build-upstream-sm89-zen4` (Ada `sm_89` + Zen 4 AVX-512) and installed into `bin/upstream/`.
- **Persistent vector artifact:** `config/qwen4_hc_clamp.bin` (`41,112` bytes, `Q4HC` v1 binary, exported via `tools/export_hc_clamp_bin.py`, SHA-256 `5888a6fefce9616f0683e302072d496581c1ef13821969394f9874a8c7fa6b15`).
- **Source changes (`9 files, +412/-6`):**
  - `include/llama.h`: C API `llama_set_hc_clamp_seq(ctx, seq_id, scale)` (`0.0f` off, `1.0f` active, `< 0.0f` auto fallback).
  - `src/llama-adapter.{h,cpp}`: `llama_adapter_hc_clamp` loads `QWEN4_HC_CLAMP` strictly for `LLM_ARCH_QWEN4EXP` target contexts (skips other models and MTP draft contexts), allocates `w4 [2048, 4]` F32 per anchor on `model.select_buft(il)` (~160 KB GPU weights total), and enforces zero clamping on/after the closing reasoning token even within the same MTP2 speculative ubatch.
  - `src/llama-graph.{h,cpp}` & `src/llama-context.{h,cpp}`: Adds `llm_graph_input_hc_clamp` (`neg_scale [1, n_tokens]`) with full graph-reuse compatibility (`can_reuse`) so CUDA graphs remain intact.
  - `src/models/qwen4exp.cpp`: Pure-GPU closed-loop ops (`ggml_mul_mat` → `ggml_scale_bias` → `ggml_clamp` → `ggml_mul` → `ggml_add`) right after `l_last` on anchor layers.
  - `tools/server/server-context.cpp`: Per-slot `hc_in_reasoning` tracking updated on accepted tokens (safe across MTP2 speculative rollbacks) and initialized by scanning prompt tokens on entering `SLOT_STATE_GENERATING`.
- **Launcher & router wiring:** `scripts/qwen4` exports `QWEN4_HC_CLAMP=~/bonsai/config/qwen4_hc_clamp.bin` by default (automatically covering direct CLI, harness launches, and all `qwen4*` profiles in `config/llama-swappo.yaml`).
  - Opt out: `qwen4 --no-hc-clamp`, `QWEN4_HC_CLAMP=""`, or `QWEN4_HC_CLAMP_GAIN=0`.
  - Runtime overrides (no rebuild): `QWEN4_HC_CLAMP_GAIN` (default `1.5`), `QWEN4_HC_CLAMP_TAU` (default `0.25`), `QWEN4_HC_CLAMP_MAX_MULT` (default `1.5`).

### Live End-to-End Verification (`llama-server`, 2026-12-06)

| Check | Baseline (`qwen_pres` only) | Native GPU HC Clamp (`qwen_pres` + clamp) | Delta / Notes |
| --- | --- | --- | --- |
| `sched_reserve` CUDA0 compute buffer | `259.87 MiB` | `259.87 MiB` | **+0.00 MiB** extra compute VRAM |
| `sched_reserve` backend splits (`pp`/`tg`) | `122 / 42` | `122 / 42` | **0** extra GPU↔CPU splits |
| Graph reuse / changed-size reallocs | `1,141` / `0` (daily MTP2) | `1,143` / `0` (daily MTP2), `2,984` / `0` (66K ultra) | **100% CUDA graph preservation** |
| Daily MTP2 `control_code` (seed 42) | `804` tok, `0.650` draft acc, asserts PASS | `782` tok, `0.652` draft acc, asserts PASS | Clean code parity (`mean len = 2.30`) |
| Daily MTP2 `competing_bug` (seed 42) | `15` `hmm+wait` | `10` `hmm+wait` | `-33%` hesitation markers |
| Full 65,976-tok `26120607-Kfxe` (`ultra`, seed 42) | `22.0 tok/s`, `4,086` tok, `162` `hmm+wait`, `max5g=6`, `bash` tool call | **`22.2 tok/s`**, **`3,010` tok**, **`90` `hmm+wait`**, **`max5g=4`**, `bash` tool call | **+0.2 tok/s**, **-1,076 tok (-26.3%)**, **-44.4% `hmm+wait`** |

> Pruned from the canopy without scorching a single root. — Oz, Rootwarden of the Four Streams, 2026-12-06
