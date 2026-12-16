# Routing Observatory, Causal Interventions & Readiness-Gated Release

*Act II of `first-question` — December 14–16, 2026. All experiments run locally on the same RTX 4050 Laptop (6 GB VRAM) + Ryzen 7 7445HS (Zen 4) driving Qwen4-35B-A3B (`qwen4exp`, 40 layers × 256 experts, top-8 routing, 4-beat `3×SSM + 1×Full-Attn` architecture).*

> **Methodological commitment:** Every positive finding in this document was paired with an explicit confound control, matched negative control, or blind baseline. Where a control caught an illusion, an underpowered lead, or a dumb baseline doing most of the lifting, it is reported here without spin.

---

## 1. Bidirectional 40×40 Cross-Layer Routing Predictability (Passes 1–4)

We measured cross-layer expert-routing predictability across all **1,560 ordered layer pairs** $(i \to j, i \ne j)$ in **both directions** (forward $i < j$ and backward $i > j$) across multiple sessions and two quantization levels (`IQ2_XS` and `Q4_K_M`), normalized against each target layer's baseline uncertainty (`Recall@16 headroom` $S_{R16}$, verified $r = 0.973$ against KL-skill in-domain without domain-shift tail blowup):

1. **Pass 1 (Raw):** Unconditional cross-layer predictability.
2. **Pass 2 (Conditioned):** Predictive gain beyond token identity and surface grammar features.
3. **Pass 3 (Residual):** Subtracting expected predictability from layer distance $\Delta L$ and 4-beat phase (fit on disjoint data).
4. **Pass 4 (Source/Target Layer Fixed Effects):**
   $$S_{ij} = f_{\text{dir}}(\Delta L, \text{phase}) + \alpha_i + \beta_j + \epsilon_{ij}$$
   Removing the inherent predictiveness of source layer $i$ and inherent predictability of target layer $j$ before inspecting pair-specific outliers.

### Key Empirical Findings
- **Directional Hourglass:** Early layers (`L0–11`) are **79–85% backward-dominant** (later layers predict early contextual branching better than vice versa), mid layers (`L12–27`) are symmetric, and late layers (`L28–39`) flip to **67–76% forward-dominant** (converging into `L39`, $\beta_{39} = +0.987$).
- **Two-Track Architecture:**
  - **Track A (`P2: SSM-3`: `L14, L18, L26`):** High expert diversity (`eff_exp = 75–169`), domain-stable specialists. **`L18 ↔ L26`** survives every Pass 4 control (disjoint, multiplicative, direction-specific, zero-stripe) and replicates on an unseen third domain (`Domain C`: $Z = +2.61 / +2.70$).
  - **Track B (`P3: Full-Attn` & `P0`: `L15, L19, L20, L23, L27`):** Narrower (`eff_exp = 41–60`), domain-sensitive contextual track. **`L19 → L18`** is the `#1` coldest negative residual across all 6 runs ($Z = -3.72$; unseen `Domain C`: $Z = -4.56$).

![Passes 1-3 40x40 Matrices](../results/routing-observatory/figures/panel1_three_passes_40x40.png)
![Pass 4 Layer Fixed Effects](../results/routing-observatory/figures/panel5_pass4_layer_fe.png)

*Scripts:* [`bidir_3pass_audit.py`](../tools/fq/bidir_3pass_audit.py), [`bidir_3pass_finalize.py`](../tools/fq/bidir_3pass_finalize.py), [`pass4_layer_fe.py`](../tools/fq/pass4_layer_fe.py), [`inspect_l18_l26.py`](../tools/fq/inspect_l18_l26.py) · *Summary:* [`bidir_3pass_summary.json`](../results/routing-observatory/summaries/bidir_3pass_summary.json)

---

## 2. Transferable Relational Scaffold & Operation: Keyhole

We decomposed domain-specific cross-layer routing predictability into a **frozen cross-domain relational scaffold** $G_{ij}$ plus low-dimensional domain marginals:
$$S^{(d)}_{ij} = G_{ij} + \alpha_i^{(d)} + \beta_j^{(d)} + \eta_{ij}^{(d)}$$

Under **Operation: Keyhole**, we froze $G_{ij}$ from Domains A+B, introduced an **unseen third domain (`Domain C`, 5,676 tokens)**, permitted observation of only $K$ layers during the first 3 turns, and reconstructed the unobserved $40 \times 40$ routing matrix.

### Results & Honest Cost Audit
- **`P2_ONLY` Keyholes (`K = 6, 8, 10`)** land in the **96th–100th percentile** against 200 random layer subsets on unseen Domain C ($R^2 = 0.64\text{–}0.77$), beating a 3-turn Full-40 Direct Oracle ($0.487$).
- **What failed:** D-optimal layer selection landed at the **4th–14th percentile** by picking noisy Track B layers (`L19/L20`).
- **Measured cost audit (keeping predictive compression separate from FLOP savings):** Pure zero-capture forward pass = `22.8s` (+4.2s load); full 40-layer capture = `96s` (`+69s` overhead, `142 MB`) + `115.4s` offline scoring. A `K=8 × 3 turns` keyhole cuts **~97% of instrumentation + analysis overhead (`42.3×` offline speedup)** while forward compute FLOPs remain 100%.

![Operation Keyhole](../results/routing-observatory/figures/panel7_operation_keyhole.png)

*Scripts:* [`scaffold_transfer_eval.py`](../tools/fq/scaffold_transfer_eval.py), [`keyhole_experiment.py`](../tools/fq/keyhole_experiment.py) · *Summaries:* [`scaffold_transfer_summary.json`](../results/routing-observatory/summaries/scaffold_transfer_summary.json), [`keyhole_summary.json`](../results/routing-observatory/summaries/keyhole_summary.json)

---

## 3. L19 vs. L23 Causal Intervention

Predictability matrices cannot prove causality. To test whether `L19` (our strongest local discontinuity) behaves differently from a matched Full-Attention control (`L23`), we ran two causal stages (HC clamp OFF):

### Stage 1 — Matched-Chunk Teacher-Forced Causal Sawtooth
Scrambling `L19` (`SHUF_L19`) vs. scrambling `L23` (`SHUF_L23`) against a matched-chunk `BASE` baseline (`upstream_min_jacc = 1.0000`, proving zero upstream leakage):
- Scrambling `L19` disrupts matched `[+1..+16]` downstream routing significantly harder than `L23` (**`0.732 vs 0.811`**, $\Delta = -0.0795, p = 0.0$).
- **The Causal Sawtooth:** `SHUF_L19` hammers Track B downstream (`L20 = 0.660`, `L21 = 0.667`, `L23 = 0.706`, `L27 = 0.704`) while **Track A layers `L22` (`0.754`) and `L26` (`0.804`) jump straight out of the blast** (`L18 → L26` $\Delta S = -0.0014$). That causally confirms the two-track split discovered in Pass 4.

### Stage 2 — Live 10-Task Held-Out CHIMERA Suite (30 paired trials/arm)
| Arm | Overall (30) | Frontier (15) | Wrong-Lead (15) | Notes |
|---|---:|---:|---:|---|
| `BASE` | 9/30 (30.0%) | — | — | HC clamp OFF |
| `SHUF_L19` | 4/30 (13.3%) | — | — | Exact destructive tie vs `SHUF_L23` ($p_{\text{mcn}} = 1.0$) |
| `SHUF_L23` | 4/30 (13.3%) | — | — | Exact destructive tie vs `SHUF_L19` |
| `Q4_L19` (Q4 weights restored on L19) | **14/30 (46.7%)** | 7/15 | 7/15 | Solved $\ge 1/3$ on all 10/10 tasks |
| `Q4_L23` (Q4 weights restored on L23) | 8/30 (26.7%) | — | — | Suggestive `+20.0 pp` lead for `Q4_L19` ($p_{\text{boot}} = 0.092$, underpowered at $N=30$) |

![L19 vs L23 Causal Intervention](../results/routing-observatory/figures/panel8_l19_vs_l23_intervention.png)

*Scripts:* [`l19_vs_l23_stage1_probe.py`](../tools/fq/l19_vs_l23_stage1_probe.py), [`l19_vs_l23_stage2_tasks.py`](../tools/fq/l19_vs_l23_stage2_tasks.py) · *Summaries:* [`stage1_probe_summary.json`](../results/routing-observatory/summaries/stage1_probe_summary.json), [`stage2_live_tasks_results.json`](../results/routing-observatory/summaries/stage2_live_tasks_results.json)

---

## 4. Begin at the End (`3 → 1 → 123`) — Prospective Ending Radar

Reversing the temporal arrow: starting at terminal tokens (prose sentence endings) and building a lag-matched 40-layer × 12-step Reverse-Radar across all 3 domains (`A`, `B`, unseen `C`):
- **Zero-shot prospective ending detection on unseen Domain C (3,931 tokens):** Internal 4-organ probes predict an approaching period 1–3 words early (**`AUC = 0.887 / 0.709 / 0.643`**; restricted to `CONTENT_WORD`-only tokens: **`0.831 / 0.704 / 0.654`** vs. surface vocab+grammar+position baseline **`0.576 / 0.566 / 0.540`**, $p = 0.0$).
- **`P0: SSM-1` leads 2–3 words out**, while the final layer `L39` sits at dead chance (`0.501`).

![Begin at the End Reverse Radar](../results/routing-observatory/figures/panel_begin_at_end.png)

*Scripts:* [`begin_at_the_end.py`](../tools/fq/begin_at_the_end.py), [`begin_at_the_end_render.py`](../tools/fq/begin_at_the_end_render.py) · *Summary:* [`begin_at_end_summary.json`](../results/routing-observatory/summaries/begin_at_end_summary.json)

---

## 5. Live Counterfactual Readiness-Gated `</think>` Release

Can we get a reasoning model to **express what it knows when it knows it** without falling for premature-commit traps?

### Step A — Internal Readiness Inside `<think>`
- Prose sentence-end probes do **not** transfer zero-shot to `<think>` (`mean AUC = 0.384`) — prose closure is grammatical, `<think>` completion is metacognitive.
- Leave-One-Task-Out (`LOTO`) inside `<think>` across archived pass traces: **internal 4-organ routing (`all4 = 0.676`, `shexp = 0.619`, `hc_nrm = 0.616`)** detects approaching closure while **output logits (`voc = 0.523`)** stay near coin-flip.

### Step B — Exact Counterfactual Prefix-Branching (10 Strictly Held-Out Tasks × 3 Seeds = 30 Trials/Arm)
We ran unmodified `BASE` once per trial (`HC clamp OFF`), recorded exact per-token `<think>` IDs and pre-sampling $P(\text{`</think>`} \mid t)$, and causally branched 4 pre-registered release gates from the **exact same pre-gate `<think>` prefix** (eliminating RNG/KV-cache drift, strictly honoring `BASE`'s token ceiling):

| Arm | All (30) | Frontier (15) | Wrong-Lead (15) | WL Bait | Clips | Avg Tok (`<think>`) | vs. `BASE` (`+resc / -brk`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BASE`** | **9/30 (30.0%)** | 5/15 | 4/15 | 3 | 19 | 849.7 (669.1) | — |
| **`LOGIT_KNOCK_GATE`** (pure logit) | 10/30 (33.3%) | 5/15 | 5/15 | 3 | 17 | 848.9 (654.7) | `+3.3 pp` (`+1/-0`, $p=0.675$) |
| **`STRICT_KNOCK_GATE`** (pure logit) | 10/30 (33.3%) | 5/15 | 5/15 | 3 | 18 | 849.7 (660.9) | `+3.3 pp` (`+1/-0`, $p=0.675$) |
| **`BLIND_650_CTRL`** (fixed-cap ctrl) | **13/30 (43.3%)** | 8/15 | 5/15 | 3 | 5 | 814.7 (553.2) | `+13.3 pp` (`+4/-0`, $p=0.057$) |
| **`READINESS_GATE`** (combined) | **14/30 (46.7%)** | 8/15 | 6/15 | 4 | 3 | 806.5 (535.4) | **`+16.7 pp` (`+5/-0`, $p_{\text{mcn}}=0.0625$, $p_{\text{boot}}=0.011$)** |

*(Statistical honesty note: exact two-sided McNemar on `+5/-0` discordant pairs is **`p = 0.0625`** [one-sided `0.031`], making this promising/suggestive at `N=30` rather than definitive; `p_boot = 0.011` is anti-conservative under zero regressions across 10 task clusters. Likewise, `0 added bait` reflects the exact counterfactual attribution of dropping the regex trigger `post_concl_recheck`.)*

### Control-Hardened Verdict
1. **Latency of Timidity:** **13 of 18 (72.2%) failed `BASE` clips already held the computed right answer inside `<think>`** (often 300–900 tokens before dying on the token limit).
2. **Why pure logit-knock missed 4/5:** **15 of 18 (83.3%) failed `BASE` clips kept $\max P(\text{`</think>`}) < 0.015$** — confirming Step A's finding that the output head stays silent while internal organs already see convergence.
3. **Honest credit to the control:** `4/5` of `READINESS_GATE`'s rescues came from the `650`-token landing floor (`BLIND_650_CTRL` got the exact same `+4/-0` with zero extra wrong-lead bait). The regex trigger (`post_concl_recheck`) delivered **`+0` rescues and `+1` extra wrong-lead bait**. Removing the regex leaves pure **`strong_knock + 650 floor`** at **14/30 (46.7%), `+5/-0`, zero broken passing runs, and zero added wrong-lead bait**.

![Readiness-Gated Release Three-Tone Lens](../results/routing-observatory/figures/panel_readiness_release.png)

### Shipped Live Tool: `tools/qwen4_release_proxy.py`
The zero-regex readiness gate (`strong_knock` + `2_knocks` + adaptive soft landing floor) is shipped as a standalone, zero-dependency OpenAI-compatible proxy ([`tools/qwen4_release_proxy.py`](../tools/qwen4_release_proxy.py)):
```bash
python3 tools/qwen4_release_proxy.py --upstream http://127.0.0.1:8080 --port 8081
# Point any OpenAI client (OpenCode, Pi, curl) at http://127.0.0.1:8081/v1
```
Supports both streaming (`stream=True`) and non-streaming (`stream=False`) `/v1/chat/completions`, native `/apply-template` + `/tokenize(parse_special=True)`, KV-cached integer token-ID continuation on gate fire, and `x_release_gate` telemetry. Verified 4/4 end-to-end against live `llama-server` ([`test_qwen4_release_live.py`](../tools/fq/test_qwen4_release_live.py)), including live `gate_fired=True` SSE continuation.

*Scripts:* [`analyze_think_readiness.py`](../tools/fq/analyze_think_readiness.py), [`readiness_release_eval.py`](../tools/fq/readiness_release_eval.py), [`readiness_release_autopsy.py`](../tools/fq/readiness_release_autopsy.py), [`qwen4_release_proxy.py`](../tools/qwen4_release_proxy.py) · *Summaries:* [`live_release_results.json`](../results/routing-observatory/summaries/live_release_results.json), [`release_autopsy.json`](../results/routing-observatory/summaries/release_autopsy.json)

---

## 6. Pre-Registered Null Replication & Pivot (`Operation: Bob & Bob`, $N = 24$ Unseen Conversations)

An $N=5$ conversation pilot (`24` blind windows) initially suggested that Track B (`P3`) routing jumps might preferentially detect conversational *stance shifts* (concessions, reframings, strategy reversals) while `nomic-embed-text` tracked *topic shifts* (pilot 2×2 main effect: `1.79 vs 0.96`, $p = 0.025$).

Before wiring anything into downstream memory tooling, we froze the exact methodology and pre-registered hard pass marks ([`PREREGISTRATION_BOB_AND_BOB.md`](PREREGISTRATION_BOB_AND_BOB.md)) across **24 strictly unseen conversations** (`272` role-controlled transitions, `158` unique deduplicated blind windows, **2 independent blind evaluators** on independent random shuffles, IRR: Stance $r = 0.837$, Topic $r = 0.935$, $\kappa = 0.741$), pitting `TRACK_B` against **exact 8,192-d mean-pooled Qwen4 hidden states** (`llama-server --embeddings --pooling mean`), `nomic-embed-text`, and 40-layer contextual `hc_summary`:

| Detector (`24/24` filled) | Primary $\Delta$ Stance (`High − Low`, 95% CI) | $p_{\text{2-sided}}$ | $\Delta$ Topic ($p_{\text{2-sided}}$) | Pre-Reg Result |
|---|---:|---:|---:|---|
| **`TRACK_B`** *(P3 Routing)* | `-0.208` `[-0.75, +0.33]` | `0.507` | `+0.083` (`0.811`) | **FAIL (Null)** |
| **`QWEN4_HIDDEN`** *(8,192-d Mean)* | `-0.250` `[-0.73, +0.23]` | `0.371` | **`+0.792`** (**`0.0024`**) | **Topic win** |
| **`NOMIC`** *(768-d Surface)* | `-0.354` `[-0.83, +0.13]` | `0.188` | `+0.250` (`0.341`) | Null |
| **`QWEN4_HC_CTX`** *(40L Ctx)* | `+0.021` `[-0.54, +0.58]` | `1.000` | `+0.375` (`0.157`) | Null |

### What That Honest Null Saved — and What It Unlocked
1. **Killed a pilot mirage in an afternoon:** Turn-averaged Track B expert histograms do **not** detect stance shifts (`-0.208, p = 0.507`; disagreement `z_TRACK_B − z_NOMIC` $r = -0.081, p = 0.31$). Deep stance flips stay anchored in the same semantic neighborhood and are washed out by whole-turn averaging.
2. **Unlocked a concrete downstream win in [`bud-rag`](https://github.com/socratic-idiotes/bud-rag):** Benchmarking rolling context windows on the exact same 158 blind topic-shift labels revealed that `nomic-embed-text` **context-2 rolling cosine distance** $d(t) = 1 - \cos(e_t, \overline{e}_{t-2:t-1})$ hits **ROC-AUC = `0.845`** and **24-fold LOCO out-of-sample `F1 = 0.581`** (`threshold = 0.38` selected in 24/24 folds; note `ctx2` vs `ctx1` `+0.020` AUC is inside noise at `p = 0.13`, and beating non-contrastive Qwen4 mean hidden states `0.656` is an architectural sanity check) — shipped with unit tests as `bud/stages/segment.py`.
3. **Methodological readout finding (exploratory, [`chop_test_qwen_hypotheses.py`](../tools/fq/chop_test_qwen_hypotheses.py)):** Switching from quantized top-8 routing (`moe_topk.i32`) to **continuous centered 256-d router logits (`moe_logits.f16`)** on repeated deictic anchors recovered subtle whitened stance correlation (`r = +0.204, p = 0.011`, pure-deixis `AUC = 0.619` after dropping `not/but/i/you/we`) — too small for a standalone sensor (`R² ≈ 4%`, Topic AUC still higher at `0.67–0.69`, and anchor-count subsampling needed on any fresh batch), but banking a real readout lesson: *continuous router logits retain angular information destroyed by top-k quantization*.

![Pre-Registered 24-Conversation Replication](../results/routing-observatory/figures/panel_prereg_replication_24.png)

*Pre-registration:* [`PREREGISTRATION_BOB_AND_BOB.md`](PREREGISTRATION_BOB_AND_BOB.md) · *Summary:* [`prereg_replication_24_summary.json`](../results/routing-observatory/summaries/prereg_replication_24_summary.json)
