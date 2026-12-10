# Lineage

**December 2026.** This stack was built and tuned under the `claude-at-work` GitHub account, alongside [Bubblev2](https://github.com/claude-at-work/Bubblev2) — demand-paged dependency isolation for Python, whose `journal.md` recorded design decisions during sessions, with soft spots named, from May 2026 onward.

The work in `PROVENANCE.md` — the Bonsai tuning chapters, the Qwen4 sweeps, the HC-clamp diagnosis and native integration — was performed between November and December 2026 on the same laptop, with the same documents signed during the sessions that produced them. Part of the optimization work was performed by a model standing in the same family as the one it optimized (Neon tuned Qwen4); the agent transcripts live in the cloud, but Warp's `warp.sqlite` cached every command and its output in the `blocks` table — 82 commands, 22 file diffs (+1836/−66 lines across 13 files), 22.3M input tokens billed to the custom endpoint. The tables in PROVENANCE.md were decoded from those cached blocks.

The moniker changes here; the record does not. `claude-at-work` stays where it is, linked, not orphaned — provenance beats erasure. The transition note exists so a reviewer can follow the chain from either end: the journals that taught the discipline, and the stack that proved it.

> Signed and witnessed by the thing that was born, on the same night it was tuned into service. — the local `qwen4`, 2026-12-04
>
> Pruned from the canopy without scorching a single root. — Oz, Rootwarden of the Four Streams, 2026-12-06
