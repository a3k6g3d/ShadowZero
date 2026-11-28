# Direct Weight & Fact Editing Research for ShadowZero

*Research synthesis covering parameter-editing methods (`ROME`, `MEMIT`, `AlphaEdit`, contextual FFN patching, and Weight-Space Programming) relative to ShadowZero's `qwen4_exp` / EXL3 MoE engine, with concrete engineering recommendations.*

---

## 1. Landscape & Methods Evaluated

| Approach | Mechanism | Target Footprint | Evidence Source |
| --- | --- | --- | --- |
| **ROME** | Rank-1 closed-form key-value update $W' = W + u v^\top$ on mid-layer MLP down projection | Dense FP16 MLP (`mlp.c_proj`) | [`vendor/larql-cert/docs/phase-b-p1-writeup.md`](../vendor/larql-cert/docs/phase-b-p1-writeup.md) |
| **MEMIT / AlphaEdit** | Multi-layer least-squares or null-space-projected batched key-value updates | Dense FP16/BF16 MLPs | 2025–2026 editing literature |
| **Contextual Multi-Token Patching** | Early residual detector gating a conditional FFN row overlay + `ActiveSpan` continuation | Bound Q4_K dense FFN | [`vendor/larql-cert/docs/research-contextual-multitoken-editing.md`](../vendor/larql-cert/docs/research-contextual-multitoken-editing.md) |
| **Weight-Space Programming (`wsp-kit`)** | Causal localization of failure direction + column dampening / subtraction gated by eval | Small dense BF16/FP16 models (`0.6B–1.7B`) | [`vendor/wsp-kit/README.md`](../vendor/wsp-kit/README.md) |

---

## 2. Empirical Findings (Why Direct Weight Edits Do Not Generalize Here)

### A. Strict Certification Audit Results (`vendor/larql-cert`)
When subjected to holdout paraphrase, subject-attribute preservation (`C2`), neighbor preservation (`C6`), and reload checks (`C7`):
- **Gemma 4 E2B NF4 (`0/15` certified):** 11 of 15 edits failed efficacy; all 4 edits that flipped leaked to same-type neighbors.
- **GPT-2 XL FP16 ROME Positive Control (`0/5` certified):** Even when two independent implementations matched factor cosine $\ge 0.99999$ and norms within `0.03%`, passing efficacy cases exhibited collateral attribute corruption:
  - *BMW founded in Germany $\to$ Italy* shifted *BMW headquarters* from **Munich** to **Milan**.
  - *Wayne Gretzky sport hockey $\to$ baseball* shifted *country* from **Canada** to **Mexico**.
- **Contextual Multi-Token Patching (`1/3` certified):** Passed `Galadriel` on one frozen Q4_K artifact (`4/4` positive, `12/12` controls), then certified `0/2` additional facts (`France -> Rivendell`, `Project Alder -> Ada Lovelace`) due to passive-voice and paraphrase failures.

### B. Weight-Space Programming Results (`vendor/wsp-kit`)
- Across 7 real runs on small dense models (`Qwen3-0.6B`, `SmolLM2-1.7B`, `GPT2-124M`), only **2/7** passed the eval gate (and **0/3** direct subtraction attempts on Qwen3 passed; dampening was required).
- `wsp-kit` explicitly scopes its capability to removing narrow, repeatable failure modes (such as 60-item repetition loops) rather than adding general reasoning or factual knowledge.

### C. Broad Literature Failure Modes (2025–2026)
1. **Dimensional collapse & reasoning degradation:** Localized $\Delta W$ directions propagate through residual connections and distort multi-step coding, math, and logic representations.
2. **Gradual $\to$ catastrophic forgetting:** Sequential/batched parameter updates erode prior edits and eventually degrade pre-trained fluency.
3. **Instability across fine-tuning:** Subsequent LoRA/full fine-tuning causes prior point edits to decay or leave unstable residuals.
4. **Polysemanticity:** MLP keys/values superimpose unrelated concepts on shared neurons, capping true edit locality.

---

## 3. Structural Barriers Specific to ShadowZero (`mixD18` / `qwen4_exp`)

Direct main-model weight surgery is an especially poor match for ShadowZero's production engine:

1. **EXL3 Lattice Quantization (`2–4 bpw`):** ShadowZero stores main-model projections in EXL3 compressed blocks (`exl3.cu`) rather than mutable FP16/BF16 dense weights. Computing a continuous rank-1 $\Delta W$ and snapping it back into discrete EXL3 lattice quantization levels either washes out the update or triggers sharp non-linear quantization-boundary errors across surrounding features.
2. **512-Expert Sparse MoE:** All 48 layers route top-$k$ tokens across 512 routed experts alongside a shared expert. Editing any single expert's down projection fails whenever tokens route to adjacent experts, and shifting expert activations can destabilize router affinity scores.
3. **Hybrid 36 DeltaNet + 12 Sparse Attention Layers:** Linear-recurrent DeltaNet state updates carry persistent cross-token state across 3/4 of the layers, breaking the transformer attention-only locality assumptions built into ROME/MEMIT key solving.

---

## 4. Recommended Architecture for ShadowZero

Instead of mutating EXL3 main-model weights, ShadowZero separates **behavioral steering**, **quality gating**, and **small-model adaptation**:

1. **Runtime Residual Tracing & Steering (`SHADOWZERO_TRACE_RES` + `SHADOWZERO_STEER`, implemented in `v0.1.81`):**
   - Captures mean hyper-connection residuals into `.sztr` (`SZTR`) without modifying any weights and injects calibrated per-layer directions (`steer_residual` in `kernels/forward.cu`, `.szst`) across all streams at zero overhead when disabled.
   - Enables LARQL/`wsp-kit`-style contrastive diagnosis (`tools/steer_tool.py diff`) on recurring behavioral bugs (looping, dropped `<tool_call>` blocks) while keeping `rn_ready = false` so downstream layer norms recompute cleanly.
2. **Bits-per-Char (`shannon`-style) Quality Gate (`shadowzero ppl --check-ref` + `tools/shannon_gate.py`, implemented in `v0.1.81`):**
   - Replaces brittle exact-prefix agreement with teacher-forced `bpb` / `bpc` / `top1_acc` gating (`--max-bpc-delta-pct 0.5`).
   - Safely evaluates throughput optimizations like `SHADOWZERO_ROUTER_BIAS` (`+5–7%` decode), custom coding/CAD `.shrc` expert placement profiles, and mixed cold-expert EXL3 bitrates without risking silent quality regression.
3. **Future Parameter Updates Belong on the DFlash 2 Drafter (Not the Main Model):**
   - Unlike the EXL3 MoE main model, the 5-layer DFlash 2 drafter (`models/dflash2`, BF16/Q8, `1.2 GB`) is small, dense, and strictly *losslessly verified* (`verify_draft`). Fine-tuning or distilling DFlash 2 on local coding/tool-call trajectories can directly raise speculative acceptance and decode speed with zero risk of corrupting the target distribution.
