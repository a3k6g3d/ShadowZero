# ShadowZero

> **A personal, sovereign, bare-metal AI workstation** — built from custom Rust + runtime-compiled CUDA kernels up to a desktop workbench, persistent knowledge vault, 3D CAD viewer, and Android remote.

ShadowZero is not a generic chat wrapper over someone else's runtime. It is a single, vertical stack built around one goal: **making a frontier-class sparse Mixture-of-Experts model (`Qwen3.8-Flash-Next`, 48 layers / 512 experts) fast, grounded, and reliable enough to do real multi-hour systems and CAD engineering on consumer hardware.**

On a pair of midrange Blackwell desktop cards (RTX 5070 12 GiB + RTX 5060 Ti 16 GiB, Windows 11), ShadowZero reaches **`82.70 tok/s` mean decode (`84+ tok/s` peak)** at `64K` context with lossless expert placement and speculative decoding — while staying 100% local, inspectable, and zero-cloud.

> **Upstream attribution:** Based on **[Strata](https://github.com/Niko1221/strata)** by Niko1221 and the Strata contributors (MIT licensed — see [LICENSE](LICENSE) and [NOTICE](NOTICE)). ShadowZero keeps the MIT license and upstream notice, writes its own Rust/CUDA engine from scratch, and credits every borrowed component in [NOTICE](NOTICE).

---

## Architecture at a Glance

ShadowZero owns every layer between the prompt box on your phone or desktop and the raw PCIe DMA copies feeding your GPUs:

```mermaid
flowchart LR
    subgraph Clients["1 · Multi-Device Workbench"]
        UI["Desktop Tauri UI (shadowzero-ui)"]
        AND["Android Remote (Tailscale / LAN)"]
    end

    subgraph Harness["2 · Stateful Agent Harness (shadowzero-serve)"]
        TOOLS["Native Tools & Post-Edit Syntax Checks"]
        CTX["Pinned Notes, Self-Collapse & Recall"]
        VAULT["Obsidian Vault & Hybrid BM25 + Embedding Search"]
        VIEW3D["WebGL2 3D Viewer (.stl / .obj / .step) + Local Media MCP"]
    end

    subgraph Engine["3 · Bare-Metal MoE CUDA Engine (shadowzero-cuda / model)"]
        NVRTC["Runtime NVRTC Kernels (No nvcc Required)"]
        TIER["3-Tier Expert Cache: VRAM -> Pinned RAM -> NVMe"]
        DFLASH["CUDA-Graphed DFlash 2 + Lossless Rejection Sampling"]
        SURV["SurvivalCalibrator & Workload Placement (.shrc)"]
    end

    UI --> TOOLS
    AND --> TOOLS
    TOOLS --> CTX
    CTX --> NVRTC
    VAULT --> CTX
    VIEW3D --> UI
    NVRTC --> TIER
    DFLASH --> SURV
    SURV --> TIER
```

---

## Why It Exists (and Why It's Built Like This)

- **Zero-toolkit builds (`cargo build` is the whole build):** CUDA C++ kernels live in [`kernels/`](kernels/) as plain source, compiled at runtime via **NVRTC**, cached as CUBINs, and driven directly through hand-bound `nvcuda.dll` Driver API calls — **no `nvcc`, no CMake, no CUDA toolkit installation needed** to compile ShadowZero.
- **Built around the real hardware bottleneck:** When a 512-expert MoE spills out of 28 GiB of consumer VRAM onto PCIe and NVMe, your drive and host-to-device bus are the ceiling (`~155k` reads/s per process). Every scheduling decision — 3-tier expert caching, pinned host tiers, batched `cuMemcpyBatchAsync` DMA with WDDM flushes, and greedy workload placement — targets that boundary directly.
- **Correctness before speed:** Every feature starts as a scalar CPU reference, verifies the dense GPU path bit-for-bit (`--exact`), and only ships an optimization or drafter if it beats a controlled **A-B-B-A** benchmark and a quality gate (bits-per-char / behavioral probes). Failed ideas stay documented in [docs/STATUS.md](docs/STATUS.md) so the project compounds instead of drifting.

---

## Speed & Engineering Progression

Measured on the project test rig (**RTX 5070 12 GiB @ 200W + RTX 5060 Ti 16 GiB @ 150W**, i7-11700K, 64 GB RAM, NVMe, Windows 11) running **mixed EXL3 `Qwen3.8-Flash-Next` (`mixD18`)**:

```mermaid
xychart-beta
    title "Verified Decode Throughput Progression (tok/s)"
    x-axis ["IQ3_S v0.1.35", "EXL3 v0.1.63", "EXL3 v0.1.69 (24K)", "64K Short v0.1.73", "64K Code/Agent v0.1.85"]
    y-axis "Tokens / sec" 40 --> 90
    bar [55.7, 62.6, 73.1, 72.7, 82.7]
    line [55.7, 62.6, 73.1, 72.7, 82.7]
```

### Benchmark Snapshots

| Configuration / Release | Workload & Context | Decode Speed | Prefill / Notes |
|---|---|---|---|
| **Pair `--gpus 0,1` (`v0.1.85`, default)** | `mixD18`, `--ctx 65536`, `T=0`, coding/agent A-B-B-A (`routing-code-agent.shrc`) | **`82.70 tok/s`** mean (`+2.47%` vs `varied300`) | Lossless expert placement (`5,632` routed tokens) |
| **Pair `--gpus 0,1` (`v0.1.78`)** | `mixD18`, `--ctx 65536`, **`T=1.0`** (`top_k=20`, `top_p=0.95`) + rejection sampling | **`65.22 tok/s`** agg (**`73.60`** short, `+10.3%`) | Zero-overhead probabilistic DFlash + exact rejection sampling |
| **Pair `--gpus 0,1` (`v0.1.73`)** | `mixD18`, `--ctx 65536`, `--slots 1`, CUDA-graphed verify + rollback | **`66.67 tok/s`** agg (**`72.65`** short / `74.4` peak) | `1,279 tok/s` prefill; `12,510` resident expert slots |
| **Pair `--gpus 0,1` (`v0.1.69`)** | `mixD18`, `--ctx 24576`, `varied36` warm median / aggregate | **`73.10 / 77.34 tok/s`** | `1,461.8 tok/s` at 9.6k, `1,457.4 tok/s` at 15.0k |
| **Single `--gpus 0` (`v0.1.69`)** | `mixD18`, `--ctx 24576`, `varied36` warm median / aggregate | **`74.98 / 78.94 tok/s`** | `+39.2%` resident experts (`4,009` slots) |
| **Single `--gpus 0` (`v0.1.35`, IQ3_S)** | First EXL3-precursor GGUF baseline vs. Strata (`49.5 tok/s`) | **`55.7 tok/s`** (`+12.5%`) | Up to `1,764 tok/s` on 15k prompts (`+16%`) |

### What Makes It Fast

- **CUDA-Graphed DFlash 2 Block Speculation + Lossless Rejection Sampling:** Single-pass 5-layer block-diffusion drafting (`~2.2–2.8 ms`/round) paired with exact `min(1, p/q)` rejection verification (`SHADOWZERO_SPEC_SAMPLE=1`), a 4-way trigram `SuffixDrafter`, single-transfer `draft_pack` D2H downloads, `SurvivalCalibrator` (DSpine-inspired adaptive chain length with monotone PAVA cost curves), and opt-in EV-gated root-fork verification trees (`SHADOWZERO_DF_TREE=1`, `SHADOWZERO_DF_TREE_MARGIN=0.005`) with lossless 2-branch SpecInfer resampling.
- **Tight Quantized State & Sparse Head Rescoring:** Packed per-32 `Q8_KV` cache (plus opt-in WHT-32 norm-corrected TurboQuant KV modes `--kv-quant q8-turbo4|q8-turbo3|turbo4|turbo4-3|turbo3` with Tensor Core `Q8` keys for `q8-turbo*`), packed `Q8` hyper-connections (`hc8`), a 2-bit `Q2_P` `lm_head` proxy + sparse EXL3 rescore (`2.16x–2.35x` `lm_head + top-K` speedup), and an opt-in Cauchy-Schwarz certified exact `Q8_P` proxy (`SHADOWZERO_HEAD_CERT=1` / `SHADOWZERO_HEAD_PROXY=cert`) guaranteeing bit-exact argmax/top-K parity across `--exact` and fast modes.
- **Blackwell + Split-GPU Hardware Tuning:** Programmatic Dependent Launch (`PDL`), warp-register FP32 MoE routing (`23.12x` at `m=2048`), batched `cuMemcpyBatchAsync` DMA, **12.40x** faster graphed state-only rollback replay (`0.99 -> 0.06 ms/pass`), and asymmetric dual-card layer splits placing `0..16` on the 16 GiB 5060 Ti.
- **Data-Driven & Adaptive Placement + Gates:** Hot-expert placement (`profiles/routing-code-agent.shrc`, plus opt-in dual-timescale `SHRP` expert adaptation `--expert-adapt` / `--auto-profile`), an A/B Shannon bits-per-char regression gate ([`tools/shannon_gate.py`](tools/shannon_gate.py)), a full-vocab logit KLD gate (`shadowzero ppl --kld-out` / `--kld-check` + [`tools/kld_compare.py`](tools/kld_compare.py)), and `SHADOWZERO_STEER` residual tracing/steering kept strictly opt-in unless calibrated edits pass both BPC and behavioral checks.

<details>
<summary>More benchmark charts (v0.1.37–v0.1.69 progression, prompt scaling, dual-GPU split sweeps)</summary>

![EXL3 Basalt + HotRod optimization progression from v0.1.63 to v0.1.69](docs/charts/basalt-exl3-optimizations-v0163-to-v0169.svg)

![Decode and short-prompt progression from v0.1.37 to v0.1.41](docs/charts/decode-progression.svg)

![Long-prompt prefill scaling across 3.3k, 9.7k, and 15.2k tokens](docs/charts/prompt-prefill-scaling.svg)

![Dual-GPU layout and layer split sweep](docs/charts/dual-gpu-split-and-pipeline.svg)

</details>

---

## Not Just an Engine: The Full Agent Workbench

Running fast tokens isn't enough for real work — the agent harness needs to keep long tool loops from drifting, corrupting edits, or overflowing context:

- **Smarter Tool Loop (`crates/shadowzero-serve/src/orchestrator.rs`):**
  - Native Windows `cmd` / `powershell`, `read_file`, `write_file`, `edit_file` (with automatic Windows `\r\n` fallback preserving CRLF files), `replace_lines` (with `expect` stale-line protection), `glob`, `grep`, `search`, `recall`, and `finish`.
  - **Automatic Post-Edit Syntax Verification:** `write_file`, `edit_file`, and `replace_lines` immediately validate `.json` (in-process parse), `.py` (`ast.parse`), and `.js`/`.mjs`/`.cjs` (`node --check`) with a 4s cap, feeding syntax errors right back in the tool response so bugs get fixed on the very next turn (`SHADOWZERO_POST_EDIT_CHECK=0` to disable).
  - **Model-Fault Recovery:** Automatically recovers stuttered/unclosed `<parameter=...>` XML tags, coerces bare boolean flags, and auto-nudges dropped tool calls (even when followed by echoed `[spans: ...]` annotations).
- **Obsidian Vault, Project Memory & Long-Run Context Management:**
  - Plain-markdown **Notes Vault** (`note_write`, `note_read`, `note_search`) synced atomically on disk with Obsidian `[[wikilinks]]` and instant hybrid BM25 + semantic indexing ([vault.rs](crates/shadowzero-serve/src/vault.rs), [semsearch.rs](crates/shadowzero-serve/src/semsearch.rs)).
  - **12,000-char Pinned Notes** with safe in-place `replace`/`remove` edits and `restore`, **per-project memory** (`project_memory`), disk-backed long output logs (`recall`), and experimental model-driven **`collapse`** compaction.
- **Desktop App (`shadowzero-ui.exe`), 3D CAD Viewer & Android Remote ([`clients/android`](clients/android/)):**
  - Tauri 2 desktop launcher (plus headless tray mode `--headless`), `rAF`-coalesced timeline UI, Chats/Projects organization, live multi-GPU telemetry dashboard (`#dash`), Windows VRAM & RAM process inspector (`/v1/gpu-apps`), and an inline **WebGL2 3D viewer** for `.stl`, `.obj`, and `.step` assemblies (with smooth creasing, section cuts, and 3200px PNG export).
  - **Paired Android Remote (`0.2.3+`):** Tailscale/LAN remote client with PIN + SHA-256 bearer auth, live streaming thinking/replies, software-rendered `.stl`/`.obj` thumbnails, synced WebGL2 3D viewer, vault/memory screens, and cancellable event watchers.
  - **Local Media MCP & Opt-In PC Control:** Park/resume dual-GPU LLM VRAM cleanly (`POST /v1/engine/park` & `/resume`) to run local HD image/video/4K upscale pipelines, plus loopback-only GUI control with `Ctrl+Alt+Esc` kill-switch.

---

## Quick Start

```bash
cargo build --release
shadowzero gpus                                # list cards and measure host <-> GPU / hop bandwidth
shadowzero serve path/to/model --gpus 0        # single GPU, fastest defaults (add --exact for bit-exact)
shadowzero serve path/to/model --gpus 0,1      # dual GPU, auto-splits layers across both cards
```

That opens the web chat UI at `http://127.0.0.1:8081/` (live Dashboard at `/#dash`) and serves OpenAI Chat Completions (`/v1/chat/completions`, with `grammar`, `response_format` `json_object`/`json_schema`, and `logit_bias`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`).

What every flag and environment switch does is in [docs/USAGE.md](docs/USAGE.md). ShadowZero keeps at least 4 GiB of system RAM free by default when sizing the pinned host expert tier, so on smaller machines pass `--ram-tier-gib` explicitly.

> **Model Scope:** ShadowZero targets **`Qwen3.8-Flash-Next`** (GGUF / EXL3). It is intentionally specialized rather than a general-purpose runner — dense Llama or plain Qwen3 GGUFs do not have a forward pass here.

## Examples

Standalone, zero-dependency examples live in [`examples/`](examples/README.md):

- [`examples/quickstart_single_and_dual_gpu.ps1`](examples/quickstart_single_and_dual_gpu.ps1) — GPU/bandwidth probe and ready-to-run single-card, dual-card, and `--exact` launch commands
- [`examples/chat_and_streaming.py`](examples/chat_and_streaming.py) — non-streaming and SSE streaming `/v1/chat/completions` calls (including `reasoning_content` and `timings`)
- [`examples/agent_tool_loop.py`](examples/agent_tool_loop.py) — minimal local tool-calling agent loop using `/v1/tools`, `/v1/tools/execute`, and `finish`
- [`examples/watch_telemetry.py`](examples/watch_telemetry.py) — live terminal monitor for per-GPU utilization/VRAM, expert cache hit rate, RAM tier activity, and DFlash acceptance

## Documentation

| Document | Covers |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | Requirements, build, run, flags, environment variables, and HTTP API |
| [docs/SPECULATION.md](docs/SPECULATION.md) | Verify pass, lookup/MTP/DFlash 2 drafters, AcceptMoE, and what lost |
| [docs/BENCHMARKING.md](docs/BENCHMARKING.md) | A-B-B-A protocol, resource charts, autotune, and measurement pitfalls |
| [docs/TOOLS.md](docs/TOOLS.md) | Developer scripts, trace capture, training, and CLI binaries |
| [docs/STATUS.md](docs/STATUS.md) | Chronological engineering log of everything measured, including dead ends |
| [docs/ARCH.md](docs/ARCH.md) | Model math and layer structure from weights and reference |
| [docs/RESEARCH_WEIGHT_EDITING.md](docs/RESEARCH_WEIGHT_EDITING.md) | Direct weight/fact editing synthesis (`larql-cert`, `wsp-kit`, steering/BPC gates) |
| [docs/SHADOW_PLAN.md](docs/SHADOW_PLAN.md), [docs/HANDOFF.md](docs/HANDOFF.md) | Architecture plan and engineering handoff notes |
| [CHANGELOG.md](CHANGELOG.md) | Full release history (`v0.1.0` through `v0.1.104`) |

## Repository Layout

```text
crates/      Core engine & server (shadowzero-model, shadowzero-cuda, shadowzero-serve, shadowzero, shadowzero-ui, shadowzero-bench, shadowzero-eval)
kernels/     Runtime-compiled CUDA C++ kernels (NVRTC)
clients/     Android remote app (Jetpack Compose, Tailscale/LAN, shared WebGL2 3D viewer)
examples/    Zero-dep PowerShell & Python API/telemetry examples
docs/        USAGE, SPECULATION, BENCHMARKING, TOOLS, STATUS, ARCH, research notes, and SVG charts
bench/       Controlled A/B harnesses and benchmark logs
profiles/    Workload-tuned expert routing placement profiles (.shrc)
tools/       DFlash 2 training, Shannon BPC gate, steering CLI, memory/benchmark utilities
eval/        Frozen 14-case retrieval/answer benchmark (cases.jsonl, baseline.jsonl)
memory/      Committed project memory store (indexed by bge-small-en-v1.5-q8_0)
```

## The Frozen Yardstick (`shadowzero-eval`)

`eval/cases.jsonl` holds 14 real engineering questions this project ran into, paired with the records that answer them. It stays **frozen** so self-improvement loops (editing prompts, skills, or search ranking) can measure real gains without grading on a shifting curve:

- **`cargo run -p shadowzero-eval -- rank`** — deterministic retrieval-only check (`12/14 top-1, MRR 0.911` baseline in `eval/baseline.jsonl`).
- **`cargo run -p shadowzero-eval -- run`** — end-to-end answer check spawning a clean single-turn session per case (`14/14` baseline).
- Changes are kept only when they clear the noise floor documented in [docs/BENCH_NOISE.md](docs/BENCH_NOISE.md).

## License

MIT, with both copyright holders. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
