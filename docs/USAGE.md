# Using ShadowZero

How to build it, run it, and what each switch does. Every claim about speed in this file is a pointer; the numbers,
how they were measured and what did not work are in [STATUS.md](STATUS.md) and [BENCHMARKING.md](BENCHMARKING.md).

## What you need

| | tested on | notes |
|---|---|---|
| OS | Windows 11 | the engine uses Win32 APIs (pinned memory, overlapped file reads, CUDA driver DLL) |
| GPU | NVIDIA GeForce RTX 5070, 12 GB (compute 12.0) | any CUDA GPU the NVRTC in use can target; 12 GB is what the defaults are sized for |
| CPU | Intel i7-11700K (AVX-512) | the hybrid CPU-expert path uses AVX-512 when present |
| RAM | 64 GB | the default 36 GiB pinned expert tier needs ~49 GiB free (else the default is 30 GiB, ~44 GiB free); see "The RAM rule" |
| Disk | NVMe | expert reads that miss both VRAM and the RAM tier come from the GGUF |
| Rust | stable (edition 2021+) | `cargo build` is the whole build: no nvcc, no CMake, no CUDA toolkit to compile |
| CUDA runtime | the driver (`nvcuda.dll`) and an `nvrtc64_*.dll` | NVRTC is found via `SHADOWZERO_NVRTC` (full path), else `%CUDA_PATH%\bin\x64` / `\bin` |
| Model | `Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S` GGUF | a plain GGUF; ShadowZero also runs the `Flint-40B-A2.5B` NVFP4 GGUF (see HANDOFF.md) |
| Drafters (optional) | `models/dflash2/model.safetensors`, `models/mtp-basalt-ft1/` | not in git (size); see [SPECULATION.md](SPECULATION.md) for where they come from |

## Build

```bash
cargo build --release            # shadow, shadowzero-bench, shadowzero-eval
cargo test --release -p shadowzero-cuda --test drift   # kernel signatures in Rust match the .cu files
```

The CUDA kernels are source files in `kernels/`, compiled when first used by NVRTC for the GPU that is present and cached
as CUBIN (`SHADOWZERO_KERNEL_CACHE` moves the cache). Every kernel entry point's parameter list is written out in
`crates/shadowzero-cuda/src/kernels.rs`, each launch is checked against it, and `tests/drift.rs` checks that list against the
`.cu` text, so the two cannot drift.

## Run the server

```bash
shadowzero serve MODEL.gguf
```

**Server only, from the Start menu (no window, no chat page):** the Start menu entry **ShadowZero (server only)** runs `shadowzero-ui.exe --headless` - the same server as the **ShadowZero** entry (same `%APPDATA%\Shadow\desktop.json`, so the same model and port 8081) but no window. A tray icon stays: hover shows the state (starting / loading / ready), the menu has *Open Chat in Browser*, *Restart Server*, *Change Model*, *Open Console Log*, *Open Settings* and *Quit* (Quit stops the server it started; a server that was already running is left alone). Point another harness (Hermes, pi, ...) at `http://127.0.0.1:8081/v1`. It is one instance with the normal launcher: start only one of the two. `tools/make_headless_shortcut.ps1` (re)creates the entry (run it again after the exe moves).

**Change Model** (tray menu, both launcher modes): the launcher keeps the running model in `%APPDATA%\ShadowZero\desktop.json` (`modelPath`) and offers a submenu of the models it found - the current one first (marked with `• `), then any extra folders listed in the new `"models"` array of the same file, then every sibling folder of the current model that holds a `config.json` or a `*.safetensors.index.json`, and any `*.gguf` files next to them. Picking an entry stops the server the launcher started, rewrites `modelPath`, and starts the new load through the same path (`shadowzero serve <path>` plus your `extraFlags`); the chat page reloads when it is ready. The `"models"` array is optional - leave it out to rely on the folder scan alone. A model whose architecture the loader does not know (for example the Qwen4-35B-A3B EXL3 pack, `qwen4_moe`) shows a load failure in the console log and the launcher keeps the tray; nothing is lost, pick the old model to go back.

With no tier flags this is the **fastest measured mode**, an OpenAI-compatible server on `http://127.0.0.1:8081`:

| default | flag it stands for | what it is |
|---|---|---|
| inexact tail skip | `--tail-skip 3` | a routed expert past the 3rd by router weight is skipped unless it is already in VRAM |
| AcceptMoE verify | `--accept-moe --accept-beta 1.0` | a verify pass routes its drafted positions through one block-wide expert set (the anchor's top-k plus the experts the likely-to-be-accepted positions demand); each token still takes k experts, re-picked inside the set |
| RAM expert tier | `--ram-tier-gib 36` | 36 GiB (30 when under 49 GiB of RAM is available at start) of pinned host memory holds the likeliest experts, copied to the GPU by DMA |
| placement | `--placement profiles/routing-varied300.shrc` | which experts the RAM tier holds (a routing profile) |
| drafter | `--dflash models/dflash2` | the DFlash 2 drafter, matrices as Q8_0 |
| draft length | `--spec 3` | up to 3 drafted tokens checked per pass |
| draft cutoff | `--dflash-min-p 0.5` | a draft chain stops after a draft the selector gives under 0.5 |

Each default applies only when you did not pass that flag and the file exists. **`--exact`** turns all of them off: the
exact, unspeculated path, bit for bit the reference (about 20 tok/s on the test machine against about 35 in the
default mode on varied text). The default mode is **not exact**: `--tail-skip` changes which experts run, so answers can differ from the
exact path. The verify pass still checks every drafted token against the model it is running, so speculation itself never
changes an answer; only the tail skip does.

Pictures: the chat page's 📎 button (or drop / paste) attaches a picture or a text/code file; the API takes `image_url` parts (`data:image/...;base64,`). The picture
encoder is `bin/strata-vision.exe` with `models/Qwen3.8-Flash-Next.mmproj-f16.gguf` (`SHADOWZERO_VISION_EXE` / `SHADOWZERO_MMPROJ` to point elsewhere); it needs ~1.8 GiB of
free RAM above the floor while it runs (docs/STATUS.md, 2026-11-01). It also reads the model's architecture and picture-grid layout from a Qwen3.8 GGUF: the served GGUF itself, else a Qwen GGUF beside an EXL3 directory, else `models/Qwen3.8-Flash-Next.vocab.gguf` (metadata only, ~11 MB, git-ignored; STATUS 243 says how it was made), or `SHADOWZERO_VISION_MODEL`. Without one, every picture fails with "the image grid is not rectangular".

The chat page (STATUS 252-256): while a run goes, a line above the input box says what it is doing, the step and the time; a failed step shows why under it, and a finished turn folds into one "steps, files changed, time, failures" line (Settings switches that off); an open question from a closing card stays above the input box while the card is out of view; from 1350 px a side panel shows the pinned notes as the plan, the files the chat changed and the context meter (its x or the "Side panel" button); Settings -> Appearance picks a colour theme (ShadowZero, Tokyo Night, Catppuccin Mocha, Rose Pine, Nord, Gruvbox, GitHub Light; remembered in the window).

Open `http://127.0.0.1:8081/` for the chat UI and its Dashboard tab (`/#dash`; `/monitor` goes there) for the telemetry (CPU, GPU load, temperature,
RAM, expert-cache hit rates, memory tiers).

## Flags

### `shadowzero serve MODEL [flags]`

| flag | default | meaning |
|---|---|---|
| `--host H`, `--port P` | `127.0.0.1`, `8081` | where to listen |
| `--ctx N` | 24576 | positions the session is built for (KV and drafter rings scale with it) |
| `--exact` | off | no speculation, no inexact modes, none of the defaults above |
| `--ram-tier-gib G` or `auto` | 36 (30 when under 49 GiB of RAM is available) | pinned host memory for the expert tier; `auto` sizes it from the RAM available now less 10 GiB |
| `--ram-floor-gib N` | 4 | RAM that must stay available after pinning (0: no check); see "The RAM rule" |
| `--placement FILE` | the six-prompt profile | a routing profile (`SHRC`) ranking which experts the tier holds |
| `--expert-cache-gib G` | all free VRAM less 384 MiB | the VRAM expert cache (LRU per layer) |
| `--kv-quant FORMAT` | `q8` (`f32` with `--exact`) | how the attention keys and values are stored, in bytes a position a KV head (head width 256): `f32` 2,048; `q8` 544; `q8-turbo4` 416 and `q8-turbo3` 384 (int8 Tensor Core keys, WHT-32 norm-corrected 4- or 3-bit values); `turbo4` 288, `turbo4-3` 256 (4-bit keys, 3-bit values), `turbo3` 224. Opt-in via `--kv-quant` (`q8` stays the default, with lower KLD `0.0107` vs `0.0331` `q8-turbo4` / `0.0407` `turbo4` against `f32`) |
| `--admit-after N` | 0 | a VRAM-cache miss gets a slot only from its (N+1)th miss (N=1: about +1%; STATUS.md) |
| `--pin-margin N` | off | pin each layer's hottest experts in VRAM, keeping N evictable slots a layer |
| `--tail-skip R` | 3 | routed experts of rank >= R are skipped when not in VRAM (0: exact; 4: the earlier default, fidelity 0.572 and 6% slower) |
| `--accept-moe`, `--accept-beta B`, `--accept-scale S`, `--accept-budget F` | on, 1.0, 1, 1 | AcceptMoE verifier expert sets (docs/SPECULATION.md); B sharpens the commitment weights, S scales the set, F the pruning budget |
| `--verify-resident` | off | **can truncate answers**: a verify pass's extra positions use only the experts already in VRAM; on varied text 11 of 14 replies ended early against 3 |
| `--verify-rank R` | off | like `--verify-resident` but each extra position keeps its top R experts even when they must be copied; R=1: about +18% tok/s and about 17% fewer generated tokens; R=2 (`shadowzero serve MODEL --verify-rank 2`, replaces AcceptMoE): 42.8 tok/s against the default's 39.4 on the varied bench, replies 11.5% shorter, same-history fidelity above Strata's (STATUS.md) |
| `--dflash DIR` or `off` | `models/dflash2` | the DFlash 2 drafter |
| `--dflash-bf16` | off | keep the drafter's matrices BF16 instead of Q8_0 (about 0.4 GB more VRAM) |
| `--dflash-min-p P` | 0.5 | stop a draft chain after a draft the selector gives under P |
| `--mtp DIR` or `off` | off | the MTP draft head instead of DFlash (`models/mtp-basalt-ft1`) |
| `--spec K` | 3 with a drafter | drafted tokens checked per pass; without a drafter, prompt-lookup drafting |
| `--cpu-experts N`, `--cpu-threads T` | 0, 8 | compute up to N RAM-tier misses a layer on the CPU instead of copying them, in decode and in verify passes (opt-in: measured a tie at N=2 and a loss at 1 and 4; STATUS.md) |
| `--direct-io`, `--no-direct-io` | off | unbuffered overlapped Direct I/O straight into pinned staging (`SHADOWZERO_DIRECT_IO=1`; measured -8.7% to -42% loss due to losing OS file cache; opt-in) |
| `--pregate N` | 0 | experimental router lookahead |
| `--pipeline` | off | a verify pass as two token groups with one group's expert work under the other's mixer (exact; measured -10% in the default mode, a tie in exact mode; STATUS.md) |
| `--fuse N` | 0 | kernel fusions, bits 1/2/4 (measured a tie or a loss; opt-in) |

`shadowzero generate MODEL "prompt" | @FILE [-n N] [--gpu] [--chat] [tier flags]` decodes greedily from the command line,
`--record-routing FILE` saves the experts a run routed to (a placement profile). `shadowzero inspect|kv|stats|dump|compare|ppl`
are the model tools: header and tensor listing, a metadata key, routing statistics, a tensor dequantized to f32, the
reference comparison, perplexity.

### Two graphics cards (experimental, `docs/PLAN_TWO_GPUS_2026-11-11.md`)

`shadowzero serve MODEL --gpus 0,1 [--split N] [--peer-cache-gib G]`: the model's first `N` layers on the first card, the rest on the second, whose VRAM then holds those layers' experts (`--split` omitted: as many layers as fit; `--peer-cache-gib` caps the second card's expert cache). The engine sees one session. The DFlash drafter runs on the second card (it needs the head; the first card hands it the features of the taps below the split with the residual streams; the auto split leaves ~1.5 GiB there for it; `--dflash off` as usual; the MTP head is not split and is dropped); conversation snapshots are not written to disk in this mode. **With one card, with `--gpus` absent or naming one card, with `--gpus` naming a card the driver does not see (a warning, then card 0 alone), or with `SHADOWZERO_GPUS=1`, the whole model runs on one card exactly as before.** `shadowzero gpus` lists the cards and measures what the host can move through each (bandwidth, the hop between them). `--gpus 0,0` runs both stages on one card (a test mode: give both a small expert cache).

`--slots N` (default 1; pass `--slots 2` on a pair for concurrent 2-request serving; `--exact` and `--mtp` use 1): N conversation slots in every stage (`Tiers::slots`, `GpuSession::activate`; `docs/PLAN_PAIR_PIPELINING_2026-11-19.md`, P1): each slot has its own DeltaNet and attention state, rollback inputs, drafter rings and CUDA graphs, and they share the weights and the expert cache; a session runs one slot at a time and switches by exchanging handles (nothing is copied). On a pair (`--gpus A,B`) with `--slots 2`, the engine runs up to N requests at once, one thread and one slot each, taking the two stages in turn (`slotsess.rs`, STATUS 184): while one request is in the second stage another is in the first. A long prompt, a reset or a restore holds both stages for its length, so another request's decoding waits for it. Each extra slot costs about 0.6–0.9 GiB of KV/state VRAM (443–888 fewer resident experts on the pair, STATUS 182 / 218) and has its own prefix cache, last logits and picture state. With one card `--slots` is ignored; for single-user chat `--slots 1` is faster (default as of `v0.1.72`). Not with the MTP head. Measured on the pair with `--slots 2`: two long answers at once decode 48% more tokens a second than one after the other; short answers gain less (the shorter stream leaves the other alone at the end).

### Environment variables

Defaults are right for normal use; these are for measurement and diagnosis.

| variable | effect |
|---|---|
| `SHADOWZERO_NVRTC`, `SHADOWZERO_KERNEL_CACHE` | where NVRTC and the CUBIN cache are |
| `SHADOWZERO_KV_QUANT=FORMAT`, `SHADOWZERO_KV_Q8=0/1` | the KV format when `--kv-quant` is not given (the flag wins, then `SHADOWZERO_KV_QUANT`, then `SHADOWZERO_KV_Q8`; `0` is `f32`) |
| `SHADOWZERO_DEFAULT_SAMPLING=model` | requests that send no sampling parameter are sampled with the model's recommended values (temperature 1.0, top-k 20, top-p 0.95) instead of greedy (STATUS 118; the chat page always sends its own) |
| `SHADOWZERO_CONV_DIR`, `SHADOWZERO_CONV_DISK_GIB` | where the conversation snapshots on disk go (default `ShadowZeroConvCache` at the root of the model's drive, one subfolder a model) and how many GiB of them one model may use (default 20; 0 = no disk copy); STATUS 120 |
| `SHADOWZERO_REPORT=1` | print the session report after each answer (tier hits, verify pass times, launches) |
| `SHADOWZERO_EXL3_GROUPED=0` | EXL3 checkpoints: a prompt batch takes the per-token expert route again (no grouped plan, no staged pass; STATUS 140) |
| `SHADOWZERO_EXL3_MMA=0` | EXL3 checkpoints: no tensor-core kernels for the prompt (dense `mma_cols_exl3`, experts `mma_grouped_exl3`); the chunked f32 ones instead (STATUS 140) |
| `SHADOWZERO_EXL3_PRE=0` | EXL3 checkpoints: rotate the prompt kernels' inputs inside each tensor-core block again (no pre-pass into the scratch; STATUS 143) |
| `SHADOWZERO_EXL3_GM=0` | EXL3 checkpoints: the 8-token expert group kernel always with 8 accumulators, not the 2- / 4-token ones (STATUS 144) |
| `SHADOWZERO_EXL3_SK=0` | EXL3 checkpoints: no split-K launches for the dense projections with few output blocks (STATUS 144) |
| `--power-limit "5070=200,5060=150"` (or `SHADOWZERO_POWER_LIMITS`) | GPU power limits set when `shadowzero serve` starts: cards matched by name (a part of it, no spaces if the launcher's `extraFlags` carries it; `all=W` for every card), clamped to the driver's range, an elevated `nvidia-smi` is started silently when UAC is set to elevate without prompting; lasts until reboot, set again at the next start (STATUS 150) |
| `SHADOWZERO_TOPK_LOGITS=0` | a speculative verify pass and a single-token step download each row's whole logits (1 MiB a row) instead of the 64 largest picked on the device; the draw or argmax is the same (identical replies on 20 requests), +3.8% decode on one card (STATUS 159); `SHADOWZERO_TOPK_STEP=0` turns off only the single-token step's (a tie, STATUS 160) |
| `SHADOWZERO_HEAD_PROXY=cert` / `SHADOWZERO_HEAD_CERT=1` | selects the `lm_head` sparse-rescore proxy mode (`0` off, `1`/`q2` 2-bit `Q2_P` fast default in `--tensor-prompt`, `cert` or `SHADOWZERO_HEAD_CERT=1` for 2-part `int8` `Q8_P` with per-row Cauchy-Schwarz error bounds guaranteeing exact argmax/top-K parity in both `--exact` and fast modes; `SHADOWZERO_HEAD_CERT_STATS=1` logs survivor block counts; STATUS 241) |
| `SHADOWZERO_SNAP_KERNEL=0` | a speculative round's rollback snapshot is taken with a `cuMemcpyDtoD` per state (~116 calls) instead of one `copy_many` launch (+0.56%, STATUS 161) |
| `SHADOWZERO_PLE_ASYNC=0` | a verify pass reads its n-gram (PLE) rows at the PLE layer instead of on a background thread from the start of the pass (+0.76%, STATUS 162) |
| `SHADOWZERO_EXL3_DEVPLAN=0` | an EXL3 long prompt's expert routing and grouping are done on the host again instead of the device planner (a ~4.7 ms stall a layer and chunk; the planner is +10.8% prompt speed, STATUS 163); `SHADOWZERO_DEVPLAN_CHECK=1` compares the device's routing with the host's, a layer at a time |
| `SHADOWZERO_EXL3_UPGRADE=DIR@0-5,18-23,dense` | an EXL3 checkpoint opened with the routed experts of those layers (and with `dense`, every non-expert tensor of the layers except the PLE module, and the head) read from the checkpoint in DIR, another quant of the same weights: a mix of two rates tried without writing it; `tools/mix_exl3.py` writes one (STATUS 165) |
| `SHADOWZERO_EXPERT_MASK=FILE` | experts pruned at run time: FILE is 48 x 512 bytes (1 = the expert stays, 0 = its router logit becomes -1e30); `tools/expert_mask.py PROFILE K OUT` makes one from a routing profile. For measuring a pruning level with `shadowzero ppl`, not a speed-up: the experts are still loaded (STATUS 168) |
| `SHADOWZERO_EXL3_V1=1` | EXL3 checkpoints: the first (one slice a block) trellis kernels instead of the k-sliced ones (STATUS 139) |
| `SHADOWZERO_LTIME=1`, `SHADOWZERO_KTIME=1`, `SHADOWZERO_PROFILE=1` | time a batched pass by segment / each kernel / the single-token step (these synchronize: they slow the run) |
| `SHADOWZERO_DF_TIME=1` | time the phases of the DFlash draft round |
| `SHADOWZERO_DF_KEEP=0` | the old behaviour: any conversation-snapshot restore switches the DFlash drafter off for the rest of the session (decode -17% to -38%, STATUS 98-99). Default on: the drafter keeps the K/V it still has after a restore |
| `SHADOWZERO_INT8_DRAFTER=0` | the DFlash drafter's Q8_0 matrices back on the float `matvec_cols_q8_0` kernel (default in fast mode: llama.cpp's int8 `mul_mat_vec_q`, +1.7% decode; STATUS 116) |
| `SHADOWZERO_DF_SURVIVAL=0` | turns off DFlash 2's calibrated survival-probability chain gate (back to flat `--spec 3 --dflash-min-p 0.5`); default `cost` adapts draft length `1..CAP` (`SHADOWZERO_DF_SURVIVAL_CAP=5`, or `logistic` / `conf`, or a float threshold e.g. `0.35`, +4.6% aggregate / +6.2% short decode in STATUS 235) |
| `SHADOWZERO_DF_TREE=1` | opt-in EV-gated small (`<= 6`-node) root-fork DFlash 2 verification trees with lossless 2-branch SpecInfer resampling and GPU state compaction/replay (`SHADOWZERO_DF_TREE_MARGIN=0.005` minimum EV gain over linear); off by default (`mixD18` RAM-tiered MoE measured `-3.75%`/`-5.58%` Greedy and `+1.86%`/`-1.80%` Focused@0.6, STATUS 242) |
| `SHADOWZERO_SPEC_SAMPLE=0` | turns off probabilistic DFlash 2 drafting + lossless `min(1, p/q)` / residual speculative rejection sampling when `temperature > 0` (back to exact-match checking against greedy argmax drafts; default on: +10.3% aggregate / +12.0% short sampled decode at `T=1.0`, STATUS 236) |
| `SHADOWZERO_GROUPED_BOUNDS=0` | the grouped expert kernels without the register cap that fits 4 blocks of 256 an SM (default: capped, down shape 36% and gate / up 15-17% faster kernels, same results bit for bit, +2.4% decode; STATUS 115) |
| `SHADOWZERO_GROUPED_UNROLL=0` | the grouped expert kernels' plain column loop for the gate / up shape too (default: unrolled 8 times, 23-29% faster kernels, the same results bit for bit, +1.7% decode; STATUS 114) |
| `SHADOWZERO_INT8_DECODE=0` | the dense projections of a verify pass (2..=8 rows) back on the float `matvec_cols_*` kernels; default in fast mode: llama.cpp's int8 `mul_mat_vec_q` (1-3 rows) and MMQ (4-8), needs `native/mmq/shadowzero_mmq.dll` built with `mmvq.cu` (+3.4% decode, STATUS 112; `--exact` never takes it) |
| `SHADOWZERO_NCU_RANGE=from:n` | for Nsight Compute started with `--profile-from-start off`: the profiler range covers batched passes of 2..=`MAX_VERIFY` rows number `from` .. `from + n` (`--launch-skip` makes each skipped launch cost ~2 s here; `tools/ncu_decode.ps1` uses this; STATUS 108) |
| `SHADOWZERO_VTIME=1` | the host's time in each verify layer's MoE, by part, in microseconds a layer (a line every 480 layers; STATUS 107) |
| `SHADOWZERO_SHARED_EARLY=0` | queue the batched MoE's shared expert after the host has the router's logits, as before STATUS 107 (default: before the host's wait, +2.3% decode) |
| `SHADOWZERO_FETCH_FIRST=0` | issue a group's expert copies after the plan and the resident experts' launches, as before STATUS 107 (default: before, +1.25% decode) |
| `SHADOWZERO_VERIFY_PREFETCH=N` | opt-in, fast mode only (STATUS 219): in a verify pass, layer l+1's router runs on layer l's MoE input while layer l's logits come down, and after layer l's own copies the top N experts of each row that only the RAM tier holds are copied into layer l+1's cache slots (layer l+1's kernels wait for them on the GPU, not the host); `SHADOWZERO_VERIFY_PREFETCH_MAX=M` caps it at M experts a layer (default 4); the counts are in the stats line (`verify prefetch: ...`) |
| `SHADOWZERO_ROUTE_F32=0` | disable the fast-mode warp-register FP32 MoE router (`route_topk_rows_f32` / `route_plan_res_small_f32`) in `--tensor-prompt` mode (default: on, 23.12x faster at m=2048 on RTX 5070; `--exact` keeps FP64) |
| `SHADOWZERO_FINISH_TOOL=0` | `shadowzero serve` stops offering the `finish` tool (the closing status of an agent task, STATUS 109): it leaves `GET /v1/tools`, `/v1/tools/execute` answers `unknown tool` for it, and the chat page stops asking the model to use it (default on) |
| `SHADOWZERO_VAULT=0` | `shadowzero serve` stops offering the notes vault's tools (`note_write`, `note_read`, `note_search`; STATUS 188): they leave `GET /v1/tools`, `/v1/tools/execute` answers `unknown tool`, and the page's pinned-notes overflow message no longer points to the vault (default on) |
| `SHADOWZERO_VAULT_DIR=DIR` | the notes vault's folder (default `<Documents>\ShadowZero Vault`, the known Documents folder, so a Documents moved to OneDrive is followed); Settings -> Notes vault shows it |
| `SHADOWZERO_FOLD_FILES=0` | `shadowzero serve` stops carrying the file paths the folded-away turns touched (`read_file` reads, `edit_file`/`write_file`/`replace_lines` writes, newest first, 12 each) into the rolling summary's `Files read:`/`Files modified:` lines when old turns are compacted (STATUS 277); the bullets and everything else are unchanged (default on) |
| `SHADOWZERO_FOLD_MERGE=1` | `shadowzero serve` merges the rolling `[Earlier conversation summary]` **with the model** when old turns are compacted (STATUS 279, borrowed from Pi): once per fold event the new bullets are handed to one small low-effort no-thinking generation pass that merges them with the summary carried from the last request, and the fit is redone with the merged text. The turns already inside that carried summary stop being re-shingled into fresh bullets, so the summary keeps what it holds instead of dropping its oldest lines every fold. The carry is thrown away and rebuilt from the mechanical bullets when the folded turns are not the ones the summary covered (their hash differs). One extra generation per fold event, and the merged text is model-written, so it is not exact. **Off by default**: the mechanical 12-bullet digest of STATUS 277 stands unchanged |
| `SHADOWZERO_MICROCOMPACT=1` | `shadowzero serve` clears old tool outputs before any other compaction (STATUS 280, borrowed from Claude Code's microcompact): when the tool results older than the newest three hold more than half the window in characters, each of them becomes a one-line pointer naming its output number and its size (`call recall with id N` gets it back inside the chat), the newest three stay whole, and nothing else about the conversation changes. It runs before the fold and the truncation, so a long tool-heavy run keeps its turns, its task and its summary instead of losing whole turns to the fold. **Off by default** |
| `SHADOWZERO_KV_RAM=1` / `=all` | the attention layers' K, V and raw indexer keys in pinned, mapped RAM instead of VRAM (the block keys stay in VRAM): `1` the stage that holds the last layer (of a pair, the RTX 5070), `all` every stage. Exact (the same replies), and frees about 1.2 GiB of the 5070 for the expert cache at a 42k window with 2 slots, but **measured much slower** (STATUS 192: prompts about 6x slower, decoding 15-30% slower): the kernels read RAM over PCIe directly, latency-bound. Off by default |
| `SHADOWZERO_GPU_CLAIM=0` | an engine claims each GPU it loads onto and a second ShadowZero engine on the same card is refused (or a parked one cannot resume) while the first holds it: two engines on one card overfill it and Windows moves the overflow into RAM (STATUS 335); `=0` skips the check |
| `SHADOWZERO_PIC_CACHE_MIB=N` | host memory for encoded pictures, reused by content across requests (default 1024, about 200 screenshots); the least recently used go first, never one the current request uses (STATUS 336) |
| `SHADOWZERO_EMBED_SERVER=0` / `=PATH` | the search's embedder: by default a resident `llama-server --embedding` from `bin/llama-server/` (llama.cpp's CPU build b12580, not in git; started on the first search, ended with ShadowZero, below normal priority; STATUS 190); `0` runs `llama-embedding.exe` once a call as before, a path uses that `llama-server.exe`. Without one, or after it failed twice, the search uses `llama-embedding.exe` |
| `SHADOWZERO_VERIFY_GRAPHS=0` | verify passes (batches of at most `MAX_VERIFY` rows) run their DeltaNet segments eagerly instead of as CUDA graphs (default on: +2.5% decode, STATUS 106; prompt passes are unaffected, `SHADOWZERO_BATCH_GRAPHS=1` is still their opt-in) |
| `SHADOWZERO_WEB_READER=0` | turns off the reader rung of the web ladder: every fetch (`web_fetch` and `web_search` alike, STATUS 316) tries its URL direct first and, on a bot-block status (`HTTP 401/403/406/429/503`), retries it once through the reader proxy `https://r.jina.ai/<url>`, which answers clean markdown for sites that refuse our plain curl (STATUS 303; measured: nytimes.com and discogs.com 403 direct, 200 through the reader; reddit's `www` `.json` stays 403 even through it). With `=0` a blocked page stays an error. Default on; direct 2xx fetches never touch the proxy, and the answer says when a page came through it. A 404 is never sent to the proxy (the proxy repeats the 404 in its body, STATUS 318) |
| `SHADOWZERO_WEB_GH_RECOVER=0` | turns off the GitHub recovery rung of the web ladder (STATUS 318): when a `raw.githubusercontent.com` file answers 404, the repository's own file list (its `git/trees/HEAD` over the API, no token) is consulted - the same path ignoring case, or the same file name in the closest directory, is fetched from the default branch and the answer says it came from the recovered address; when nothing matches with confidence, up to three close names come back inside the error to fetch next, never guessed at. `rust-lang/rust` and other repositories whose list GitHub truncates report that instead. Default on |
| `SHADOWZERO_REPLAY_FAST=0` | speculative rollback replay runs the eager token-by-token `delta_mid` + `ple_conv_step` loop instead of batched CUDA-graphed state-only replay (`conv_silu_steps_kv_f` -> K-only `l2norm_qk_rows_f` -> `delta_replay128_kh2` + `ple_state_update`; default on in `--tensor-prompt` mode, 16.5x faster rollback, STATUS 222; `--exact` stays eager) |
| `SHADOWZERO_ATTN_FFN_GRAPHS=0` | post-attention FFN router/norms/experts (`hc_write_batch` -> `hc_read_batch` -> `moe_router_batch` and resident `moe_batch_resident`) run eagerly instead of captured in per-layer CUDA graphs (default on in `--tensor-prompt` mode when graphs are active, STATUS 222; `--exact` stays eager) |
| `SHADOWZERO_CONV_F32=0` | small batched DeltaNet steps (`m < 8`) run the FP64-accumulating `conv_silu_steps` kernel instead of FP32 `conv_silu_steps_f` (default on in `--tensor-prompt` mode, STATUS 222; `--exact` keeps FP64) |
| `SHADOWZERO_SPEC_BYTES=1` | per verify pass: the experts copied, by the lowest row that routes to them, the share copied only for drafts that were rejected, and what a rank-1 verify from each depth would skip (a line every 100 passes; STATUS 105) |
| `SHADOWZERO_HOP=0` | the hand-off between two stages (`--gpus A,B`) through host vectors and a copy a row, as before STATUS 104 (default: one copy of a chunk through a pinned buffer) |
| `SHADOWZERO_HOP_TIME=1` | per hop, by pass size: the wait for the sending stage's GPU, the copy down, the upload queued (a line every 10 hops) |
| `SHADOWZERO_HOP_CHUNK=N` | rows per copy through the hop's pinned buffer (default and maximum 1,024; the tests use small ones) |
| `SHADOWZERO_HOP_RING=1` | the hand-off of a small pass (up to 32 rows: a token, a verify pass) between two stages through a ring of four mapped pinned slots as exact FP32 (STATUS 181): the first stage's scratch is free as soon as its part is queued, replies are bit for bit those of the pinned-buffer hop; a tie (default off until a second request needs it, `docs/PLAN_PAIR_PIPELINING_2026-11-19.md`) |
| `SHADOWZERO_HOP_BF16=1` | the same ring for passes up to a chunk, rounded to BF16: inexact, off under `--exact`, opt-in (a hop of one row is 2x faster in isolation, STATUS 180; end to end unmeasured apart from STATUS 181's +1.9% with different replies) |
| `SHADOWZERO_HOP_P2P=0` | with either ring on, use the pinned-buffer hop anyway |
| `SHADOWZERO_HOP_FUSED=0` | a one-chunk hop (a token, a verify pass) as one fused copy sequence is the default; `=0` the chunked path |
| `SHADOWZERO_SLOT_TIMES=1` | with `--slots N`: when a request ends, a line with its rounds, the seconds it waited for each stage's lock, held the second stage, and spent inside the first stage, and the times it gave the second stage up because the first was busy |
| `SHADOWZERO_P2_PROBE=1` | not a server: with `--gpus A,B --slots 2` it loads the pair, decodes `bench/dfdata/varied36.json`'s first prompts as one conversation and as two on two threads, prints each arm's tokens a second and exits (`p2probe.rs`, STATUS 183); `SHADOWZERO_P2_PROMPTS`, `_K` (prompts a conversation, 4), `_GEN` (tokens, 128), `_ARMS=one` or `two` |
| `SHADOWZERO_PAIR_SPLIT=0` | a pair's token or verify pass as the first stage calling the second inside its own call (default: two calls, stage A's part then stage B's, the same work and the same replies; STATUS 181) |
| `SHADOWZERO_DF_DUMP=DIR` | write the drafter's features and tokens (`feats.bin`) for training and the reference check; `SHADOWZERO_DF_DUMP_DRAFTS=1` also each draft |
| `SHADOWZERO_RECORD_ROUTING=FILE` | `serve` rewrites a routing profile of everything it has read after each answer |
| `SHADOWZERO_NO_PREFIX=1` | no shared-prefix snapshots (every new conversation reads its whole prompt) |
| `SHADOWZERO_SPEC_MIN_P`, `SHADOWZERO_LOOKUP_MIN` | the MTP chain cutoff; the shortest repeat that prompt-lookup drafts |
| `SHADOWZERO_GRAPHS=0`, `SHADOWZERO_OVERLAP=0`, `SHADOWZERO_BATCH=n`, `SHADOWZERO_REF_ORDER=1` | switch off CUDA graphs / overlapped copies / batching / use the reference sum order |
| `SHADOWZERO_FUSE`, `SHADOWZERO_ZERO_COPY`, `SHADOWZERO_SYNC`, `SHADOWZERO_HUGE_PAGES` | opt-in experiments (all measured; see STATUS.md) |

## Permission modes of the chat page

The button next to "Windows Tools" in the chat page's bar sets what ShadowZero's tool calls may do without asking you (kept per browser in local storage, `shadow_perm_mode`):

| mode | runs without asking | asks first |
|---|---|---|
| **Auto** | reads (`read_file`, `glob`, `grep`, `search`, `recall`, `notes`, `memory_list`, `web_search`, `web_fetch`, the time tools), file edits (`edit_file`, `replace_lines`, `write_file`, `memory_save` / `memory_forget`) and `cmd` lines judged safe: listing / reading (`dir`, `Get-ChildItem`, `Get-Content`, `Select-String` ...), `git status / diff / log / show`, `cargo check / build / test`, `python file.py`, `node file.js`, `pytest`, `mkdir` | every other command (anything that deletes, redirects with `>`, downloads, starts a process, changes git history, installs, or whose first word is not on the list; `$`, braces and `..\` also make a line ask) and every other tool (the browser tools, unknown MCP tools) |
| **Accept edits** | reads and file edits | every `cmd` and every other tool |
| **Bypass permissions** (default: how the page behaved before the button) | everything | nothing |

A call that asks shows a box in its tool card with the command or arguments and three buttons: **Allow**, **Always allow this command / this tool in this chat** (forgotten when the chat changes), **Deny**. A denied call is answered to the model as "the user denied this call, do not repeat it, use another way or ask", and the task goes on; **Stop** while a box is open ends the task. The modes are the page's: the HTTP API (`/v1/tools/execute`) runs whatever it is asked, as before, and the safe-command list is a convenience, not a sandbox (a script file you allow can do anything).

## Closing an agent task: the `finish` tool

A task that used tools should end with what is finished, what is **not** done or not verified and, only when the model cannot go on without the user, one question with its options. The server offers one tool for that, `finish` (in `GET /v1/tools`), with string fields `done`, `pending`, `question`, `options` (one item a line, or a JSON array as text; only `done` is required and an empty status is refused).

- **Chat page:** when the tools are on and the server offers `finish`, the system prompt gets a short instruction (after the persona and memory: a saved persona gets it too) and the model closes a task by calling `finish`. The page draws the call as a status card (Done / Not done / not verified / Needs your answer, with one button per option that sends that answer), ends the turn without another model step, and draws the same card again when the chat is reopened. A `finish` that comes with other tool calls, or says nothing, is refused as a tool result and the task goes on. A plain question, or a chat with the tools off, is unchanged: no instruction, no tool, no card. Settings -> Task status turns it off for the page (a new chat; `shadow_finish_on` in local storage), `SHADOWZERO_FINISH_TOOL=0` turns it off for the server.
- **API clients:** `finish` is a normal function tool. A client that lists it in `tools` gets it back as a `tool_calls` entry; executing it through `/v1/tools/execute` returns an acknowledgement (`Status recorded; ...`), and the status is the call's own arguments. The server does not add the tool or the instruction to a request that did not list it, so headless harnesses are unchanged unless they take the tool from `/v1/tools`.

## Long chats: what the model reads (STATUS 203)

The chat page keeps the context the model reads small and ordered, so a long task does not lose its instructions in the middle of a full window:

| layer | what it holds | where it goes in the request | changed by |
|---|---|---|---|
| **Project memory** | rules, decisions and facts for every chat of a project (`memory` in `projects.json`, at most 6,000 characters) | the system prompt, as the chat found it when it started (a change applies to the next chat, so the start of the prompt never changes mid-chat) | the project's Edit dialog; the model's `project_memory` tool (offered only in a project chat) |
| **State snapshot** | a structured summary of the older part of the chat (Goal, Rules and constraints, Decisions, Done, Facts, Next steps, Open questions), plus the user's first (and latest) message word for word | the first message, standing for every message before its cut | the model, once the last request used 65% of the window; the newest messages (a quarter of the room) stay whole; written again when the window fills up again |
| **Pinned notes** | this task's plan and progress (12,000 characters) | the end of the last message (the start of the prompt stays the same, so the server's cached prompt is reused) | the notes box; the `notes` tool |
| **Recent messages** | the conversation since the snapshot | as they are; older tool outputs shortened with a `recall` pointer when the room runs low | - |

The chat file keeps every message: `recall message=N` reads any of them again. The snapshot is saved with the chat and carried into an automatic rollover's first message. Settings -> Task status turns the snapshot off (`shadow_ctx_snapshot` in local storage: older messages are then only shortened and folded into one-line summaries, as before).

**`extract`** (a page tool, Settings -> Task status, `shadow_extract_on`): a question about a file (`path`) or an earlier tool output (`id`) too big to read whole. The page reads it whole (`POST /v1/tools/source`, this PC only, at most 1,500,000 characters), cuts it into parts of 30,000 characters on line boundaries with line numbers, and asks the model about each part in a request of its own that sees only that part and the question (no chat, no tools, no thinking); only the quoted lines the parts found come back into the chat, combined by one more request when they are long. About 20 seconds a part.

**Self-managed context (`collapse`)** (experimental opt-in, Settings -> Task status, `shadow_self_ctx`, off by default; STATUS 232/234, after arXiv:2611.34147v1): pauses the 65% state snapshot and mid-window client shortening up to the effective prompt budget (`hardRoom`), tags each tool response with `[mN · prompt X% of Y-token budget]` (`(spans: mA-mB Nk, ...)` from 75%, urgent at 85%), and lets the model replace finished earlier spans with concise verbatim summaries via `collapse(start, end, summary)` (auto-snapping to atomic step boundaries while keeping `m0`, the latest user message, and the active tail intact; originals remain readable via `recall message=N`; emergency page-break fallback only if `prevUsedTokens >= 95% && est >= 97%`).

## The notes vault: notes that outlast a chat

The pinned notes of a chat (the notes box, the `notes` tool) are shown to the model at the end of every request, so they are capped at 12,000 characters. Anything longer or lasting goes in the **notes vault** (STATUS 188): a folder of markdown files, one sub-folder a project (`General` for a chat outside a project), which is an Obsidian vault as it is (Obsidian: *Open folder as vault*, then read, edit, link and graph the notes; ShadowZero reads the changes).

- **Tools:** `note_write` (`path`, `text`; `mode` replace (default), append or delete; `find`: one exact passage of the note that `text` replaces), `note_read` (`path`: a note by name or path, a folder, `/` for the whole vault, nothing for the project's notes; `start`/`end`), `note_search` (`query`, `max_results`, `folder`: keywords and meaning together, the same index as `search`; the whole vault, the chat's project folder first when its notes match about as well, one hit a note).
- **Names:** a bare name is in the chat's project folder (`build plan` -> `RSI/build plan.md`); a path whose first folder is a folder of the vault starts at its top (`General/inbox`); `/` starts at the top explicitly. A read by bare name finds the note anywhere (the project's folder first); a miss names the closest notes. Characters Windows or Obsidian links do not allow become spaces; `..`, a path outside the vault and hidden folders (`.obsidian`, `.trash`) cannot be reached.
- **Files:** each note gets front matter with `created` and `updated` (the user's own properties are kept on a replace); a note keeps its line endings; at most 100,000 characters a note (split and link longer ones). Writes are atomic and one at a time; a note saved in Obsidian between the read and the write is read again. A delete moves the note to `.trash` (Obsidian's trash folder).
- **Search:** a note written by the tools is in the index at once (keywords), its vectors follow on one worker thread; notes changed outside are picked up by a rescan at most every 5 s, on the next search. The index is kept under the tool cache like the project's. Long lines (a paragraph) are wrapped, not clipped, and the front matter is left out. How the two rankings are joined (also for the project's `search`): when the best keyword hit holds at least 70% of the query's weight (the idf of its terms) the keywords answer alone and the query is not embedded (a few ms); else the meaning ranking counts twice as much as the keywords' (it joins once 90% of the searched chunks have a vector, or when the keywords find nothing). The last 256 queries' vectors are kept; a new one takes a few ms from the resident embedder (`SHADOWZERO_EMBED_SERVER`), ~0.4 s without it. The project's `search` cuts `.md` / `.txt` files the same way (wrapped) and reads them up to 2 MB.
- **Pinned notes that run over (STATUS 267):** with the vault on, a change to the pinned notes that would pass the 12,000 characters is not refused: the part that does not fit is appended to the vault note `Notes overflow - <chat title> <id>` (the chat's project folder; dated heading per move) and the notes keep the rest plus a link line `(More of these notes are in the vault: [[...]])`. A change that grows the notes moves their oldest blocks; a rewrite (`text`) moves its last blocks; the notes are left at about 70% of the limit; a block is a heading to the next heading or a blank line. The model is told what moved and where. If the vault write fails, or the vault is off, the save is refused as before. No switch of its own (`SHADOWZERO_VAULT=0` turns the vault off).
- **Memory:** with the vault on, the memory notes (Settings -> Memory) are also written to `Memory/Memory.md` (to read and search; it is rewritten from memory, so change them in Settings), and a note saved when memory is full (60 notes) moves the oldest one to `Memory/Archive.md` instead of being refused.
- **Projects:** the page sends the chat's project with each tool call (`project_id` beside `name` and `arguments` in `POST /v1/tools/execute`); renaming a project renames its folder when the new name is free. An API client that sends no project writes in `General`.
- **Off:** `SHADOWZERO_VAULT=0`; elsewhere: `SHADOWZERO_VAULT_DIR`. `GET /v1/vault` answers `{enabled, root, notes}`.

## The phone app and Tailscale (STATUS 191)

The Android app (`clients/android`, `gradlew assembleDebug` with JDK 17 and the SDK at `F:\Android\Sdk`; the APK is `app/build/outputs/apk/debug/app-debug.apk`, signed with the SDK's debug key; `tools/android_release.ps1` builds `clients/android/dist/ShadowZero-Remote-<version>.apk` signed with your own key, made on its first run in `~/.android/shadowzero-release.jks`, the password asked for each time and never stored - keep both, and uninstall a debug-signed app once before installing it (STATUS 247); it shows the PC's pictures, videos and 3-D models in the chat, the viewer being the page's own, cut from `ui.rs` at build time) talks to a server that listens on the network: start it with `--host 0.0.0.0 --port 8081` (the launcher's extra flags take the same; **not** `--host 0.0.0.0:8081`, which is refused). A peer that is not this machine needs the pairing token for every `/v1*` route; `/health`, `/pair/status` and `POST /pair` are open.

- **Away from home: Tailscale.** Install it on the PC and the phone, sign in to the same account, switch it on on the phone, and give the app the PC's Tailscale address (`100.x.x.x`; a name only works when MagicDNS is on). Settings -> Remote access on the desktop lists the addresses to type, the Tailscale one first, each with a Copy button, with the pairing pin below (`GET /pair/info`, this machine only: `{port, hostname, reachable_from_network, tailscale, addresses: [{kind: "tailnet"|"lan", host, url}]}`; the Tailscale address is what `tailscale ip -4` says, else the IPv4 of the `ipconfig` adapter named Tailscale; the LAN one is the address the OS sends internet traffic from). A firewall rule for the tailnet only: `tools/fw_tailnet_8081.ps1` (elevated; inbound 8081 from 100.64.0.0/10, any profile).
- **In the app:** the PC address is typed (a bare `100.95.23.34` becomes `http://100.95.23.34:8081`); **Test connection** (on the pairing screen and in Status) asks `/pair/status` and `/health` and says what is wrong: the phone's Tailscale is off (with a button that opens the Tailscale app), the PC does not answer, nothing listens on the port, the name is unknown, the model is still loading. Failed requests in a chat are explained the same way.
- **Busy on the PC:** a message sent while the PC is writing a reply steers it exactly like typing on the PC page does (STATUS 304): the current step stops and the message goes next (the app says "The PC is stopping its current step; your message goes next"); a send while the PC is busy with *another* chat is refused.

## The RAM rule

ShadowZero never pins memory that would leave less than **4 GiB** of RAM available, checks again after the pages are locked and
again as the tier fills: a pinned tier cannot be paged out, and the test machine has frozen hard at 0.4 GiB free.
The default 36 GiB tier runs with `--ram-floor-gib 3` (available RAM bottoms out at 4.1-5.1 GiB from a start of ~49); any tier you give keeps the 4 GiB floor unless you pass the flag. `--ram-floor-gib N` changes the floor (0 turns the check off); `tools/run_capped.ps1 -FloorGiB N` and `tools/run_strata.ps1` do the same for the
watchdog that kills a run below it. Lower it only to try a bigger `--ram-tier-gib`, and measure that it pays. The default 36 GiB tier peaks around 41 GiB resident (the 30 GiB one around 35) for the process. On a smaller
machine pass `--ram-tier-gib` explicitly (or `auto`), or `--exact` with a small tier.

## The API

OpenAI-compatible: `POST /v1/chat/completions` (streaming and not; `reasoning_effort`, `chat_template_kwargs.enable_thinking`, and the sampling parameters below),
`GET /v1/models`, `/health`, `/metrics` (Prometheus), `/v1/status` (throughput, queue, memory tiers), `/v1/telemetry`
(CPU, RAM, GPU, expert-cache stats), `/v1/tools`, `/v1/tools/execute` (the native Windows agent tools), `GET /v1/media/<file>` (generated photos/videos with HTTP `Range` support, and `.stl` / `.obj` / `.step` models for the page's 3-D viewer; a reply that writes `![name](/v1/media/part.stl)` shows the model as a card that opens the viewer, and `![name](/v1/media/p.png)` shows a picture that enlarges on a click), and loopback-only `POST /v1/engine/park` / `POST /v1/engine/resume` (frees/reloads all GPU VRAM & pinned RAM on demand for local media generation). The response
carries llama.cpp-style `timings` (`predicted_n`, `predicted_ms`, `predicted_per_second`, `prompt_n`, ...), which
`shadowzero-bench` reads.

### Sampling

A request with none of these is decoded greedily (the likeliest token every time: what `--exact` and the benchmarks use). Any of them switches sampling on (temperature 1.0 unless given):
`temperature` (0 = greedy), `top_k` (0 = all), `top_p`, `min_p`, `repeat_penalty` (or `repetition_penalty`; llama.cpp's multiplicative penalty, 1 = off), `presence_penalty`, `frequency_penalty`
(the penalties look at the reply so far, thinking included, last 512 tokens), `seed`. The model's own recommendation, which the GGUF carries, is temperature 1.0, top-k 20, top-p 0.95; `GET /props` lists
it as `sampling_defaults`. The same seed on the same conversation gives the same reply (bit for bit in `--exact`; in the fast modes the numerics of the speculative passes can still change a token).
Speculative decoding stays on while sampling: a drafted token is accepted when it is the token the model would have drawn at that position (STATUS 118), so acceptance is lower than greedy (about 56% against 79% in
the one measurement) and decode a little slower. The chat page sends its own from Settings > Sampling (focused by default; model default / greedy / custom).

## MCP tools

`mcp.json` in the ShadowZero folder lists the MCP servers `shadowzero serve` starts (the format of Claude Desktop / Claude Code, so a list can be copied, plus optional `"timeout_secs"` per server, default `180`). Shipped on: `browser` (`@playwright/mcp`), `time` (`uvx mcp-server-time`), and `media` (`tools/media_mcp.py`, `generate_photo` via Z-Image-Turbo, `generate_video` via Wan2.2-TI2V-5B, and `upscale_media` to 4K via Real-ESRGAN with automatic VRAM park/reload). Shipped off, set `"disabled": false` or delete the line to use them: `thinking` (sequential thinking), `git` (`uvx mcp-server-git`) and `files` (the filesystem server on `J:/ShadowZero`). The `time` entry names `uvx.exe` by its full WinGet path (WinGet had not put it on `PATH`; a server that fails to start now shows its last error lines on the Dashboard). They need `uvx` / `npx` (installed) and the network
the first time (the packages are fetched once). Each tool is offered to the model as `mcp__<server>__<tool>` and costs prompt tokens in every chat's start (the first chat reads them once, then the server caches them);
`mcp.json` is looked for in the working directory, beside the exe, in the checkout ShadowZero was built from, then `%APPDATA%\ShadowZero` (`SHADOWZERO_MCP_CONFIG` names one). The Dashboard's Tools card shows each server and its tool count or error.
