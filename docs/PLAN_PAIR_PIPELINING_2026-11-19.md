# Plan: two requests in flight across the two cards (pair pipelining)

Written 2026-11-19. Scope only: nothing in this plan is built. Companion to [PLAN_PAIR_HOP_2026-11-17.md](PLAN_PAIR_HOP_2026-11-17.md): that plan's item 3
pipelines *one* request across the cards by speculating its next token (high risk, needs the drafter's accept rate); this one pipelines *two different
requests* (no speculation, each request's math unchanged, so every reply stays bit-identical to running it alone). Numbers marked *estimate* are arithmetic
from the measurements below, to be replaced at the gate named beside them.

## 1. Why: what the pair does with its time today (measured 2026-11-19, STATUS 180)

`nsys` capture of a two-card decode (`--gpus 1,0`, mixD18, 6 requests of `varied36`; `bench/nsys-pair-1119.sqlite`, git-ignored), 238 decode rounds:

| per round (39.4 ms wall under nsys) | busy | share |
|---|---|---|
| RTX 5070, stage B (layers 15..48, head, DFlash) | 20.5 ms | 52% |
| RTX 5060 Ti, stage A (layers 0..15) | 13.3 ms | 34% |
| both cards busy at the same time | 0.9 ms | 2% |
| neither card busy (host gaps, hop, sampling) | 6.6 ms | 17% |

The cards run one after the other, so a pair decodes at the speed of one card (about 72 tok/s, the 5070 alone about 75). The second card's gain today is
VRAM (about 12.5k resident experts against 4k), not speed.

Copies per round: stage B streams 58 expert blobs, 84 MB, from the RAM tier (4.2 ms of copy-engine time, about 20 GB/s on its x16 link); stage A copies nothing
(all its experts are resident). So the chipset x4 slot of the 5060 Ti is not in the decode path, and two requests in flight would roughly double stage B's
streaming (about 4 GB/s average), which the x16 link carries.

The hop is not the lever: in the engine a verify-round hop costs about 131 us (copy down) + 25 us (upload queued) per hop (`SHADOWZERO_HOP_TIME=1`), 0.3% of a
round. Gemini's uncommitted BF16 mapped-memory hop is 2x faster in isolation (36 vs 85 us for one row) and ties end to end (STATUS 180).

## 2. The ceiling

With two requests alternating, stage B is the bottleneck: each request-round needs 20.5 ms of it, so a pair completes at most one request-round per 20.5 ms
against one per 39.4 ms today: **at most 1.9x aggregate tokens per second** (*estimate*; stage A, 13.3 ms a round, has room for three requests). A third request
adds nothing; the second is the whole gain. Realistic with host overhead and expert-cache contention: **1.5x to 1.7x** (*estimate*, gate G3 measures it).

A single request gains nothing and must lose nothing (`slots = 1` is today's code path).

Moving layers from B to A would balance the stages (A 0.88 ms a layer, B 0.62 ms a layer: about 20 layers on A and 28 on B give about 17.5 ms each, up to
2.2x), but A's 15.9 GiB is nearly full of resident experts; a separate experiment after G3, not part of this plan.

## 3. The design in one paragraph

Every stage is already its own `GpuSession` (the first holds the second as `peer`); a pass is "stage A's `batch`, hop, stage B's `batch`". Give each stage
`N` conversation slots (`ConvState`, section 4) that are swapped by moving handles, no copy. Run one OS thread per request; each pass takes stage A's lock,
activates its slot, runs stage A's part, releases the lock, takes stage B's lock, runs stage B's part, releases. Two requests then overlap by themselves: while
request 1 is in stage B, request 2 is in stage A. The prompt path already runs stages on two threads (`std::thread::scope` with `SendMut` in `step_batch_opt`,
`use_two_halves`), so a stage on its own thread is known to work in this code base.

## 4. What is per conversation and what is shared

Per conversation (moves into `ConvState`, one per slot, per stage): `delta` (DeltaNet states, 36 layers x 48 heads x 128 x 128 f32 = about 108 MiB for the
model), `attn` (the KV of the 12 full-attention layers, q8: about 13 KiB a token, about 310 MiB at `--ctx 24576`, plus the indexer rows and pooled blocks,
which I have not sized), `ple_state`, `tokens`, `ple_tickets`, `reset_tokens`, `pictures` / `rope_tab` / `rope_on`, `replay` (the verify rollback's inputs),
`kv_regions` and their lend bookkeeping, `tap_feat` / `feat_in` / `df_feat_ok`, the drafter's K/V ring and pending residual (`dflash`, `mtp`), `spec_bytes`.
A second slot is therefore about 0.45 GiB at the default context (arithmetic from the config, not measured), 2 to 3% of the experts the pair holds resident.

Shared per stage: the weights (`w`, `v`), the expert cache and RAM tier, the scratch buffers (`b`, `bb`, `mmq_y`, `rparts`, ...), the copy streams, the native
DLLs. The scratch is safe to share because a stage runs one request's part at a time (its lock), provided nothing that leaves the part still points into it.

## 5. Hazards to design for (found by reading the code, not yet tried)

1. **The hop reads stage A's scratch after A's part returns.** `HopSrc` holds device pointers into `bb.r`; stage B pulls them later. With two requests, request
   2's part would overwrite `bb.r` first. Fix: the sender copies its payload into a ring slot at the end of its part and the receiver reads the ring. Gemini's
   uncommitted mapped ring (`hop_p2p_*`, four slots, `hop_pack_bf16` / `hop_unpack_bf16`) is this primitive; the plan needs it in **FP32 (exact)**, which costs
   2x the bytes (about 40 KiB a token, a few us) and removes the BF16 rounding that changed 41 replies in STATUS 180. This is why that work is not wasted.
2. **CUDA graphs bake in buffer addresses** (`graphs`, `batch_graphs`, `bb_sig`): the graph key must include the slot, or the state buffers must be reached by
   indirection. Keying by slot doubles the graph count and the warm-up captures of the second slot.
3. **The prompt path lends the unfilled KV tail** (`kv_regions`, `lend_kv`, `vmm_pool`) to a long prompt: with a second resident slot the lend must be
   per-slot, or off for a slot while the other holds state.
4. **Shared statics**: the PLE n-gram prefetch (`ple_prefetch_start` / `wait`) has one outstanding slot; it is started and joined inside stage A's part, so
   the stage lock covers it. `CROSS_WAIT` (hop event mode) and `HOP_T` are process-wide: read-mostly, to be checked.
5. **Expert cache contention.** Two requests route to different experts, so the resident set serves each less well and stage B streams more per round. The
   84 MB a round above is the baseline to compare against (gate G3 reports misses and copy volume).
6. **Fairness.** A long prompt of one request occupies both stages for seconds. Take the stage lock per sub-chunk, not per prompt, so the other request's
   rounds interleave.
7. **The engine.** `answer()` (`engine.rs`, about 730 lines) borrows one `&mut GpuSession` for a whole request and calls about 25 of its methods (`step_*`,
   `snapshot*`, `restore*`, `reset`, `rollback`, `dflash_draft`, ...). It stays as it is if those methods move onto a per-request handle that selects the slot
   and takes the stage locks. The prefix cache and conversation snapshots (`PrefixCache`, `Snapshot`) need a lock and a target slot; the drafters
   (`SuffixDrafter`, `DraftPolicy`) are per request already.

## 6. Phases and gates (each: an off switch, A-B-B-A on a fresh server, a STATUS entry, a commit of only that step's files)

* **P0, prerequisites, no behaviour change** (small).
  P0.1: the exact FP32 ring hop (hazard 1), off switch `SHADOWZERO_HOP_RING=0`. **G0:** single-request replies bit-identical (`--exact` pair 10 of 10, fast mode
  `two_stage` 6 of 6), decode and prompt a tie or better.
  P0.2: split the pair's small-pass path into `stage_a_part` / `stage_b_part` (the generic branch of `step_batch_opt` already has the shape) with
  `step_batch` calling both. **G0b:** `two_stage.rs`, `pair_e2e_test.py`, bit-for-bit unchanged.
* **P1, slots** (the largest step). `ConvState`, `slots`, `activate(slot)`, slot in the graph keys, `replay` and snapshot/restore per slot, drafter ring per slot.
  `slots = 1` default. **G1:** every existing GPU test and the pair tests pass; single-request decode and prompt within noise (A-B-B-A); a unit test that runs two
  conversations interleaved token by token on one thread and gets each one's logits bit-identical to running it alone. Stop here if the graph-by-slot cost or the
  VMM lend turns out to need a redesign, and record it.
* **P2, scheduler.** Stage locks, one thread per request, request-to-slot assignment and queueing in `run_cycle`, the locked prefix cache, per-sub-chunk fairness,
  cancel and error paths, `--slots N` / `SHADOWZERO_SLOTS` (default 1 until G3). **G2:** two simultaneous requests return the same greedy replies as run
  one after the other, over `varied36` and the 10-request conversation; a request that is cancelled or fails frees its slot; no deadlock under a 30-minute soak.
* **P3, measure.** Two concurrent clients on `varied36` (three runs): aggregate tok/s, each request's tok/s and first-token latency, cache misses and copy
  volume per round, RAM, VRAM. **G3: aggregate at least +30% with two requests, single request within noise;** below that, stop and record the loss. If it
  passes, make `--slots 2` the default for `serve --gpus A,B` and add the off switch.
* **P4, optional after G3.** Re-split the layers (more on A), a third slot (expected to add nothing), the orchestrator's parallel agents and the OpenCode
  subagent traffic pointed at two slots.

Effort (*estimate*): P0 a couple of days, P1 the better part of a week (graphs, replay, snapshots, drafter), P2 a few days, P3 a day or two.

## 7. Not in this plan

Speculative single-request pipelining ([PLAN_PAIR_HOP_2026-11-17.md](PLAN_PAIR_HOP_2026-11-17.md) item 3); the BF16 mapped hop as a default (it is a tie and
inexact); two processes (the VRAM is full by design and there is no switch to cap a process's expert cache); a single-card machine (`slots` only matters on a
pair, where the stages can overlap; on one card a second request only time-slices the GPU).

## 8. Open questions

* How much of the 6.6 ms "neither busy" is host launch latency that a second request fills for free, and how much is the dependency chain (sampling,
  drafting, the hop sync) that stays per request?
* Whether the WDDM scheduler overlaps two threads' launches to the same GPU as well as one thread's (the prompt pipeline says yes).
* The indexer rows and pooled blocks of the attention layers were not sized; the 0.45 GiB per slot is the DeltaNet states plus the q8 K and V only.
* Whether stage A's resident experts leave room for a second slot's KV on the 5060 Ti (it is at 13.8 of 15.9 GiB with one).

## 9. Update after P0 (STATUS 181, same day)

* **Correction to section 1 and STATUS 180.** The mapped hop ring of the uncommitted pair-hop work was never active in `shadowzero serve` (its once-flag was set by a warm-up pass before the second stage was
  attached), so STATUS 180's end-to-end BF16 numbers, and the idea that BF16 rounding changed replies, are not evidence of anything. The isolated hop numbers, the busy times per card and the copy volumes stand.
* **P0 is done and gated** (`SHADOWZERO_PAIR_SPLIT=0` and `SHADOWZERO_HOP_RING=1` are the switches; both tie the nested pinned-buffer hop on the real pair, 67.5 / 67.3 against 67.6 tok/s, and the six pair tests are
  bit for bit with them). Built: the exact FP32 ring with its own mapped memory (the first stage's scratch is free once its part is queued, hazard 1), the pair's pass as `pair_step` / `pair_batch` (stage A's part)
  plus `stage_b_step` / `stage_b_batch` (a call on the second stage alone, what P2's thread runs), and two fixes to the fused hop and the ring that the drafter test found.
* **What P1 inherits:** the ring's four slots are indexed by a counter on the first stage and guarded by the second stage's `p2p_done` events (reuse of a slot waits for its unpack); with two requests in flight the
  counter and those events must be per request or per ring, a P2 decision. The split's `defer_peer` flag and `hop_src` are single per stage session: P2 replaces them with a handed-over value (`HopSrc`) passed
  between the two threads, which `stage_b_*` already takes by value.
* Still open from section 8: how much of the 6.6 ms "neither busy" a second request fills.

## 10. Update after P1 (STATUS 182, same day)

* **P1 is done and gated.** `--slots N` / `Tiers::slots`: a conversation's state (DeltaNet and attention state with their virtual-memory regions, PLE state, tokens, rollback inputs, the graph and
  job-table caches, the drafter's rings and draft graphs) is parked or active, exchanged by `activate_slot` / `activate` as handles. Two conversations taking turns, with the drafter and through a pair, give
  every logit and every draft that each gives alone; one slot is a tie with the code before; a second slot reserves about 0.6 GiB (443 of 12,391 resident experts) and costs no measurable decode speed.
* **What P2 inherits:** the engine calls nothing of this yet. P2 needs (a) one thread per request, each holding a slot, taking stage A's lock then stage B's per pass and calling `activate_slot(slot)` on the stage it
  holds (the hand-over is `HopSrc` by value, `stage_b_*` already takes it), (b) the ring's slot counter and `p2p_done` events made safe for two requests in flight (the ring is exact and small:
  1.6 MB a slot), (c) the lend of the cache and KV tail (`activate_slot` gives it back first; a long prompt in one slot while the other decodes is untested and needs the stage lock to cover the whole
  prompt or the lend to be refused), (d) `engine.rs`'s request loop, prefix cache and conversation snapshots made per slot.
* Open: the cold first request of a second slot (graphs are captured per slot at first use), more than two slots.

## 11. Update after P2 (STATUS 183 and 184, same day)

* **The probe passed the gate first** (STATUS 183: two conversations on two threads over the real pair, +37% to +45% tokens a second, both cards busy at once 1% -> 28% of the decode window), so the engine
  work went ahead.
* **P2 is built:** `--slots N` on a pair now runs up to N requests at once (`engine.rs` `run_slots`, `slotsess.rs`): a dispatcher, one worker thread and one slot per request, each worker with its own prefix
  cache and picture state; `answer()` takes a `SessApi` handle (`Direct` = the whole session as before, `Slot` = this request's slot of the shared pair). The handle takes one stage's lock per call in a speculation
  round and both for a prompt, a reset, a restore, a snapshot or a single-token step (`begin_exclusive` / `end_exclusive` hold both across the prompt phase).
* **What mattered, found by measuring the engine and not only the probe:** per-call locking gave only +4%: `answer()` asks the second stage for the draft and the snapshot before the first stage can start the
  next verify pass, so a second request's first half never ran under the first one's second half. The handle therefore keeps the second stage's lock from a verify pass through the accept test, the rollback and
  the draft (a lease, given up only when the next first-stage half starts), and defers the first stage's half of the rollback to the next snapshot, after the lease is given up (`flush_round` at the two places
  `answer()` leaves the rounds). That gave +20% on short mixed answers and **+48% on equal-length long answers** (62 -> 92 tok/s).
* Open: a long prompt in one request stalls the other's decoding; the two stages' host gaps are not all hidden (the second stage is `68%` busy in the probe); picture encoders and prefix snapshots are per slot
  (RAM); more than two slots; the fast mode's own non-determinism means exactness is shown in `--exact` (with and without the drafter), not in fast mode.

## 12. The default (STATUS 185, same day)

* Measured before the change: a lone request, a chat's follow-up turns and a long prompt cost nothing with a second slot once two bugs of the first multi-request build were fixed (a remembered `batch_rows` that is not
  constant: prompts `6x` slower; a dispatcher that sent a conversation's next turn to the other slot: its cache missed). The one real trade is the stall: a long prompt arriving during another request's decoding
  holds both stages for its length (`6.2 s` for `8,836` tokens) while it would otherwise have waited in the queue (`9.6 s`).
* `--slots 2` is therefore the default on a pair in the fast mode (`--slots 1` = the old behaviour; not with `--exact`, `--mtp`, one card).
* If the stall matters: let a prompt's chunks yield the stages between chunks (a prompt takes both locks per chunk, not for its whole length), at the price of more lock hand-offs in the prompt path and of the
  lend of the expert cache, which a prompt holds from its first chunk to its last.
