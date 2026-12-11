//! The forward pass on the GPU (docs/SHADOWZERO_PLAN.md, stage 2): a device-resident mirror of the CPU reference
//! `shadowzero_model::forward::Session`, step for step and with the same trace names, so the reference comparison can hold
//! it to the same fixtures.
//!
//! On the device: every dense weight as stored (matvec.cu decodes it), the small tensors as f32, the residual streams,
//! every DeltaNet state, every KV cache with the indexer's keys, and the n-gram conv state.  Still on the host, because
//! each is a small decision or a read the next stage replaces: the token's embedding row and its n-gram rows (read and
//! dequantized on the CPU, then uploaded: 10 KiB each), the router's top-10 (512 logits come down), the indexer's
//! top-512 blocks past 2,051 positions (its scores come down), and the routed experts' first use.
//!
//! The routed experts live in a VRAM cache (stage 3's first tier, docs/SHADOWZERO_PLAN.md): one arena of equal slots, each
//! holding one expert's gate, up and down slices; a miss reads the slices from the file and uploads them into the
//! least recently used slot.  The experts the current token routes to are never the victims of its own misses.

use crate::driver::{Context, DeviceBuffer, Event, Graph, Stream};
use crate::kernels::{file, Arg, Program, FAST_KERNELS, PAIR2_KERNELS, PAIR_KERNELS, QUANT_KERNELS};
use crate::pinned::PinnedRegion;
use shadowzero_model::forward::{ple_rows, route, route_biased, route_fast_into, route_into, Model, Stepper};
use shadowzero_model::gguf::TensorInfo;
use shadowzero_model::placement::{uniform_order, RoutingCounts, RoutingProfile};
use shadowzero_model::quant::dequantize;
use std::collections::{BTreeMap, HashMap};

#[path = "session_mtp.rs"]
mod mtp_layer;
#[path = "session_dflash.rs"]
mod dflash_layer;
#[path = "session_pipeline.rs"]
mod pipeline_layer;

struct Attn<'c> {
    k: DeviceBuffer<'c>,
    v: DeviceBuffer<'c>,
    raw: DeviceBuffer<'c>,
    blocks: DeviceBuffer<'c>,
    nblocks: usize,
}

/// The layers' state of one conversation: DeltaNet states and conv windows, attention K/V (and their virtual-memory regions), the PLE conv state.
type ConvAlloc<'c> = (Vec<Option<(DeviceBuffer<'c>, DeviceBuffer<'c>)>>, Vec<Option<Attn<'c>>>, Vec<crate::kvvmm::VmmRegion<'c>>, DeviceBuffer<'c>, Vec<crate::driver::PinnedHost>);

/// Everything of a `GpuSession` that belongs to one conversation (conversation slots, `Tiers::slots`): the fields a parked slot keeps here while another slot's are in the
/// session.  `GpuSession::swap_conv` exchanges them handle for handle (nothing is copied).  The CUDA graphs, the rollback inputs and the job tables are in it because they
/// captured the addresses of the state above.
struct ConvState<'c> {
    delta: Vec<Option<(DeviceBuffer<'c>, DeviceBuffer<'c>)>>,
    attn: Vec<Option<Attn<'c>>>,
    kv_regions: Vec<crate::kvvmm::VmmRegion<'c>>,
    kv_host: Vec<crate::driver::PinnedHost>,
    ple_state: DeviceBuffer<'c>,
    tokens: Vec<u32>,
    reset_tokens: Vec<u32>,
    pictures: Vec<(usize, usize, usize, std::sync::Arc<Vec<f32>>)>,
    rope_tab: Option<DeviceBuffer<'c>>,
    rope_on: bool,
    replay: Replay<'c>,
    graphs: HashMap<(usize, bool), Graph<'c>>,
    batch_graphs: HashMap<(usize, bool, usize, bool, usize, u64, u64), Graph<'c>>,
    replay_graphs: HashMap<(usize, u64), Graph<'c>>,
    multi: HashMap<(usize, u8, bool), DeviceBuffer<'c>>,
    df: Option<crate::dflash::DfConv<'c>>,
}

/// The part of the expert cache a long prompt borrows: `n` staging slots from `ptr`, the cache slots from `s0` on (their
/// entries `saved`, for the restoration) and every layer's evictable range as it was.
struct Lent {
    ptr: u64,
    n: usize,
    saved: Vec<(usize, usize, usize)>,
    evict_saved: Vec<std::ops::Range<usize>>,
}

/// A long prompt's layer-ahead pipeline (`moe_staged`): two halves of the lent cache hold the experts of the layer being computed and of
/// the next one (slot = expert number), the next layer's are copied in while this one runs, and the file-only ones (in neither the VRAM
/// cache nor the RAM tier) are read from the file on the read pool one layer further ahead, into two pinned buffers by layer parity.
struct StagePipe<'c> {
    /// device address of half 0; half p is at base + p * n_expert * slot_bytes
    base: u64,
    /// the copy of the layer in `ready[p]` into half p is queued (and done when `events[p]` is)
    events: [Event<'c>; 2],
    /// recorded on the compute stream after layer l's combine (half l & 1 is read by its experts until then): the copy two layers on waits for it
    done: [Event<'c>; 2],
    ready: [usize; 2],
    /// three read-ahead buffers, layer l's in `l % 3`: the one the next layer's read fills was last used two layers back, whose copy is long done, so the host
    /// need not wait for the copy it just queued (with two, the host blocked on every layer's copy before it could queue the next layer's compute)
    bufs: [PinnedRegion<'c>; 3],
    /// recorded on the copy stream after the copy out of buffer b
    buf_done: [Event<'c>; 3],
    /// the layer whose file-only experts buffer p holds, and expert -> slot in it
    layer: [usize; 3],
    at: [HashMap<usize, usize>; 3],
    slots: usize,
    pending: bool,
}

/// Short- and long-timescale EMA retention factors per `adapt_every` decode tokens (RustingStrata `expert_cache.rs`).
const ADAPT_KEEP: f32 = 0.95;
const ADAPT_LONG_KEEP: f32 = 0.999;

/// Routed experts resident in VRAM: either partitioned per layer at each layer's exact expert size (0 wasted padding
/// across mixed-quant layers) or shared `slots` of `slot_bytes` when the budget is too small to give every layer its
/// minimum slots.
struct ExpertCache<'c> {
    arena: Option<DeviceBuffer<'c>>,
    slot_offset: Vec<u64>,
    layer_range: Vec<std::ops::Range<usize>>,
    evict_range: Vec<std::ops::Range<usize>>,
    slot_bytes: usize,
    arena_bytes: usize,
    used_bytes: usize,
    slots: usize,
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    stamp: Vec<u64>,
    clock: u64,
    hits: u64,
    misses: u64,
    /// `--admit-after N`: an expert missed fewer than N times before is read through scratch, not given a cache slot
    admit_after: usize,
    seen: HashMap<(usize, usize), u32>,
    scratch_reads: u64,
    /// Online dual-timescale EMA adaptation (`short_ema` for live swaps/eviction, `long_ema` for saved profiles).
    adapt_on: bool,
    n_layer: usize,
    n_expert: usize,
    short_ema: Vec<f32>,
    long_ema: Vec<f32>,
    prompt_ema: Vec<f32>,
    steady: f32,
    decode_steps: usize,
    decode_tokens_total: u64,
    adapt_every: usize,
    adapt_swaps_cap: usize,
    adapt_swaps: u64,
    hysteresis_skips: u64,
}

impl ExpertCache<'_> {
    /// The slot of (layer, expert) if resident, marked as used now.
    fn touch(&mut self, key: (usize, usize)) -> Option<usize> {
        let s = *self.map.get(&key)?;
        self.stamp[s] = self.clock;
        Some(s)
    }

    fn init_ema(&mut self, seed: Option<&[f32]>) {
        let total = self.n_layer * self.n_expert;
        self.short_ema.resize(total, 0.0);
        self.long_ema.resize(total, 0.0);
        self.prompt_ema.resize(total, 0.0);
        let Some(src) = seed else { return };
        if src.len() != total {
            return;
        }
        self.long_ema.copy_from_slice(src);
        let ne = self.n_expert.max(1);
        for l in 0..self.n_layer {
            let r = l * ne..(l + 1) * ne;
            let sum: f32 = src[r.clone()].iter().sum();
            if sum > 0.0 {
                let scale = self.steady / sum;
                for i in r {
                    self.short_ema[i] = src[i] * scale;
                }
            }
        }
    }

    fn record_decode(&mut self, l: usize, e: usize) {
        if !self.adapt_on || l >= self.n_layer || e >= self.n_expert {
            return;
        }
        let idx = l * self.n_expert + e;
        self.short_ema[idx] += 1.0;
        self.long_ema[idx] += 1.0;
    }

    fn record_prompt(&mut self, l: usize, e: usize) {
        if !self.adapt_on || l >= self.n_layer || e >= self.n_expert {
            return;
        }
        self.prompt_ema[l * self.n_expert + e] += 1.0;
    }

    /// Blends prefill routing counts gently into `short_ema` (never `long_ema`, so huge prompts never drown decode profiles).
    fn settle_prefill(&mut self, mode: &str) {
        if !self.adapt_on || self.prompt_ema.is_empty() {
            return;
        }
        if !mode.eq_ignore_ascii_case("strict") {
            let ne = self.n_expert.max(1);
            let prompt_cap = 0.25 * self.steady;
            for l in 0..self.n_layer {
                let r = l * ne..(l + 1) * ne;
                let psum: f32 = self.prompt_ema[r.clone()].iter().sum();
                if psum <= 0.0 {
                    continue;
                }
                let pscale = if psum > prompt_cap { prompt_cap / psum } else { 1.0 };
                for i in r.clone() {
                    self.short_ema[i] += self.prompt_ema[i] * pscale;
                }
                let sum: f32 = self.short_ema[r.clone()].iter().sum();
                if sum > self.steady && sum > 0.0 {
                    let s = self.steady / sum;
                    for i in r {
                        self.short_ema[i] *= s;
                    }
                }
            }
        }
        self.prompt_ema.fill(0.0);
    }

    fn slot_ema(&self, slot: usize) -> f32 {
        match self.owner[slot] {
            Some((ol, oe)) => self.short_ema.get(ol * self.n_expert + oe).copied().unwrap_or(0.0),
            None => -1.0,
        }
    }

    /// How many evictable slots in layer `l` can be evicted right now (`owner.is_none() || stamp < clock`).
    fn free_evictable_count(&self, l: usize) -> usize {
        self.evict_range[l].clone().filter(|&i| self.owner[i].is_none() || self.stamp[i] < self.clock).count()
    }

    /// Whether layer l has a slot `victim` may take now.
    fn has_victim(&self, l: usize) -> bool {
        self.evict_range[l].clone().any(|i| self.owner[i].is_none() || self.stamp[i] < self.clock)
    }

    fn coldest_victim(&self, l: usize) -> Option<usize> {
        let r = self.evict_range[l].clone();
        if self.adapt_on {
            r.filter(|&i| self.owner[i].is_none() || self.stamp[i] < self.clock).min_by(|&a, &b| {
                self.owner[a]
                    .is_some()
                    .cmp(&self.owner[b].is_some())
                    .then_with(|| self.slot_ema(a).total_cmp(&self.slot_ema(b)))
                    .then_with(|| self.stamp[a].cmp(&self.stamp[b]))
            })
        } else {
            r.filter(|&i| self.owner[i].is_none() || self.stamp[i] < self.clock)
                .min_by_key(|&i| (self.owner[i].is_some(), self.stamp[i]))
        }
    }

    fn should_admit(&self, l: usize, e: usize, victim_slot: usize) -> bool {
        if !self.adapt_on || self.owner[victim_slot].is_none() {
            return true;
        }
        let hot = self.short_ema.get(l * self.n_expert + e).copied().unwrap_or(0.0);
        let cold = self.slot_ema(victim_slot);
        hot >= 1.5 * cold + 2.0
    }

    /// Picks a victim slot in `evict_range[l]`, or skips eviction (`None`) when `allow_scratch` and hysteresis rejects admission.
    fn victim_for(&mut self, l: usize, e: usize, allow_scratch: bool) -> Option<usize> {
        let s = self.coldest_victim(l)?;
        if allow_scratch && !self.should_admit(l, e, s) {
            self.hysteresis_skips += 1;
            return None;
        }
        if let Some(old) = self.owner[s].take() {
            self.map.remove(&old);
        }
        Some(s)
    }

    fn victim(&mut self, l: usize) -> usize {
        let s = self.coldest_victim(l).expect("the cache has fewer slots than one token routes to");
        if let Some(old) = self.owner[s].take() {
            self.map.remove(&old);
        }
        s
    }

    fn decay_tick(&mut self) {
        if !self.adapt_on {
            return;
        }
        for c in &mut self.short_ema {
            *c *= ADAPT_KEEP;
        }
        for c in &mut self.long_ema {
            *c *= ADAPT_LONG_KEEP;
        }
    }

    /// Plans up to `max_swaps` swaps per MoE layer in `layers` inside `evict_range[l]`, replacing cold residents
    /// with significantly hotter RAM-resident experts (`short_ema >= 1.5 * cold + 2.0`).
    fn plan_adapt_swaps(
        &self,
        layers: std::ops::Range<usize>,
        ram_contains: impl Fn(usize, usize) -> bool,
        max_swaps: usize,
    ) -> Vec<(usize, usize, usize)> {
        if !self.adapt_on || max_swaps == 0 {
            return Vec::new();
        }
        let ne = self.n_expert;
        let mut swaps = Vec::new();
        for l in layers {
            if self.evict_range[l].is_empty() {
                continue;
            }
            let base = l * ne;
            let mut hot: Vec<usize> = (0..ne)
                .filter(|&e| !self.map.contains_key(&(l, e)) && ram_contains(l, e))
                .collect();
            if hot.is_empty() {
                continue;
            }
            hot.sort_by(|&a, &b| self.short_ema[base + b].total_cmp(&self.short_ema[base + a]).then_with(|| a.cmp(&b)));
            hot.truncate(max_swaps);

            let mut cold: Vec<usize> = self.evict_range[l]
                .clone()
                .filter(|&s| self.owner[s].is_none() || self.stamp[s] < self.clock)
                .collect();
            if cold.is_empty() {
                continue;
            }
            cold.sort_by(|&a, &b| {
                self.owner[a]
                    .is_some()
                    .cmp(&self.owner[b].is_some())
                    .then_with(|| self.slot_ema(a).total_cmp(&self.slot_ema(b)))
                    .then_with(|| self.stamp[a].cmp(&self.stamp[b]))
            });
            cold.truncate(max_swaps);

            for (&h, &slot) in hot.iter().zip(&cold) {
                if self.owner[slot].is_none() || self.short_ema[base + h] >= 1.5 * self.slot_ema(slot) + 2.0 {
                    swaps.push((l, h, slot));
                } else {
                    break;
                }
            }
        }
        swaps
    }
}

/// Where a step's time goes, with `SHADOWZERO_PROFILE=1`: each `mark` synchronizes the device and charges the wall time
/// since the previous mark to a phase.  The synchronizations themselves cost time, so a profiled run is slower than an
/// unprofiled one; the split is what it is for.
struct Prof {
    last: std::time::Instant,
    phases: Vec<(&'static str, f64)>,
}

/// Scratch vectors, one per intermediate the forward pass names.
struct Bufs<'c> {
    r: DeviceBuffer<'c>,
    rn: DeviceBuffer<'c>,
    down: DeviceBuffer<'c>,
    up: DeviceBuffer<'c>,
    u: DeviceBuffer<'c>,
    g: DeviceBuffer<'c>,
    y: DeviceBuffer<'c>,
    e: DeviceBuffer<'c>,
    // DeltaNet
    qkv: DeviceBuffer<'c>,
    x: DeviceBuffer<'c>,
    z: DeviceBuffer<'c>,
    beta: DeviceBuffer<'c>,
    alpha: DeviceBuffer<'c>,
    o: DeviceBuffer<'c>,
    // attention
    qg: DeviceBuffer<'c>,
    q: DeviceBuffer<'c>,
    gate: DeviceBuffer<'c>,
    kk: DeviceBuffer<'c>,
    iq: DeviceBuffer<'c>,
    iqn: DeviceBuffer<'c>,
    ao: DeviceBuffer<'c>,
    scores: DeviceBuffer<'c>,
    toks: DeviceBuffer<'c>,
    scratch: DeviceBuffer<'c>,
    // MoE
    rl: DeviceBuffer<'c>,
    eg: DeviceBuffer<'c>,
    eu: DeviceBuffer<'c>,
    act: DeviceBuffer<'c>,
    eo: DeviceBuffer<'c>,
    sgl: DeviceBuffer<'c>,
    wg: DeviceBuffer<'c>,
    wu: DeviceBuffer<'c>,
    wd: DeviceBuffer<'c>,
    /// Per layer: the routed experts' gate, up and down addresses (u64 each) and their weights (f32), for the batched
    /// matvecs and axpy_many.
    tab: DeviceBuffer<'c>,
    // PLE
    pe: DeviceBuffer<'c>,
    key: DeviceBuffer<'c>,
    keyn: DeviceBuffer<'c>,
    val: DeviceBuffer<'c>,
    qry: DeviceBuffer<'c>,
    gv: DeviceBuffer<'c>,
    gvn: DeviceBuffer<'c>,
    // head
    logits: DeviceBuffer<'c>,
}

/// The most tokens `step_batch` takes through the layers together.  The projections take them COLS_MAX at a time
/// (matvec_cols' limit); the MoE fetches the union of all of them, which grows slowly: on an 1,271-token prompt a
/// token needs 5.95 experts of its 10 a layer in groups of 8, 3.60 in groups of 32, 2.51 in groups of 64.
pub const MAX_BATCH: usize = 256;
/// Tokens a long prompt reads together in the lent cache (`big_batch_on`): per-token buffers carved from it, not kept.
pub const BIG_BATCH: usize = 2048;
/// Tokens a pass can take at most (`lend_kv` picks 2,048, 1,024 or 512 by the lent KV tail). 4,096 was tried (half the copying a token) but the drafter's feature buffers have to hold a whole pass: +150 MB of VRAM, -2 points of the 24k window's prompt speed, and the tail is only that big in a window band where the staging pipeline cannot start (STATUS.md 2026-11-03)
pub const BIG_BATCH_MAX: usize = 16384;
/// `SHADOWZERO_PHASES=1`: wall-clock phases of a prompt pass (embedding rows, the layer loop with the device drained at its end, the logits, the lend and the
/// restore of the expert cache) on stderr.  Off, the code adds no synchronization.
pub fn phases_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_PHASES").is_ok_and(|v| v == "1"))
}

/// Rows a pass takes when the lent room allows (`SHADOWZERO_BIG_ROWS` sets it): 4,096 read 9.5k and 15k prompts 14% and 23% faster than 2,048, 8,192 (run in sub-chunks, `sub_rows_cap`) 5-8% faster again
/// (docs/STATUS.md 2026-11-04), at some cost to the first reply's decode speed (the cache is emptier)
fn big_rows_cap() -> usize {
    std::env::var("SHADOWZERO_BIG_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16384).min(BIG_BATCH_MAX)
}
/// Rows of the layer's temporary buffers when a pass is bigger (`SHADOWZERO_SUB_ROWS`): the pass is run layer by layer in sub-chunks of this many rows, so only the residual
/// streams (4 x hidden floats a row) are kept for the whole pass and a pass of 8,192 rows takes less VRAM than 4,096 rows used to.
fn sub_rows_cap() -> usize {
    std::env::var("SHADOWZERO_SUB_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2048).max(256)
}
/// `SHADOWZERO_AVALON_ORACLE=n` (timing only, the output is WRONG): the staged copy leaves out the n highest-numbered experts of every layer that the VRAM cache does not hold - no file
/// read, no copy - as if a CPU path computed them for free and hid every cycle of it.  That is an upper bound for any "compute the miss on the CPU" design (docs/STATUS.md
/// 2026-11-10).  A fixed set of expert numbers (not a per-layer choice): their stage slots are zeroed at the start of a pass and never written, so the GPU runs the same kernels
/// on finite zeros (stale bytes from another layer's quantization crashed the fused int8 kernels: CUDA 700).  Off by default.
fn avalon_oracle_n() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("SHADOWZERO_AVALON_ORACLE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0))
}
/// Whether expert `e` of `ne` is one the oracle leaves out.
fn avalon_oracle_skips(e: usize, ne: usize) -> bool {
    let n = avalon_oracle_n();
    n > 0 && e + n >= ne
}
static AVALON_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AVALON_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bytes the big batch's buffers take for `total` rows a pass: the temporaries for the sub-chunk and the residual streams of every row.
fn big_batch_bytes(c: &shadowzero_model::forward::Config, total: usize) -> usize {
    let sub = sub_rows_cap().min(total);
    bb_row_floats(c) * 4 * sub + bb_table_extra(c, sub) + if total > sub { c.streams * c.hidden * 4 * total.next_multiple_of(sub) } else { 0 }
}
/// Bytes the table buffer (`gtab`) takes beyond its 96 k words a row at `rows` rows: the width-class planner's tables have a part that does not shrink with the rows, so a small
/// buffer needs more (see `BatchBufs`' allocation).
fn bb_table_extra(c: &shadowzero_model::forward::Config, rows: usize) -> usize {
    let k = c.n_expert_used;
    bucket_layout(rows, k, c.n_expert).total.div_ceil(4 * rows).saturating_sub(96 * k) * 4 * rows
}
/// Unread prompt tokens from which the layer-ahead pipeline and the big batch are used.
// 512 since 2026-11-07 (it was 1,024): below it a prompt reads in passes of 256 rows at ~1.9 s each (every pass fetches most experts of every layer), above it one big pass costs ~4 s
// whatever its length up to ~2k tokens, plus ~0.65 s to lend and restore the cache; the two meet at ~500 tokens (A-B-B-A, docs/STATUS.md 58).
pub const LONG_PROMPT: usize = 512;

/// `LONG_PROMPT`, or `SHADOWZERO_LONG_PROMPT=n` tokens: from this many unread tokens a prompt takes the layer-ahead pipeline and the big batch.
pub fn long_prompt() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("SHADOWZERO_LONG_PROMPT").ok().and_then(|v| v.parse().ok()).unwrap_or(LONG_PROMPT))
}
const COLS_MAX: usize = 8;
/// Tokens a batched attention launch takes (its score scratch is per token).
const ATT_ROWS: usize = 8;
/// Tokens of a long prompt whose indexer selections are made together (`attention_batch`): one scores download for all of them.
/// Rows per group of the sparse attention's selection and attention launches (`SHADOWZERO_SEL_ROWS`): one group is ~5 launches, so the launch count of a long prompt scales with
/// Tokens a group of the tensor-core grouped expert kernels holds (`SHADOWZERO_MMA_GROUP`, 32 or 64): a weight tile is dequantized once for a whole group, so 64 halves the
/// Tokens a tile of the dense tensor-core projections (`mma_cols_*`) holds (`SHADOWZERO_MMA_COLS_TOK`, 32 or 64): a weight tile is dequantized once for a whole tile of tokens.
fn cols_tok() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("SHADOWZERO_MMA_COLS_TOK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n == 32 || n == 64).unwrap_or(64))
}

/// dequantization of an expert with more than 32 tokens (an average expert has ~40 in a 2,048-row sub-chunk).
fn mma_group() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new()
    ;
    *N.get_or_init(|| std::env::var("SHADOWZERO_MMA_GROUP").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n == 32 || n == 48 || n == 64).unwrap_or(32))
}

/// 1 / this (the host's launches stall once per Windows timer tick, docs/STATUS.md 2026-11-05 (29)).
fn sel_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("SHADOWZERO_SEL_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(128).clamp(1, 256))
}

/// The most tokens a speculative verify pass (`step_batch_verify`) keeps the recurrences' inputs of.
pub const MAX_VERIFY: usize = 8;

/// Topology of a small verify pass (`2..=MAX_VERIFY` rows). Root `0` has `parent = -1, depth = 0`; each subsequent row
/// names its parent (`-1` or `0..j`) and depth from the context end `p0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyTree {
    pub len: usize,
    pub parents: [i8; MAX_VERIFY],
    pub depths: [u8; MAX_VERIFY],
}

impl VerifyTree {
    pub fn linear(len: usize) -> Self {
        assert!((2..=MAX_VERIFY).contains(&len), "verify tree len {len} out of 2..={MAX_VERIFY}");
        let mut parents = [-1i8; MAX_VERIFY];
        let mut depths = [0u8; MAX_VERIFY];
        for j in 1..len {
            parents[j] = (j - 1) as i8;
            depths[j] = j as u8;
        }
        Self { len, parents, depths }
    }

    /// Root-fork tree of `1 + k_trunk + k_branch` rows:
    /// row `0` is root (`parent = -1, depth = 0`), rows `1..=k_trunk` are trunk (`parent = j - 1`),
    /// row `1 + k_trunk` forks from `0` (`parent = 0, depth = 1`), and any second branch token extends it.
    pub fn root_fork(k_trunk: usize, k_branch: usize) -> Self {
        let len = 1 + k_trunk + k_branch;
        assert!(k_trunk >= 1 && k_branch >= 1 && len <= MAX_VERIFY, "root_fork({k_trunk}, {k_branch}) exceeds {MAX_VERIFY}");
        let mut parents = [-1i8; MAX_VERIFY];
        let mut depths = [0u8; MAX_VERIFY];
        for j in 1..=k_trunk {
            parents[j] = (j - 1) as i8;
            depths[j] = j as u8;
        }
        let b0 = 1 + k_trunk;
        parents[b0] = 0;
        depths[b0] = 1;
        for b in 1..k_branch {
            parents[b0 + b] = (b0 + b - 1) as i8;
            depths[b0 + b] = (b + 1) as u8;
        }
        Self { len, parents, depths }
    }

    pub fn is_root_fork(&self) -> bool {
        if !(2..=MAX_VERIFY).contains(&self.len) || self.parents[0] != -1 {
            return false;
        }
        let mut forks = 0usize;
        for j in 1..self.len {
            let p = self.parents[j];
            if p == 0 && j > 1 {
                forks += 1;
            } else if p != (j as i8 - 1) {
                return false;
            }
        }
        forks <= 1
    }

    pub fn parents_packed(&self) -> u32 {
        let mut packed = 0u32;
        for j in 0..self.len.min(MAX_VERIFY) {
            let p = if self.parents[j] < 0 { 0xfu32 } else { (self.parents[j] as u32) & 0xfu32 };
            packed |= p << (4 * j);
        }
        packed
    }

    pub fn depths_packed(&self) -> u32 {
        let mut packed = 0u32;
        for j in 0..self.len.min(MAX_VERIFY) {
            packed |= ((self.depths[j] as u32) & 0xfu32) << (4 * j);
        }
        packed
    }

    pub fn anc_masks(&self) -> (u32, u32) {
        let (mut lo, mut hi) = (0u32, 0u32);
        for j in 0..self.len.min(MAX_VERIFY) {
            let mut mask = 0u32;
            let mut cur = j as isize;
            while cur >= 0 {
                mask |= 1u32 << (cur as u32);
                cur = self.parents[cur as usize] as isize;
            }
            if j < 4 {
                lo |= (mask & 0xffu32) << (8 * j);
            } else {
                hi |= (mask & 0xffu32) << (8 * (j - 4));
            }
        }
        (lo, hi)
    }

    pub fn ancestors_of(&self, row: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = row as isize;
        while cur >= 0 {
            let u = cur as usize;
            path.push(u);
            cur = self.parents[u] as isize;
        }
        path.reverse();
        path
    }
}

fn ple_rows_tree(c: &shadowzero_model::forward::Config, prefix: &[u32], batch_toks: &[u32], tree: VerifyTree, j: usize) -> Vec<i64> {
    let keep_prefix = prefix.len().saturating_sub(c.ple_ngram);
    let anc = tree.ancestors_of(j);
    let mut hist = Vec::with_capacity((prefix.len() - keep_prefix) + anc.len());
    hist.extend_from_slice(&prefix[keep_prefix..]);
    for r in anc {
        hist.push(batch_toks[r]);
    }
    ple_rows(c, &hist)
}

/// What `step_batch_verify` keeps so `rollback` can redo only the recurrences for the tokens it keeps: per DeltaNet
/// layer each token's conv input and beta / alpha, each token's n-gram conv input, and (first position, tokens).
struct Replay<'c> {
    qkv: DeviceBuffer<'c>,
    ba: DeviceBuffer<'c>,
    ple: DeviceBuffer<'c>,
    pass: Option<(usize, Vec<u32>)>,
    on: std::cell::Cell<bool>,
    df_ok: std::cell::Cell<bool>,
}

/// Expert slots outside the cache for a batched step's misses beyond the layer's free cache slots (a layer keeps only
/// a dozen evictable slots next to its pinned hot experts, and a prompt misses most of its experts); `SHADOWZERO_BATCH_SCRATCH`
/// overrides it.
const BATCH_SCRATCH_SLOTS: usize = 32;

/// `step_batch`'s per-token intermediates, MAX_BATCH rows each, row j of a buffer at ptr + j * its stride: what goes
/// into or comes out of a projection all m tokens share (the rest stay in `Bufs`, used one token at a time).
struct BatchBufs<'c> {
    /// the allocation `qkv`..`ao` are views into when the two layer kinds share their buffers (`alias_sets`): it must live as long as they do
    _region: Option<DeviceBuffer<'c>>,
    r: DeviceBuffer<'c>,
    rn: DeviceBuffer<'c>,
    u: DeviceBuffer<'c>,
    g: DeviceBuffer<'c>,
    y: DeviceBuffer<'c>,
    down: DeviceBuffer<'c>,
    up: DeviceBuffer<'c>,
    qkv: DeviceBuffer<'c>,
    /// the conv's output, normalized: DeltaNet's q, k, v per token
    x: DeviceBuffer<'c>,
    z: DeviceBuffer<'c>,
    beta: DeviceBuffer<'c>,
    alpha: DeviceBuffer<'c>,
    o: DeviceBuffer<'c>,
    qg: DeviceBuffer<'c>,
    q: DeviceBuffer<'c>,
    gate: DeviceBuffer<'c>,
    kk: DeviceBuffer<'c>,
    iq: DeviceBuffer<'c>,
    ao: DeviceBuffer<'c>,
    /// attention_heads_rows' scores for ATT_ROWS tokens (heads x cap doubles each)
    att: DeviceBuffer<'c>,
    rl: DeviceBuffer<'c>,
    /// sel_rows() tokens' indexer queries (normalized, rotated), block scores and selected positions (`attention_batch`)
    sel_iqn: DeviceBuffer<'c>,
    sel_scores: DeviceBuffer<'c>,
    sel_toks: DeviceBuffer<'c>,
    sgl: DeviceBuffer<'c>,
    sg: DeviceBuffer<'c>,
    su: DeviceBuffer<'c>,
    sa: DeviceBuffer<'c>,
    so: DeviceBuffer<'c>,
    logits: DeviceBuffer<'c>,
    /// the grouped routed experts' tables (`moe_batch`), and per (token, routing rank): gate+up outputs,
    /// activations, outputs
    gtab: DeviceBuffer<'c>,
    eg: DeviceBuffer<'c>,
    act: DeviceBuffer<'c>,
    eo: DeviceBuffer<'c>,
}

/// The buffers of a `BatchBufs` that do not grow with the batch (`make_bb`'s `fixed`).
struct FixedBufs<'c> {
    att: DeviceBuffer<'c>,
    sel_iqn: DeviceBuffer<'c>,
    sel_scores: DeviceBuffer<'c>,
    sel_toks: DeviceBuffer<'c>,
    logits: DeviceBuffer<'c>,
}

/// Floats a row of `BatchBufs` takes, all the buffers that grow with the batch.
fn bb_row_floats(c: &shadowzero_model::forward::Config) -> usize {
    let (h, cs, k) = (c.hidden, c.streams, c.n_expert_used);
    let ch = cs * h;
    let kd = c.ssm_k_heads * c.ssm_head_dim;
    let vd = c.ssm_v_heads * c.ssm_head_dim;
    let (qd, kvd) = (c.n_head * c.head_dim, c.n_kv_head * c.head_dim);
    if std::env::var("SHADOWZERO_ROW_INVENTORY").is_ok_and(|v| v == "1") {
        let parts = [("r,rn,up (3 x ch)", 3 * ch), ("u + y (2 x h)", 2 * h), ("g", cs), ("down (hc_rank)", c.hc_rank), ("qkv + x (2 x (2kd+vd))", 2 * (2 * kd + vd)), ("z + o (2 x vd)", 2 * vd),
                     ("beta + alpha", 2 * c.ssm_v_heads), ("qg + q + gate + ao", 2 * qd + qd + qd + qd), ("kk (kvd)", kvd), ("iq (idx_heads*idx_dim)", c.idx_heads * c.idx_dim),
                     ("rl + sgl (n_expert + 1)", c.n_expert + 1), ("sg + su + sa (3 x shared_ff)", 3 * c.shared_ff), ("so (h)", h), ("gtab (96 k)", 96 * k),
                     ("eg (2 k ff)", 2 * k * c.expert_ff), ("act (k ff)", k * c.expert_ff), ("eo (k h)", k * h)];
        let total: usize = parts.iter().map(|p| p.1).sum();
        eprintln!("ROWS: hidden {h} streams {cs} k {k} expert_ff {} shared_ff {} qd {qd} kvd {kvd} kd {kd} vd {vd}: {total} floats = {:.0} KB a row", c.expert_ff, c.shared_ff, total as f64 * 4.0 / 1024.0);
        for (n, f) in parts {
            eprintln!("ROWS   {n:<34} {f:>7} floats {:>5.1}%", 100.0 * f as f64 / total as f64);
        }
    }
    let (delta_set, attn_set) = (2 * (2 * kd + vd) + 2 * vd, 2 * qd + qd + qd + qd);
    // a layer is DeltaNet or attention, never both: the two sets of per-row buffers share one region (`alias_rows`), and `up`, which lives only inside a hyper-connection
    // read, shares `eg`'s, which lives only inside the experts
    let sets = if alias_sets() { delta_set.max(attn_set) } else { delta_set + attn_set };
    let up = if alias_up() { 0 } else { ch };
    2 * ch + up + 2 * h + cs + c.hc_rank + sets + 2 * c.ssm_v_heads + kvd
        + c.idx_heads * c.idx_dim + c.n_expert + 1 + 3 * c.shared_ff + h + 96 * k + 2 * k * c.expert_ff + k * c.expert_ff + k * h
}

/// Whether the per-row buffers of the two layer kinds (and `up` / `eg`) share memory: on by default (`SHADOWZERO_ALIAS_ROWS=0` off, `sets` / `up` one of the two): +9-12% on 9-15k prompts, `--exact` byte-identical, but the fast modes agree less with `--exact` (0.219 against 0.339, docs/STATUS.md 2026-11-04); a pipelined session never.
static ALIAS_ROWS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);
fn alias_sets() -> bool {
    ALIAS_ROWS.load(std::sync::atomic::Ordering::Relaxed) & 1 != 0
}
fn alias_up() -> bool {
    ALIAS_ROWS.load(std::sync::atomic::Ordering::Relaxed) & 2 != 0
}

/// `BatchBufs` for `rows` tokens, each buffer from `take(floats)`, with the buffers that do not grow with the batch given.
fn make_bb<'c>(c: &shadowzero_model::forward::Config, rows: usize,
               take: &mut dyn FnMut(usize) -> Result<DeviceBuffer<'c>, String>, fixed: FixedBufs<'c>) -> Result<BatchBufs<'c>, String> {
    let (h, cs, k) = (c.hidden, c.streams, c.n_expert_used);
    let ch = cs * h;
    let kd = c.ssm_k_heads * c.ssm_head_dim;
    let vd = c.ssm_v_heads * c.ssm_head_dim;
    let (qd, kvd) = (c.n_head * c.head_dim, c.n_kv_head * c.head_dim);
    let id = c.idx_dim;
    let mut ab = |n: usize| take(rows * n);
    let (delta_set, attn_set) = (2 * (2 * kd + vd) + 2 * vd, 2 * qd + qd + qd + qd);
    let (alias, alias_up) = (alias_sets(), alias_up());
    // the two sets from one region when aliased: each buffer is its own rows x n array, laid end to end from the region's start
    // each carved buffer starts on a 256-byte boundary, as the separate allocations do (the tensor-core and vector loads need it; a row count that is no multiple of 64 breaks it otherwise), so the region has up to 4 x 63 floats of padding
    let region = if alias { Some(ab(delta_set.max(attn_set) + 256usize.div_ceil(rows))?) } else { None };
    let carve = |off: &mut usize, n: usize, region: &Option<DeviceBuffer<'c>>, ab: &mut dyn FnMut(usize) -> Result<DeviceBuffer<'c>, String>| -> Result<DeviceBuffer<'c>, String> {
        match region {
            // SAFETY: inside the region, which the BatchBufs keeps for as long as these views live; the two sets are never in use at once (`alias_rows`)
            Some(r) => { let b = unsafe { r.subview(*off * 4, rows * n * 4) }; *off += (rows * n).next_multiple_of(64); Ok(b) }
            None => ab(n),
        }
    };
    let mut off = 0usize;
    let qkv = carve(&mut off, 2 * kd + vd, &region, &mut ab)?;
    let x = carve(&mut off, 2 * kd + vd, &region, &mut ab)?;
    let z = carve(&mut off, vd, &region, &mut ab)?;
    let o = carve(&mut off, vd, &region, &mut ab)?;
    let mut off = 0usize;
    let qg = carve(&mut off, 2 * qd, &region, &mut ab)?;
    let q = carve(&mut off, qd, &region, &mut ab)?;
    let gate = carve(&mut off, qd, &region, &mut ab)?;
    let ao = carve(&mut off, qd, &region, &mut ab)?;
    let eg = ab(2 * k * c.expert_ff)?;
    // SAFETY: `up` is read and written only between a hyper-connection's down projection and its mix, `eg` only inside the experts: never at once (`alias_rows`)
    let up = if alias_up { unsafe { eg.subview(0, rows * ch * 4) } } else { ab(ch)? };
    Ok(BatchBufs {
        _region: region,
        r: ab(ch)?, rn: ab(ch)?, u: ab(h)?, g: ab(cs)?, y: ab(h)?, down: ab(c.hc_rank)?, up,
        qkv, x, z, beta: ab(c.ssm_v_heads)?, alpha: ab(c.ssm_v_heads)?, o,
        qg, q, gate, att: fixed.att, kk: ab(kvd)?, iq: ab(c.idx_heads * id)?, ao,
        rl: ab(c.n_expert)?, sgl: ab(1)?,
        sel_iqn: fixed.sel_iqn, sel_scores: fixed.sel_scores, sel_toks: fixed.sel_toks,
        sg: ab(c.shared_ff)?, su: ab(c.shared_ff)?, sa: ab(c.shared_ff)?, so: ab(h)?, logits: fixed.logits,
        // 96 k words a row for the host-planned tables; the width-class planner's tables (`bucket_layout`) carry a part that does not shrink with the rows (up to one group an expert
        // and class: ~3.3 MB), so a buffer of few rows (768 on a small sub-chunk) needs more a row than 96 k
        gtab: ab((96 * k).max(bucket_layout(rows, k, c.n_expert).total.div_ceil(4 * rows)))?, eg, act: ab(k * c.expert_ff)?, eo: ab(k * h)?,
    })
}

pub enum HeadProxy<'c> {
    Q2 {
        w_q2: DeviceBuffer<'c>,
        w_sc: DeviceBuffer<'c>,
        xq: DeviceBuffer<'c>,
        x_sc: DeviceBuffer<'c>,
        x_corr: DeviceBuffer<'c>,
        bmax: DeviceBuffer<'c>,
        seen: DeviceBuffer<'c>,
        sel_blks: DeviceBuffer<'c>,
        bits: &'static str,
        rows: usize,
        cols: usize,
        k_blk: usize,
    },
    Cert {
        w_q8: DeviceBuffer<'c>,
        w_sc: DeviceBuffer<'c>,
        coef: DeviceBuffer<'c>,
        qn: DeviceBuffer<'c>,
        xq_hi: DeviceBuffer<'c>,
        x_sc_hi: DeviceBuffer<'c>,
        xq_lo: DeviceBuffer<'c>,
        x_sc_lo: DeviceBuffer<'c>,
        h2: DeviceBuffer<'c>,
        d2: DeviceBuffer<'c>,
        best_lb_key: DeviceBuffer<'c>,
        tau: DeviceBuffer<'c>,
        blk_lb: DeviceBuffer<'c>,
        blk_ub: DeviceBuffer<'c>,
        sel_blks: DeviceBuffer<'c>,
        bits: &'static str,
        rows: usize,
        cols: usize,
    },
}

impl<'c> HeadProxy<'c> {
    pub fn is_cert(&self) -> bool {
        matches!(self, Self::Cert { .. })
    }
}

pub struct GpuSession<'c, 'm> {
    ctx: &'c Context,
    m: &'m Model,
    mvp: Program<'c>,
    /// The EXL3 trellis kernels (`kernels/exl3.cu`), loaded when the model has EXL3 matrices.
    ex3: Option<Program<'c>>,
    /// The rotated f16 rows of an EXL3 projection's prompt input (`exl3_rotate_rows`, then `mma_cols_exl3_pre_*`): `EXL3_ROT_ROWS` rows of the widest EXL3 dense input, and that width.
    exl3_rot: Option<(DeviceBuffer<'c>, usize)>,
    /// 2-bit dp4a `lm_head` proxy screen or Q8 Cauchy-Schwarz certified exact screen + sparse EXL3 rescore state.
    head_proxy: Option<HeadProxy<'c>>,
    fw: Program<'c>,
    w: HashMap<String, DeviceBuffer<'c>>,
    v: HashMap<String, DeviceBuffer<'c>>,
    b: Bufs<'c>,
    bb: BatchBufs<'c>,
    replay: Replay<'c>,
    /// `delta_chunk_prep`'s output for up to BIG_BATCH tokens: 8,448 floats a (64-token chunk, value head)
    dscr: DeviceBuffer<'c>,
    /// llama.cpp's int8 MMQ products for the quantized dense projections of a long prompt (`mmq.rs`, `SHADOWZERO_MMQ=0` off), and the buffer for the quantized activations
    mmq: Option<crate::mmq::Mmq>,
    mmq_y: DeviceBuffer<'c>,
    /// `(x_ptr, k, m, xs, ds_layout)` of the activations currently quantized in `mmq_y`, so back-to-back projections on `bb.u` skip re-quantizing (`SHADOWZERO_MMQ_REUSE=0` off)
    mmq_y_tag: std::cell::Cell<(u64, usize, usize, usize, u8)>,
    /// Strata's fused int8 experts for the width-class planner's phases (`fused.rs`, on by default with `--tensor-prompt` when `native/fused/shadowzero_fused.dll` is built; `SHADOWZERO_FUSED_MOE=0` off)
    fused: Option<crate::fused::Fused>,
    /// with `--tensor-prompt` (`SHADOWZERO_PREFILL_DEVPLAN=0` off): a long prompt's MoE is routed and planned on the device (`dev_plan`); these are its scratch buffers:
    /// each token's chosen experts, the users of each expert, each expert's first group, and the host's per-layer expert tables (copied flags, addresses)
    /// the residual streams of every row of a pass bigger than `rows` (see `sub_rows_cap`), one buffer of `rows` rows a part (carved wherever the lent ranges have room:
    /// a part is a sub-chunk's storage; the first sub-chunk, the remainder, sits at the end of part 0); `bb.r` is then a view of the sub-chunk being run
    rparts: Vec<DeviceBuffer<'c>>,
    /// a hash of where every big-batch buffer (and every part of the residual streams) lies, 0 with the small batch: part of a prompt graph's key, because a captured graph carries
    /// the buffers' addresses, and a prompt that lends another stretch of memory (another length: the KV tail kept, the arena part lent) puts them elsewhere
    bb_sig: u64,
    /// `prefill` wants the last row's logits only: `batch` skips the output projection of the rows before it (0.2 s of a 15k prompt)
    logits_last: bool,
    /// whether the sub-chunk being run is the pass's last (the layer's copy pipeline advances once a layer, after it)
    sub_last: bool,
    sub_first: bool,
    devplan: bool,
    dp_tidx: DeviceBuffer<'c>,
    dp_cnt: DeviceBuffer<'c>,
    dp_gstart: DeviceBuffer<'c>,
    dp_copied: DeviceBuffer<'c>,
    dp_copied_dirty: bool,
    dp_eaddr: DeviceBuffer<'c>,
    /// Pre-uploaded `[gate, up, down]` device address table (`3 * n_expert * 8` bytes) for each layer whose experts are 100% resident in `cache.arena`.
    res_eaddr: Vec<Option<DeviceBuffer<'c>>>,
    /// the width-class planner's layout words (`bucket_layout`)
    dp_lay: DeviceBuffer<'c>,
    /// `SHADOWZERO_KV_LEND=1`: the KV window's buffers are virtual-memory regions, and a long prompt borrows the unfilled tail of them (`lend_kv`) for its batch buffers
    kv_regions: Vec<crate::kvvmm::VmmRegion<'c>>,
    /// `SHADOWZERO_KV_RAM` (`kv_ram_for`): the attention layers' K, V and raw indexer keys live in this pinned RAM (mapped: the kernels read and write it over PCIe), not in
    /// VRAM; the indexer's block keys stay in VRAM (every query scores all of them).  Empty when off.
    kv_host: Vec<crate::driver::PinnedHost>,
    /// Active KV cache format (see `KvFormat`).
    kv_fmt: KvFormat,
    /// Packed per-32 symmetric Q8 hyper-connection weights (`SHADOWZERO_HC_Q8=0` off; default ON with `--tensor-prompt`).
    hc_q8: bool,
    /// Bytes per token position in each attention layer's K buffer.
    k_row_bytes: usize,
    /// Bytes per token position in each attention layer's V buffer (differs from `k_row_bytes` for `Turbo43` and the `Q8Turbo*` formats).
    v_row_bytes: usize,
    kv_extra: Option<DeviceBuffer<'c>>,
    /// the address range `kv_extra` lives in: fixed, so the CUDA graphs captured over the big batch's buffers stay valid from one prompt to the next
    kv_extra_reg: Option<crate::kvvmm::VmmRegion<'c>>,
    /// physical 2 MiB VMM chunk handles unmapped from `kv_regions` while a prompt borrows the KV tail (`SHADOWZERO_VMM_POOL=0` off)
    vmm_pool: Vec<u64>,
    prompt_hint: usize,
    /// rows of the batch buffers `lend_kv` made room for (BIG_BATCH or BIG_BATCH_MAX)
    kv_rows: usize,
    /// `kv_extra` also holds the two staging halves (the cache arena is too small to lend them: windows past ~40k)
    kv_halves: bool,
    /// `SHADOWZERO_ROUTER_BIAS=x`: x is added to the router logits of the experts the VRAM cache holds when the top-k is chosen (not to their weights)
    router_bias: f32,
    delta: Vec<Option<(DeviceBuffer<'c>, DeviceBuffer<'c>)>>,
    attn: Vec<Option<Attn<'c>>>,
    ple_state: DeviceBuffer<'c>,
    ple_tickets: std::collections::VecDeque<u64>,
    tokens: Vec<u32>,
    /// The layers this session runs, `[lo, hi)` (`Tiers::stage`), and the residual streams a stage hands over (`stage_out`) or takes in (`stage_in`) for the one step
    layers: (usize, usize),
    layers_in: Option<Vec<f32>>,
    layers_out: Option<Vec<f32>>,
    /// The next stage (`attach_peer`): this session then runs `0..k` and hands its residual streams on, so the pair is one session to the engine.
    peer: Option<Box<GpuSession<'c, 'm>>>,
    /// A first stage whose second stage has the drafter (`Tiers::df_taps`): the feature rows the taps below its last layer write (`df_capture`), laid out as the
    /// drafter's own (`DF_ROWS` x `NFEAT`); they go to the second stage with the residual streams.
    tap_feat: Option<DeviceBuffer<'c>>,
    /// The second stage's side of that: the first stage's feature rows (`taps below its end` x `HIDDEN` floats a row) for the pass about to run, and whether they
    /// match the rows this stage captures (`df_feat_ok`; when they do not the drafter skips the pass, as after any hole)
    feat_in: Option<Vec<f32>>,
    df_feat_ok: bool,
    /// The hop between two stages through pinned host memory (STATUS 104): the first stage leaves a description of where its rows are (`hop_src`), the second copies
    /// them down into double-buffered `hop.bufs` and up into its own row storage in chunks, alternating slots so DtoH and HtoD overlap cleanly.
    hop: Option<HopPipe<'c>>,
    hop_src: Option<HopSrc<'c>>,
    hop_down_stream: Stream<'c>,
    hop_compute_ev: Event<'c>,
    hop_down_done: [Event<'c>; 2],
    hop_p2p_ev: [Event<'c>; 4],
    hop_p2p_done_raw: [*mut std::ffi::c_void; 4],
    hop_p2p_src: [u64; 4],
    hop_p2p_slot: std::cell::Cell<usize>,
    hop_p2p_init: bool,
    /// the hop ring's element size in bytes: 0 off, 4 exact FP32 (`SHADOWZERO_HOP_RING=1`), 2 BF16 (`SHADOWZERO_HOP_BF16=1`: rounds the streams); set by `hop_p2p_ensure`
    hop_ring_es: usize,
    /// rows of a pass the ring carries (a bigger pass takes the pinned-buffer hop)
    hop_ring_rows: usize,
    /// per ring slot, the sequence number plus one of the last hop the second stage has issued the unpack of: the first stage does not reuse a slot before the hop four earlier is marked
    /// (the event the second stage records may not have been recorded yet when the first stage's host thread looks, with two threads: so the host says it)
    hop_ring_done: Option<std::sync::Arc<[std::sync::atomic::AtomicUsize; 4]>>,
    in_scoped_pipe: bool,
    defer_peer: bool,
    hop_pulled: bool,
    spec_bytes: Option<SpecBytes>,
    /// The tokens the session held when it was last `reset` (not emptied by a second reset): the drafter's K/V ring still describes them, so a
    /// snapshot restore right after the reset can keep the positions the two share (`restore`, STATUS 98)
    reset_tokens: Vec<u32>,
    /// Pictures: (first token index, rows, the rows as n x hidden floats); the embedding of a token inside one is its row (`set_pictures`).
    pictures: Vec<(usize, usize, usize, std::sync::Arc<Vec<f32>>)>,
    /// The rotary position table (token index -> t, h, w; forward.cu `g_rope_tab`), made with the first picture; `rope_on`: the kernels read it.
    rope_tab: Option<DeviceBuffer<'c>>,
    rope_on: bool,
    /// Conversation slots (`Tiers::slots`): `parked[s]` holds slot s's state while another slot is the session's (`None` for the active slot, whose state is in the fields of this
    /// struct); `activate_slot` swaps them.
    parked: Vec<Option<ConvState<'c>>>,
    active_slot: usize,
    cap: usize,
    pub trace: Option<BTreeMap<String, Vec<f32>>>,
    pub stop_after: Option<usize>,
    pub(super) hook: Option<crate::steer::ResidualHook<'c>>,
    /// Bytes of weights uploaded to the device at the start, and expert slices uploaded per use since.
    pub resident_bytes: usize,
    pub expert_uploads: usize,
    cache: ExpertCache<'c>,
    /// Expert slots of `cache.slot_bytes` for `moe_batch`'s overflow misses (not cached), and how many.
    batch_scratch: Option<(DeviceBuffer<'c>, usize)>,
    ram: RamTier<'c>,
    copy_stream: Stream<'c>,
    /// a second copy stream for the staged halves of a long prompt (`SHADOWZERO_COPY_STREAMS=2`: the experts of a layer are split between the two)
    copy_stream2: Stream<'c>,
    copy_ev2: Event<'c>,
    copy_event: Event<'c>,
    staging: Option<PinnedRegion<'c>>,
    /// This layer's drive reads, put off until all its misses are known so `read_drive` can issue them together.
    pending: Vec<PendingRead>,
    /// How often each (layer, expert) was routed to by this session (`--record-routing` saves it).
    pub routing: RoutingCounts,
    prof: Option<Prof>,
    /// `SHADOWZERO_ROUTE_LOG=FILE`: every MoE layer's routed experts, in order, written with the tokens when the session
    /// drops (tools/spec_probe.py reads it).
    route_log: Option<(String, Vec<u16>)>,
    /// The hybrid MoE's CPU side (`Tiers::cpu_experts`), and how many experts it has computed.
    cpu: Option<(shadowzero_model::cpu_expert::ExpertPool, usize)>,
    pub cpu_served: u64,
    /// the verify pass's CPU experts: how many joins, the host's seconds waiting in them, and the seconds from each
    /// job's submit to its result (the job is out of the host's way until the join)
    cpu_join: (u64, f64, f64),
    /// seconds of host time choosing and submitting the CPU experts / uploading their outputs
    cpu_host: (f64, f64),
    tensor_prompt: bool,
    /// the tail of the VRAM expert cache, lent to a long prompt as staging (`lend_cache` / `restore_cache`)
    lent: Option<Lent>,
    sp: Option<StagePipe<'c>>,
    /// the last prompt's pipeline buffers and events, kept (pinned) for the next long prompt while RAM is plentiful: pinning three regions took 0.25 s a prompt and freeing them 0.1 s
    /// (`SHADOWZERO_KEEP_PIPE=0` frees them as before)
    sp_spare: Option<StagePipe<'c>>,
    /// rows of `bb` now (`MAX_BATCH`, or `BIG_BATCH` while a long prompt is read), and the small buffers while the big ones are in
    rows: usize,
    small_bb: Option<BatchBufs<'c>>,
    /// `--pipeline`: a verify pass as two token groups (session_pipeline.rs); `pipe_active` while one runs, `row_shift` the
    /// first row of the group whose view of the batch buffers is current, `ticket_stage` the staging mark of each group's
    /// queued router read
    pipeline: bool,
    pipe_active: bool,
    pipelined_passes: u64,
    /// the batched MoE's host latency from "router logits received" to the first expert kernel queued: layers, seconds
    plan_lat: (u64, f64),
    row_shift: usize,
    mapped_event2: Event<'c>,
    group_event: Event<'c>,
    ticket_stage: [usize; 2],
    prefetch: Option<Prefetch<'c>>,
    vpf: Option<VerifyPrefetch<'c>>,
    /// Mapped pinned memory the router logits are copied into by a kernel, and the event the host waits on for them:
    /// a device-to-host memcpy would queue in the copy engine behind `copy_stream`'s uploads.
    mapped: PinnedRegion<'c>,
    mapped_event: Event<'c>,
    /// Small uploads (embeddings, expert tables, n-gram rows) go through here: the host writes them into this mapped
    /// region and `copy_words` moves them on the default stream, so they never queue in the copy engine behind
    /// `copy_stream`.  `stage_at` is reset whenever the host has seen the default stream drain.
    stage: PinnedRegion<'c>,
    stage_ptr: *mut u8,
    stage_at: std::cell::Cell<usize>,
    /// Seconds the host spent waiting: for router logits, for `copy_stream`, and on the file (unsynchronized timing).
    pub waits: [f64; 3],
    /// `SHADOWZERO_PREGATE_PROBE=1`: layer l+1's router applied to layer l's MoE input, against l+1's real choice.
    pregate: Option<Pregate<'c>>,
    /// `SHADOWZERO_MTP_PROBE=1` with `--mtp`: every step drafts first and counts (drafts, hits) against its own argmax.
    mtp_probe: Option<(u64, u64)>,
    pub mtp: Option<crate::mtp::MtpModel<'c>>,
    /// The DFlash 2 drafter (`--dflash DIR`).
    pub dflash: Option<crate::dflash::DflashModel<'c>>,
    /// The most tokens `step_batch` takes through the layers together: `MAX_BATCH`, or `SHADOWZERO_BATCH=n` (1: one token
    /// at a time, for comparisons).
    pub batch_max: usize,
    /// CUDA graphs of the launches between two router reads that do not depend on the position (a DeltaNet layer's
    /// hc glue, mixer and router), keyed by (layer, whether its first norm was fused into the previous write); captured
    /// on first use on `gstream`, which orders with the default stream.  `SHADOWZERO_GRAPHS=0`: none.
    graphs: HashMap<(usize, bool), Graph<'c>>,
    /// The same for the batched step: (layer, fused norm, tokens, keeping the rollback's inputs, rows, bb.r.ptr, tree_sig).
    batch_graphs: HashMap<(usize, bool, usize, bool, usize, u64, u64), Graph<'c>>,
    /// Batched state-only rollback replay graphs: `(m_keep, bb.r.ptr)`.
    replay_graphs: HashMap<(usize, u64), Graph<'c>>,
    /// `SHADOWZERO_FILE_VIEWS=1`: a long prompt's file-only experts are copied to the GPU straight from the OS file cache (read-only views of the model files, registered
    /// for a layer at a time) instead of being read into pinned buffers by the CPU first
    fv_on: bool,
    fv: Option<crate::fileview::FileMaps>,
    fv_regs: [crate::fileview::RangeSet; 2],
    graphs_on: bool,
    /// `matvec_cols_multi`'s job tables, by (layer, group, rollback inputs): built before a graph is captured.
    multi: HashMap<(usize, u8, bool), DeviceBuffer<'c>>,
    /// `SHADOWZERO_FUSE` bits: 1 the merged projections, 2 the hyper-connection up+mix, 4 the delta+norm kernel (0: none).
    fuse: u8,
    /// `SHADOWZERO_LTIME=1`: CUDA events between a batched pass's layer segments, summed by kind in the report.
    ltime: Option<std::cell::RefCell<Vec<(&'static str, crate::driver::Event<'c>)>>>,
    timing_no_sync: bool,
    /// Host seconds and calls in the n-gram rows' reads (`ple_at`).
    ple_host: std::cell::Cell<f64>,
    ple_calls: std::cell::Cell<u64>,
    stale_logits: HashMap<(usize, usize), Vec<Vec<f32>>>,
    /// `step_batch_verify_top`: the logits of this pass are reduced on the device to their 64 largest a row (STATUS 159); the last stage sets `top_out`
    top_want: bool,
    /// Minimum top-k rank certified by `HeadProxy::Cert` (`1` = exact argmax, `<= 64` = exact top-k).
    top_need_k: usize,
    /// `SHADOWZERO_EXPERT_MASK=FILE` (STATUS 168): a file of n_layer x n_expert bytes, 1 = the expert stays, 0 = it is pruned at run time (its router logit becomes -1e30: the routing of a pruned model);
    /// the additive mask on the host (`n_layer * n_expert` floats) and on the device (one layer's row at a time is added to the router logits)
    expert_mask: Option<Vec<f32>>,
    expert_mask_dev: Option<DeviceBuffer<'c>>,
    /// `snapshot_again`'s and `restore_local`'s copies as one launch (STATUS 161): the (dst, src, bytes) entries of the table on the device, and the table
    snap_copy: std::cell::RefCell<Option<(Vec<[u64; 3]>, DeviceBuffer<'c>)>>,
    snap_restore: std::cell::RefCell<Option<(Vec<[u64; 3]>, DeviceBuffer<'c>)>>,
    top_buf: Option<DeviceBuffer<'c>>,
    top_out: Vec<Vec<(f32, u32)>>,
    /// `SHADOWZERO_ZERO_COPY=1`: the single-token path's RAM-tier misses are read in place over PCIe, not copied.
    zero_copy: bool,
    /// BF16 / F32 matrices in the 8-at-a-time sum order the quantized ones use (vector loads; one token and a batch
    /// still agree bit for bit); `SHADOWZERO_REF_ORDER=1`: the reference kernels' order.
    fast_order: bool,
    /// Verify passes: count, tokens, seconds, of them waiting for the GPU (router reads) and the file, host seconds
    /// in kernel launches, launches.
    verify_stats: [f64; 7],
    /// `Tiers::tail_skip` (0: off), and how many routed experts it has skipped.
    tail_skip: usize,
    pub tail_skipped: u64,
    /// `--accept-moe`: AcceptMoE's verifier expert sets; `accept_beta` its commitment exponent; `commit` per draft position
    /// (committed, tried) from the verify passes so far (`note_verify`).
    accept_moe: bool,
    accept_beta: f64,
    accept_scale: f64,
    accept_budget: f64,
    commit: Vec<(u32, u32)>,
    verify_resident: bool,
    verify_rank: usize,
    /// `routed_overlapped` instead of waiting on the host for a layer's copies (`SHADOWZERO_OVERLAP=0`: off).
    overlap: bool,
    moe_meta: Vec<Option<std::sync::Arc<MoeLayerMeta>>>,
    moe_scratch: MoeScratch,
    gstream: Stream<'c>,
    capturing: std::cell::Cell<bool>,
    verify_tree: Option<VerifyTree>,
    in_prefill: bool,
    adapt_ev: Event<'c>,
    /// Execution schedule over `[layers.0..layers.1)`: maps each forward step to `(phys, slot)` (the layers in order since the loop was removed, STATUS 272).
    schedule: Vec<LayerStep>,
    /// Mapping `slot -> physical_layer` for all `0..n_slots`.
    slot_phys: Vec<usize>,
}

/// What the pre-gating probe has seen: the prediction waiting for each layer, and per-layer counts of (real experts,
/// predicted in the top 10, in the top 16, real misses, misses predicted in the top 16).
pub struct Pregate<'c> {
    buf: DeviceBuffer<'c>,
    pred: Vec<Option<Vec<usize>>>,
    pub counts: Vec<[u64; 5]>,
}

/// The pre-gated prefetch (`Tiers::pregate`): the next layer's router logits, what was copied up ahead and not yet
/// routed to, and whether the default stream still has to wait for `copy_event` before the next layer's experts run.
struct Prefetch<'c> {
    k: usize,
    buf: DeviceBuffer<'c>,
    ahead: std::collections::HashSet<(usize, usize)>,
    wait: bool,
    issued: u64,
    used: u64,
}

/// `SHADOWZERO_VERIFY_PREFETCH=N` (STATUS 219; opt-in, fast mode only): the batched verify path's cross-layer prefetch.  While layer l's router logits come down, layer
/// l+1's router runs on layer l's MoE input (the proxy `--pregate` uses); once layer l's own copies are queued, the top N experts of each row that are neither in VRAM nor
/// only on the drive (at most `max` a layer, `SHADOWZERO_VERIFY_PREFETCH_MAX`, default 4) are copied from the RAM tier into layer l+1's cache slots on `copy_stream`, and
/// layer l+1's experts wait for `ev` on the GPU only.  Unlike `--pregate` it leaves batching and the verify graphs on.
struct VerifyPrefetch<'c> {
    n: usize,
    max: usize,
    /// the proxy logits (MAX_VERIFY rows of n_expert) on the device, and mapped on the host
    dev: DeviceBuffer<'c>,
    out: PinnedRegion<'c>,
    /// recorded on the default stream after the proxy logits are in `out`; `ev` on `copy_stream` after the prefetch copies
    ready: Event<'c>,
    ev: Event<'c>,
    /// the layer whose prefetched experts are in flight, and whether its experts already wait for them
    target: Option<usize>,
    waited: bool,
    ahead: std::collections::HashSet<(usize, usize)>,
    /// the RAM-tier offsets the copies read (kept claimed against file reads until the target layer is done)
    offs: Vec<usize>,
    /// cache misses when the target layer started
    miss0: u64,
    layers: u64,
    copied_layers: u64,
    issued: u64,
    used: u64,
    misses_after: u64,
}

fn verify_prefetch_env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The mapped staging region for small uploads (`GpuSession::upload_to`).
const STAGE_BYTES: usize = 4 << 20;

/// `SHADOWZERO_SPEC_BYTES=1` (STATUS 105): where a verify pass's copied experts go.  Each expert a verify pass copies (not in VRAM) is put on the lowest row
/// that routes to it (row 0 is the token being stepped, row j the j-th draft); when the engine says how many rows it kept (`note_verify`), an expert whose
/// lowest row was not kept was copied for nothing.  `cf[d]`: the bytes a rank-1 verify from draft depth d + 1 on would not have copied (every row that routes to
/// the expert is that deep or deeper and has it at rank 2 or lower).
#[derive(Default)]
struct SpecBytes {
    /// this pass: [lowest row][from the RAM tier, from the file] bytes, and the counterfactual bytes [depth][lowest row]
    pass: [[u64; 2]; 8],
    cf_pass: [[u64; 8]; 3],
    /// every pass so far: the same, and [lowest row] bytes of rejected rows
    tot: [[u64; 2]; 8],
    waste: [u64; 8],
    cf: [[u64; 2]; 3],
    passes: u64,
    rows: u64,
    kept: u64,
}

impl SpecBytes {
    fn report(&self) -> String {
        let n = self.passes.max(1) as f64;
        let mb = |x: u64| x as f64 / n / 1e6;
        let all: u64 = self.tot.iter().map(|r| r[0] + r[1]).sum();
        let file: u64 = self.tot.iter().map(|r| r[1]).sum();
        let waste: u64 = self.waste.iter().sum();
        let rows: Vec<String> = (0..8).filter(|&j| self.tot[j][0] + self.tot[j][1] > 0).map(|j| {
            let t = self.tot[j][0] + self.tot[j][1];
            format!("row {j}: {:.1} MB ({:.0}% of it rejected)", mb(t), 100.0 * self.waste[j] as f64 / t as f64)
        }).collect();
        let cf: Vec<String> = (0..3).map(|d| format!("from depth {}: {:.1} MB ({:.1} MB of it in rejected rows)", d + 1, mb(self.cf[d][0]), mb(self.cf[d][1]))).collect();
        format!("spec bytes: {} verify passes, {:.2} rows and {:.2} kept a pass; copied {:.1} MB a pass ({:.1} MB from the file), {:.1} MB a kept token; \
                 copied only for rejected rows {:.1} MB a pass ({:.1}%); by the lowest row that routes to the expert: {}; a rank-1 verify would skip {}",
                self.passes, self.rows as f64 / n, self.kept as f64 / n, mb(all), mb(file), all as f64 / self.kept.max(1) as f64 / 1e6,
                mb(waste), 100.0 * waste as f64 / all.max(1) as f64, rows.join(", "), cf.join(", "))
    }
}

/// `SHADOWZERO_KV_RAM` (STATUS 192): whether the stage holding layers `layers` keeps its attention K/V in pinned RAM.  `1` / `on`: the stage that holds the last layer (a
/// single card's only stage; of a pair the second, which on this PC is the RTX 5070 on PCIe 4.0 x16), `all`: every stage; anything else (the default): none.
pub fn kv_ram_for(layers: (usize, usize), n_layer: usize) -> bool {
    match std::env::var("SHADOWZERO_KV_RAM").as_deref().map(str::trim) {
        Ok("all") => true,
        Ok("1") | Ok("on") | Ok("true") => layers.1 >= n_layer,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LayerStep {
    /// Physical layer index `0..n_layer` (weights, ExpertCache, is_attention, compress, res_eaddr).
    pub(super) phys: usize,
    /// State slot index `0..n_slots` (`delta`, `attn`, `replay`, CUDA graph & multi job keys); the same as `phys` since the loop was removed (STATUS 272).
    pub(super) slot: usize,
}

/// The stage's layers in order: `(schedule_for_stage, n_slots, slot_phys)`.
fn build_schedule(lo: usize, hi: usize, n_layer: usize) -> (Vec<LayerStep>, usize, Vec<usize>) {
    let sched = (lo..hi).map(|l| LayerStep { phys: l, slot: l }).collect();
    (sched, n_layer, (0..n_layer).collect())
}

/// KV cache storage / quantization format (`--kv-quant` or `SHADOWZERO_KV_QUANT`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KvFormat {
    F32,
    Q8,
    Turbo4,
    Turbo43,
    Turbo3,
    /// Q8 keys (unrotated, as `Q8`) with TurboQuant 4-bit values.
    Q8Turbo4,
    /// Q8 keys with TurboQuant 3-bit values.
    Q8Turbo3,
}

impl KvFormat {
    /// Parses a KV cache format name (`f32`, `q8`, `q8-turbo4`, `q8-turbo3`, `turbo4`, `turbo4-3`, `turbo3`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "off" => Ok(Self::F32),
            "q8" | "q8_kv" | "1" | "on" | "true" => Ok(Self::Q8),
            "turbo4" | "tq4" => Ok(Self::Turbo4),
            "turbo4-3" | "turbo4_3" | "tq4-3" | "tq43" => Ok(Self::Turbo43),
            "turbo3" | "tq3" => Ok(Self::Turbo3),
            "q8-turbo4" | "q8_turbo4" | "q8-tq4" | "q8tq4" => Ok(Self::Q8Turbo4),
            "q8-turbo3" | "q8_turbo3" | "q8-tq3" | "q8tq3" => Ok(Self::Q8Turbo3),
            _ => Err(format!("unknown KV format '{s}' (expected f32, q8, q8-turbo4, q8-turbo3, turbo4, turbo4-3, or turbo3)")),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::Turbo4 => "turbo4",
            Self::Turbo43 => "turbo4-3",
            Self::Turbo3 => "turbo3",
            Self::Q8Turbo4 => "q8-turbo4",
            Self::Q8Turbo3 => "q8-turbo3",
        }
    }

    /// A format with TurboQuant (WHT-rotated) values: none of the tensor-core attention kernels reads those.
    pub const fn is_turbo(self) -> bool {
        matches!(self, Self::Turbo4 | Self::Turbo43 | Self::Turbo3 | Self::Q8Turbo4 | Self::Q8Turbo3)
    }

    /// Packed `(k_head_bytes, v_head_bytes)` per KV head.
    pub const fn head_bytes(self, hd: usize) -> (usize, usize) {
        match self {
            Self::F32 => (hd * 4, hd * 4),
            Self::Q8 => (kv_q8_head_bytes(hd), kv_q8_head_bytes(hd)),
            Self::Turbo4 => (kv_tq4_head_bytes(hd), kv_tq4_head_bytes(hd)),
            Self::Turbo43 => (kv_tq4_head_bytes(hd), kv_tq3_head_bytes(hd)),
            Self::Turbo3 => (kv_tq3_head_bytes(hd), kv_tq3_head_bytes(hd)),
            Self::Q8Turbo4 => (kv_q8_head_bytes(hd), kv_tq4_head_bytes(hd)),
            Self::Q8Turbo3 => (kv_q8_head_bytes(hd), kv_tq3_head_bytes(hd)),
        }
    }

    /// Bytes per token position `(k_row_bytes, v_row_bytes)` across all KV heads.
    pub const fn row_bytes(self, nkv: usize, hd: usize) -> (usize, usize) {
        let (kh, vh) = self.head_bytes(hd);
        (nkv * kh, nkv * vh)
    }

    pub(crate) const fn supports_head_dim(self, hd: usize) -> bool {
        match self {
            Self::F32 => true,
            Self::Q8 => hd > 0 && hd.is_multiple_of(32),
            // the dense and v3 attention bodies hold a head in 256 floats of shared memory
            Self::Turbo4 | Self::Turbo43 | Self::Turbo3 | Self::Q8Turbo4 | Self::Q8Turbo3 => hd > 0 && hd.is_multiple_of(32) && hd <= 256,
        }
    }

    /// True for formats whose K representation uses unrotated F32 or Q8_KV, enabling FP16 Tensor Core Q·K.
    const fn supports_tc_k(self) -> bool {
        matches!(self, Self::F32 | Self::Q8 | Self::Q8Turbo4 | Self::Q8Turbo3)
    }

    const fn v_quant_kernel(self) -> Option<&'static str> {
        match self {
            Self::F32 => None,
            Self::Q8 => Some("kv_quant_q8_rows"),
            Self::Turbo4 | Self::Q8Turbo4 => Some("kv_quant_tq4_rows"),
            Self::Turbo43 | Self::Turbo3 | Self::Q8Turbo3 => Some("kv_quant_tq3_rows"),
        }
    }

    const fn qgk_kernel(self, fast: bool, tree: bool) -> &'static str {
        match (self, fast, tree) {
            (Self::F32, false, false) => "head_norm_rope_qgk_rows",
            (Self::F32, true, false) => "head_norm_rope_qgk_rows_f",
            (Self::F32, false, true) => "head_norm_rope_qgk_rows_tree",
            (Self::F32, true, true) => "head_norm_rope_qgk_rows_tree_f",
            (Self::Q8 | Self::Q8Turbo4 | Self::Q8Turbo3, false, false) => "head_norm_rope_qgk_rows_q8",
            (Self::Q8 | Self::Q8Turbo4 | Self::Q8Turbo3, true, false) => "head_norm_rope_qgk_rows_fq8",
            (Self::Q8 | Self::Q8Turbo4 | Self::Q8Turbo3, false, true) => "head_norm_rope_qgk_rows_tree_q8",
            (Self::Q8 | Self::Q8Turbo4 | Self::Q8Turbo3, true, true) => "head_norm_rope_qgk_rows_tree_fq8",
            (Self::Turbo4 | Self::Turbo43, false, false) => "head_norm_rope_qgk_rows_tq4",
            (Self::Turbo4 | Self::Turbo43, true, false) => "head_norm_rope_qgk_rows_ftq4",
            (Self::Turbo4 | Self::Turbo43, false, true) => "head_norm_rope_qgk_rows_tree_tq4",
            (Self::Turbo4 | Self::Turbo43, true, true) => "head_norm_rope_qgk_rows_tree_ftq4",
            (Self::Turbo3, false, false) => "head_norm_rope_qgk_rows_tq3",
            (Self::Turbo3, true, false) => "head_norm_rope_qgk_rows_ftq3",
            (Self::Turbo3, false, true) => "head_norm_rope_qgk_rows_tree_tq3",
            (Self::Turbo3, true, true) => "head_norm_rope_qgk_rows_tree_ftq3",
        }
    }

    const fn decode_kernel(self) -> &'static str {
        match self {
            Self::F32 => "attention_heads",
            Self::Q8 => "attention_heads_q8",
            Self::Turbo4 => "attention_heads_tq44",
            Self::Turbo43 => "attention_heads_tq43",
            Self::Turbo3 => "attention_heads_tq33",
            Self::Q8Turbo4 => "attention_heads_tq84",
            Self::Q8Turbo3 => "attention_heads_tq83",
        }
    }

    const fn rows_kernel(self) -> &'static str {
        match self {
            Self::F32 => "attention_heads_rows",
            Self::Q8 => "attention_heads_rows_q8",
            Self::Turbo4 => "attention_heads_rows_tq44",
            Self::Turbo43 => "attention_heads_rows_tq43",
            Self::Turbo3 => "attention_heads_rows_tq33",
            Self::Q8Turbo4 => "attention_heads_rows_tq84",
            Self::Q8Turbo3 => "attention_heads_rows_tq83",
        }
    }

    const fn sel_rows_kernel(self) -> &'static str {
        match self {
            Self::F32 => "attention_heads_sel_rows",
            Self::Q8 => "attention_heads_sel_rows_q8",
            Self::Turbo4 => "attention_heads_sel_rows_tq44",
            Self::Turbo43 => "attention_heads_sel_rows_tq43",
            Self::Turbo3 => "attention_heads_sel_rows_tq33",
            Self::Q8Turbo4 => "attention_heads_sel_rows_tq84",
            Self::Q8Turbo3 => "attention_heads_sel_rows_tq83",
        }
    }

    const fn group_sel_v3_kernel(self, tc: bool) -> &'static str {
        match (self, tc) {
            (Self::Q8, true) => "attention_group_sel_rows_tc_q8",
            (Self::Q8, false) => "attention_group_sel_rows_v3_q8",
            (Self::Turbo4, _) => "attention_group_sel_rows_v3_tq44",
            (Self::Turbo43, _) => "attention_group_sel_rows_v3_tq43",
            (Self::Turbo3, _) => "attention_group_sel_rows_v3_tq33",
            (Self::Q8Turbo4, true) => "attention_group_sel_rows_tc_tq84",
            (Self::Q8Turbo4, false) => "attention_group_sel_rows_v3_tq84",
            (Self::Q8Turbo3, true) => "attention_group_sel_rows_tc_tq83",
            (Self::Q8Turbo3, false) => "attention_group_sel_rows_v3_tq83",
            (Self::F32, true) => "attention_group_sel_rows_tc",
            (Self::F32, false) => "attention_group_sel_rows_v3",
        }
    }

    const fn dense_rows_kernel(self, tcd: bool, tree: bool) -> &'static str {
        match (self, tcd, tree) {
            (Self::Q8, true, false) => "attention_group_dense_rows_tc_q8",
            (Self::Q8, false, false) => "attention_group_dense_rows_f32_q8",
            (Self::Q8, true, true) => "attention_group_dense_rows_tree_tc_q8",
            (Self::Q8, false, true) => "attention_group_dense_rows_tree_f32_q8",
            (Self::Turbo4, _, false) => "attention_group_dense_rows_f32_tq44",
            (Self::Turbo4, _, true) => "attention_group_dense_rows_tree_f32_tq44",
            (Self::Turbo43, _, false) => "attention_group_dense_rows_f32_tq43",
            (Self::Turbo43, _, true) => "attention_group_dense_rows_tree_f32_tq43",
            (Self::Turbo3, _, false) => "attention_group_dense_rows_f32_tq33",
            (Self::Turbo3, _, true) => "attention_group_dense_rows_tree_f32_tq33",
            (Self::Q8Turbo4, true, false) => "attention_group_dense_rows_tc_tq84",
            (Self::Q8Turbo4, false, false) => "attention_group_dense_rows_f32_tq84",
            (Self::Q8Turbo4, true, true) => "attention_group_dense_rows_tree_tc_tq84",
            (Self::Q8Turbo4, false, true) => "attention_group_dense_rows_tree_f32_tq84",
            (Self::Q8Turbo3, true, false) => "attention_group_dense_rows_tc_tq83",
            (Self::Q8Turbo3, false, false) => "attention_group_dense_rows_f32_tq83",
            (Self::Q8Turbo3, true, true) => "attention_group_dense_rows_tree_tc_tq83",
            (Self::Q8Turbo3, false, true) => "attention_group_dense_rows_tree_f32_tq83",
            (Self::F32, true, false) => "attention_group_dense_rows_tc",
            (Self::F32, false, false) => "attention_group_dense_rows_f32",
            (Self::F32, true, true) => "attention_group_dense_rows_tree_tc",
            (Self::F32, false, true) => "attention_group_dense_rows_tree_f32",
        }
    }
}

/// Packed 16-byte-aligned symmetric Q8_KV bytes for one KV head (`hd % 32 == 0`):
/// `hd` int8 elements followed by `hd / 32` fp16 scales padded to a 16-byte multiple.
/// For `hd = 256`: `256 + 16 = 272` bytes (8 fp16 scales, zero wasted padding).
pub const fn kv_q8_head_bytes(hd: usize) -> usize {
    hd + (((hd >> 5) * 2 + 15) & !15)
}

/// Packed 16-byte-aligned WHT-32 TurboQuant 4-bit bytes for one KV head (`hd % 32 == 0`):
/// `hd / 2` nibble bytes followed by `hd / 32` fp16 scales (group L2 norm over codebook norm) padded to 16 bytes (`144` B at `hd = 256`).
pub const fn kv_tq4_head_bytes(hd: usize) -> usize {
    (hd >> 1) + (((hd >> 5) * 2 + 15) & !15)
}

/// Packed 16-byte-aligned WHT-32 TurboQuant 3-bit bytes for one KV head (`hd % 32 == 0`):
/// `hd * 3 / 8` 3-bit packed bytes followed by `hd / 32` fp16 scales padded to 16 bytes (`112` B at `hd = 256`).
pub const fn kv_tq3_head_bytes(hd: usize) -> usize {
    ((hd * 3) >> 3) + (((hd >> 5) * 2 + 15) & !15)
}

/// Bytes per token position in a Q8_KV K or V buffer (`n_kv_head * kv_q8_head_bytes(hd)`).
pub fn kv_q8_row_bytes(nkv: usize, hd: usize) -> usize {
    nkv * kv_q8_head_bytes(hd)
}

/// Resolves the effective KV cache format for `head_dim`: `--kv-quant` (`explicit`) > `SHADOWZERO_KV_QUANT` >
/// `SHADOWZERO_KV_Q8` > `tensor_prompt` (`Q8` when `true`, `F32` when `false`).
pub fn kv_format_enabled(head_dim: usize, tensor_prompt: bool, explicit: Option<KvFormat>) -> KvFormat {
    let pick = explicit
        .or_else(|| std::env::var("SHADOWZERO_KV_QUANT").ok().and_then(|v| KvFormat::parse(&v).ok()))
        .unwrap_or_else(|| {
            match std::env::var("SHADOWZERO_KV_Q8").as_deref() {
                Ok("0") | Ok("off") | Ok("false") => KvFormat::F32,
                Ok("1") | Ok("on") | Ok("true") => KvFormat::Q8,
                _ if tensor_prompt => KvFormat::Q8,
                _ => KvFormat::F32,
            }
        });
    if pick.supports_head_dim(head_dim) {
        pick
    } else if KvFormat::Q8.supports_head_dim(head_dim) && pick != KvFormat::F32 {
        KvFormat::Q8
    } else {
        KvFormat::F32
    }
}

/// Whether packed symmetric Q8_KV is enabled: requires `head_dim % 32 == 0`; `SHADOWZERO_KV_Q8` overrides,
/// otherwise follows `tensor_prompt` (default ON for `shadowzero serve`, OFF for `--exact`).
pub fn kv_q8_enabled(head_dim: usize, tensor_prompt: bool) -> bool {
    kv_format_enabled(head_dim, tensor_prompt, None) == KvFormat::Q8
}

/// Whether per-32 symmetric Q8 hyper-connection weights (`hc8`) are enabled: requires `(hidden * streams) % 32 == 0`
/// and `hc_rank % 32 == 0`; `SHADOWZERO_HC_Q8` overrides, otherwise follows `tensor_prompt` (default ON for `serve`, OFF for `--exact`).
pub fn hc_q8_enabled(ch: usize, hc_rank: usize, tensor_prompt: bool) -> bool {
    ch > 0
        && hc_rank > 0
        && ch % 32 == 0
        && hc_rank % 32 == 0
        && match std::env::var("SHADOWZERO_HC_Q8").as_deref() {
            Ok("0") | Ok("off") | Ok("false") => false,
            Ok("1") | Ok("on") | Ok("true") => true,
            _ => tensor_prompt,
        }
}

/// Mode for the `lm_head` proxy screen + sparse EXL3 rescore (`SHADOWZERO_HEAD_CERT=1` / `SHADOWZERO_HEAD_PROXY=cert|q2|0`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeadProxyMode {
    Off,
    Q2,
    Cert,
}

/// Resolves the `lm_head` proxy mode from `SHADOWZERO_HEAD_CERT` / `SHADOWZERO_HEAD_PROXY` and `tensor_prompt`.
pub fn head_proxy_mode(tensor_prompt: bool) -> HeadProxyMode {
    if std::env::var("SHADOWZERO_HEAD_CERT").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
        return HeadProxyMode::Cert;
    }
    match std::env::var("SHADOWZERO_HEAD_PROXY").as_deref() {
        Ok("cert") => HeadProxyMode::Cert,
        Ok("0") | Ok("off") | Ok("false") => HeadProxyMode::Off,
        Ok("1") | Ok("on") | Ok("true") | Ok("q2") => HeadProxyMode::Q2,
        _ => {
            if tensor_prompt {
                HeadProxyMode::Q2
            } else {
                HeadProxyMode::Off
            }
        }
    }
}

/// Whether any `lm_head` proxy screen + sparse EXL3 rescore is enabled.
pub fn head_proxy_enabled(tensor_prompt: bool) -> bool {
    head_proxy_mode(tensor_prompt) != HeadProxyMode::Off
}

/// Dense weight names quantized to per-32 `hc8` when `hc_q8_enabled` holds.
pub fn is_hc_weight(name: &str) -> bool {
    let is_proj = name.ends_with("_down.weight") || name.ends_with("_inject.weight") || name.ends_with("_up.weight");
    is_proj && (name.contains(".hc_attn_") || name.contains(".hc_ffn_") || name.contains(".attn_hc_") || name.contains(".mlp_hc_") || name.starts_with("output_hc_"))
}

/// Pack a row-major `[rows, cols]` (`cols % 32 == 0`) BF16 dense weight matrix into `hc8` SOA format:
/// `[0..rows*cols)` = `i8` weights, `[rows*cols..)` = `rows * (cols / 32)` IEEE `f16` scales.
pub fn quantize_bf16_hc8(bf16_bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols % 32 == 0, "hc8 cols ({cols}) must be a multiple of 32");
    assert_eq!(bf16_bytes.len(), rows * cols * 2, "hc8 BF16 input byte length mismatch");
    let ngrp = cols >> 5;
    let payload_len = rows * cols;
    let mut out = vec![0u8; payload_len + rows * ngrp * 2];
    let (qs, scs) = out.split_at_mut(payload_len);
    for r in 0..rows {
        let row_in = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        let row_q = &mut qs[r * cols..(r + 1) * cols];
        let row_s = &mut scs[r * ngrp * 2..(r + 1) * ngrp * 2];
        for g in 0..ngrp {
            let mut vals = [0f32; 32];
            let mut amax = 0f32;
            let base = g * 32;
            for k in 0..32 {
                let b = u16::from_le_bytes([row_in[(base + k) * 2], row_in[(base + k) * 2 + 1]]);
                let v = shadowzero_model::half::bf16_to_f32(b);
                vals[k] = v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let (sh, inv) = if amax > 0.0 {
                let s = shadowzero_model::half::f32_to_f16(amax / 127.0);
                let sr = shadowzero_model::half::f16_to_f32(s);
                (s, if sr > 0.0 { 1.0 / sr } else { 0.0 })
            } else {
                (0u16, 0.0)
            };
            let sb = sh.to_le_bytes();
            row_s[g * 2] = sb[0];
            row_s[g * 2 + 1] = sb[1];
            for k in 0..32 {
                let q = (vals[k] * inv).round().clamp(-127.0, 127.0) as i8;
                row_q[base + k] = q as u8;
            }
        }
    }
    out
}

/// `SHADOWZERO_VERIFY_GRAPHS=0`: a verify pass (and any batch of at most `MAX_VERIFY` rows) runs its DeltaNet segments eagerly, as every batch has since
/// `SHADOWZERO_BATCH_GRAPHS` went off for prompts (STATUS 58, which measured prompts only).  A verify pass has a handful of shapes, so its graphs are captured once
/// (STATUS 106).
fn verify_graphs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_VERIFY_GRAPHS").is_ok_and(|v| v == "0"))
}

/// `SHADOWZERO_REPLAY_FAST=0`: use eager token-by-token `delta_mid` in rollback replay instead of batched graphed state-only replay.
fn replay_fast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_REPLAY_FAST").is_ok_and(|v| v == "0"))
}

/// `SHADOWZERO_ATTN_FFN_GRAPHS=0`: run post-attention FFN router/norms/experts eagerly instead of capturing post-attention FFN CUDA graphs.
fn attn_ffn_graphs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_ATTN_FFN_GRAPHS").is_ok_and(|v| v == "0"))
}

/// `SHADOWZERO_CONV_F32=0`: use mixed-precision `conv_silu_steps` instead of FP32 `conv_silu_steps_f` for small batched DeltaNet steps.
fn conv_f32_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_CONV_F32").is_ok_and(|v| v == "0"))
}

/// `SHADOWZERO_VTIME=1` (STATUS 107): the host's time in `moe_batch` for a verify pass, by part, in ns summed over layers: [layers, wait for the router logits, `route_all`,
/// the routing bookkeeping (counters, rank / tail skip), names + tensor infos + sizes, building the group's expert set, the cache's slot bookkeeping, `grouped_plan` + its
/// upload, the first (resident) launches, the fetch copies, the second launches + combine].
const VT_N: usize = 12;
const VT_NAMES: [&str; VT_N] = ["layers", "wait for the router", "route_all", "routing bookkeeping", "names / infos / sizes", "group set", "cache slots", "plan + upload", "first launches", "fetch copies", "second launches + combine", "shared expert launches"];
static VT: [std::sync::atomic::AtomicU64; VT_N] = [const { std::sync::atomic::AtomicU64::new(0) }; VT_N];

fn vtime_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_VTIME").is_ok_and(|v| v == "1"))
}

fn vt_lap(t: &mut Option<std::time::Instant>, slot: usize) {
    if let Some(t0) = t.as_mut() {
        VT[slot].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        *t0 = std::time::Instant::now();
    }
}

fn vt_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = VT[0].load(Relaxed);
    if n > 0 && n % 480 == 0 {
        let g = |i: usize| VT[i].load(Relaxed) as f64 / n as f64 / 1e3;
        let parts: Vec<String> = (2..VT_N).map(|i| format!("{} {:.1}", VT_NAMES[i], g(i))).collect();
        eprintln!("vtime: {n} verify layers; per layer in us: wait for the router {:.0}; host {:.0} = {}", g(1), (2..VT_N).map(g).sum::<f64>(), parts.join(", "));
    }
}

/// `SHADOWZERO_HOST_DELAY=<us>` (STATUS 307): spin the host this many microseconds at the end of a verify layer's host work,
/// once per layer, only where vtime counts it (replay on, a verify pass). If decode slows by the share of the check pass the
/// injected time is, the host's rebuild is EXPOSED (the GPU sits idle while it runs) and the graph-replay copy-list lead is
/// worth building; if the loss lands inside the noise, it is hidden behind the GPU's tail and the lead is shelved.
fn host_delay_us() -> u64 {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *US.get_or_init(|| std::env::var("SHADOWZERO_HOST_DELAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn host_spin(vt: &Option<std::time::Instant>) {
    let us = host_delay_us();
    if us == 0 || vt.is_none() {
        return;
    }
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_micros() < us as u128 {}
}

/// `SHADOWZERO_SHARED_EARLY=0`: the batched MoE queues the shared expert after it has the router's logits on the host (STATUS 107: by default it is queued behind the logits' copy, before
/// the host's wait, so its launches cost nothing and its kernels run while the host routes).
fn shared_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_SHARED_EARLY").is_ok_and(|v| v == "0"))
}

/// `SHADOWZERO_FETCH_FIRST=0`: the batched MoE issues a group's expert copies after it has built the plan and launched the resident experts (STATUS 107: by default before).
fn fetch_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_FETCH_FIRST").is_ok_and(|v| v == "0"))
}

/// `SHADOWZERO_ROUTE_F32=0`: disable the FP32 warp-register router (`route_topk_rows_f32` / `route_plan_res_small_f32`) in `--tensor-prompt` fast mode.
fn route_f32_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_ROUTE_F32").is_ok_and(|v| v == "0"))
}

fn rope_f32_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_ROPE_F32").is_ok_and(|v| v == "0"))
}

fn att_f32_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_ATT_F32").is_ok_and(|v| v == "0"))
}

fn att_tcd_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_ATT_TCD").is_ok_and(|v| v == "1"))
}

fn att_hb() -> usize {
    static HB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HB.get_or_init(|| std::env::var("SHADOWZERO_ATT_HB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).clamp(1, 8))
}

fn sel_time_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_SEL_TIME").is_ok_and(|v| v == "1"))
}

fn sel_cpu_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_SEL_CPU").is_ok_and(|v| v == "1"))
}

fn idx_f32_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_IDX_F32").is_ok_and(|v| v == "0"))
}

fn idx_v2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_IDX_V2").is_ok_and(|v| v == "0"))
}

fn att_v2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_ATT_V2").is_ok_and(|v| v == "0"))
}

fn att_v3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_ATT_V3").is_ok_and(|v| v == "0"))
}

fn att_tc_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("SHADOWZERO_ATT_TC").ok().as_deref() {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    })
}

fn stage_time_level() -> u8 {
    static LVL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LVL.get_or_init(|| match std::env::var("SHADOWZERO_STAGE_TIME").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        _ => 0,
    })
}

fn route_uniform_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_ROUTE_UNIFORM").is_ok_and(|v| v == "1"))
}

fn route_1t_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_ROUTE_1T").is_ok_and(|v| v == "1"))
}

fn devplan_check_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("SHADOWZERO_DEVPLAN_CHECK").ok().as_deref() {
        None => 0,
        Some("1") => 2,
        Some(_) => 1,
    })
}

fn moe_stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_MOE_STATS").is_ok_and(|v| v == "1"))
}

/// `SHADOWZERO_NCU_RANGE=from:n` (STATUS 108): for Nsight Compute started with `--profile-from-start off`: the driver's profiler range covers batched passes of 2..=`MAX_VERIFY` rows number
/// `from` up to (not including) `from + n`, counted from 0 since the start.  Nsight Compute's `--launch-skip` made every launch it skipped cost ~2 s (it backs the device memory up
/// for each), so a decode kernel late in a run could not be reached; kernels outside the range are not intercepted at all.
fn ncu_range() -> Option<(usize, usize)> {
    static R: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("SHADOWZERO_NCU_RANGE").ok()?;
        let (a, n) = v.split_once(':')?;
        Some((a.parse().ok()?, n.parse().ok()?))
    })
}

static NCU_PASS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn ncu_pass(ctx: &Context, rows: usize) {
    let Some((from, n)) = ncu_range() else { return };
    if !(2..=MAX_VERIFY).contains(&rows) {
        return;
    }
    let c = NCU_PASS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if c == from || c == from + n {
        // the previous pass's kernels end before the range changes
        let _ = ctx.synchronize();
        ctx.bind().unwrap();
        // SAFETY: the driver's profiler start / stop, no arguments.
        let r = unsafe { if c == from { (ctx.api.cuProfilerStart)() } else { (ctx.api.cuProfilerStop)() } };
        eprintln!("ncu range: {} at batched pass {c} ({rows} rows), driver result {r}", if c == from { "start" } else { "stop" });
    }
}

/// `SHADOWZERO_INT8_DECODE=0` (STATUS 109): the dense projections of a verify pass (2..=8 inputs) run on llama.cpp's int8 kernels in fast mode, as the prompt path's do from 128 rows: `mul_mat_vec_q` for
/// 1-3 inputs (and for Q8_0 / IQ4_NL, which the MMQ wrapper lacks), the int8 MMQ from 4.  The activations are quantized to int8 (~0.4% a product), so `--exact` (no `--tensor-prompt`) never takes this path.
fn int8_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_INT8_DECODE").is_ok_and(|v| v == "0"))
}

/// Rows per copy through the hop's pinned buffer (a chunk is at most `HOP_CHUNK_ROWS` x `NFEAT` floats = 50 MiB of pinned memory, taken at the first hop).
const HOP_CHUNK_ROWS: usize = 2048;

/// Rows of a pass the exact hop ring carries (`SHADOWZERO_HOP_RING=1`): a token, a verify pass (`MAX_VERIFY` = 8), a small batch; a bigger pass takes the pinned-buffer hop.
const HOP_RING_ROWS: usize = 32;

/// `HOP_CHUNK_ROWS`, or `SHADOWZERO_HOP_CHUNK=N` rows (the tests make it small to run the chunked path on short passes).
fn hop_chunk_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("SHADOWZERO_HOP_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 1).map_or(HOP_CHUNK_ROWS, |n| n.min(HOP_CHUNK_ROWS)))
}

/// What the first stage leaves for the second at the layer boundary: where in its own memory the pass's residual streams are (runs of consecutive rows: first row,
/// rows, device address) and, for the drafter, its feature rows (consecutive, `NFEAT` floats each).
pub struct HopSrc<'c> {
    ctx: &'c Context,
    down_stream: *mut std::ffi::c_void,
    compute_ev: *mut std::ffi::c_void,
    down_done: [*mut std::ffi::c_void; 2],
    runs: Vec<(usize, usize, u64)>,
    feat_ptr: Option<u64>,
    feat_rows: usize,
    feat_w_bytes: usize,
    p2p_slot: Option<(usize, usize, usize, usize, usize)>,
}

// SAFETY: a `HopSrc` is raw driver handles of the sending stage (`P2` of docs/PLAN_PAIR_PIPELINING_2026-11-19.md hands it from that stage's thread to the receiving stage's); the
// handles are used by the receiving thread only for event waits and the unpack launch, while the sending stage is never touched.
unsafe impl Send for HopSrc<'_> {}

struct HopPipe<'c> {
    bufs: [Option<crate::driver::PinnedHost>; 2],
    up_done: [Event<'c>; 2],
    p2p_done: [Event<'c>; 4],
    dst_map: [u64; 4],
    p2p_slot_bytes: usize,
    /// the ring (`SHADOWZERO_HOP_RING=1` / `SHADOWZERO_HOP_BF16=1`): four slots of `p2p_slot_bytes` in mapped pinned memory, made by `hop_p2p_ensure`, and the element size they carry
    ring: Option<crate::driver::PinnedHost>,
    ring_es: usize,
    ring_done: Option<std::sync::Arc<[std::sync::atomic::AtomicUsize; 4]>>,
    up_stream: Stream<'c>,
    slot: usize,
}

struct SendMut<'a, T>(&'a mut T);
// SAFETY: Used inside `step_batch_opt`'s scoped thread only to run Stage 1's `batch()` concurrently with Stage 0 on disjoint GPU/host state.
unsafe impl<T> Send for SendMut<'_, T> {}

impl<'c> HopPipe<'c> {
    fn sync_up(&self) {
        for ev in &self.up_done {
            ev.synchronize().unwrap();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pull(
        &mut self,
        dst_ctx: &'c Context,
        row_b: usize,
        feat_ptr: Option<u64>,
        feat_dst_w_bytes: usize,
        src: &HopSrc<'c>,
        row_ptr: &dyn Fn(usize) -> u64,
        own_feat_rows: usize,
        use_up_stream: bool,
    ) -> bool {
        use crate::driver::{CuMemcpy2d, CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST};
        static CROSS_WAIT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let api = dst_ctx.api;
        let timed = hop_time();
        let (mut t_down, mut t_up) = (0u64, 0u64);
        let up_s = if use_up_stream { self.up_stream.raw() } else { std::ptr::null_mut() };
        let pingpong = self.bufs[1].is_some() && !std::env::var("SHADOWZERO_HOP_PINGPONG").is_ok_and(|v| v == "0");
        let mut bi = if pingpong { self.slot & 1 } else { 0 };
        let mut src_waited = false;
        let mut last_down_done: Option<*mut std::ffi::c_void> = None;

        let w_b = src.feat_w_bytes.min(feat_dst_w_bytes);
        let has_feat = own_feat_rows > 0 && src.feat_rows == own_feat_rows && w_b > 0 && src.feat_ptr.is_some() && feat_ptr.is_some();
        let single_chunk = !timed
            && src.runs.len() == 1
            && src.runs[0].1 <= hop_chunk_rows()
            && (!has_feat || src.feat_rows <= hop_chunk_rows())
            && !std::env::var("SHADOWZERO_HOP_FUSED").is_ok_and(|v| v == "0");

        if single_chunk {
            let (j0, n, dev) = src.runs[0];
            let r_bytes = n * row_b;
            let f_bytes = if has_feat { src.feat_rows * src.feat_w_bytes } else { 0 };
            let buf_ref = self.bufs[bi].as_ref().expect("hop_ensure first");
            if r_bytes + f_bytes <= buf_ref.bytes {
                let buf_p = buf_ref.p;
                self.up_done[bi].synchronize().unwrap();
                src.ctx.bind().unwrap();
                unsafe {
                    let r = (api.cuStreamWaitEvent)(src.down_stream, src.compute_ev, 0);
                    assert_eq!(r, 0, "hop: cuStreamWaitEvent failed ({r})");
                    let r = (api.cuMemcpyDtoHAsync)(buf_p, dev, r_bytes, src.down_stream);
                    assert_eq!(r, 0, "hop: cuMemcpyDtoHAsync failed ({r})");
                    if has_feat {
                        let fp = src.feat_ptr.unwrap();
                        let buf_f = (buf_p as *mut u8).add(r_bytes) as *mut std::ffi::c_void;
                        let r = (api.cuMemcpyDtoHAsync)(buf_f, fp, f_bytes, src.down_stream);
                        assert_eq!(r, 0, "hop: cuMemcpyDtoHAsync (feat) failed ({r})");
                    }
                    let down_ev = src.down_done[bi];
                    let r = (api.cuEventRecord)(down_ev, src.down_stream);
                    assert_eq!(r, 0, "hop: cuEventRecord failed ({r})");
                    if !use_up_stream {
                        let r = (api.cuStreamWaitEvent)(std::ptr::null_mut(), down_ev, 0);
                        assert_eq!(r, 0, "hop: cuStreamWaitEvent sender default failed ({r})");
                    }
                    let _ = (api.cuStreamQuery)(src.down_stream);

                    let mode = CROSS_WAIT.load(std::sync::atomic::Ordering::Relaxed);
                    let mut need_sync = src.ctx.device != dst_ctx.device && mode == 2;
                    dst_ctx.bind().unwrap();
                    if !need_sync {
                        let wr = (api.cuStreamWaitEvent)(up_s, down_ev, 0);
                        if wr == 0 {
                            if src.ctx.device != dst_ctx.device && mode == 0 {
                                CROSS_WAIT.store(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        } else {
                            CROSS_WAIT.store(2, std::sync::atomic::Ordering::Relaxed);
                            need_sync = true;
                        }
                    }
                    if need_sync {
                        src.ctx.bind().unwrap();
                        let r = (api.cuEventSynchronize)(down_ev);
                        assert_eq!(r, 0, "hop: cuEventSynchronize failed ({r})");
                        dst_ctx.bind().unwrap();
                    }

                    let mut a = 0;
                    while a < n {
                        let start = row_ptr(j0 + a);
                        let mut e = a + 1;
                        while e < n && row_ptr(j0 + e) == start + ((e - a) * row_b) as u64 {
                            e += 1;
                        }
                        let r = (api.cuMemcpyHtoDAsync)(
                            start,
                            (buf_p as *const u8).add(a * row_b) as *const std::ffi::c_void,
                            (e - a) * row_b,
                            up_s,
                        );
                        assert_eq!(r, 0, "hop: cuMemcpyHtoDAsync failed ({r})");
                        a = e;
                    }
                    if has_feat {
                        let df_ptr = feat_ptr.unwrap();
                        let dst_stride_b = crate::dflash::df_nfeat() * 4;
                        let buf_f = (buf_p as *const u8).add(r_bytes) as *const std::ffi::c_void;
                        if src.feat_rows == 1 || src.feat_w_bytes == dst_stride_b {
                            let r = (api.cuMemcpyHtoDAsync)(df_ptr, buf_f, src.feat_rows * w_b, up_s);
                            assert_eq!(r, 0, "hop: cuMemcpyHtoDAsync (feat) failed ({r})");
                        } else {
                            let c2d = CuMemcpy2d {
                                src_x_in_bytes: 0,
                                src_y: 0,
                                src_memory_type: CU_MEMORYTYPE_HOST,
                                src_host: buf_f,
                                src_device: 0,
                                src_array: std::ptr::null_mut(),
                                src_pitch: src.feat_w_bytes,
                                dst_x_in_bytes: 0,
                                dst_y: 0,
                                dst_memory_type: CU_MEMORYTYPE_DEVICE,
                                dst_host: std::ptr::null_mut(),
                                dst_device: df_ptr,
                                dst_array: std::ptr::null_mut(),
                                dst_pitch: dst_stride_b,
                                width_in_bytes: w_b,
                                height: src.feat_rows,
                            };
                            let r = (api.cuMemcpy2DAsync)(&c2d, up_s);
                            assert_eq!(r, 0, "hop: cuMemcpy2DAsync (feat) failed ({r})");
                        }
                    }
                    let r = (api.cuEventRecord)(self.up_done[bi].raw(), up_s);
                    assert_eq!(r, 0, "hop: cuEventRecord failed ({r})");
                    if use_up_stream {
                        let _ = (api.cuStreamQuery)(up_s);
                    }
                }
                if pingpong {
                    bi ^= 1;
                }
                self.slot = bi;
                // what the chunked path below answers: with a feature buffer on each side the rows must have matched (`has_feat`); with none (a first stage below the first tap, so
                // the second captures every row itself) the drafter's rows are fine as long as the second stage has some to capture
                return if src.feat_ptr.is_some() && feat_ptr.is_some() { has_feat } else { own_feat_rows > 0 };
            }
        }

        // Helper: async DtoH on src's copy stream (waiting on Stage 0's compute event once), then wait-or-sync cleanly before HtoD on dst's stream.
        let mut xfer_down = |slot_idx: usize, dev: u64, bytes: usize| -> *mut std::ffi::c_void {
            self.up_done[slot_idx].synchronize().unwrap();
            let buf_p = self.bufs[slot_idx].as_ref().expect("hop_ensure first").p;
            let t0 = timed.then(std::time::Instant::now);
            src.ctx.bind().unwrap();
            if !src_waited {
                let r = unsafe { (api.cuStreamWaitEvent)(src.down_stream, src.compute_ev, 0) };
                assert_eq!(r, 0, "hop: cuStreamWaitEvent failed ({r})");
                src_waited = true;
            }
            let r = unsafe { (api.cuMemcpyDtoHAsync)(buf_p, dev, bytes, src.down_stream) };
            assert_eq!(r, 0, "hop: cuMemcpyDtoHAsync failed ({r})");
            let down_ev = src.down_done[slot_idx];
            let r = unsafe { (api.cuEventRecord)(down_ev, src.down_stream) };
            assert_eq!(r, 0, "hop: cuEventRecord failed ({r})");
            let _ = unsafe { (api.cuStreamQuery)(src.down_stream) };
            if timed {
                let r = unsafe { (api.cuEventSynchronize)(down_ev) };
                assert_eq!(r, 0, "hop: cuEventSynchronize failed ({r})");
                t_down += t0.unwrap().elapsed().as_nanos() as u64;
            }
            last_down_done = Some(down_ev);
            let mode = CROSS_WAIT.load(std::sync::atomic::Ordering::Relaxed);
            let mut need_sync = src.ctx.device != dst_ctx.device && mode == 2;
            dst_ctx.bind().unwrap();
            if !need_sync {
                let wr = unsafe { (api.cuStreamWaitEvent)(up_s, down_ev, 0) };
                if wr == 0 {
                    if src.ctx.device != dst_ctx.device && mode == 0 {
                        CROSS_WAIT.store(1, std::sync::atomic::Ordering::Relaxed);
                    }
                } else {
                    CROSS_WAIT.store(2, std::sync::atomic::Ordering::Relaxed);
                    need_sync = true;
                }
            }
            if need_sync {
                src.ctx.bind().unwrap();
                let r = unsafe { (api.cuEventSynchronize)(down_ev) };
                assert_eq!(r, 0, "hop: cuEventSynchronize failed ({r})");
                dst_ctx.bind().unwrap();
            }
            buf_p
        };

        for &(j0, n, dev) in &src.runs {
            let mut k = 0;
            while k < n {
                let cnt = (n - k).min(hop_chunk_rows());
                let buf_p = xfer_down(bi, dev + (k * row_b) as u64, cnt * row_b);
                let t0 = timed.then(std::time::Instant::now);
                let mut a = 0;
                while a < cnt {
                    let start = row_ptr(j0 + k + a);
                    let mut e = a + 1;
                    while e < cnt && row_ptr(j0 + k + e) == start + ((e - a) * row_b) as u64 {
                        e += 1;
                    }
                    let r = unsafe {
                        (api.cuMemcpyHtoDAsync)(start, (buf_p as *const u8).add(a * row_b) as *const std::ffi::c_void, (e - a) * row_b, up_s)
                    };
                    assert_eq!(r, 0, "hop: cuMemcpyHtoDAsync failed ({r})");
                    a = e;
                }
                let r = unsafe { (api.cuEventRecord)(self.up_done[bi].raw(), up_s) };
                assert_eq!(r, 0, "hop: cuEventRecord failed ({r})");
                if use_up_stream {
                    let _ = unsafe { (api.cuStreamQuery)(up_s) };
                }
                if let Some(t0) = t0 {
                    t_up += t0.elapsed().as_nanos() as u64;
                }
                if pingpong {
                    bi ^= 1;
                }
                k += cnt;
            }
        }

        let mut feats_ok = own_feat_rows > 0;
        if let (Some(fp), Some(df_ptr)) = (src.feat_ptr, feat_ptr) {
            let w_b = src.feat_w_bytes.min(feat_dst_w_bytes);
            if own_feat_rows > 0 && src.feat_rows == own_feat_rows && w_b > 0 {
                let dst_stride_b = crate::dflash::df_nfeat() * 4;
                let mut k = 0;
                while k < src.feat_rows {
                    let cnt = (src.feat_rows - k).min(hop_chunk_rows());
                    let buf_p = xfer_down(bi, fp + (k * src.feat_w_bytes) as u64, cnt * src.feat_w_bytes);
                    let t0 = timed.then(std::time::Instant::now);
                    if cnt == 1 || src.feat_w_bytes == dst_stride_b {
                        let r = unsafe { (api.cuMemcpyHtoDAsync)(df_ptr + (k * dst_stride_b) as u64, buf_p as *const std::ffi::c_void, cnt * w_b, up_s) };
                        assert_eq!(r, 0, "hop: cuMemcpyHtoDAsync (feat) failed ({r})");
                    } else {
                        let c2d = CuMemcpy2d {
                            src_x_in_bytes: 0,
                            src_y: 0,
                            src_memory_type: CU_MEMORYTYPE_HOST,
                            src_host: buf_p as *const std::ffi::c_void,
                            src_device: 0,
                            src_array: std::ptr::null_mut(),
                            src_pitch: src.feat_w_bytes,
                            dst_x_in_bytes: 0,
                            dst_y: k,
                            dst_memory_type: CU_MEMORYTYPE_DEVICE,
                            dst_host: std::ptr::null_mut(),
                            dst_device: df_ptr,
                            dst_array: std::ptr::null_mut(),
                            dst_pitch: dst_stride_b,
                            width_in_bytes: w_b,
                            height: cnt,
                        };
                        let r = unsafe { (api.cuMemcpy2DAsync)(&c2d, up_s) };
                        assert_eq!(r, 0, "hop: cuMemcpy2DAsync (feat) failed ({r})");
                    }
                    let r = unsafe { (api.cuEventRecord)(self.up_done[bi].raw(), up_s) };
                    assert_eq!(r, 0, "hop: cuEventRecord failed ({r})");
                    if use_up_stream {
                        let _ = unsafe { (api.cuStreamQuery)(up_s) };
                    }
                    if let Some(t0) = t0 {
                        t_up += t0.elapsed().as_nanos() as u64;
                    }
                    if pingpong {
                        bi ^= 1;
                    }
                    k += cnt;
                }
            } else {
                feats_ok = false;
            }
        }
        if !use_up_stream {
            if let Some(down_ev) = last_down_done {
                src.ctx.bind().unwrap();
                let r = unsafe { (api.cuStreamWaitEvent)(std::ptr::null_mut(), down_ev, 0) };
                assert_eq!(r, 0, "hop: cuStreamWaitEvent sender default failed ({r})");
                dst_ctx.bind().unwrap();
            }
        }
        self.slot = bi;
        if timed {
            hop_add(4, t_down);
            hop_add(5, t_up);
            hop_report();
        }
        feats_ok
    }
}

/// `SHADOWZERO_HOP=0`: the hand-off through host `Vec`s and a copy a row, as before STATUS 104.
fn hop_pinned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SHADOWZERO_HOP").is_ok_and(|v| v == "0"))
}

/// `SHADOWZERO_HOP_TIME=1`: what the hand-off between two stages costs (STATUS 104), by the size of the pass: 1 row, 2..=8 (a verify pass), more (a prompt).  Per bucket
/// [hops, rows, bytes, ns waiting for the sending stage's GPU, ns copying down + packing, ns queueing the upload]
static HOP_T: [[std::sync::atomic::AtomicU64; 6]; 3] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 6] }; 3];
static HOP_BUCKET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn hop_time() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_HOP_TIME").is_ok_and(|v| v == "1"))
}

/// Sets the bucket of the hop about to be timed (the sender knows the rows; the receiver adds to the same one).
fn hop_rows(rows: usize) {
    HOP_BUCKET.store(if rows <= 1 { 0 } else if rows <= 8 { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
}

fn hop_add(slot: usize, v: u64) {
    HOP_T[HOP_BUCKET.load(std::sync::atomic::Ordering::Relaxed)][slot].fetch_add(v, std::sync::atomic::Ordering::Relaxed);
}

fn hop_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let total: u64 = HOP_T.iter().map(|t| t[0].load(Relaxed)).sum();
    if total == 0 || total % 10 != 0 {
        return;
    }
    let mut line = String::from("hop:");
    for (name, t) in ["1 row", "2-8 rows", "more"].iter().zip(&HOP_T) {
        let n = t[0].load(Relaxed);
        if n == 0 {
            continue;
        }
        let g = |i: usize| t[i].load(Relaxed) as f64 / n as f64;
        line += &format!(" [{name}: {n} hops, {:.1} rows, {:.0} KB; sender GPU wait {:.0} us, copy down {:.0} us, upload queued {:.0} us]",
                         g(1), g(2) / 1e3, g(3) / 1e3, g(4) / 1e3, g(5) / 1e3);
    }
    eprintln!("{line}");
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// The disk format of the conversation cache (`shadowzero-serve/src/convdisk.rs`): a snapshot is split into its per-position rows (the attention layers' keys, values,
// indexer rows and pooled blocks, the draft layer's K/V), which depend only on the tokens before them and so are stored once for every conversation that starts
// the same way, and the rest (the DeltaNet states, the PLE state, the draft layer's pending residual), which is a point in one conversation and is stored per
// snapshot.  Strides (bytes a position or a block takes) are in the state part so the loader can allocate the whole snapshot before the rows arrive.

/// What a snapshot's per-position rows (for positions `a..b`) hold, in order: for each attention layer with a KV: K, V, indexer rows (positions `a..b`),
/// the pooled blocks that positions `a..b` complete; then the draft layer's K and V.  The lengths follow from the state part and `a`, `b`.
struct RowGeom {
    /// per attention layer: (K bytes a position, V bytes a position, indexer bytes a position (= bytes a block), positions a block)
    layers: Vec<Option<(usize, usize, usize, usize)>>,
    /// the draft layer's K / V bytes a position, when it has a KV
    mtp: Option<usize>,
}

impl RowGeom {
    fn blocks(ratio: usize, x: usize) -> usize {
        if ratio == 0 { 0 } else { x / ratio }
    }
    /// The byte lengths of positions `a..b` in each row buffer, in the order of the rows payload.
    fn lens(&self, a: usize, b: usize) -> Vec<usize> {
        let mut o = Vec::new();
        for (kst, vst, rst, ratio) in self.layers.iter().flatten().copied() {
            o.push((b - a) * kst);
            o.push((b - a) * vst);
            o.push((b - a) * rst);
            o.push((Self::blocks(ratio, b) - Self::blocks(ratio, a)) * rst);
        }
        if let Some(m) = self.mtp {
            o.push((b - a) * m);
            o.push((b - a) * m);
        }
        o
    }
}

fn host_slice<'a, 'c>(s: &'a Saved<'c>) -> Result<&'a [u8], String> {
    match s {
        Saved::Host(v) => Ok(v),
        Saved::Dev(..) => Err("a snapshot kept on the device cannot be written to a file".into()),
    }
}

impl<'c> Snapshot<'c> {
    /// The snapshot for the conversation cache (host snapshot with the KV only): `(state, rows)`, the rows being the per-position buffers' rows for the positions
    /// `base..len` (what an earlier snapshot of the same start does not already hold) in the order `SnapBuilder::add_rows` takes them.
    pub fn disk_parts(&self, base: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        fn put_u64(o: &mut Vec<u8>, v: usize) {
            o.extend_from_slice(&(v as u64).to_le_bytes());
        }
        fn blob(o: &mut Vec<u8>, s: &Saved) -> Result<(), String> {
            let v = host_slice(s)?;
            put_u64(o, v.len());
            o.extend_from_slice(v);
            Ok(())
        }
        if self.peer.is_some() {
            return Err("the snapshot of a pair of sessions is not written to a file yet".into());
        }
        let n = self.tokens.len();
        if base > n {
            return Err("disk_parts: base past the end".into());
        }
        let per = |len: usize, what: &str| -> Result<usize, String> {
            if n == 0 || len == 0 {
                Ok(0)
            } else if len % n != 0 {
                Err(format!("disk_parts: the {what} buffer is not a whole number of positions"))
            } else {
                Ok(len / n)
            }
        };
        let mut st = Vec::with_capacity(1 << 20);
        let mut rows: Vec<u8> = Vec::new();
        put_u64(&mut st, n);
        put_u64(&mut st, self.delta.len());
        for d in &self.delta {
            match d {
                Some((a, b)) => {
                    st.push(1);
                    blob(&mut st, a)?;
                    blob(&mut st, b)?;
                }
                None => st.push(0),
            }
        }
        blob(&mut st, &self.ple)?;
        put_u64(&mut st, self.kv.len());
        for k in &self.kv {
            match k {
                None => st.push(0),
                Some(k) => {
                    let (kk, vv, raw, blocks) = (host_slice(&k.k)?, host_slice(&k.v)?, host_slice(&k.raw)?, host_slice(&k.blocks)?);
                    let kst = per(kk.len(), "K")?;
                    let vst = per(vv.len(), "V")?;
                    let rst = per(raw.len(), "indexer")?;
                    if rst > 0 && (k.ratio == 0 || blocks.len() != RowGeom::blocks(k.ratio, n) * rst) {
                        return Err("disk_parts: the pooled blocks are not those of the positions held".into());
                    }
                    if rst == 0 && !blocks.is_empty() {
                        return Err("disk_parts: blocks without an indexer".into());
                    }
                    // flag 1: V takes the bytes K takes (the layout of every snapshot written before the asymmetric KV formats); flag 2: V's own follows K's
                    st.push(if vst == kst { 1 } else { 2 });
                    put_u64(&mut st, kst);
                    if vst != kst {
                        put_u64(&mut st, vst);
                    }
                    put_u64(&mut st, rst);
                    put_u64(&mut st, k.ratio);
                    put_u64(&mut st, k.nblocks);
                    let ratio = if rst > 0 { k.ratio } else { 0 };
                    rows.extend_from_slice(&kk[base * kst..n * kst]);
                    rows.extend_from_slice(&vv[base * vst..n * vst]);
                    rows.extend_from_slice(&raw[base * rst..n * rst]);
                    rows.extend_from_slice(&blocks[RowGeom::blocks(ratio, base) * rst..RowGeom::blocks(ratio, n) * rst]);
                }
            }
        }
        put_u64(&mut st, self.nblocks.len());
        for &x in &self.nblocks {
            put_u64(&mut st, x);
        }
        match &self.mtp {
            None => st.push(0),
            Some((last, pending, kv)) => {
                st.push(1);
                blob(&mut st, last)?;
                st.push(*pending as u8);
                match kv {
                    None => st.push(0),
                    Some((k, v)) => {
                        let (kk, vv) = (host_slice(k)?, host_slice(v)?);
                        let m = per(kk.len(), "draft K")?;
                        if vv.len() != kk.len() {
                            return Err("disk_parts: the draft layer's K and V differ in size".into());
                        }
                        st.push(1);
                        put_u64(&mut st, m);
                        rows.extend_from_slice(&kk[base * m..n * m]);
                        rows.extend_from_slice(&vv[base * m..n * m]);
                    }
                }
            }
        }
        Ok((st, rows))
    }

    /// The start of the snapshot `disk_parts` wrote: its state part and tokens in, a builder (every row buffer allocated, zeroed) out; `SnapBuilder::add_rows` fills it.
    pub fn builder_from_disk(state: &[u8], tokens: Vec<u32>) -> Result<SnapBuilder<'c>, String> {
        struct R<'a> {
            b: &'a [u8],
            at: usize,
        }
        impl R<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                if self.at.checked_add(n).is_none_or(|e| e > self.b.len()) {
                    return Err("the snapshot state is cut short".into());
                }
                let s = &self.b[self.at..self.at + n];
                self.at += n;
                Ok(s)
            }
            fn u64(&mut self) -> Result<usize, String> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize)
            }
            fn u8(&mut self) -> Result<u8, String> {
                Ok(self.take(1)?[0])
            }
            fn saved<'c>(&mut self) -> Result<Saved<'c>, String> {
                let n = self.u64()?;
                Ok(Saved::Host(self.take(n)?.to_vec()))
            }
        }
        let mut r = R { b: state, at: 0 };
        let n = r.u64()?;
        if n != tokens.len() {
            return Err("the snapshot state and its tokens disagree".into());
        }
        let alloc = |bytes: usize| -> Result<Saved<'c>, String> {
            if bytes > (1usize << 36) {
                return Err("a snapshot buffer of an implausible size".into());
            }
            Ok(Saved::Host(vec![0u8; bytes]))
        };
        let nd = r.u64()?;
        let mut delta = Vec::with_capacity(nd.min(1024));
        for _ in 0..nd {
            delta.push(if r.u8()? == 1 { Some((r.saved()?, r.saved()?)) } else { None });
        }
        let ple = r.saved()?;
        let nk = r.u64()?;
        let mut kv = Vec::with_capacity(nk.min(1024));
        let mut layers = Vec::with_capacity(nk.min(1024));
        for _ in 0..nk {
            let flag = r.u8()?;
            if flag == 1 || flag == 2 {
                let kst = r.u64()?;
                let vst = if flag == 2 { r.u64()? } else { kst };
                let (rst, ratio, nblocks) = (r.u64()?, r.u64()?, r.u64()?);
                let nb = RowGeom::blocks(if rst > 0 { ratio } else { 0 }, n);
                kv.push(Some(SnapKv { k: alloc(n * kst)?, v: alloc(n * vst)?, raw: alloc(n * rst)?, blocks: alloc(nb * rst)?, nblocks, ratio }));
                layers.push(Some((kst, vst, rst, if rst > 0 { ratio } else { 0 })));
            } else {
                kv.push(None);
                layers.push(None);
            }
        }
        let nn = r.u64()?;
        let mut nblocks = Vec::with_capacity(nn.min(1024));
        for _ in 0..nn {
            nblocks.push(r.u64()?);
        }
        let (mtp, mgeom) = if r.u8()? == 1 {
            let last = r.saved()?;
            let pending = r.u8()? == 1;
            if r.u8()? == 1 {
                let m = r.u64()?;
                (Some((last, pending, Some((alloc(n * m)?, alloc(n * m)?)))), Some(m))
            } else {
                (Some((last, pending, None)), None)
            }
        } else {
            (None, None)
        };
        Ok(SnapBuilder {
            snap: Snapshot { tokens, delta, ple, kv, nblocks, mtp, peer: None },
            geom: RowGeom { layers, mtp: mgeom },
            have: 0,
        })
    }
}

/// A snapshot being read back from the conversation cache: its rows arrive in position order, a range at a time (`add_rows`), each copied into place.
pub struct SnapBuilder<'c> {
    snap: Snapshot<'c>,
    geom: RowGeom,
    have: usize,
}

impl<'c> SnapBuilder<'c> {
    /// The rows of positions `a..b` as `Snapshot::disk_parts` laid them out; `a` must be where the previous range ended.
    pub fn add_rows(&mut self, a: usize, b: usize, rows: &[u8]) -> Result<(), String> {
        self.add_segment_rows(a, b, a, b, rows)
    }

    /// Positions `a..b`, taken from a stored segment: `payload` holds the rows of positions `start..end` (`a..b` inside them) laid out as `disk_parts` does.
    pub fn add_segment_rows(&mut self, a: usize, b: usize, start: usize, end: usize, payload: &[u8]) -> Result<(), String> {
        let n = self.snap.tokens.len();
        if a != self.have || b < a || start > a || b > end || b > n {
            return Err(format!("the snapshot's rows arrive out of order (have {}, got {a}..{b} of a segment {start}..{end}, {n} positions)", self.have));
        }
        let lens = self.geom.lens(start, end);
        if lens.iter().sum::<usize>() != payload.len() {
            return Err("a stored range of rows is not the size its positions need".into());
        }
        // where each buffer's rows start in the payload
        let mut offs = Vec::with_capacity(lens.len());
        let mut acc = 0usize;
        for l in &lens {
            offs.push(acc);
            acc += l;
        }
        let mut j = 0usize;
        let geom = &self.geom;
        for (kv, g) in self.snap.kv.iter_mut().zip(&geom.layers) {
            let (Some(k), Some((kst, vst, rst, ratio))) = (kv.as_mut(), g) else { continue };
            let (Saved::Host(kb), Saved::Host(vb), Saved::Host(rb), Saved::Host(bb)) = (&mut k.k, &mut k.v, &mut k.raw, &mut k.blocks) else {
                return Err("a builder holds host buffers only".into());
            };
            kb[a * kst..b * kst].copy_from_slice(&payload[offs[j] + (a - start) * kst..offs[j] + (b - start) * kst]);
            vb[a * vst..b * vst].copy_from_slice(&payload[offs[j + 1] + (a - start) * vst..offs[j + 1] + (b - start) * vst]);
            rb[a * rst..b * rst].copy_from_slice(&payload[offs[j + 2] + (a - start) * rst..offs[j + 2] + (b - start) * rst]);
            let (b0, b1, bs) = (RowGeom::blocks(*ratio, a), RowGeom::blocks(*ratio, b), RowGeom::blocks(*ratio, start));
            bb[b0 * rst..b1 * rst].copy_from_slice(&payload[offs[j + 3] + (b0 - bs) * rst..offs[j + 3] + (b1 - bs) * rst]);
            j += 4;
        }
        if let (Some((_, _, Some((Saved::Host(kb), Saved::Host(vb))))), Some(m)) = (self.snap.mtp.as_mut(), geom.mtp) {
            kb[a * m..b * m].copy_from_slice(&payload[offs[j] + (a - start) * m..offs[j] + (b - start) * m]);
            vb[a * m..b * m].copy_from_slice(&payload[offs[j + 1] + (a - start) * m..offs[j + 1] + (b - start) * m]);
        }
        self.have = b;
        Ok(())
    }

    /// The snapshot, once every position's rows have been added.
    pub fn finish(self) -> Result<Snapshot<'c>, String> {
        if self.have != self.snap.tokens.len() {
            return Err(format!("the stored rows end at position {} of {}", self.have, self.snap.tokens.len()));
        }
        Ok(self.snap)
    }
}

/// A session's state at a token boundary (`GpuSession::snapshot`).
pub struct Snapshot<'c> {
    tokens: Vec<u32>,
    delta: Vec<Option<(Saved<'c>, Saved<'c>)>>,
    ple: Saved<'c>,
    kv: Vec<Option<SnapKv<'c>>>,
    nblocks: Vec<usize>,
    /// The draft layer's pending residual (and with the KV its K/V cells), when the session has one.
    mtp: Option<(Saved<'c>, bool, Option<(Saved<'c>, Saved<'c>)>)>,
    /// The next stage's snapshot, when the session has a peer.
    peer: Option<Box<Snapshot<'c>>>,
}

impl<'c> Snapshot<'c> {
    /// The second stage's part of a pair's snapshot (`GpuSession::snapshot` on a pair takes both).
    pub fn peer(&self) -> Option<&Snapshot<'c>> {
        self.peer.as_deref()
    }

    pub fn peer_mut(&mut self) -> Option<&mut Snapshot<'c>> {
        self.peer.as_deref_mut()
    }
}

struct SnapKv<'c> {
    k: Saved<'c>,
    v: Saved<'c>,
    raw: Saved<'c>,
    blocks: Saved<'c>,
    nblocks: usize,
    /// Positions per pooled block of this layer (0: unknown, a snapshot read from the old file format): what `disk_parts` needs to say which blocks a range of positions completes.
    ratio: usize,
}

/// The first bytes of a device buffer, kept on the device (fast, costs VRAM) or in host memory (costs a PCIe trip).
enum Saved<'c> {
    Dev(DeviceBuffer<'c>, usize),
    Host(Vec<u8>),
}

impl<'c> Saved<'c> {
    fn take(ctx: &'c Context, b: &DeviceBuffer<'c>, bytes: usize, host: bool) -> Result<Saved<'c>, String> {
        let e = |x: crate::driver::CudaError| x.to_string();
        if host {
            let mut v = Vec::new();
            v.try_reserve_exact(bytes)
                .map_err(|e| format!("host snapshot allocation of {:.1} MiB failed: {e}", bytes as f64 / 1_048_576.0))?;
            v.resize(bytes, 0);
            if bytes > 0 {
                b.download(&mut v).map_err(e)?;
            }
            Ok(Saved::Host(v))
        } else {
            let d = ctx.alloc(bytes.max(4)).map_err(e)?;
            d.copy_prefix_from(b, bytes).map_err(e)?;
            Ok(Saved::Dev(d, bytes))
        }
    }

    fn put(&self, b: &DeviceBuffer<'c>) -> Result<(), String> {
        let e = |x: crate::driver::CudaError| x.to_string();
        match self {
            Saved::Dev(d, n) => b.copy_prefix_from(d, *n).map_err(e),
            Saved::Host(v) if v.is_empty() => Ok(()),
            Saved::Host(v) => b.upload(v).map_err(e),
        }
    }

    fn len(&self) -> usize {
        match self {
            Saved::Dev(_, n) => *n,
            Saved::Host(v) => v.len(),
        }
    }
}

impl Snapshot<'_> {
    /// The tokens the snapshot was taken after.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The snapshot as bytes (a host snapshot only: `snapshot_to(_, true)`), for a file; `from_bytes` is the other way.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        fn put_u64(o: &mut Vec<u8>, v: usize) {
            o.extend_from_slice(&(v as u64).to_le_bytes());
        }
        fn put(o: &mut Vec<u8>, s: &Saved) -> Result<(), String> {
            let Saved::Host(v) = s else { return Err("a snapshot kept on the device cannot be written to a file".into()) };
            put_u64(o, v.len());
            o.extend_from_slice(v);
            Ok(())
        }
        if self.peer.is_some() {
            return Err("the snapshot of a pair of sessions is not written to a file yet".into());
        }
        let mut o = Vec::with_capacity(self.host_bytes() + (1 << 16));
        put_u64(&mut o, self.tokens.len());
        for t in &self.tokens {
            o.extend_from_slice(&t.to_le_bytes());
        }
        put_u64(&mut o, self.delta.len());
        for d in &self.delta {
            match d {
                Some((a, b)) => { o.push(1); put(&mut o, a)?; put(&mut o, b)?; }
                None => o.push(0),
            }
        }
        put(&mut o, &self.ple)?;
        put_u64(&mut o, self.kv.len());
        for k in &self.kv {
            match k {
                Some(k) => { o.push(1); put(&mut o, &k.k)?; put(&mut o, &k.v)?; put(&mut o, &k.raw)?; put(&mut o, &k.blocks)?; put_u64(&mut o, k.nblocks); }
                None => o.push(0),
            }
        }
        put_u64(&mut o, self.nblocks.len());
        for &n in &self.nblocks {
            put_u64(&mut o, n);
        }
        match &self.mtp {
            Some((a, flag, kv)) => {
                o.push(1);
                put(&mut o, a)?;
                o.push(*flag as u8);
                match kv {
                    Some((b, c)) => { o.push(1); put(&mut o, b)?; put(&mut o, c)?; }
                    None => o.push(0),
                }
            }
            None => o.push(0),
        }
        Ok(o)
    }

    pub fn from_bytes<'c>(b: &[u8]) -> Result<Snapshot<'c>, String> {
        struct R<'a> { b: &'a [u8], at: usize }
        impl R<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                if self.at + n > self.b.len() {
                    return Err("the snapshot file is cut short".into());
                }
                let s = &self.b[self.at..self.at + n];
                self.at += n;
                Ok(s)
            }
            fn u64(&mut self) -> Result<usize, String> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize)
            }
            fn u8(&mut self) -> Result<u8, String> {
                Ok(self.take(1)?[0])
            }
            fn saved<'c>(&mut self) -> Result<Saved<'c>, String> {
                let n = self.u64()?;
                Ok(Saved::Host(self.take(n)?.to_vec()))
            }
        }
        let mut r = R { b, at: 0 };
        let nt = r.u64()?;
        let tokens: Vec<u32> = r.take(nt * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let nd = r.u64()?;
        let mut delta = Vec::with_capacity(nd);
        for _ in 0..nd {
            delta.push(if r.u8()? == 1 { Some((r.saved()?, r.saved()?)) } else { None });
        }
        let ple = r.saved()?;
        let nk = r.u64()?;
        let mut kv = Vec::with_capacity(nk);
        for _ in 0..nk {
            kv.push(if r.u8()? == 1 {
                let (k, v, raw, blocks) = (r.saved()?, r.saved()?, r.saved()?, r.saved()?);
                Some(SnapKv { k, v, raw, blocks, nblocks: r.u64()?, ratio: 0 })
            } else {
                None
            });
        }
        let nn = r.u64()?;
        let mut nblocks = Vec::with_capacity(nn);
        for _ in 0..nn {
            nblocks.push(r.u64()?);
        }
        let mtp = if r.u8()? == 1 {
            let a = r.saved()?;
            let flag = r.u8()? == 1;
            let kv = if r.u8()? == 1 { Some((r.saved()?, r.saved()?)) } else { None };
            Some((a, flag, kv))
        } else {
            None
        };
        Ok(Snapshot { tokens, delta, ple, kv, nblocks, mtp, peer: None })
    }

    /// Bytes this snapshot holds in host memory (what a pool of them costs in RAM).
    pub fn host_bytes(&self) -> usize {
        let h = |s: &Saved| if let Saved::Host(v) = s { v.len() } else { 0 };
        let mut n = h(&self.ple);
        for d in self.delta.iter().flatten() {
            n += h(&d.0) + h(&d.1);
        }
        for k in self.kv.iter().flatten() {
            n += h(&k.k) + h(&k.v) + h(&k.raw) + h(&k.blocks);
        }
        if let Some(p) = &self.peer {
            n += p.host_bytes();
        }
        if let Some((a, _, kv)) = &self.mtp {
            n += h(a);
            if let Some((b, c)) = kv {
                n += h(b) + h(c);
            }
        }
        n
    }
}

/// An expert to read from the file into pinned memory and then copy to `dst`: into `RamTier`'s region at `off` when
/// `ring`, else into the staging buffer at `off`.
struct PendingRead {
    e: usize,
    ring: bool,
    off: usize,
    dst: [u64; 3],
}

/// Sizes and placement of the expert tiers below VRAM's dense weights.
/// What a stage's batched step returns (`GpuSession::step_batch_stage`).
pub enum StageOut {
    /// every token's residual streams, `streams x hidden` floats each, in order: the next stage's input
    Streams(Vec<f32>),
    /// the last stage: every row's logits
    Logits(Vec<Vec<f32>>),
}

/// A pair taken apart (`GpuSession::parts`): raw pointers to the first stage and to the second, each to be used by one thread at a time (a lock per stage), through the
/// stage-local calls only (`activate_slot`, `section_begin`, `stage_a_verify` / `stage_b_verify`, `snapshot_local` / `snapshot_again_local`, `rollback_replay_local`,
/// `dflash_draft` on the second): nothing the first stage's section does reaches the second stage's memory.  Calls that take the whole pair (`reset`, `snapshot`, `restore`,
/// prompts) need both locks.  The pair must outlive the parts.
pub struct PairParts<'c, 'm> {
    a: *mut GpuSession<'c, 'm>,
    b: *mut GpuSession<'c, 'm>,
}

// SAFETY: see the type's documentation; the pointers are used under the caller's per-stage locks.
unsafe impl Send for PairParts<'_, '_> {}
unsafe impl Sync for PairParts<'_, '_> {}

impl<'c, 'm> PairParts<'c, 'm> {
    /// SAFETY: the caller holds stage A's lock (no other thread is inside the first stage), and the pair is alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn a(&self) -> &mut GpuSession<'c, 'm> {
        unsafe { &mut *self.a }
    }

    /// SAFETY: the caller holds stage B's lock (no other thread is inside the second stage), and the pair is alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn b(&self) -> &mut GpuSession<'c, 'm> {
        unsafe { &mut *self.b }
    }
}

#[derive(Default, Clone)]
pub struct Tiers {
    /// The layers this session owns, `[lo, hi)`: `None` is all of them (a single session).  A session that owns part of the model keeps only those layers'
    /// weights, state and experts, takes the previous stage's residual streams instead of a token when `lo > 0` and hands its own on when `hi < n_layer`
    /// (`GpuSession::step_stage`; docs/PLAN_TWO_GPUS_2026-11-11.md, phase 1).  `output.weight` and the output hyper-connection are the last stage's.
    pub layers: Option<(usize, usize)>,
    /// The VRAM expert cache in bytes; `None`: the free VRAM less `VRAM_RESERVE`.
    pub vram_cache: Option<usize>,
    /// The pinned RAM tier in bytes (0: none).  Refused if it would leave less than the RAM floor (`pinned::ram_floor`, `--ram-floor-gib`) available.
    pub ram_bytes: usize,
    /// Size the RAM tier as `pinned::auto_tier_bytes()` says, measured when the session fills it - after the dense
    /// weights are loaded and uploaded, so the figure is what is really left (`ram_bytes` is then ignored).
    pub ram_auto: bool,
    /// Which experts the RAM tier holds, best first; `None`: `placement::uniform_order`.
    pub order: Option<Vec<(usize, usize)>>,
    /// Path to tuned MTP head directory (e.g. models/mtp-basalt-ft1).
    pub mtp_dir: Option<std::path::PathBuf>,
    /// `--dflash DIR`: the DFlash 2 drafter (models/dflash2).
    pub dflash_dir: Option<std::path::PathBuf>,
    /// A first stage (`layers` = `0..k`) whose second stage runs the drafter: keep the feature rows of the taps below `k` for it (`attach_peer` checks).
    pub df_taps: bool,
    /// `--dflash-min-p P`: a DFlash chain stops after a draft the selector gives less than P (default 0: all).
    pub dflash_min_p: f32,
    /// The drafter's matrices as Q8_0 (half the VRAM, ~220 more expert slots); `--dflash-bf16` keeps them BF16.
    pub dflash_q8: bool,
    /// Hybrid MoE: up to this many of a layer's misses that the RAM tier holds are computed on the CPU instead of
    /// copied to the GPU (0: off), on `cpu_threads` workers.
    pub cpu_experts: usize,
    pub cpu_threads: usize,
    /// Pre-gated prefetch: layer l+1's router applied to layer l's MoE input; its top `pregate` experts that the RAM
    /// tier holds and VRAM does not are copied up while layer l computes (0: off).
    pub pregate: usize,
    /// `--pin-margin N`: keep the placement's hottest experts pinned in VRAM (and out of the RAM tier), N evictable
    /// slots a layer; `None` (the default): every slot is LRU.  On real routing, LRU over a layer's slots hits more:
    /// 70.7% vs 56.6% with N = 12 (docs/STATUS.md, tools/cache_sim.py).
    pub pin_margin: Option<usize>,
    /// `--admit-after N`: a miss gets a VRAM slot only from its (N+1)th miss on; the first N are read through scratch
    /// slots (kept out of the cache, so a one-off expert does not push a useful one out).  0: every miss is admitted.
    pub admit_after: usize,
    /// `--tail-skip R` (inexact, off by default; Strata's STRATA_ROUTE_TAIL_SKIP): a routed expert that is not in VRAM
    /// and that every token of a step or verify pass routes only at rank >= R (0-based, of the top 10) is neither
    /// copied nor computed - its contribution is zero and the others keep their weights.  Changes answers.
    pub tail_skip: usize,
    /// `--verify-resident` (inexact; AcceptMoE, arXiv 2608.02989): in a speculative verify pass, the drafted positions
    /// (all but the first) use only the routed experts already in VRAM, so the pass copies about what one step does.
    pub verify_resident: bool,
    /// `--verify-rank R` (inexact, implies `--verify-resident`): the drafted positions keep their top R routed experts even
    /// when they are not in VRAM (copied as usual) and drop only the non-resident ones below that; 0 = `--verify-resident`.
    pub verify_rank: usize,
    /// `--tensor-prompt` (or `SHADOWZERO_TENSOR_PROMPT=1`): a prompt's Q6_K and IQ4_XS projections (16 or more inputs at once) run on the tensor cores with
    /// FP16 operands and FP32 accumulation (relative error ~3e-4 against the reference sums): inexact, so default mode only.
    pub tensor_prompt: bool,
    /// `--pipeline` (or `SHADOWZERO_PIPELINE=1`): a verify pass as two token groups, one group's expert phase running under the
    /// other group's mixer (session_pipeline.rs).  Same arithmetic per token.
    pub pipeline: bool,
    /// Conversation slots (`GpuSession::activate_slot`): how many conversations the session keeps at once, each with its own DeltaNet and attention state, drafter rings and
    /// graphs, sharing the weights and the expert cache.  0 and 1: one (the default; nothing changes).  Not with the MTP head.
    pub slots: usize,
    /// `--accept-moe` (inexact; AcceptMoE, arXiv 2608.02989, docs/SPECULATION.md): a verify pass routes its drafted positions
    /// through one block-wide eligible expert set (the anchor's top-k plus the experts the committed positions demand, sized
    /// by the demand's effective rank, non-resident members pruned lowest demand first); each token still takes k experts,
    /// re-picked among the eligible ones.  `--accept-beta B` (default 1.0; the paper uses 0.5) sharpens the commitment weights.
    pub accept_moe: bool,
    pub accept_beta: f64,
    /// `--accept-scale S` (default 1): the set holds S x the effective rank of the demand beyond the anchor; `--accept-budget F`
    /// (default 1): the pruning may displace F x the assignments forming the set already displaced.
    pub accept_scale: f64,
    pub accept_budget: f64,
    /// `--fuse N`: the kernel fusions to use (`SHADOWZERO_FUSE`'s bits; default none: measured 1.1% slower at 7, a tie at 0).
    pub fuse: Option<u8>,
    /// Long-EMA or raw routing vector loaded from `--placement` (`SHRC` / `SHRP`), used to seed online EMA adaptation.
    pub placement_ema: Option<Vec<f32>>,
    /// Override dual-timescale expert cache adaptation (`Some(true)` from `--expert-adapt`, `Some(false)` from `--no-expert-adapt` / `--exact`, `None` reads `SHADOWZERO_EXPERT_ADAPT=1`).
    pub adapt_experts: Option<bool>,
    /// KV cache quantization (`--kv-quant f32|q8|q8-turbo4|q8-turbo3|turbo4|turbo4-3|turbo3`). `None` uses `SHADOWZERO_KV_QUANT` / `tensor_prompt`.
    pub kv_quant: Option<KvFormat>,
}

impl Tiers {
    /// From command-line flags: `--expert-cache-gib G`, `--ram-tier-gib G|auto`, `--placement FILE` (SHRC), `--mtp DIR|off`.
    pub fn from_args(args: &[String]) -> Result<Tiers, String> {
        const GIB: f64 = (1u64 << 30) as f64;
        let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1));
        let gib = |f: &str| -> Result<Option<usize>, String> {
            flag(f).map(|v| v.parse::<f64>().map(|g| (g * GIB) as usize).map_err(|_| format!("{f}: not a number: {v}")))
                .transpose()
        };
        if let Some(v) = flag("--vram-reserve-mib") {
            let mib: usize = v.parse().map_err(|_| format!("--vram-reserve-mib: not a number: {v}"))?;
            VRAM_RESERVE_SET.store(mib << 20, std::sync::atomic::Ordering::Relaxed);
        }
        // the RAM black box: available RAM every second, and what held it when it ran low (rambox.rs; SHADOWZERO_RAM_BOX=0 turns it off)
        crate::rambox::start(crate::rambox::default_dir());
        crate::pinned::start_watchdog(); // gives pinned tier chunks back when available RAM falls under the floor (SHADOWZERO_RAM_WATCHDOG=0 off)
        crate::pinned::ram_map("the tier flags are read (the server has just started)");
        if let Some(g) = gib("--ram-floor-gib")? {
            crate::pinned::set_ram_floor(g as u64);
            if (g as u64) < crate::pinned::RAM_FLOOR {
                eprintln!("RAM floor: {:.1} GiB (default {:.0}): a pinned tier cannot be paged out, and this PC has frozen hard at 0.4 GiB free",
                          g as f64 / GIB, crate::pinned::RAM_FLOOR as f64 / GIB);
            }
        }
        let (order, placement_ema) = match flag("--placement") {
            Some(p) => {
                let loaded = RoutingCounts::load_any_order(std::path::Path::new(p)).map_err(|e| format!("--placement: {e}"))?;
                eprintln!(
                    "placement: {p}, {} tokens of routing ({})",
                    loaded.tokens,
                    if loaded.is_profile { "SHRP profile" } else { "SHRC" }
                );
                (Some(loaded.order), loaded.long_ema)
            }
            None => (None, None),
        };
        let adapt_experts = if args.iter().any(|a| a == "--no-expert-adapt") {
            Some(false)
        } else if args.iter().any(|a| a == "--expert-adapt") {
            Some(true)
        } else {
            None
        };
        let kv_quant = flag("--kv-quant").map(|v| KvFormat::parse(v)).transpose()?;
        let ram_auto = flag("--ram-tier-gib").map(String::as_str) == Some("auto");
        let ram_bytes = if ram_auto { 0 } else { gib("--ram-tier-gib")?.unwrap_or(0) };
        if (ram_auto || ram_bytes > 0) && order.is_none() {
            eprintln!("RAM tier: no --placement, so an arbitrary (uniform) choice of experts");
        }
        let mtp_dir = match flag("--mtp").map(String::as_str) {
            Some("off") => None,
            Some(p) => Some(std::path::PathBuf::from(p)),
            None => None,
        };
        let num = |f: &str, d: usize| -> Result<usize, String> {
            flag(f).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{f}: not a number: {v}")))
        };
        let dflash_dir = flag("--dflash").filter(|p| p.as_str() != "off").map(std::path::PathBuf::from);
        Ok(Tiers { layers: None, vram_cache: gib("--expert-cache-gib")?, ram_bytes, ram_auto, order, mtp_dir, dflash_dir, df_taps: false,
                   dflash_q8: !args.iter().any(|a| a == "--dflash-bf16"),
                   dflash_min_p: flag("--dflash-min-p").and_then(|v| v.parse().ok()).unwrap_or(0.0),
                   cpu_experts: num("--cpu-experts", 0)?, cpu_threads: num("--cpu-threads", 8)?,
                   pregate: num("--pregate", 0)?,
                   tail_skip: num("--tail-skip", 0)?,
                   verify_resident: args.iter().any(|a| a == "--verify-resident" || a == "--verify-rank"),
                   accept_moe: args.iter().any(|a| a == "--accept-moe"),
                   accept_beta: flag("--accept-beta").and_then(|v| v.parse().ok()).unwrap_or(1.0),
                   accept_scale: flag("--accept-scale").and_then(|v| v.parse().ok()).unwrap_or(1.0),
                   accept_budget: flag("--accept-budget").and_then(|v| v.parse().ok()).unwrap_or(1.0),
                   pipeline: args.iter().any(|a| a == "--pipeline") || std::env::var("SHADOWZERO_PIPELINE").is_ok_and(|v| v == "1"),
                   tensor_prompt: args.iter().any(|a| a == "--tensor-prompt") || std::env::var("SHADOWZERO_TENSOR_PROMPT").is_ok_and(|v| v == "1"),
                   verify_rank: flag("--verify-rank").and_then(|v| v.parse().ok()).unwrap_or(0),
                   fuse: flag("--fuse").and_then(|v| v.parse().ok()),
                   admit_after: num("--admit-after", 0)?,
                   slots: num("--slots", 1)?,
                   pin_margin: flag("--pin-margin").map(|v| v.parse().map_err(|_| format!("--pin-margin: not a number: {v}")))
                       .transpose()?,
                   placement_ema,
                   adapt_experts,
                   kv_quant })
    }
}

/// Routed experts in pinned RAM (stage 3's second tier): each expert's [gate | up | down] slices packed together at
/// their exact layer size, filled at the start from the placement order.  The cold tail slots form an exact-size
/// Clock-replaced promotion ring so any out-of-profile expert read from the file is retained in pinned RAM.
struct RamTier<'c> {
    region: Option<PinnedRegion<'c>>,
    at: HashMap<(usize, usize), usize>,
    ring_by_off: HashMap<usize, usize>,
    ring_offs: Vec<usize>,
    ring_sizes: Vec<usize>,
    ring_owner: Vec<Option<(usize, usize)>>,
    ring_ref: Vec<bool>,
    ring_hand: usize,
    /// The packed size of one expert of each layer (0 for a layer without experts): what `trim` needs to tell which experts lie wholly inside what is left.
    layer_size: Vec<usize>,
    /// Bytes given back to the OS under RAM pressure, and experts that went with them.
    trimmed_bytes: usize,
    trimmed_experts: usize,
    /// Offsets in use since the copies were last waited for (a copy from them in flight, or a file read into them
    /// pending): the Clock hand must not hand them out again, even when it wraps.  Cleared by `moe` per layer.
    claimed: std::collections::HashSet<usize>,
    /// Experts the kernels read in place (`SHADOWZERO_ZERO_COPY=1`).
    zc_reads: u64,
    /// Misses served from this tier, and from the file.
    served: u64,
    drive: u64,
    fill_secs: f64,
}

impl<'c> RamTier<'c> {
    fn fill(ctx: &'c Context, m: &Model, bytes: usize, order: Option<Vec<(usize, usize)>>,
            vram_pinned: &[(usize, usize, u64)], arena_ptr: u64) -> Result<RamTier<'c>, String> {
        let mut t = RamTier {
            region: None, at: HashMap::new(), ring_by_off: HashMap::new(), ring_offs: Vec::new(),
            ring_sizes: Vec::new(), ring_owner: Vec::new(), ring_ref: Vec::new(), ring_hand: 0,
            layer_size: Vec::new(), trimmed_bytes: 0, trimmed_experts: 0,
            claimed: Default::default(), zc_reads: 0, served: 0, drive: 0, fill_secs: 0.0,
        };
        if bytes == 0 {
            return Ok(t);
        }
        let c = &m.cfg;
        let order = order.unwrap_or_else(|| uniform_order(c.n_layer, c.n_expert));
        let names = |l: usize| ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].map(|r| format!("blk.{l}.{r}.weight"));
        let size = |l: usize| names(l).iter().map(|n| m.expert_bytes(n)).sum::<usize>().next_multiple_of(256);
        t.layer_size = (0..c.n_layer).map(|l| if c.is_moe(l) { size(l) } else { 0 }).collect();
        let pinned_set: std::collections::HashSet<(usize, usize)> = vram_pinned.iter().map(|&(l, e, _)| (l, e)).collect();
        let mut chosen = Vec::new();
        let mut total = 0usize;
        for &(l, e) in &order {
            // pairs from a placement file recorded for a wider model can name experts this model does not have
            if !c.is_moe(l) || e >= c.n_expert || pinned_set.contains(&(l, e)) {
                continue;
            }
            let s = size(l);
            total = PinnedRegion::fit(total, s, crate::pinned::CHUNK); // no expert across a chunk boundary: each chunk has its own device address and can be given back alone
            if total + s > bytes {
                break;
            }
            t.at.insert((l, e), total);
            chosen.push((l, e, total, s));
            total += s;
        }
        if chosen.is_empty() {
            return Ok(t);
        }
        let ring_count = (chosen.len() / 8).min(1536);
        let ring_start_idx = chosen.len().saturating_sub(ring_count);
        for &(l, e, off, s) in &chosen[ring_start_idx..] {
            let idx = t.ring_offs.len();
            t.ring_by_off.insert(off, idx);
            t.ring_offs.push(off);
            t.ring_sizes.push(s);
            t.ring_owner.push(Some((l, e)));
            t.ring_ref.push(false);
        }
        let t0 = std::time::Instant::now();
        // in 1 GiB chunks, so the watchdog can give the tail back (`trim`)
        let mut region = PinnedRegion::new_chunked(ctx, total, crate::pinned::CHUNK)?;
        let e_err = |x: crate::driver::CudaError| x.to_string();
        // First pass: if VRAM has exclusively pinned hot experts, stream them sequentially through `region` into VRAM.
        if !vram_pinned.is_empty() && arena_ptr != 0 {
            let mut v_chosen = Vec::with_capacity(vram_pinned.len());
            let mut v_off = 0usize;
            for &(l, ep, slot_off) in vram_pinned {
                let s = size(l);
                v_off = PinnedRegion::fit(v_off, s, crate::pinned::CHUNK);
                if v_off + s <= total {
                    v_chosen.push((l, ep, v_off, slot_off));
                    v_off += s;
                }
            }
            let mut v_reads = Vec::with_capacity(v_chosen.len() * 3);
            for &(l, ep, r_off, _) in &v_chosen {
                let mut o = r_off;
                for (part, n) in names(l).iter().enumerate() {
                    let nb = m.expert_bytes(n);
                    v_reads.push((l, part, ep, o, nb));
                    o += nb;
                }
            }
            v_reads.sort_unstable_by_key(|&(l, part, ep, _, _)| (l, part, ep));
            for (l, part, ep, o, nb) in v_reads {
                m.expert_into(&names(l)[part], ep, region.slice_mut(o, nb));
            }
            ctx.bind().map_err(e_err)?;
            for (l, _ep, r_off, slot_off) in v_chosen {
                let tot: usize = names(l).iter().map(|n| m.expert_bytes(n)).sum();
                let s = region.slice(r_off, tot);
                let r = unsafe {
                    (ctx.api.cuMemcpyHtoDAsync)(arena_ptr + slot_off, s.as_ptr() as *const std::ffi::c_void,
                                                tot, std::ptr::null_mut())
                };
                assert_eq!(r, 0, "cuMemcpyHtoDAsync vram_pinned failed ({r})");
            }
            ctx.synchronize().map_err(e_err)?;
        }
        // Sort the reads by (layer, tensor, expert) so file I/O is strictly sequential regardless of placement order.
        let mut reads: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(chosen.len() * 3);
        for (l, e, off, _) in chosen {
            let mut o = off;
            for (part, n) in names(l).iter().enumerate() {
                let n_bytes = m.expert_bytes(n);
                reads.push((l, part, e, o, n_bytes));
                o += n_bytes;
            }
        }
        reads.sort_unstable_by_key(|&(l, part, e, _, _)| (l, part, e));
        let mut since_check = 0usize;
        for (l, part, e, o, n_bytes) in reads {
            let n = &names(l)[part];
            m.expert_into(n, e, region.slice_mut(o, n_bytes));
            since_check += n_bytes;
            if since_check >= 256 << 20 {
                region.check_floor()?; // the file cache and everything else move while we fill
                since_check = 0;
            }
        }
        region.check_floor()?;
        t.fill_secs = t0.elapsed().as_secs_f64();
        t.region = Some(region);
        Ok(t)
    }

    /// Gives back at least `want` bytes of the tier's tail (whole chunks; `ctx` waited for first): drops every expert that is not wholly inside what is left, and the
    /// tail slots of the promotion ring.  Returns (bytes released, experts dropped).
    fn trim(&mut self, ctx: &Context, want: usize) -> (usize, usize) {
        let Some(region) = self.region.as_mut() else { return (0, 0) };
        if let Err(err) = ctx.synchronize() {
            eprintln!("RAM tier trim: waiting for the GPU failed ({err}): not trimming");
            return (0, 0);
        }
        let freed = region.shrink_by(want);
        let new_len = region.len();
        let before = self.at.len();
        let layer_size = &self.layer_size;
        self.at.retain(|&(l, _), &mut off| off + layer_size.get(l).copied().unwrap_or(usize::MAX) <= new_len);
        let keep = self.ring_offs.iter().zip(&self.ring_sizes).take_while(|&(&o, &s)| o + s <= new_len).count();
        self.ring_offs.truncate(keep);
        self.ring_sizes.truncate(keep);
        self.ring_owner.truncate(keep);
        self.ring_ref.truncate(keep);
        self.ring_by_off.retain(|&off, _| off < new_len);
        self.ring_hand = if keep == 0 { 0 } else { self.ring_hand % keep };
        self.claimed.retain(|&off| off < new_len);
        let dropped = before - self.at.len();
        self.trimmed_bytes += freed;
        self.trimmed_experts += dropped;
        (freed, dropped)
    }

    /// Picks a Clock victim slot in the tail promotion ring whose byte size matches `req_size`, evicting its old owner.
    fn promote_slot(&mut self, key: (usize, usize), req_size: usize) -> Option<usize> {
        let len = self.ring_offs.len();
        if len == 0 {
            return None;
        }
        for _ in 0..(2 * len) {
            let h = self.ring_hand;
            self.ring_hand = (h + 1) % len;
            if self.ring_sizes[h] != req_size || self.claimed.contains(&self.ring_offs[h]) {
                continue;
            }
            if self.ring_ref[h] {
                self.ring_ref[h] = false;
                continue;
            }
            if let Some(old) = self.ring_owner[h].take() {
                self.at.remove(&old);
            }
            let off = self.ring_offs[h];
            self.claimed.insert(off);
            self.ring_owner[h] = Some(key);
            self.ring_ref[h] = true;
            self.at.insert(key, off);
            return Some(off);
        }
        None
    }
}

/// VRAM left free for everything else when the expert cache sizes itself (the desktop, the driver, other programs).
// 96 MiB: the display runs off the integrated GPU here, so the RTX card's VRAM is ShadowZero's alone (384 MiB left 288 MiB, ~147 expert slots, unused:
// +4.5% decode, 52.26 against 50.01 tok/s, 3 runs; 16 MiB tied with 96).  `--vram-reserve-mib` raises it for a card that also drives the display.
pub const VRAM_RESERVE: usize = 96 << 20;
/// `--vram-reserve-mib`: the VRAM left unused by the expert cache, in bytes (`usize::MAX`: `VRAM_RESERVE`).
static VRAM_RESERVE_SET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
fn vram_reserve() -> usize {
    match VRAM_RESERVE_SET.load(std::sync::atomic::Ordering::Relaxed) {
        usize::MAX => VRAM_RESERVE,
        b => b,
    }
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Rows a block of a matvec_cols kernel covers (8 warps): the reference-order kernels take one row a warp below
/// COLS_REF_SPLIT (2048) rows (matvec.cu), the others COLS_ROWS (4).
fn cols_rows_per_block(entry: &str, rows: usize) -> u32 {
    let reference = entry.starts_with("matvec_cols_ref") || entry.starts_with("hc_down_inject_cols");
    if reference && rows < 2048 { 8 } else if reference { 32 } else { COLS_PLAIN_ROWS }
}

/// Rows a block of the plain `matvec_cols_*` kernels (and `matvec_cols_multi`) covers: 8 warps x `COLS_PLAIN` (matvec.cu) rows (tests/matvec.rs assumes 8).
const COLS_PLAIN_ROWS: u32 = 8; // 8 warps x 1 row each (matvec.cu; tests/matvec.rs assumes 8)

/// Widths of the device planner's group classes (`plan_fill_w`, docs/STATUS.md 60): an expert's tokens fill groups of 64 and one group of the narrowest width that holds the rest.
const BUCKET_W: [usize; 3] = [16, 32, 64];

/// Where the width-class planner puts its tables in `bb.gtab` for m rows: per phase and class the matrix addresses (gate, up, down: `caps[class]` groups of 8 bytes each), then
/// the records (1 + 2 W words a group), then the routing weights and the per-token expert counts.  `lay_words` is what `plan_fill_w` reads of it.
struct BucketLayout {
    caps: [usize; 3],
    aoff: [[usize; 3]; 2],
    roff: [[usize; 3]; 2],
    weights: usize,
    counts: usize,
    total: usize,
}

/// Whether the CPU expert path (`--cpu-experts`) can compute a layer: its three matrices' quant types have a CPU decoder (`cpu_expert::layout`).
/// The IQ2_XXS / IQ2_XS layers of the Swift IQ3_XXS file do not (STATUS 128): those layers go to the GPU as without the flag, instead of panicking in a CPU worker.
fn cpu_expert_types_ok(infos: &[TensorInfo]) -> bool {
    infos.iter().take(3).all(|t| shadowzero_model::cpu_expert::layout(&t.ty.name()).is_some())
}

fn bucket_layout(m: usize, k: usize, ne: usize) -> BucketLayout {
    // at most one remainder group an expert in each class, and the full groups of 64 are at most m * k / 64 in all
    let caps = [ne, ne, ne + (m * k) / 64];
    let mut off = 0usize;
    let mut aoff = [[0usize; 3]; 2];
    for a in aoff.iter_mut() {
        for (cl, o) in a.iter_mut().enumerate() {
            *o = off;
            off += 3 * caps[cl] * 8;
        }
    }
    let mut roff = [[0usize; 3]; 2];
    for r in roff.iter_mut() {
        for (cl, o) in r.iter_mut().enumerate() {
            *o = off;
            off += 3 * caps[cl] * (1 + 2 * BUCKET_W[cl]) * 4;
        }
    }
    let weights = off;
    off += m * k * 4;
    let counts = off;
    off += m * 4;
    BucketLayout { caps, aoff, roff, weights, counts, total: off }
}

impl BucketLayout {
    fn lay_words(&self) -> Vec<u8> {
        let mut w: Vec<u32> = self.caps.iter().map(|&x| x as u32).collect();
        w.extend(self.aoff.iter().flatten().map(|&x| x as u32));
        w.extend(self.roff.iter().flatten().map(|&x| x as u32));
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

struct MoeLayerMeta {
    names: [String; 3],
    infos: [TensorInfo; 3],
    sizes: [usize; 3],
}

#[derive(Default)]
struct MoeScratch {
    logits_flat: Vec<f32>,
    tops: Vec<Vec<(usize, f64)>>,
    set: Vec<usize>,
    copying: Vec<(usize, u64)>,
    extra: Vec<(usize, u64)>,
    plan_bytes: Vec<u8>,
    e_slot: Vec<usize>,
    e_users: Vec<Vec<(usize, usize)>>,
    groups: [Vec<(usize, usize, usize, usize)>; 2],
}

/// `moe_batch`'s grouped routed experts for tokens start..end, as one upload: per phase (0: experts resident before
/// this group's copies, 1: the ones being copied) the groups - an expert and up to 8 of its tokens - as matrix
/// addresses [gate.., up.., down..] and 17-u32 records [gate.., up.., down..] (count, input rows, output rows), then
/// each token's routing weights.  Pair (token j, rank i) is row j * k + i of eg's gate half, of eg's up half (`up`
/// rows on), of act and of eo; gate and up read token j's row of u, down reads the pair's row of act.
struct GroupedPlan {
    bytes: Vec<u8>,
    /// per phase: (groups, byte offset of its matrix addresses, byte offset of its records)
    phase: [(usize, u64, u64); 2],
    /// byte offset of the routing weights (k f32 per token, from token 0)
    weights: u64,
    /// byte offset of each token's expert count (u32, from token 0)
    counts: u64,
    /// tokens a group holds (8: `matvec_grouped_*`; 32: `mma_grouped_*`)
    chunk_n: usize,
    /// the most tokens any group of this plan holds (a verify pass's groups are mostly 1-2: the EXL3 8-token kernel is made for 2, 4 and 8)
    max_group: usize,
}

#[allow(clippy::too_many_arguments)]
fn grouped_plan_into(
    tops: &[Vec<(usize, f64)>], start: usize, end: usize, set: &[usize], ne: usize, k: usize, up: usize,
    addr: impl Fn(usize) -> u64, copied: impl Fn(usize) -> bool, part: [u64; 3], chunk_n: usize, sc: &mut MoeScratch,
) -> GroupedPlan {
    let slot_len = ne.max(set.iter().copied().max().map_or(0, |e| e + 1));
    if sc.e_slot.len() < slot_len {
        sc.e_slot.resize(slot_len, usize::MAX);
    }
    if sc.e_users.len() < set.len() {
        sc.e_users.resize_with(set.len(), Vec::new);
    }
    for (idx, &e) in set.iter().enumerate() {
        sc.e_slot[e] = idx;
        sc.e_users[idx].clear();
    }
    for j in start..end {
        for (i, &(x, _)) in tops[j].iter().enumerate() {
            if let Some(&idx) = sc.e_slot.get(x).filter(|&&s| s != usize::MAX) {
                let u = &mut sc.e_users[idx];
                if u.last().is_none_or(|l| l.0 != j) {
                    u.push((j, i));
                }
            }
        }
    }
    sc.groups[0].clear();
    sc.groups[1].clear();
    let mut max_group = 0usize;
    for (idx, &e) in set.iter().enumerate() {
        let len = sc.e_users[idx].len();
        let ph = copied(e) as usize;
        for off in (0..len).step_by(chunk_n) {
            let cnt = chunk_n.min(len - off);
            max_group = max_group.max(cnt);
            sc.groups[ph].push((e, idx, off, cnt));
        }
    }
    for &e in set {
        sc.e_slot[e] = usize::MAX;
    }

    let rec_words = 1 + 2 * chunk_n;
    let total_groups = sc.groups[0].len() + sc.groups[1].len();
    let est_bytes = total_groups * 3 * (8 + 4 * rec_words) + end * (k + 1) * 4;
    let bytes = &mut sc.plan_bytes;
    bytes.clear();
    if bytes.capacity() < est_bytes {
        bytes.reserve(est_bytes - bytes.capacity());
    }
    let mut spans = [(0usize, 0usize, 0usize); 2];
    for ph in 0..2 {
        spans[ph].0 = sc.groups[ph].len();
        spans[ph].1 = bytes.len();
        for &p in &part {
            for &(e, _, _, _) in &sc.groups[ph] {
                bytes.extend_from_slice(&(addr(e) + p).to_le_bytes());
            }
        }
    }
    let rec_at = bytes.len();
    let mut rec_words_written = 0usize;
    for ph in 0..2 {
        spans[ph].2 = rec_at + rec_words_written * 4;
        for pi in 0..3usize {
            for &(_, idx, off, cnt) in &sc.groups[ph] {
                let base = bytes.len();
                bytes.resize(base + rec_words * 4, 0);
                bytes[base..base + 4].copy_from_slice(&(cnt as u32).to_le_bytes());
                let users = &sc.e_users[idx][off..off + cnt];
                for (u, &(j, i)) in users.iter().enumerate() {
                    let pair = (j * k + i) as u32;
                    let (a, b) = match pi {
                        0 => (j as u32, pair),
                        1 => (j as u32, up as u32 + pair),
                        _ => (pair, pair),
                    };
                    let a_off = base + (1 + u) * 4;
                    let b_off = base + (1 + chunk_n + u) * 4;
                    bytes[a_off..a_off + 4].copy_from_slice(&a.to_le_bytes());
                    bytes[b_off..b_off + 4].copy_from_slice(&b.to_le_bytes());
                }
                rec_words_written += rec_words;
            }
        }
    }
    let weights = bytes.len() as u64;
    for top in tops.iter().take(end) {
        for i in 0..k {
            let w = top.get(i).map_or(0.0, |&(_, w)| w as f32);
            bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    let counts = bytes.len() as u64;
    for top in tops.iter().take(end) {
        bytes.extend_from_slice(&(top.len() as u32).to_le_bytes());
    }
    let phase = spans.map(|(n, a, r)| (n, a as u64, r as u64));
    GroupedPlan { bytes: Vec::new(), phase, weights, counts, chunk_n, max_group }
}

#[allow(clippy::too_many_arguments)]
/// The sub-chunks of a prompt pass of `m` rows over temporaries of `rows` rows, as (first row, rows), and the first one's length (the residual streams' storage starts
/// `rows - first` rows into part 0, so every sub-chunk lies inside one part).  The first sub-chunk takes the remainder, so the rest are full ones - except that a remainder of
/// `MAX_VERIFY` rows or fewer would make a first sub-chunk that runs the small-batch MoE path, which stages no experts, while the sub-chunks after it (`sub_fast`) take
/// the layer's experts to be staged already: they read whatever the stage buffers held (stale weights: a silently wrong answer; uninitialized ones: NaN, or an illegal
/// address in the fused path - docs/STATUS.md 111).  Such a remainder is given `MAX_VERIFY + 8` more rows, taken from the last sub-chunk.
fn prompt_subchunks(m: usize, rows: usize) -> (Vec<(usize, usize)>, usize) {
    let r = m % rows;
    let first = if r > 0 && r <= MAX_VERIFY && m > rows { r + MAX_VERIFY + 8 } else { r };
    let mut v = vec![];
    if first > 0 {
        v.push((0, first));
    }
    v.extend((first..m).step_by(rows).map(|s0| (s0, rows.min(m - s0))));
    (v, first)
}

/// `route` (or `route_biased`) for every token's logits, spread over the CPU's threads when there are many (a long prompt's pass: 4,000+ tokens x 512 f64 exponentials
/// was ~27 ms of one thread a layer with the GPU idle); each token is routed by the same code on one thread, so the result is bit for bit the sequential one.
fn route_all(logits: &[Vec<f32>], k: usize, bias: Option<(&HashMap<(usize, usize), usize>, usize, f32)>) -> Vec<Vec<(usize, f64)>> {
    let one = |lg: &Vec<f32>| match bias {
        Some((map, l, b)) => route_biased(lg, &|e| if map.contains_key(&(l, e)) { b } else { 0.0 }, k),
        None => route(lg, k),
    };
    if logits.len() < 256 {
        return logits.iter().map(one).collect();
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let chunk = logits.len().div_ceil(threads);
    let mut out: Vec<Vec<(usize, f64)>> = vec![vec![]; logits.len()];
    std::thread::scope(|s| {
        for (lc, oc) in logits.chunks(chunk).zip(out.chunks_mut(chunk)) {
            let one = &one;
            s.spawn(move || {
                for (lg, o) in lc.iter().zip(oc.iter_mut()) {
                    *o = one(lg);
                }
            });
        }
    });
    out
}

/// `SHADOWZERO_HEAPCHECK=1` (debugging a heap-corruption crash): validates the process heap and reports the first `what` after which it is corrupt.
#[cfg(windows)]
fn heap_check(what: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static BAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static VERBOSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("SHADOWZERO_HEAPCHECK").is_ok_and(|v| v == "1" || v == "2")) || BAD.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if *VERBOSE.get_or_init(|| std::env::var("SHADOWZERO_HEAPCHECK").is_ok_and(|v| v == "2")) {
        eprintln!("HEAPCHECK ok before: {what}");
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcessHeap() -> *mut std::ffi::c_void;
        fn HeapValidate(heap: *mut std::ffi::c_void, flags: u32, mem: *const std::ffi::c_void) -> i32;
    }
    // SAFETY: plain Win32 calls on the process heap.
    if unsafe { HeapValidate(GetProcessHeap(), 0, std::ptr::null()) } == 0 {
        BAD.store(true, std::sync::atomic::Ordering::Relaxed);
        eprintln!("HEAPCHECK: the process heap is CORRUPT after: {what}");
    }
}
#[cfg(not(windows))]
fn heap_check(_what: &str) {}

fn grouped_plan(tops: &[Vec<(usize, f64)>], start: usize, end: usize, set: &[usize], k: usize, up: usize,
                addr: impl Fn(usize) -> u64, copied: impl Fn(usize) -> bool, part: [u64; 3], chunk_n: usize) -> GroupedPlan {
    // (expert, [(token, rank)]) per phase, at most `chunk_n` (8, or 32 for the tensor-core kernels) tokens a group
    let mut groups: [Vec<(usize, Vec<(usize, usize)>)>; 2] = [vec![], vec![]];
    // each expert's (token, rank) pairs in token order, from one walk over the tokens (it was a search of every token for every expert)
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![vec![]; set.iter().copied().max().map_or(0, |e| e + 1)];
    for j in start..end {
        for (i, &(x, _)) in tops[j].iter().enumerate() {
            if let Some(u) = by_expert.get_mut(x) {
                // the first rank an expert has in a token's list (a list names an expert once)
                if u.last().is_none_or(|l| l.0 != j) {
                    u.push((j, i));
                }
            }
        }
    }
    for &e in set {
        let users = &by_expert[e];
        for chunk in users.chunks(chunk_n) {
            groups[copied(e) as usize].push((e, chunk.to_vec()));
        }
    }
    let mut addrs: Vec<u8> = vec![];
    let mut recs: Vec<u32> = vec![];
    let mut spans = [(0usize, 0usize, 0usize); 2];
    for (ph, gs) in groups.iter().enumerate() {
        spans[ph] = (gs.len(), addrs.len(), recs.len());
        for (pi, p) in part.iter().enumerate() {
            for (e, users) in gs {
                addrs.extend_from_slice(&(addr(*e) + p).to_le_bytes());
                let mut r = vec![0u32; 1 + 2 * chunk_n];
                r[0] = users.len() as u32;
                for (u, &(j, i)) in users.iter().enumerate() {
                    let pair = (j * k + i) as u32;
                    (r[1 + u], r[1 + chunk_n + u]) = match pi {
                        0 => (j as u32, pair),
                        1 => (j as u32, up as u32 + pair),
                        _ => (pair, pair),
                    };
                }
                recs.extend_from_slice(&r);
            }
        }
    }
    let rec_at = addrs.len();
    let mut bytes = addrs;
    bytes.extend(recs.iter().flat_map(|r| r.to_le_bytes()));
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    let weights = bytes.len() as u64;
    for top in tops.iter().take(end) {
        for i in 0..k {
            let w = top.get(i).map_or(0.0, |&(_, w)| w as f32);
            bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    let counts = bytes.len() as u64;
    for top in tops.iter().take(end) {
        bytes.extend_from_slice(&(top.len() as u32).to_le_bytes());
    }
    let phase = spans.map(|(n, a, r)| (n, a as u64, (rec_at + 4 * r) as u64));
    let max_group = groups.iter().flatten().map(|g| g.1.len()).max().unwrap_or(0);
    GroupedPlan { bytes, phase, weights, counts, chunk_n, max_group }
}

/// Row j of a [rows][stride] f32 buffer.
fn row(b: &DeviceBuffer, stride: usize, j: usize) -> u64 {
    b.ptr + (j * stride * 4) as u64
}

fn is_small(name: &str) -> bool {
    name.contains("norm") || name.ends_with(".ssm_a") || name.ends_with(".ssm_dt.bias")
        || name.ends_with("conv1d.weight") || name.ends_with(".attn_sinks.weight")
}

impl<'c, 'm> GpuSession<'c, 'm> {
    /// Uploads the dense weights and allocates every state for sequences of up to `cap` positions; the expert cache
    /// takes the VRAM left over, less `VRAM_RESERVE`.
    pub fn new(ctx: &'c Context, m: &'m Model, cap: usize) -> Result<GpuSession<'c, 'm>, String> {
        Self::with_cache(ctx, m, cap, None)
    }

    /// As `new`, with the expert cache's size in bytes (`Some(0)`: no cache, every expert uploaded per use).
    pub fn with_cache(ctx: &'c Context, m: &'m Model, cap: usize, cache_bytes: Option<usize>)
                      -> Result<GpuSession<'c, 'm>, String> {
        Self::with_tiers(ctx, m, cap, Tiers { vram_cache: cache_bytes, ..Tiers::default() })
    }

    /// As `new`, with every tier's size and the RAM tier's placement.
    pub fn with_tiers(ctx: &'c Context, m: &'m Model, cap: usize, tiers: Tiers)
                      -> Result<GpuSession<'c, 'm>, String> {
        let cache_bytes = tiers.vram_cache;
        let c = &m.cfg;
        let layers = tiers.layers.unwrap_or((0, c.n_layer));
        if layers.0 >= layers.1 || layers.1 > c.n_layer {
            return Err(format!("the layer range {}..{} is not inside 0..{}", layers.0, layers.1, c.n_layer));
        }
        let (schedule, n_slots, slot_phys) = build_schedule(layers.0, layers.1, c.n_layer);
        let in_stage = |l: usize| l >= layers.0 && l < layers.1;
        // the drafter runs on the last stage (it uses the head); a first stage only keeps the taps' features for it (`df_taps`); the MTP head is not split
        if tiers.layers.is_some() && (tiers.mtp_dir.is_some() || (tiers.dflash_dir.is_some() && layers.1 < c.n_layer)) {
            return Err("a session with a layer range has no MTP head, and its drafter only on the last stage (docs/PLAN_TWO_GPUS_2026-11-11.md, phase 3)".into());
        }
        if tiers.df_taps && !(layers.0 == 0 && layers.1 < c.n_layer) {
            return Err("df_taps is for a first stage that is not the last".into());
        }
        let e = |x: crate::driver::CudaError| x.to_string();
        let vmap = std::env::var("SHADOWZERO_VRAM_MAP").is_ok();
        let rmap = std::env::var("SHADOWZERO_RAM_MAP").is_ok();
        let vm = |s: &str| {
            if rmap {
                crate::pinned::ram_map(s);
            }
            if vmap {
                eprintln!("vram map: {s}: {} MiB free", ctx.mem_info().map_or(0, |x| x.0 >> 20));
            }
        };
        vm("start");
        let mvp = Program::load(ctx, file("matvec.cu").ok_or("matvec.cu")?)?;
        let ex3 = if m.g.tensors.iter().any(|t| t.ty.exl3().is_some()) { Some(Program::load(ctx, file("exl3.cu").ok_or("exl3.cu")?)?) } else { None };
        let exl3_rot = if ex3.is_some() {
            let maxc = m.g.tensors.iter().filter(|t| t.ty.exl3().is_some() && !t.name.contains("_exps")).map(|t| t.dims[0] as usize).max().unwrap_or(0);
            Some((ctx.alloc(EXL3_ROT_ROWS * maxc * 2).map_err(|e| format!("EXL3 rotation scratch: {e}"))?, maxc))
        } else {
            None
        };
        let fw = Program::load(ctx, file("forward.cu").ok_or("forward.cu")?)?;
        let hc_q8 = hc_q8_enabled(c.hidden * c.streams, c.hc_rank, tiers.tensor_prompt);
        let mut hc_q8_ok = hc_q8;
        let mut w = HashMap::new();
        let mut v = HashMap::new();
        let mut resident_bytes = 0;
        let mut names: Vec<&str> = m.dense_names().collect();
        names.sort_unstable();
        for name in names {
            if name == "token_embd.weight" || name.ends_with(".scale") {
                continue; // the embedding row is dequantized on the host; .scale scalars/vectors stay on the host
            }
            // a stage keeps its own layers' weights; what is outside the layers (the head, the output hyper-connection) is the last stage's
            match name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()) {
                Some(l) if !in_stage(l) => continue,
                None if layers.1 != c.n_layer => continue,
                _ => {}
            }
            let bytes: std::borrow::Cow<'_, [u8]> = if hc_q8 && is_hc_weight(name) {
                let t = m.g.tensor(name).ok_or_else(|| format!("missing tensor meta for {name}"))?;
                let cols = t.dims[0] as usize;
                let rows = t.dims[1] as usize;
                if t.ty.name() == "BF16" && cols % 32 == 0 && m.scale(name) == 1.0 {
                    let raw = m.read_dense(name)?;
                    std::borrow::Cow::Owned(quantize_bf16_hc8(&raw, rows, cols))
                } else {
                    hc_q8_ok = false;
                    m.read_dense(name)?
                }
            } else {
                m.read_dense(name)? // from the RAM copy when the model keeps one, else read from the file now and dropped after the upload
            };
            let buf = ctx.alloc(bytes.len()).map_err(e)?;
            buf.upload(&bytes).map_err(e)?;
            resident_bytes += bytes.len();
            w.insert(name.to_string(), buf);
            if is_small(name) {
                let f = f32s(&m.vec(name));
                let sb = ctx.alloc(f.len()).map_err(e)?;
                sb.upload(&f).map_err(e)?;
                v.insert(name.to_string(), sb);
            }
        }
        vm("dense weights on the GPU");
        let (h, cs) = (c.hidden, c.streams);
        let ch = cs * h;
        let kd = c.ssm_k_heads * c.ssm_head_dim;
        let vd = c.ssm_v_heads * c.ssm_head_dim;
        let qd = c.n_head * c.head_dim;
        let kvd = c.n_kv_head * c.head_dim;
        let id = c.idx_dim;
        let ratio = c.compress.iter().copied().filter(|&r| r > 0).max().unwrap_or(1);
        let max_expert = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
            .iter()
            .flat_map(|r| (0..c.n_layer).map(move |l| format!("blk.{l}.{r}.weight")))
            .filter_map(|n| m.g.tensor(&n).map(|t| (t.nbytes() / t.dims[2]) as usize))
            .max()
            .unwrap_or(0);
        let a = |n: usize| ctx.alloc(n.max(1) * 4).map_err(e);
        let k = c.n_expert_used;
        let max_ff = ((k + 2) * c.expert_ff).max(c.dense_ff).max(c.shared_ff);
        let scratch_exp = if cache_bytes == Some(0) { (k * max_expert).max(4) } else { 4 };
        let mut b = Bufs {
            r: a(ch)?, rn: a(ch)?, down: a(c.hc_rank)?, up: a(ch)?, u: a(h)?, g: a(cs)?, y: a(h)?, e: a(h)?,
            qkv: a(2 * kd + vd)?, x: a(2 * kd + vd)?, z: a(vd)?, beta: a(c.ssm_v_heads)?, alpha: a(c.ssm_v_heads)?,
            o: a(vd)?,
            qg: a(2 * qd)?, q: a(qd)?, gate: a(qd)?, kk: a(kvd)?, iq: a(c.idx_heads * id)?,
            iqn: a(c.idx_heads * id)?, ao: a(qd)?, scores: a(cap / ratio + 1)?,
            toks: a(c.idx_budget + ratio)?, scratch: ctx.alloc(c.n_head * cap * 8).map_err(e)?,
            // the routed experts' intermediates, one row per routed expert (eg holds 2*max_ff when gate+up batch together)
            rl: a(c.n_expert)?, eg: a(2 * max_ff)?, eu: a(max_ff)?, act: a(max_ff)?,
            eo: a((k + 1).max(1) * h)?, sgl: a(1)?, wg: ctx.alloc(scratch_exp).map_err(e)?, wu: ctx.alloc(scratch_exp).map_err(e)?,
            wd: ctx.alloc(scratch_exp).map_err(e)?, tab: ctx.alloc((k + 2).max(1) * (3 * 8 + 4 * 4)).map_err(e)?,
            pe: a(h)?, key: a(ch)?, keyn: a(ch)?, val: a(h)?, qry: a(ch)?, gv: a(ch)?, gvn: a(ch)?,
            logits: a(c.vocab)?,
        };
        let fixed = FixedBufs {
            att: ctx.alloc(ATT_ROWS * c.n_head * cap * 8).map_err(e)?,
            sel_iqn: a(sel_rows() * c.idx_heads * id)?,
            sel_scores: a(sel_rows() * (cap / c.compress.iter().copied().filter(|&r| r > 0).min().unwrap_or(1) + 1))?,
            sel_toks: a(sel_rows() * (c.idx_budget + ratio + MAX_VERIFY) + sel_rows())?,
            logits: a(COLS_MAX * c.vocab)?,
        };
        ALIAS_ROWS.store(if tiers.pipeline { 0 } else { match std::env::var("SHADOWZERO_ALIAS_ROWS").as_deref() { Ok("sets") => 1, Ok("up") => 2, Ok("0") | Ok("off") => 0, _ => 3 } }, std::sync::atomic::Ordering::Relaxed);
        let bb = make_bb(c, MAX_BATCH, &mut |n| a(n), fixed)?;
        let make_replay = || -> Result<Replay<'c>, String> {
            Ok(Replay {
                qkv: a(n_slots * MAX_VERIFY * (2 * kd + vd))?, ba: a(n_slots * MAX_VERIFY * 2 * c.ssm_v_heads)?,
                ple: a(MAX_VERIFY * ch)?, pass: None, on: std::cell::Cell::new(false), df_ok: std::cell::Cell::new(false),
            })
        };
        let replay = make_replay()?;
        let dscr = a(BIG_BATCH.div_ceil(64) * c.ssm_v_heads * 8448)?;
        let mmq = if tiers.tensor_prompt { crate::mmq::Mmq::load() } else { None };
        let fused = if tiers.tensor_prompt { crate::fused::Fused::load() } else { None };
        // the largest input a projection takes is the attention output's (n_head * head_dim) or the SSM output's, for the rows of a sub-chunk
        let mmq_y = a(mmq.as_ref().map_or(1, |q| q.y_bytes((c.n_head * c.head_dim).max(c.ssm_v_heads * c.ssm_head_dim).max(c.hidden), sub_rows_cap().max(MAX_BATCH)).div_ceil(4)))?;
        let (mut dp_tidx, mut dp_cnt, mut dp_gstart, mut dp_copied, mut dp_eaddr, mut dp_lay) = (a(BIG_BATCH_MAX * 16)?, a(1024)?, a(3072)?, a(256)?, a(6144)?, a(32)?);
        dp_copied.zero().map_err(e)?;
        let _ = (&mut dp_tidx, &mut dp_cnt, &mut dp_gstart, &mut dp_eaddr, &mut dp_lay);
        let kv_ram = kv_ram_for(layers, c.n_layer);
        // a K/V in RAM is not VRAM to lend: the prompt borrows from the expert cache instead (as with `SHADOWZERO_KV_LEND=0`)
        let kv_lend = !kv_ram && !std::env::var("SHADOWZERO_KV_LEND").is_ok_and(|v| v == "0");
        let kv_fmt = kv_format_enabled(c.head_dim, tiers.tensor_prompt, tiers.kv_quant);
        let (k_row_bytes, v_row_bytes) = kv_fmt.row_bytes(c.n_kv_head, c.head_dim);
        let kv_extra_reg: Option<crate::kvvmm::VmmRegion<'c>> = None; // made at the first lend, when the slot size is known
        // one conversation's layers' state; made once, and once more for every further conversation slot
        let conv_alloc = || -> Result<ConvAlloc<'c>, String> {
        let mut kv_regions: Vec<crate::kvvmm::VmmRegion<'c>> = Vec::new();
        let mut kv_host: Vec<crate::driver::PinnedHost> = Vec::new();
        let mut delta: Vec<Option<(DeviceBuffer<'c>, DeviceBuffer<'c>)>> = (0..n_slots).map(|_| None).collect();
        let mut attn: Vec<Option<Attn<'c>>> = (0..n_slots).map(|_| None).collect();
        for &step in &schedule {
            let l = step.phys;
            let slot = step.slot;
            if c.is_attention(l) {
                let blocks = if id > 0 { cap / c.compress[l].max(1) + 1 } else { 0 };
                let at = if kv_ram {
                    // pinned and mapped RAM, zeroed on the host; the kernels get its device address
                    let mut mk = |bytes: usize| -> Result<DeviceBuffer<'c>, String> {
                        let h = crate::driver::PinnedHost::new(ctx, bytes.max(4)).map_err(|x| format!("K/V in RAM (SHADOWZERO_KV_RAM): {x}"))?;
                        // SAFETY: `h.p` is `h.bytes` of host memory this allocation owns
                        unsafe { std::ptr::write_bytes(h.p as *mut u8, 0, h.bytes) };
                        let d = h.dev_ptr_at(ctx, 0).ok_or("K/V in RAM (SHADOWZERO_KV_RAM): the card cannot map pinned RAM")?;
                        // SAFETY: a view of mapped pinned memory that `kv_host` keeps for as long as the session (or the slot) holds this buffer
                        let v = unsafe { DeviceBuffer::view(ctx, d, bytes.max(4)) };
                        kv_host.push(h);
                        Ok(v)
                    };
                    let (k, v, raw) = (mk(cap * k_row_bytes)?, mk(cap * v_row_bytes)?, mk(cap * id * 4)?);
                    Attn { k, v, raw, blocks: a(blocks * id)?, nblocks: 0 }
                } else if kv_lend {
                    let mk = |per_pos: usize, regs: &mut Vec<crate::kvvmm::VmmRegion<'c>>| -> Result<DeviceBuffer<'c>, String> {
                        let r = crate::kvvmm::VmmRegion::new(ctx, per_pos, cap)?;
                        // SAFETY: a view of the region's address range; the session owns the region for as long as the view lives.
                        let v = unsafe { DeviceBuffer::view(ctx, r.base, cap * per_pos) };
                        regs.push(r);
                        Ok(v)
                    };
                    let (k, v, raw) = (mk(k_row_bytes, &mut kv_regions)?, mk(v_row_bytes, &mut kv_regions)?, mk(id * 4, &mut kv_regions)?);
                    Attn { k, v, raw, blocks: a(blocks * id)?, nblocks: 0 }
                } else {
                    let mut at = Attn {
                        k: ctx.alloc((cap * k_row_bytes).max(4)).map_err(e)?,
                        v: ctx.alloc((cap * v_row_bytes).max(4)).map_err(e)?,
                        raw: a(cap * id)?,
                        blocks: a(blocks * id)?,
                        nblocks: 0,
                    };
                    at.k.zero().map_err(e)?;
                    at.v.zero().map_err(e)?;
                    at
                };
                attn[slot] = Some(at);
            } else {
                let mut s = a(c.ssm_v_heads * c.ssm_head_dim * c.ssm_head_dim)?;
                let mut conv = a((c.conv_k.max(1) - 1) * (2 * kd + vd))?;
                let (sb, cb) = (s.bytes, conv.bytes);
                s.zero().map_err(|x| format!("zeroing a DeltaNet state of {sb} bytes at layer {l} (slot {slot}) on {}: {x}", ctx.name))?;
                conv.zero().map_err(|x| format!("zeroing a conv state of {cb} bytes at layer {l} (slot {slot}) on {}: {x}", ctx.name))?;
                delta[slot] = Some((s, conv));
            }
        }
        let mut ple_state = a((c.ple_conv_k.max(1) - 1) * c.ple_ngram * ch)?;
        let pb = ple_state.bytes;
        ple_state.zero().map_err(|x| format!("zeroing the PLE state of {pb} bytes on {}: {x}", ctx.name))?;
        Ok((delta, attn, kv_regions, ple_state, kv_host))
        };
        let (delta, attn, kv_regions, ple_state, kv_host) = conv_alloc()?;
        if kv_ram {
            let bytes: usize = kv_host.iter().map(|h| h.bytes).sum();
            eprintln!(
                "{}: K/V of {} attention layers in pinned RAM: {:.2} GiB a conversation slot ({} positions; SHADOWZERO_KV_RAM)",
                ctx.name, attn.iter().flatten().count(), bytes as f64 / 1073741824.0, cap
            );
        }

        let mtp = match tiers.mtp_dir.as_ref() {
            Some(p) if c.hidden != crate::mtp::HIDDEN => {
                eprintln!("mtp: skipped the draft head {} - the model is {} wide, the head is {}", p.display(), c.hidden, crate::mtp::HIDDEN);
                None
            }
            Some(p) => match crate::mtp::MtpModel::load(ctx, p, cap, c.vocab) {
                Ok(m) => {
                    eprintln!("mtp: loaded tuned draft head from {} (~824 MB VRAM)", p.display());
                    Some(m)
                }
                Err(err) => {
                    eprintln!("mtp: warning: failed to load {}: {err}", p.display());
                    None
                }
            },
            None => None,
        };

        let dflash = match tiers.dflash_dir.as_ref() {
            Some(p) if crate::dflash::drafter_hidden(p).is_some_and(|h| h != c.hidden) => {
                eprintln!("dflash: skipped the drafter {} - the model is {} wide, the drafter is {}", p.display(), c.hidden,
                          crate::dflash::drafter_hidden(p).unwrap_or(crate::dflash::HIDDEN));
                None
            }
            Some(p) => match crate::dflash::DflashModel::load(ctx, p, cap, tiers.dflash_q8) {
                Ok(mut m) => {
                    m.min_p = tiers.dflash_min_p;
                    eprintln!("dflash: loaded the drafter from {} (~1.2 GB VRAM)", p.display());
                    Some(m)
                }
                Err(err) => {
                    eprintln!("dflash: warning: failed to load {}: {err}", p.display());
                    None
                }
            },
            None => None,
        };

        // a first stage feeding a drafter on the next one: room for only the taps below its upper boundary, taken before the cache sizes itself
        let tap_w = Self::taps_below(layers.1) * crate::dflash::df_hidden();
        let tap_feat = if tiers.df_taps && tap_w > 0 {
            Some(a(crate::dflash::DF_ROWS * tap_w)?)
        } else {
            None
        };

        // the further conversation slots (`Tiers::slots`): their state is taken before the cache sizes itself, so the cache gives them their room
        let n_slots = tiers.slots.max(1);
        if n_slots > 1 && mtp.is_some() {
            return Err("conversation slots do not go with the MTP draft head".into());
        }
        let mut parked: Vec<Option<ConvState<'c>>> = vec![None];
        for _ in 1..n_slots {
            let (delta, attn, kv_regions, ple_state, kv_host) = conv_alloc()?;
            let replay = make_replay()?;
            let df = match dflash.as_ref() {
                Some(d) => Some(d.new_conv(ctx)?),
                None => None,
            };
            parked.push(Some(ConvState {
                delta, attn, kv_regions, kv_host, ple_state, tokens: Vec::new(), reset_tokens: Vec::new(), pictures: Vec::new(), rope_tab: None, rope_on: false, replay,
                graphs: HashMap::new(), batch_graphs: HashMap::new(), replay_graphs: HashMap::new(), multi: HashMap::new(), df,
            }));
        }

        let hp_mode = head_proxy_mode(tiers.tensor_prompt);
        let head_proxy = if hp_mode != HeadProxyMode::Off {
            if let (Some(p3), Some((_, maxc)), Some(w_out), Some(t_out)) = (
                ex3.as_ref(),
                exl3_rot.as_ref(),
                w.get("output.weight"),
                m.g.tensor("output.weight"),
            ) {
                let rate: Option<&'static str> = t_out.ty.exl3().and_then(|(bits, cb)| {
                    if cb != 2 { return None; }
                    match (bits, t_out.ty.exl3_half()) {
                        (2, false) => Some("2"),
                        (2, true) => Some("2h"),
                        (3, false) => Some("3"),
                        (3, true) => Some("3h"),
                        (4, false) => Some("4"),
                        (5, false) => Some("5"),
                        (6, false) => Some("6"),
                        (8, false) => Some("8"),
                        _ => None,
                    }
                });
                let rows = t_out.dims[1] as usize;
                let cols = t_out.dims[0] as usize;
                if let Some(bits) = rate.filter(|_| rows >= 131072 && rows % 128 == 0 && cols % 128 == 0 && cols <= *maxc && cols <= 4096) {
                    let n_ob = rows / 128;
                    let n_b = cols / 128;
                    match hp_mode {
                        HeadProxyMode::Q2 => {
                            let k_blk = std::env::var("SHADOWZERO_HEAD_KBLK").ok().and_then(|v| v.parse().ok()).unwrap_or(128usize).clamp(16, n_ob);
                            let w_q2 = ctx.alloc(rows * cols / 4).map_err(e)?;
                            let w_sc = ctx.alloc(rows * n_b * 2).map_err(e)?;
                            let xq = ctx.alloc(COLS_MAX * n_b * 32 * 4).map_err(e)?;
                            let x_sc = ctx.alloc(COLS_MAX * n_b * 4).map_err(e)?;
                            let x_corr = ctx.alloc(COLS_MAX * n_b * 4).map_err(e)?;
                            let bmax = ctx.alloc(COLS_MAX * n_ob * 4).map_err(e)?;
                            let mut seen = ctx.alloc(n_ob.div_ceil(32) * 4).map_err(e)?;
                            seen.zero().map_err(e)?;
                            let max_sel = (COLS_MAX * k_blk).min(n_ob);
                            let sel_blks = ctx.alloc((1 + max_sel) * 4).map_err(e)?;
                            unsafe {
                                p3.launch(&format!("exl3_build_q2_proxy_{bits}"), (n_ob as u32, n_b as u32, 1), (256, 1, 1), 0, None, &[
                                    Arg::Ptr(w_out.ptr), Arg::Ptr(w_q2.ptr), Arg::Ptr(w_sc.ptr), Arg::U32(rows as u32), Arg::U32(cols as u32),
                                ]).map_err(|err| format!("exl3_build_q2_proxy_{bits}: {err}"))?;
                            }
                            ctx.synchronize().map_err(e)?;
                            Some(HeadProxy::Q2 { w_q2, w_sc, xq, x_sc, x_corr, bmax, seen, sel_blks, bits, rows, cols, k_blk })
                        }
                        HeadProxyMode::Cert => {
                            let w_q8 = ctx.alloc(rows * cols).map_err(e)?;
                            let w_sc = ctx.alloc(rows * n_b * 2).map_err(e)?;
                            let coef = ctx.alloc(rows * 4).map_err(e)?;
                            let qn = ctx.alloc(rows * 4).map_err(e)?;
                            let xq_hi = ctx.alloc(COLS_MAX * n_b * 32 * 4).map_err(e)?;
                            let x_sc_hi = ctx.alloc(COLS_MAX * n_b * 4).map_err(e)?;
                            let xq_lo = ctx.alloc(COLS_MAX * n_b * 32 * 4).map_err(e)?;
                            let x_sc_lo = ctx.alloc(COLS_MAX * n_b * 4).map_err(e)?;
                            let h2 = ctx.alloc(COLS_MAX * 4).map_err(e)?;
                            let d2 = ctx.alloc(COLS_MAX * 4).map_err(e)?;
                            let best_lb_key = ctx.alloc(COLS_MAX * 4).map_err(e)?;
                            let tau = ctx.alloc(COLS_MAX * 4).map_err(e)?;
                            let blk_lb = ctx.alloc(COLS_MAX * n_ob * 4).map_err(e)?;
                            let blk_ub = ctx.alloc(COLS_MAX * n_ob * 4).map_err(e)?;
                            let sel_blks = ctx.alloc((1 + n_ob) * 4).map_err(e)?;
                            let mut d_e2 = ctx.alloc(rows * 4).map_err(e)?;
                            let mut d_w2 = ctx.alloc(rows * 4).map_err(e)?;
                            let mut d_q2 = ctx.alloc(rows * 4).map_err(e)?;
                            d_e2.zero().map_err(e)?;
                            d_w2.zero().map_err(e)?;
                            d_q2.zero().map_err(e)?;
                            unsafe {
                                p3.launch(&format!("exl3_build_q8_proxy_{bits}"), (n_ob as u32, n_b as u32, 1), (256, 1, 1), 0, None, &[
                                    Arg::Ptr(w_out.ptr), Arg::Ptr(w_q8.ptr), Arg::Ptr(w_sc.ptr),
                                    Arg::Ptr(d_e2.ptr), Arg::Ptr(d_w2.ptr), Arg::Ptr(d_q2.ptr),
                                    Arg::U32(rows as u32), Arg::U32(cols as u32),
                                ]).map_err(|err| format!("exl3_build_q8_proxy_{bits}: {err}"))?;
                                fw.launch("proxy_q8_finalize_cert", ((rows as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
                                    Arg::Ptr(d_e2.ptr), Arg::Ptr(d_w2.ptr), Arg::Ptr(d_q2.ptr),
                                    Arg::Ptr(coef.ptr), Arg::Ptr(qn.ptr), Arg::U32(rows as u32),
                                ]).map_err(|err| format!("proxy_q8_finalize_cert: {err}"))?;
                            }
                            ctx.synchronize().map_err(e)?;
                            drop((d_e2, d_w2, d_q2));
                            let total_mib = (w_q8.bytes + w_sc.bytes + coef.bytes + qn.bytes + xq_hi.bytes + x_sc_hi.bytes
                                + xq_lo.bytes + x_sc_lo.bytes + h2.bytes + d2.bytes + best_lb_key.bytes + tau.bytes
                                + blk_lb.bytes + blk_ub.bytes + sel_blks.bytes) as f64 / (1u64 << 20) as f64;
                            eprintln!("head_proxy: q8cert ({total_mib:.1} MiB on {})", ctx.name);
                            Some(HeadProxy::Cert {
                                w_q8, w_sc, coef, qn, xq_hi, x_sc_hi, xq_lo, x_sc_lo, h2, d2, best_lb_key, tau,
                                blk_lb, blk_ub, sel_blks, bits, rows, cols,
                            })
                        }
                        HeadProxyMode::Off => None,
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        vm("buffers and the drafter, before the expert cache");
        // the expert cache: partitioned per layer at each layer's exact expert size (0 internal fragmentation) when
        // the budget covers at least `n_expert_used` slots per MoE layer, otherwise uniform `slot_bytes` slots.
        let per = |name: String| m.g.tensor(&name).map(|t| (t.nbytes() / t.dims[2]) as usize).unwrap_or(0);
        let l_bytes: Vec<usize> = (0..c.n_layer)
            .map(|l| (per(format!("blk.{l}.ffn_gate_exps.weight")) + per(format!("blk.{l}.ffn_up_exps.weight"))
                + per(format!("blk.{l}.ffn_down_exps.weight"))).next_multiple_of(256))
            .collect();
        let slot_bytes = l_bytes.iter().copied().max().unwrap_or(0);
        let min_per_layer: usize = (0..c.n_layer).filter(|&l| c.is_moe(l) && in_stage(l)).map(|l| c.n_expert_used * l_bytes[l]).sum();
        let batch_scratch = match (cache_bytes, slot_bytes) {
            (Some(0), _) | (_, 0) => None,
            _ => {
                let n = std::env::var("SHADOWZERO_BATCH_SCRATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(BATCH_SCRATCH_SLOTS);
                (n > 0).then(|| ctx.alloc(n * slot_bytes).map(|b| (b, n))).transpose().map_err(e)?
            }
        };
        let mut budget = match cache_bytes {
            Some(b) => b,
            None => ctx.mem_info().map_err(e)?.0.saturating_sub(vram_reserve()),
        };
        let mut order = tiers.order.clone().unwrap_or_else(|| uniform_order(c.n_layer, c.n_expert));
        // a placement file recorded for a wider model can name experts this model does not have (a 512-expert
        // profile on a 256-expert pack): drop those pairs, or their index runs off the end of the expert table
        order.retain(|&(l, e)| in_stage(l) && e < c.n_expert);
        {
            let mut seen_ord: std::collections::HashSet<(usize, usize)> = order.iter().copied().collect();
            for l in layers.0..layers.1 {
                if c.is_moe(l) {
                    for ep in 0..c.n_expert {
                        if seen_ord.insert((l, ep)) {
                            order.push((l, ep));
                        }
                    }
                }
            }
        }
        let mut arena = None;
        let mut slot_offset = Vec::new();
        let mut layer_range = vec![0..0; c.n_layer];
        let mut arena_bytes = 0usize;
        let mut used_bytes = 0usize;
        let mut slots = 0usize;
        while budget >= slot_bytes.max(1) * c.n_expert_used.max(1) {
            slot_offset.clear();
            layer_range = vec![0..0; c.n_layer];
            if min_per_layer > 0 && budget >= min_per_layer {
                let mut l_slots = vec![0usize; c.n_layer];
                let mut used = 0usize;
                for l in 0..c.n_layer {
                    if c.is_moe(l) && in_stage(l) {
                        l_slots[l] = c.n_expert_used;
                        used += c.n_expert_used * l_bytes[l];
                    }
                }
                for &(l, _) in &order {
                    if c.is_moe(l) && in_stage(l) && l_slots[l] < c.n_expert && used + l_bytes[l] <= budget {
                        l_slots[l] += 1;
                        used += l_bytes[l];
                    }
                }
                let mut cur_s = 0usize;
                let mut cur_off = 0u64;
                for l in 0..c.n_layer {
                    let n_s = l_slots[l];
                    layer_range[l] = cur_s..cur_s + n_s;
                    for _ in 0..n_s {
                        slot_offset.push(cur_off);
                        cur_off += l_bytes[l] as u64;
                    }
                    cur_s += n_s;
                }
                used_bytes = cur_off as usize;
                let all_full = (layers.0..layers.1).filter(|&l| c.is_moe(l)).all(|l| l_slots[l] >= c.n_expert);
                let want_tail = if all_full && tiers.vram_cache.is_none() {
                    big_batch_bytes(c, sub_rows_cap()) + (64 << 20)
                } else {
                    0
                };
                arena_bytes = (used_bytes + want_tail).min(budget);
                slots = cur_s;
            } else {
                slots = budget / slot_bytes;
                arena_bytes = slots * slot_bytes;
                used_bytes = arena_bytes;
                for s in 0..slots {
                    slot_offset.push((s * slot_bytes) as u64);
                }
                layer_range = vec![0..slots; c.n_layer];
            }
            match ctx.alloc(arena_bytes) {
                Ok(buf) => {
                    arena = Some(buf);
                    break;
                }
                Err(_) => budget = budget * 7 / 8,
            }
        }
        vm("expert cache arena");
        if arena.is_none() {
            slot_offset.clear();
            layer_range = vec![0..0; c.n_layer];
            arena_bytes = 0;
            used_bytes = 0;
            slots = 0;
            let need = (k * max_expert).max(4);
            if b.wg.bytes < need {
                b.wg = ctx.alloc(need).map_err(e)?;
                b.wu = ctx.alloc(need).map_err(e)?;
                b.wd = ctx.alloc(need).map_err(e)?;
            }
        }
        let ram_bytes = if tiers.ram_auto {
            let b = crate::pinned::auto_tier_bytes() as usize;
            eprintln!("RAM tier: auto = {:.2} GiB ({:.2} GiB available less a {:.0} GiB margin)", b as f64 / (1u64 << 30) as f64,
                      crate::pinned::available_ram() as f64 / (1u64 << 30) as f64,
                      crate::pinned::auto_margin() as f64 / (1u64 << 30) as f64);
            b
        } else {
            tiers.ram_bytes
        };
        let per_layer_mode = layer_range.iter().filter(|r| !r.is_empty()).count() > 1
            && layer_range.windows(2).any(|w| w[0] != w[1]);
        let mut evict_range = layer_range.clone();
        let mut vram_pinned: Vec<(usize, usize, u64)> = Vec::new();
        let mut vram_pinned_slots: Vec<(usize, usize, usize)> = Vec::new();
        let mut next_in_layer: Vec<usize> = layer_range.iter().map(|r| r.start).collect();
        // When a sizable RAM tier is present and per-layer VRAM slots are active, pin the hottest slots permanently in
        // VRAM (keeping `margin` LRU slots per layer for transient misses) and exclude them from `RamTier` so `RamTier`
        // covers ~1,800+ additional experts without duplicating VRAM-pinned ones.
        if slots > 0 && per_layer_mode && ram_bytes >= (4usize << 30) {
            let margin = tiers.pin_margin.unwrap_or(usize::MAX).max(c.n_expert_used + 2);
            let mut pin_end = vec![0usize; c.n_layer];
            for l in 0..c.n_layer {
                let len = layer_range[l].len();
                let n_pin = len.saturating_sub(margin);
                pin_end[l] = layer_range[l].start + n_pin;
                evict_range[l] = pin_end[l]..layer_range[l].end;
            }
            for &(l, ep) in &order {
                if !c.is_moe(l) || next_in_layer[l] >= pin_end[l] {
                    continue;
                }
                let s = next_in_layer[l];
                next_in_layer[l] += 1;
                vram_pinned.push((l, ep, slot_offset[s]));
                vram_pinned_slots.push((l, ep, s));
            }
        }
        let arena_ptr = arena.as_ref().map_or(0, |a| a.ptr);
        vm("before the RAM tier");
        let ram = RamTier::fill(ctx, m, ram_bytes, if layers == (0, c.n_layer) { tiers.order.clone() } else { Some(order.clone()) }, &vram_pinned, arena_ptr)?;
        vm("RAM tier filled");
        let adapt_on = slots > 0
            && tiers.adapt_experts.unwrap_or_else(|| {
                std::env::var("SHADOWZERO_EXPERT_ADAPT").is_ok_and(|v| v == "1" || v == "on" || v == "true")
            });
        let adapt_every = std::env::var("SHADOWZERO_ADAPT_EVERY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .max(1);
        let adapt_swaps_cap = std::env::var("SHADOWZERO_ADAPT_SWAPS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1);
        let steady = (c.n_expert_used * adapt_every) as f32 / (1.0 - ADAPT_KEEP);
        let mut cache = ExpertCache {
            arena, slot_offset, layer_range, evict_range, slot_bytes, arena_bytes, used_bytes, slots, map: HashMap::new(),
            owner: vec![None; slots], stamp: vec![0; slots], clock: 0, hits: 0, misses: 0,
            admit_after: tiers.admit_after, seen: HashMap::new(), scratch_reads: 0,
            adapt_on,
            n_layer: c.n_layer,
            n_expert: c.n_expert,
            short_ema: Vec::new(),
            long_ema: Vec::new(),
            prompt_ema: Vec::new(),
            steady,
            decode_steps: 0,
            decode_tokens_total: 0,
            adapt_every,
            adapt_swaps_cap,
            adapt_swaps: 0,
            hysteresis_skips: 0,
        };
        if adapt_on {
            cache.init_ema(tiers.placement_ema.as_deref());
        }
        for (l, ep, s) in vram_pinned_slots {
            cache.owner[s] = Some((l, ep));
            cache.map.insert((l, ep), s);
        }
        if let Ok(path) = std::env::var("SHADOWZERO_CACHE_DUMP") {
            // per layer: slots, evictable slots, then the pinned experts (tools/cache_sim.py reads it)
            let lines: Vec<String> = (0..c.n_layer).map(|l| {
                let pinned: Vec<String> = cache.layer_range[l].clone().filter(|s| !cache.evict_range[l].contains(s))
                    .filter_map(|s| cache.owner[s].map(|(_, e)| e.to_string())).collect();
                format!("{} {} {} {}", l, cache.layer_range[l].len(), cache.evict_range[l].len(), pinned.join(","))
            }).collect();
            if let Err(err) = std::fs::write(&path, lines.join("
")) {
                eprintln!("SHADOWZERO_CACHE_DUMP {path}: {err}");
            }
        }
        // Pre-warm the remaining (evictable) VRAM expert cache slots from the RAM tier in placement order.
        if let Some(region) = ram.region.as_ref().filter(|_| cache.slots > 0) {
            let names = |l: usize| ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].map(|r| format!("blk.{l}.{r}.weight"));
            let mut global_s = 0usize;
            for &(l, ep) in &order {
                if cache.map.contains_key(&(l, ep)) {
                    continue;
                }
                let s = if per_layer_mode {
                    if next_in_layer[l] >= cache.layer_range[l].end {
                        continue;
                    }
                    let s = next_in_layer[l];
                    next_in_layer[l] += 1;
                    s
                } else {
                    if global_s >= cache.slots {
                        break;
                    }
                    let s = global_s;
                    global_s += 1;
                    s
                };
                let Some(&off) = ram.at.get(&(l, ep)) else { continue };
                let total: usize = names(l).iter().map(|n| m.expert_bytes(n)).sum();
                let dst = arena_ptr + cache.slot_offset[s];
                let src = region.slice(off, total);
                ctx.bind().map_err(e)?;
                let r = unsafe {
                    (ctx.api.cuMemcpyHtoDAsync)(dst, src.as_ptr() as *const std::ffi::c_void, total,
                                                std::ptr::null_mut())
                };
                assert_eq!(r, 0, "cuMemcpyHtoDAsync pre-warm failed ({r})");
                cache.owner[s] = Some((l, ep));
                cache.map.insert((l, ep), s);
            }
            ctx.synchronize().map_err(e)?;
        }
        if ram.region.is_none()
            && cache.slots > 0
            && arena_ptr != 0
            && (tiers.vram_cache.is_none() || (layers.0..layers.1).any(|l| c.is_moe(l) && cache.layer_range[l].len() >= c.n_expert))
        {
            let mut to_warm: Vec<(usize, usize, usize)> = Vec::new();
            let mut global_s = 0usize;
            for &(l, ep) in &order {
                if cache.map.contains_key(&(l, ep)) {
                    continue;
                }
                let s = if per_layer_mode {
                    if next_in_layer[l] >= cache.layer_range[l].end {
                        continue;
                    }
                    let s = next_in_layer[l];
                    next_in_layer[l] += 1;
                    s
                } else {
                    if global_s >= cache.slots {
                        break;
                    }
                    let s = global_s;
                    global_s += 1;
                    s
                };
                to_warm.push((l, ep, s));
            }
            if !to_warm.is_empty() {
                to_warm.sort_unstable_by_key(|&(l, ep, _)| (l, ep));
                let batch_n = ((64 << 20) / slot_bytes.max(1)).clamp(1, 64);
                let mut warm_buf = PinnedRegion::new(ctx, batch_n * slot_bytes)?;
                ctx.bind().map_err(e)?;
                for batch in to_warm.chunks(batch_n) {
                    let mut sizes_of: Vec<[usize; 3]> = Vec::with_capacity(batch.len());
                    let mut names_of: Vec<[String; 3]> = Vec::with_capacity(batch.len());
                    for &(l, _, _) in batch {
                        let nms = ["gate", "up", "down"].map(|p| format!("blk.{l}.ffn_{p}_exps.weight"));
                        sizes_of.push([m.expert_bytes(&nms[0]), m.expert_bytes(&nms[1]), m.expert_bytes(&nms[2])]);
                        names_of.push(nms);
                    }
                    {
                        let mut jobs: Vec<(&str, usize, &mut [u8])> = Vec::with_capacity(3 * batch.len());
                        for (((&(_, ep, _), nms), sz), slot) in batch.iter().zip(&names_of).zip(&sizes_of).zip(warm_buf.as_mut_slice().chunks_mut(slot_bytes)) {
                            let (gate, more) = slot[..sz[0] + sz[1] + sz[2]].split_at_mut(sz[0]);
                            let (up, down) = more.split_at_mut(sz[1]);
                            jobs.push((&nms[2], ep, down));
                            jobs.push((&nms[0], ep, gate));
                            jobs.push((&nms[1], ep, up));
                        }
                        m.experts_into_many(&mut jobs);
                    }
                    for (i, &(l, ep, s)) in batch.iter().enumerate() {
                        let total: usize = sizes_of[i].iter().sum();
                        let dst = arena_ptr + cache.slot_offset[s];
                        let src = &warm_buf.as_slice()[i * slot_bytes..i * slot_bytes + total];
                        let r = unsafe {
                            (ctx.api.cuMemcpyHtoDAsync)(dst, src.as_ptr() as *const std::ffi::c_void, total, std::ptr::null_mut())
                        };
                        assert_eq!(r, 0, "cuMemcpyHtoDAsync file pre-warm failed ({r})");
                        cache.owner[s] = Some((l, ep));
                        cache.map.insert((l, ep), s);
                    }
                    ctx.synchronize().map_err(e)?;
                }
            }
        }
        let mut res_eaddr: Vec<Option<DeviceBuffer<'c>>> = (0..c.n_layer).map(|_| None).collect();
        for l in layers.0..layers.1 {
            if c.is_moe(l) && (0..c.n_expert).all(|ep| cache.map.contains_key(&(l, ep))) {
                cache.evict_range[l] = cache.layer_range[l].end..cache.layer_range[l].end;
                let nms = ["gate", "up", "down"].map(|p| format!("blk.{l}.ffn_{p}_exps.weight"));
                let s0 = m.expert_bytes(&nms[0]) as u64;
                let s1 = m.expert_bytes(&nms[1]) as u64;
                let part = [0u64, s0, s0 + s1];
                let mut bytes = Vec::with_capacity(3 * c.n_expert * 8);
                for pt in 0..3 {
                    for ep in 0..c.n_expert {
                        let slot = cache.map[&(l, ep)];
                        let addr = arena_ptr + cache.slot_offset[slot] + part[pt];
                        bytes.extend_from_slice(&addr.to_le_bytes());
                    }
                }
                let buf = ctx.alloc(bytes.len()).map_err(e)?;
                buf.upload(&bytes).map_err(e)?;
                res_eaddr[l] = Some(buf);
            }
        }
        let all_layers_res = cache.slots > 0 && (layers.0..layers.1).filter(|&l| c.is_moe(l)).all(|l| res_eaddr[l].is_some());
        let copy_stream = ctx.stream().map_err(e)?;
        let copy_stream2 = ctx.stream().map_err(e)?;
        let copy_ev2 = ctx.event().map_err(e)?;
        let copy_event = ctx.event().map_err(e)?;
        let staging_slots = if !std::env::var("SHADOWZERO_KEEP_PIPE").is_ok_and(|v| v == "0") {
            std::env::var("SHADOWZERO_PREFILL_STAGING").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256)
        } else {
            4 * c.n_expert_used
        };
        let staging = if !all_layers_res && slot_bytes > 0 && staging_slots > 0 {
            // room for a prompt chunk's share of misses (`SHADOWZERO_PREFILL_STAGING` slots, else four tokens' worth)
            PinnedRegion::new(ctx, staging_slots * slot_bytes)
                .or_else(|_| PinnedRegion::new(ctx, 4 * c.n_expert_used * slot_bytes))
                .ok()
        } else {
            None
        };
        let sp_spare = if !all_layers_res && slot_bytes > 0 && !std::env::var("SHADOWZERO_KEEP_PIPE").is_ok_and(|v| v == "0") {
            let ne = c.n_expert;
            let mut per_layer = vec![0usize; c.n_layer];
            for &(l, _) in ram.at.keys() {
                per_layer[l] += 1;
            }
            let mut sp_slots = (layers.0..layers.1).filter(|&l| c.is_moe(l)).map(|l| ne.saturating_sub(per_layer[l])).max().unwrap_or(ne).max(1);
            if let Some(n) = std::env::var("SHADOWZERO_STAGE_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
                sp_slots = n.max(1);
            }
            let bytes = sp_slots * slot_bytes;
            match (PinnedRegion::new(ctx, bytes), PinnedRegion::new(ctx, bytes), PinnedRegion::new(ctx, bytes), ctx.event(), ctx.event(),
                   ctx.event(), ctx.event(), ctx.event(), ctx.event(), ctx.event()) {
                (Ok(a), Ok(b), Ok(c3), Ok(e0), Ok(e1), Ok(d0), Ok(d1), Ok(b0), Ok(b1), Ok(b2)) => {
                    Some(StagePipe { base: 0, events: [e0, e1], done: [d0, d1], ready: [usize::MAX; 2], bufs: [a, b, c3], buf_done: [b0, b1, b2], layer: [usize::MAX; 3],
                                     at: [HashMap::new(), HashMap::new(), HashMap::new()], slots: sp_slots, pending: false })
                }
                _ => None,
            }
        } else {
            None
        };
        let mut moe_meta: Vec<Option<std::sync::Arc<MoeLayerMeta>>> = (0..c.n_layer).map(|_| None).collect();
        for l in layers.0..layers.1 {
            if !c.is_moe(l) {
                continue;
            }
            let p = format!("blk.{l}");
            let names = [format!("{p}.ffn_gate_exps.weight"), format!("{p}.ffn_up_exps.weight"), format!("{p}.ffn_down_exps.weight")];
            if names.iter().all(|n| m.g.tensor(n).is_some()) {
                let infos = [
                    { let mut t = m.g.tensor(&names[0]).unwrap().clone(); t.dims = vec![t.dims[0], t.dims[1]]; t },
                    { let mut t = m.g.tensor(&names[1]).unwrap().clone(); t.dims = vec![t.dims[0], t.dims[1]]; t },
                    { let mut t = m.g.tensor(&names[2]).unwrap().clone(); t.dims = vec![t.dims[0], t.dims[1]]; t },
                ];
                let sizes = [m.expert_bytes(&names[0]), m.expert_bytes(&names[1]), m.expert_bytes(&names[2])];
                moe_meta[l] = Some(std::sync::Arc::new(MoeLayerMeta { names, infos, sizes }));
            }
        }
        let mut s = GpuSession {
            ctx, m, mvp, ex3, exl3_rot, head_proxy, fw, w, v, b, bb, replay, dscr, mmq, mmq_y, mmq_y_tag: std::cell::Cell::new((0, 0, 0, 0, 0)), fused,
            rparts: Vec::new(), bb_sig: 0, logits_last: false, sub_last: true, sub_first: true,
            devplan: tiers.tensor_prompt && !std::env::var("SHADOWZERO_PREFILL_DEVPLAN").is_ok_and(|v| v == "0"), dp_tidx, dp_cnt, dp_gstart, dp_copied, dp_copied_dirty: false, dp_eaddr, res_eaddr, dp_lay, kv_regions, kv_host, kv_fmt, hc_q8: hc_q8_ok, k_row_bytes, v_row_bytes, kv_extra: None, kv_extra_reg, vmm_pool: Vec::new(), prompt_hint: 0, kv_rows: 0, kv_halves: false, router_bias: std::env::var("SHADOWZERO_ROUTER_BIAS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0), batch_scratch, delta, attn, ple_state, ple_tickets: std::collections::VecDeque::new(), tokens: vec![], layers, layers_in: None, layers_out: None, peer: None, reset_tokens: vec![], pictures: vec![], rope_tab: None, rope_on: false, cap, trace: None, stop_after: None,
            hook: crate::steer::ResidualHook::from_env(ctx, c.hidden, layers)?,
            resident_bytes, expert_uploads: 0, cache, ram, copy_stream, copy_stream2, copy_ev2, copy_event, staging,
            pending: vec![], routing: RoutingCounts::new(c.n_layer, c.n_expert),
            prof: std::env::var("SHADOWZERO_PROFILE").is_ok_and(|v| v == "1")
                .then(|| Prof { last: std::time::Instant::now(), phases: vec![] }),
            route_log: std::env::var("SHADOWZERO_ROUTE_LOG").ok().map(|p| (p, vec![])),
            cpu: (tiers.cpu_experts > 0 && tiers.cpu_threads > 0)
                .then(|| (shadowzero_model::cpu_expert::ExpertPool::new(tiers.cpu_threads), tiers.cpu_experts)),
            cpu_served: 0,
            cpu_join: (0, 0.0, 0.0),
            cpu_host: (0.0, 0.0),
            tensor_prompt: tiers.tensor_prompt,
            lent: None,
            sp: None,
            sp_spare,
            rows: MAX_BATCH,
            small_bb: None,
            pipeline: tiers.pipeline,
            pipe_active: false,
            pipelined_passes: 0,
            plan_lat: (0, 0.0),
            row_shift: 0,
            mapped_event2: ctx.event().map_err(e)?,
            group_event: ctx.event().map_err(e)?,
            ticket_stage: [usize::MAX; 2],
            mapped: PinnedRegion::new(ctx, BIG_BATCH_MAX.max(2) * c.n_expert * 4)?,
            mapped_event: ctx.event().map_err(e)?,
            waits: [0.0; 3],
            stage_ptr: std::ptr::null_mut(),
            stage: PinnedRegion::new(ctx, STAGE_BYTES)?,
            stage_at: std::cell::Cell::new(0),
            prefetch: match tiers.pregate {
                0 => None,
                k => Some(Prefetch { k, buf: ctx.alloc(c.n_expert * 4).map_err(e)?, ahead: Default::default(), wait: false,
                                     issued: 0, used: 0 }),
            },
            vpf: match verify_prefetch_env("SHADOWZERO_VERIFY_PREFETCH", 0) {
                n if n > 0 && tiers.tensor_prompt => {
                    let max = verify_prefetch_env("SHADOWZERO_VERIFY_PREFETCH_MAX", 4).max(1);
                    eprintln!("verify prefetch: on (top {n} of each row, at most {max} experts a layer)");
                    Some(VerifyPrefetch { n: n.min(c.n_expert_used), max, dev: ctx.alloc(MAX_VERIFY * c.n_expert * 4).map_err(e)?,
                                          out: PinnedRegion::new(ctx, MAX_VERIFY * c.n_expert * 4)?, ready: ctx.event().map_err(e)?,
                                          ev: ctx.event().map_err(e)?, target: None, waited: false, ahead: Default::default(), offs: vec![],
                                          miss0: 0, layers: 0, copied_layers: 0, issued: 0, used: 0, misses_after: 0 })
                }
                _ => None,
            },
            pregate: match std::env::var("SHADOWZERO_PREGATE_PROBE").is_ok_and(|v| v == "1") {
                true => Some(Pregate { buf: ctx.alloc(c.n_expert * 4).map_err(e)?, pred: vec![None; c.n_layer],
                                       counts: vec![[0; 5]; c.n_layer] }),
                false => None,
            },
            mtp_probe: std::env::var("SHADOWZERO_MTP_PROBE").is_ok_and(|v| v == "1").then_some((0, 0)),
            mtp,
            dflash,
            tap_feat,
            feat_in: None,
            df_feat_ok: true,
            hop: None,
            hop_src: None,
            hop_down_stream: ctx.stream().map_err(e)?,
            hop_compute_ev: ctx.event().map_err(e)?,
            hop_down_done: [ctx.event().map_err(e)?, ctx.event().map_err(e)?],
            hop_p2p_ev: [ctx.event().map_err(e)?, ctx.event().map_err(e)?, ctx.event().map_err(e)?, ctx.event().map_err(e)?],
            hop_p2p_done_raw: [std::ptr::null_mut(); 4],
            hop_p2p_src: [0; 4],
            hop_p2p_slot: std::cell::Cell::new(0),
            hop_p2p_init: false,
            hop_ring_es: 0,
            hop_ring_rows: 0,
            hop_ring_done: None,
            in_scoped_pipe: false,
            defer_peer: false,
            hop_pulled: false,
            spec_bytes: std::env::var("SHADOWZERO_SPEC_BYTES").is_ok_and(|v| v == "1").then(SpecBytes::default),
            parked,
            active_slot: 0,
            graphs: HashMap::new(),
            multi: HashMap::new(),
            fuse: tiers.fuse.or_else(|| std::env::var("SHADOWZERO_FUSE").ok().and_then(|v| v.parse().ok())).unwrap_or(0),
            ltime: std::env::var("SHADOWZERO_LTIME").is_ok_and(|v| v == "1").then(Default::default),
            ple_host: std::cell::Cell::new(0.0),
            ple_calls: std::cell::Cell::new(0),
            timing_no_sync: std::env::var("SHADOWZERO_TIMING_NO_SYNC").is_ok_and(|v| v == "1"),
            stale_logits: HashMap::new(),
            top_want: false,
            top_need_k: 64,
            expert_mask: None,
            expert_mask_dev: None,
            snap_copy: std::cell::RefCell::new(None),
            snap_restore: std::cell::RefCell::new(None),
            top_buf: None,
            top_out: Vec::new(),
            zero_copy: std::env::var("SHADOWZERO_ZERO_COPY").is_ok_and(|v| v == "1"),
            batch_graphs: HashMap::new(),
            replay_graphs: HashMap::new(),
            fv_on: std::env::var("SHADOWZERO_FILE_VIEWS").is_ok_and(|v| v == "1"),
            fv: None,
            fv_regs: Default::default(),
            fast_order: !std::env::var("SHADOWZERO_REF_ORDER").is_ok_and(|v| v == "1"),
            verify_stats: [0.0; 7],
            tail_skip: tiers.tail_skip,
            verify_resident: tiers.verify_resident,
            verify_rank: tiers.verify_rank,
            tail_skipped: 0,
            accept_moe: tiers.accept_moe,
            accept_beta: tiers.accept_beta,
            accept_scale: tiers.accept_scale,
            accept_budget: tiers.accept_budget,
            commit: vec![],
            graphs_on: std::env::var("SHADOWZERO_GRAPHS").map_or(true, |v| v != "0")
                && !std::env::var("SHADOWZERO_KTIME").is_ok_and(|v| v == "1"),
            overlap: std::env::var("SHADOWZERO_OVERLAP").map_or(true, |v| v != "0"),
            moe_meta,
            moe_scratch: MoeScratch::default(),
            gstream: ctx.blocking_stream().map_err(e)?,
            capturing: std::cell::Cell::new(false),
            verify_tree: None,
            batch_max: std::env::var("SHADOWZERO_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_BATCH).clamp(1, MAX_BATCH),
            in_prefill: false,
            adapt_ev: ctx.event().map_err(e)?,
            schedule,
            slot_phys,
        };
        s.stage_ptr = s.stage.as_mut_slice().as_mut_ptr();
        if let Ok(path) = std::env::var("SHADOWZERO_EXPERT_MASK") {
            let (nl, ne) = (s.m.cfg.n_layer, s.m.cfg.n_expert);
            let bytes = std::fs::read(&path).map_err(|e| format!("SHADOWZERO_EXPERT_MASK {path}: {e}"))?;
            if bytes.len() != nl * ne {
                return Err(format!("SHADOWZERO_EXPERT_MASK {path}: {} bytes, expected {} ({nl} layers x {ne} experts)", bytes.len(), nl * ne));
            }
            let mask: Vec<f32> = bytes.iter().map(|&b| if b != 0 { 0.0 } else { -1.0e30 }).collect();
            let dev = ctx.alloc(mask.len() * 4).map_err(|e| e.to_string())?;
            dev.upload(&mask.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())?;
            let kept: usize = bytes.iter().map(|&b| (b != 0) as usize).sum();
            eprintln!("SHADOWZERO_EXPERT_MASK: {kept} of {} experts kept ({:.1} a layer)", nl * ne, kept as f64 / nl as f64);
            s.expert_mask = Some(mask);
            s.expert_mask_dev = Some(dev);
        }
        Ok(s)
    }

    /// Adds layer `l`'s mask to a router logit row (`SHADOWZERO_EXPERT_MASK`).
    fn mask_logits(&self, l: usize, row: &mut [f32]) {
        if let Some(mask) = self.expert_mask.as_ref() {
            let ne = self.m.cfg.n_expert;
            for (x, m) in row.iter_mut().zip(&mask[l * ne..(l + 1) * ne]) {
                *x += m;
            }
        }
    }

    /// Charges the time since the last mark to `phase` (profiling only; synchronizes the device first).
    fn mark(&mut self, phase: &'static str) {
        let Some(p) = self.prof.as_mut() else { return };
        self.ctx.synchronize().unwrap();
        let now = std::time::Instant::now();
        let dt = (now - p.last).as_secs_f64();
        p.last = now;
        match p.phases.iter_mut().find(|(n, _)| *n == phase) {
            Some(x) => x.1 += dt,
            None => p.phases.push((phase, dt)),
        }
    }

    /// (slots, bytes per slot, hits, misses) of the expert cache (summed across both stages when paired).
    pub fn cache_stats(&self) -> (usize, usize, u64, u64) {
        let (ps, _, ph, pm) = self.peer.as_ref().map_or((0, 0, 0, 0), |p| p.cache_stats());
        (self.cache.slots + ps, self.cache.slot_bytes, self.cache.hits + ph, self.cache.misses + pm)
    }

    pub fn gpu_name(&self) -> &str {
        &self.ctx.name
    }

    pub fn mem_info(&self) -> (usize, usize) {
        let (f0, t0) = self.ctx.mem_info().unwrap_or((0, 0));
        let (f1, t1) = self.peer.as_ref().map_or((0, 0), |p| p.mem_info());
        (f0 + f1, t0 + t1)
    }

    /// The RAM watchdog's request, acted on here - between steps and batches, where no copy from or read into the tier is pending: the tier gives its last chunks back
    /// (docs/STATUS.md, Phase A3).  Costs one atomic load when there is no request.
    fn ram_pressure_poll(&mut self) {
        let want = crate::pinned::take_trim_request();
        if want == 0 {
            return;
        }
        self.release_ram(want as usize, "under RAM pressure");
    }

    /// Gives the RAM tier's last chunks back to the OS - at least `bytes`, whole chunks - for the caller that needs the room (the watchdog; a picture's encoder, whose helper takes
    /// ~1.8 GiB above the floor): the experts in them are served from the file afterwards.  Only between steps and batches (the caller owns the session).  Returns the bytes released.
    pub fn release_ram(&mut self, bytes: usize, why: &str) -> usize {
        if bytes == 0 {
            return 0;
        }
        let mut freed = 0usize;
        if self.ram.region.is_some() {
            let avail0 = crate::pinned::available_ram();
            let (f, dropped) = self.ram.trim(self.ctx, bytes);
            freed += f;
            crate::pinned::note_trimmed(f as u64);
            let g = |b: u64| b as f64 / (1u64 << 30) as f64;
            eprintln!("RAM tier: gave back {:.0} GiB {why} ({dropped} experts dropped; tier now {:.0} GiB, {} experts); available RAM {:.2} -> {:.2} GiB",
                      g(f as u64), g(self.ram.region.as_ref().map_or(0, |r| r.len()) as u64), self.ram.at.len(), g(avail0), g(crate::pinned::available_ram()));
        }
        if freed < bytes {
            if let Some(p) = self.peer.as_mut() {
                freed += p.release_ram(bytes - freed, why);
            }
        }
        freed
    }

    /// (bytes, experts) the RAM tier has given back under RAM pressure.
    pub fn ram_tier_trimmed(&self) -> (usize, usize) {
        let (pb, pe) = self.peer.as_ref().map_or((0, 0), |p| p.ram_tier_trimmed());
        (self.ram.trimmed_bytes + pb, self.ram.trimmed_experts + pe)
    }

    pub fn ram_tier_stats(&self) -> (usize, usize, u64, u64) {
        let (pe, pb, ps, pd) = self.peer.as_ref().map_or((0, 0, 0, 0), |p| p.ram_tier_stats());
        (self.ram.at.len() + pe, self.ram.region.as_ref().map_or(0, |r| r.len()) + pb, self.ram.served + ps, self.ram.drive + pd)
    }

    /// The tokens this session has read, in order: its state is exactly the state after them.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The positions this session was made for.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Back to the state before any token: every DeltaNet state and conv window, the attention caches (as `new` leaves
    /// them: zeroed, no complete blocks) and the n-gram conv state zeroed, the token list emptied.  The weights, the
    /// expert cache and the RAM tier stay.
    /// Pictures for the prompt about to be read: (first token index, rows, the rows as rows x hidden floats).  The tokens there
    /// (the `<|image_pad|>` id, which also gives their per-layer inputs) keep their ids; only their embeddings are the rows.
    pub fn set_pictures(&mut self, pics: Vec<(usize, usize, usize, std::sync::Arc<Vec<f32>>)>) {
        if let Some(p) = self.peer.as_mut() {
            p.set_pictures(pics.clone());
        }
        self.pictures = pics;
        self.sync_rope_tab();
    }

    fn picture_row(&self, idx: usize) -> Option<&[f32]> {
        let h = self.m.cfg.hidden;
        self.pictures.iter().find(|(s, n, _, _)| idx >= *s && idx < s + n).map(|(s, _, _, rows)| &rows[(idx - s) * h..(idx - s + 1) * h])
    }

    /// The rotary positions when pictures are in the conversation, as a table over every token index (as a Qwen-VL runtime counts them): a text
    /// token is the next position; a picture row at grid (x, y) is (start, start + y, start + x) for the position `start` the picture begins at;
    /// the token after the picture is `start + max(width, height)`.  No pictures: the table pointer is cleared (the kernels use plain positions).
    fn sync_rope_tab(&mut self) {
        if self.pictures.is_empty() {
            if self.rope_on {
                self.fw.module.set_global_ptr("g_rope_tab", 0).unwrap();
                self.rope_on = false;
            }
            return;
        }
        let cap = self.cap;
        let mut tab = vec![0i32; cap * 3];
        let (mut idx, mut next) = (0usize, 0i32);
        while idx < cap {
            if let Some(&(_, n, nx, _)) = self.pictures.iter().find(|p| p.0 == idx) {
                let (n, nx) = (n.min(cap - idx), nx.max(1));
                for k in 0..n {
                    let (y, x) = ((k / nx) as i32, (k % nx) as i32);
                    tab[(idx + k) * 3..(idx + k) * 3 + 3].copy_from_slice(&[next, next + y, next + x]);
                }
                next += nx.max(n.div_ceil(nx)) as i32;
                idx += n;
            } else {
                tab[idx * 3..idx * 3 + 3].copy_from_slice(&[next; 3]);
                next += 1;
                idx += 1;
            }
        }
        let bytes: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        if self.rope_tab.is_none() {
            self.rope_tab = Some(self.ctx.alloc(cap * 12).unwrap());
        }
        let buf = self.rope_tab.as_ref().unwrap();
        buf.upload(&bytes).unwrap();
        self.fw.module.set_global_ptr("g_rope_tab", buf.ptr).unwrap();
        self.rope_on = true;
    }

    /// How many conversations this session (with its second stage) keeps at once (`Tiers::slots`).
    pub fn slots(&self) -> usize {
        self.parked.len()
    }

    /// The conversation slot whose state the session is running now.
    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    /// Makes slot `slot`'s conversation the session's, on this stage and on the next one: the state of the slot that was active is parked, the other's is put in, handle for
    /// handle (nothing is copied; the weights, the expert cache and the scratch buffers are shared).  A long prompt's lent memory is given back first, so call it between
    /// passes.  `slot == active_slot()` does nothing.
    pub fn activate(&mut self, slot: usize) {
        self.activate_slot(slot);
        if let Some(p) = self.peer.as_mut() {
            p.activate(slot);
        }
    }

    /// `activate` for this stage only (what a stage's own thread calls).
    pub fn activate_slot(&mut self, slot: usize) {
        assert!(slot < self.parked.len(), "conversation slot {slot} of {}", self.parked.len());
        if slot == self.active_slot {
            return;
        }
        self.restore_cache_local();
        assert!(self.ple_tickets.is_empty() && self.kv_extra.is_none() && !self.pipe_active, "a conversation slot changes between passes, not inside one");
        let mut incoming = self.parked[slot].take().expect("the parked slot");
        self.swap_conv(&mut incoming);
        self.parked[self.active_slot] = Some(incoming);
        self.active_slot = slot;
    }

    /// Exchanges this session's conversation state with `c` (see `ConvState`).
    fn swap_conv(&mut self, c: &mut ConvState<'c>) {
        std::mem::swap(&mut self.delta, &mut c.delta);
        std::mem::swap(&mut self.attn, &mut c.attn);
        std::mem::swap(&mut self.kv_regions, &mut c.kv_regions);
        std::mem::swap(&mut self.kv_host, &mut c.kv_host);
        std::mem::swap(&mut self.ple_state, &mut c.ple_state);
        std::mem::swap(&mut self.tokens, &mut c.tokens);
        std::mem::swap(&mut self.reset_tokens, &mut c.reset_tokens);
        std::mem::swap(&mut self.pictures, &mut c.pictures);
        std::mem::swap(&mut self.rope_tab, &mut c.rope_tab);
        std::mem::swap(&mut self.rope_on, &mut c.rope_on);
        std::mem::swap(&mut self.replay, &mut c.replay);
        std::mem::swap(&mut self.graphs, &mut c.graphs);
        std::mem::swap(&mut self.batch_graphs, &mut c.batch_graphs);
        std::mem::swap(&mut self.replay_graphs, &mut c.replay_graphs);
        std::mem::swap(&mut self.multi, &mut c.multi);
        match (self.dflash.as_mut(), c.df.as_mut()) {
            (Some(d), Some(dc)) => d.swap_conv(dc),
            (None, None) => {}
            _ => panic!("conversation slots: the drafter is in one of the two states only"),
        }
    }

    pub fn reset(&mut self) {
        let card = self.ctx.name.clone();
        for (s, conv) in self.delta.iter_mut().flatten() {
            let (sb, cb) = (s.bytes, conv.bytes);
            s.zero().unwrap_or_else(|e| panic!("reset: zeroing a DeltaNet state of {sb} bytes on {card}: {e}"));
            conv.zero().unwrap_or_else(|e| panic!("reset: zeroing a conv state of {cb} bytes on {card}: {e}"));
        }
        if self.kv_host.is_empty() {
            for a in self.attn.iter_mut().flatten() {
                a.k.zero().unwrap();
                a.v.zero().unwrap();
            }
        } else {
            let _ = self.ctx.synchronize();
            for h in &self.kv_host {
                // SAFETY: the pinned RAM the attention buffers are views of; the device is idle
                unsafe { std::ptr::write_bytes(h.p as *mut u8, 0, h.bytes) };
            }
        }
        for a in self.attn.iter_mut().flatten() {
            a.nblocks = 0;
        }
        self.ple_state.zero().unwrap();
        if !self.tokens.is_empty() && self.pictures.is_empty() {
            self.reset_tokens = std::mem::take(&mut self.tokens);
        } else if !self.tokens.is_empty() {
            self.reset_tokens.clear(); // the old session had pictures: its drafter features are not the plain tokens'
        }
        self.tokens.clear();
        self.pictures.clear();
        if let Some(mt) = self.mtp.as_mut() {
            mt.pending = false;
        }
        if let Some(p) = self.peer.as_mut() {
            p.reset();
        }
    }

    /// The session's state after its first `tokens().len()` tokens, on the device: every DeltaNet state and conv
    /// window, the n-gram conv state, and - with `with_kv` - each attention layer's keys, values and indexer keys up to
    /// that position.  Without the KV it can only be restored onto a session whose first positions are still the same
    /// tokens (a speculative pass rolled back); with it, onto any (a shared prompt prefix, reused by a new chat).
    pub fn snapshot(&self, with_kv: bool) -> Result<Snapshot<'c>, String> {
        self.snapshot_to(with_kv, false)
    }

    /// `snapshot`, kept in host memory (`host`) or on the device.
    pub fn snapshot_to(&self, with_kv: bool, host: bool) -> Result<Snapshot<'c>, String> {
        self.snapshot_to_inner(with_kv, host, true)
    }

    /// `snapshot` of this stage only (a pair's stage on its own thread, `PairParts`): the snapshot has no second stage's part.
    pub fn snapshot_local(&self, with_kv: bool) -> Result<Snapshot<'c>, String> {
        self.snapshot_to_inner(with_kv, false, false)
    }

    fn snapshot_to_inner(&self, with_kv: bool, host: bool, with_peer: bool) -> Result<Snapshot<'c>, String> {
        let copy = |b: &DeviceBuffer<'c>, bytes: usize| Saved::take(self.ctx, b, bytes, host);
        let n = self.tokens.len();
        let c = &self.m.cfg;
        let mut delta = Vec::with_capacity(self.delta.len());
        for d in &self.delta {
            delta.push(match d {
                Some((s, conv)) => Some((copy(s, s.bytes)?, copy(conv, conv.bytes)?)),
                None => None,
            });
        }
        let mut kv = Vec::with_capacity(self.attn.len());
        for (l, a) in self.attn.iter().enumerate() {
            kv.push(match a.as_ref().filter(|_| with_kv) {
                Some(a) => {
                    let id = if a.raw.bytes > 0 { a.raw.bytes / self.cap } else { 0 };
                    Some(SnapKv {
                        k: copy(&a.k, n * self.k_row_bytes)?, v: copy(&a.v, n * self.v_row_bytes)?, raw: copy(&a.raw, n * id)?,
                        blocks: copy(&a.blocks, (a.nblocks * id).min(a.blocks.bytes))?, nblocks: a.nblocks,
                        ratio: self.slot_phys.get(l).and_then(|&p| c.compress.get(p)).map_or(0, |r| (*r).max(1)),
                    })
                }
                None => None,
            });
        }
        let mtp = match self.mtp.as_ref() {
            Some(mt) => {
                let kvd = crate::mtp::N_HEAD_KV * crate::mtp::HEAD_DIM * 4;
                let kv = if with_kv { Some((copy(&mt.bufs.kv_k, n * kvd)?, copy(&mt.bufs.kv_v, n * kvd)?)) } else { None };
                Some((copy(&mt.bufs.last_r, mt.bufs.last_r.bytes)?, mt.pending, kv))
            }
            None => None,
        };
        let peer = match self.peer.as_ref() {
            Some(p) if with_peer => Some(Box::new(p.snapshot_to(with_kv, host)?)),
            _ => None,
        };
        Ok(Snapshot { tokens: self.tokens.clone(), delta, ple: copy(&self.ple_state, self.ple_state.bytes)?, kv,
                      nblocks: self.attn.iter().map(|a| a.as_ref().map_or(0, |a| a.nblocks)).collect(), mtp, peer })
    }

    /// The copies of `ents` ((dst, src, bytes) device ranges) as one `copy_many` launch on the default stream (ordered with the kernels after it); the table is kept while the entries are the same.
    /// False (nothing copied) when switched off or the table cannot be made.
    fn copy_many_with(&self, slot: &std::cell::RefCell<Option<(Vec<[u64; 3]>, DeviceBuffer<'c>)>>, ents: &[[u64; 3]]) -> bool {
        if ents.is_empty() || std::env::var("SHADOWZERO_SNAP_KERNEL").is_ok_and(|v| v == "0") {
            return false;
        }
        let mut cache = slot.borrow_mut();
        if cache.as_ref().is_none_or(|(k, _)| k.as_slice() != ents) {
            let Ok(tab) = self.ctx.alloc(ents.len() * 24) else { return false };
            let bytes: Vec<u8> = ents.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            if tab.upload(&bytes).is_err() {
                return false;
            }
            *cache = Some((ents.to_vec(), tab));
        }
        let ptr = cache.as_ref().unwrap().1.ptr;
        self.k("copy_many", (ents.len() * 8) as u32, 256, &[Arg::Ptr(ptr), Arg::U32(8)]);
        true
    }

    /// Takes `snap` again at the current position, into its own buffers: a speculative pass's rollback point, once per
    /// pass without allocating (a device snapshot without the KV, from this session; otherwise a new one).
    pub fn snapshot_again(&self, snap: &mut Snapshot<'c>) -> Result<(), String> {
        self.snapshot_again_inner(snap, true)
    }

    /// `snapshot_again` of this stage only (see `snapshot_local`).
    pub fn snapshot_again_local(&self, snap: &mut Snapshot<'c>) -> Result<(), String> {
        self.snapshot_again_inner(snap, false)
    }

    fn snapshot_again_inner(&self, snap: &mut Snapshot<'c>, with_peer: bool) -> Result<(), String> {
        let reusable = snap.kv.iter().all(|k| k.is_none()) && snap.delta.len() == self.delta.len()
            && (!with_peer || snap.peer.is_some() == self.peer.is_some())
            && matches!(snap.ple, Saved::Dev(..))
            && match (&snap.mtp, &self.mtp) {
                (Some((Saved::Dev(..), _, None)), Some(_)) | (None, None) => true,
                _ => false,
            }
            && snap.delta.iter().zip(&self.delta).all(|(s, d)| match (s, d) {
                (Some((Saved::Dev(a, an), Saved::Dev(b, bn))), Some((st, conv))) => {
                    *an == st.bytes && *bn == conv.bytes && a.bytes >= st.bytes && b.bytes >= conv.bytes
                }
                (None, None) => true,
                _ => false,
            });
        if !reusable {
            if with_peer {
                *snap = self.snapshot(false)?;
            } else {
                let peer = snap.peer.take();
                *snap = self.snapshot_local(false)?;
                snap.peer = peer;
            }
            return Ok(());
        }
        let e = |x: crate::driver::CudaError| x.to_string();
        // the recurrent states and the PLE state in one launch (`SHADOWZERO_SNAP_KERNEL=0`: a synchronous copy each, ~116 calls and 0.9 ms of idle GPU a round)
        let mut ents: Vec<[u64; 3]> = Vec::with_capacity(2 * self.delta.len() + 1);
        for (s, d) in snap.delta.iter().zip(&self.delta) {
            if let (Some((Saved::Dev(a, an), Saved::Dev(b, bn))), Some((st, conv))) = (s, d) {
                ents.push([a.ptr, st.ptr, *an as u64]);
                ents.push([b.ptr, conv.ptr, *bn as u64]);
            }
        }
        if let Saved::Dev(p, n) = &snap.ple {
            ents.push([p.ptr, self.ple_state.ptr, *n as u64]);
        }
        if !self.copy_many_with(&self.snap_copy, &ents) {
            for (s, d) in snap.delta.iter().zip(&self.delta) {
                if let (Some((Saved::Dev(a, an), Saved::Dev(b, bn))), Some((st, conv))) = (s, d) {
                    a.copy_prefix_from(st, *an).map_err(e)?;
                    b.copy_prefix_from(conv, *bn).map_err(e)?;
                }
            }
            if let Saved::Dev(p, n) = &snap.ple {
                p.copy_prefix_from(&self.ple_state, *n).map_err(e)?;
            }
        }
        snap.tokens.clone_from(&self.tokens);
        snap.nblocks = self.attn.iter().map(|a| a.as_ref().map_or(0, |a| a.nblocks)).collect();
        if let (Some((Saved::Dev(d, n), pending, _)), Some(mt)) = (snap.mtp.as_mut(), self.mtp.as_ref()) {
            d.copy_prefix_from(&mt.bufs.last_r, *n).map_err(e)?;
            *pending = mt.pending;
        }
        if let (true, Some(ps), Some(p)) = (with_peer, snap.peer.as_mut(), self.peer.as_ref()) {
            p.snapshot_again(ps)?;
        }
        Ok(())
    }

    /// Puts the session back to `snap`: the token list, every recurrent state, and the KV prefix if the snapshot has
    /// it.  Without the KV, the session must still hold the snapshot's tokens as its first positions.
    pub fn restore(&mut self, snap: &Snapshot<'c>) -> Result<(), String> {
        self.restore_local(snap)?;
        match (self.peer.as_mut(), snap.peer.as_ref()) {
            (Some(p), Some(ps)) => p.restore(ps),
            (None, None) => Ok(()),
            _ => Err("restore: the snapshot and the session do not both have a second stage".into()),
        }
    }

    /// `restore` for this session's own layers only (a pair's `rollback_replay` restores the stages one by one).
    fn restore_local(&mut self, snap: &Snapshot<'c>) -> Result<(), String> {
        let has_kv = snap.kv.iter().any(|k| k.is_some());
        if !has_kv {
            let n = snap.tokens.len();
            if self.tokens.len() < n || self.tokens[..n] != snap.tokens[..] {
                return Err("restore: this snapshot has no KV and the session no longer starts with its tokens".into());
            }
        }
        let dev_only = !has_kv
            && matches!(snap.ple, Saved::Dev(..))
            && self.delta.iter().zip(&snap.delta).all(|(d, s)| match (d, s) {
                (Some(_), Some((Saved::Dev(..), Saved::Dev(..)))) | (None, None) => true,
                _ => false,
            });
        let restored_fast = if dev_only {
            let mut ents: Vec<[u64; 3]> = Vec::with_capacity(2 * self.delta.len() + 1);
            for (d, s) in self.delta.iter().zip(&snap.delta) {
                if let (Some((st, conv)), Some((Saved::Dev(ss, sn), Saved::Dev(sc, cn)))) = (d, s) {
                    ents.push([st.ptr, ss.ptr, *sn as u64]);
                    ents.push([conv.ptr, sc.ptr, *cn as u64]);
                }
            }
            if let Saved::Dev(p, n) = &snap.ple {
                ents.push([self.ple_state.ptr, p.ptr, *n as u64]);
            }
            self.copy_many_with(&self.snap_restore, &ents)
        } else {
            false
        };
        if !restored_fast {
            for (d, s) in self.delta.iter().zip(&snap.delta) {
                if let (Some((st, conv)), Some((ss, sc))) = (d, s) {
                    ss.put(st)?;
                    sc.put(conv)?;
                }
            }
            snap.ple.put(&self.ple_state)?;
        }
        for (l, a) in self.attn.iter_mut().enumerate() {
            let Some(a) = a.as_mut() else { continue };
            match &snap.kv[l] {
                Some(k) => {
                    let expect_k = snap.tokens.len() * self.k_row_bytes;
                    let expect_v = snap.tokens.len() * self.v_row_bytes;
                    if k.k.len() != expect_k || k.v.len() != expect_v {
                        let got_k = if snap.tokens.is_empty() { 0 } else { k.k.len() / snap.tokens.len() };
                        let got_v = if snap.tokens.is_empty() { 0 } else { k.v.len() / snap.tokens.len() };
                        return Err(format!("restore: snapshot KV format mismatch ({got_k}/{got_v} vs {}/{} bytes/pos)", self.k_row_bytes, self.v_row_bytes));
                    }
                    for (saved, buf) in [(&k.k, &a.k), (&k.v, &a.v), (&k.raw, &a.raw), (&k.blocks, &a.blocks)] {
                        if saved.len() > buf.bytes {
                            return Err("restore: the snapshot is from a session with a larger context".into());
                        }
                        saved.put(buf)?;
                    }
                    a.nblocks = k.nblocks;
                }
                None => a.nblocks = a.nblocks.min(snap.nblocks[l]),
            }
        }
        if let (Some(mt), Some((last, pending, kv))) = (self.mtp.as_mut(), snap.mtp.as_ref()) {
            last.put(&mt.bufs.last_r)?;
            mt.pending = *pending;
            if let Some((k, v)) = kv {
                k.put(&mt.bufs.kv_k)?;
                v.put(&mt.bufs.kv_v)?;
            }
        }
        self.tokens = snap.tokens.clone();
        Ok(())
    }

    /// `restore` for the server going back to a conversation snapshot (a new conversation from the shared-prefix snapshot, one read lately, one from
    /// disk), not for a speculation's `rollback`: the drafter keeps its K/V where it can (`dflash_restored`, STATUS 98).  The drafter's ring still
    /// holds the old session's positions; those below the snapshot are the snapshot's when the old session starts with its tokens (and had no
    /// pictures, whose rows change the features).
    pub fn restore_conv(&mut self, snap: &Snapshot<'c>) -> Result<(), String> {
        let n_s = snap.tokens.len();
        // right after a `reset` the session holds no tokens but the ring still describes the ones it had
        let old: &[u32] = if self.tokens.is_empty() { &self.reset_tokens } else { &self.tokens };
        let same = self.pictures.is_empty() && old.len() >= n_s && old[..n_s] == snap.tokens[..];
        self.restore(snap)?;
        self.dflash_restored(same, n_s);
        if let Some(p) = self.peer.as_mut() {
            // the second stage holds the same tokens (and, after a `reset`, the same old ones)
            p.dflash_restored(same, n_s);
        }
        Ok(())
    }

    /// One expert's slice of a fused `[in, out, n_expert]` tensor: its info as a 2-D matrix, without reading it.
    fn expert_info(&self, name: &str) -> TensorInfo {
        let mut t = self.m.g.tensor(name).unwrap_or_else(|| panic!("no tensor {name}")).clone();
        t.dims = vec![t.dims[0], t.dims[1]];
        t
    }

    // -------------------------------------------------------------------------------------------- launch helpers
    /// The stream launches go to: the graph stream while a graph is being captured, else the default stream.
    fn ls(&self) -> Option<&Stream<'c>> {
        self.capturing.get().then_some(&self.gstream)
    }

    /// Runs `f`'s launches as the graph `key`: captured from `f` the first time, replayed after.  `f` must launch the
    /// same kernels with the same arguments every time (no host decisions, uploads or reads inside).
    /// `graph_segment` for the batched step's segments.
    fn batch_graph_segment(&mut self, key: (usize, bool, usize, bool, usize, u64), f: impl FnOnce(&Self)) {
        // the key's last part is one buffer's address; the others' addresses (`bb_sig`) belong to it too, or a graph captured for another layout of the same row count is replayed
        // over buffers that have moved (the garbled reply of a chat resumed from the shared-prefix snapshot, docs/STATUS.md 2026-11-06 (53))
        let tsig = self.verify_tree.as_ref().map_or(0u64, |t| ((t.parents_packed() as u64) << 32) | (t.depths_packed() as u64));
        let key = (key.0, key.1, key.2, key.3, key.4, key.5.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ self.bb_sig, tsig);
        if !self.batch_graphs.contains_key(&key) {
            self.gstream.begin_capture().unwrap();
            self.capturing.set(true);
            f(self);
            self.capturing.set(false);
            let g = self.gstream.end_capture().unwrap_or_else(|e| panic!("graph capture of layer {} x {}: {e}", key.0, key.2));
            self.batch_graphs.insert(key, g);
        }
        if let Err(e) = self.batch_graphs[&key].launch(&self.gstream) {
            panic!("batch graph (layer {}, rn_ready {}, m {}, on {}, rows {}, tree {:#x}): {e}", key.0, key.1, key.2, key.3, key.4, key.6);
        }
        // the graph's launches may have quantized other activations into `mmq_y` (a captured projection quantizes every time): the host's note of what it holds is stale
        self.mmq_y_tag.set((0, 0, 0, 0, 0));
    }

    fn graph_segment(&mut self, key: (usize, bool), f: impl FnOnce(&Self)) {
        if !self.graphs.contains_key(&key) {
            self.gstream.begin_capture().unwrap();
            self.capturing.set(true);
            f(self);
            self.capturing.set(false);
            let g = self.gstream.end_capture().unwrap_or_else(|e| panic!("graph capture of layer {}: {e}", key.0));
            self.graphs.insert(key, g);
        }
        self.graphs[&key].launch(&self.gstream).unwrap();
        self.mmq_y_tag.set((0, 0, 0, 0, 0));
    }

    /// A point on the default stream for `SHADOWZERO_LTIME`: the time since the previous point is charged to `name`.
    fn lt_point(&self, name: &'static str) {
        if let Some(l) = self.ltime.as_ref() {
            let e = self.ctx.event().unwrap();
            e.record(None).unwrap();
            l.borrow_mut().push((name, e));
        }
    }

    fn k(&self, name: &str, grid: u32, block: u32, args: &[Arg]) {
        // SAFETY: every pointer passed is a buffer of this session sized for the dimensions passed beside it (the
        // registry checks the argument types and count).
        unsafe { self.fw.launch(name, (grid, 1, 1), (block, 1, 1), 0, self.ls(), args) }
            .unwrap_or_else(|err| panic!("{name}: {err}"));
    }

    /// A launch over (gx, gy) blocks: gy = the batch's rows for the `_rows` kernels.
    fn k2(&self, name: &str, gx: u32, gy: u32, block: u32, args: &[Arg]) {
        // SAFETY: as `k`; the `_rows` kernels' row strides are the batch buffers' (BatchBufs).
        unsafe { self.fw.launch(name, (gx, gy, 1), (block, 1, 1), 0, self.ls(), args) }
            .unwrap_or_else(|err| panic!("{name}: {err}"));
    }

    fn k1(&self, name: &str, n: usize, args: &[Arg]) {
        self.k(name, (n as u32).div_ceil(256), 256, args);
    }

    /// The EXL3 program and bit rate of an EXL3 matrix (None for any other type).  Only the `mul1` codebook has kernels.
    fn exl3_prog(&self, t: &TensorInfo) -> Option<(&Program<'c>, std::borrow::Cow<'static, str>)> {
        let (bits, cb) = t.ty.exl3()?;
        assert_eq!(cb, 2, "{}: only the mul1 codebook has GPU kernels", t.name);
        // the kernels' name suffix: K, or `Kh` for K + 0.5 bits a weight (`matvec_exl3_s4_2h`)
        let rate: std::borrow::Cow<'static, str> = match (bits, t.ty.exl3_half()) {
            (1, false) => "1".into(),
            (1, true) => "1h".into(),
            (2, false) => "2".into(),
            (2, true) => "2h".into(),
            (3, false) => "3".into(),
            (3, true) => "3h".into(),
            (4, false) => "4".into(),
            (4, true) => "4h".into(),
            (5, false) => "5".into(),
            (6, false) => "6".into(),
            (7, false) => "7".into(),
            (8, false) => "8".into(),
            (b, true) => format!("{b}h").into(),
            (b, false) => b.to_string().into(),
        };
        Some((self.ex3.as_ref().expect("an EXL3 matrix needs the exl3.cu program"), rate))
    }

    fn matvec(&self, t: &TensorInfo, wptr: u64, rows: usize, x: u64, y: u64) {
        if let Some((p, bits)) = self.exl3_prog(t) {
            // SAFETY: a blob of dims[0] x rows weights at wptr (an EXL3 matrix's dims are [in, out]); x holds dims[0] floats, y `rows`.
            unsafe {
                let (name, threads, shared) = exl3_kernel("matvec_exl3", &bits, t.dims[0] as usize, false);
                p.launch(&name, ((rows as u32).div_ceil(128), 1, 1), (threads, 1, 1), shared, self.ls(),
                         &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::Ptr(y), Arg::U32(rows as u32), Arg::U32(t.dims[0] as u32)])
            }
            .unwrap_or_else(|err| panic!("{}: {err}", t.name));
            return;
        }
        let ty = t.ty.name();
        // the 8-at-a-time kernel where tests/matvec.rs measured it faster than the reference one (every block-quantized
        // type), and for BF16 / F32 too unless the reference sum order is asked for (`fast_order`)
        let fast = (self.fast_order || !matches!(ty.as_str(), "BF16" | "F32")) && t.dims[0].is_multiple_of(8);
        let entry = if fast {
            FAST_KERNELS.iter().find(|q| q.0 == ty).unwrap().1
        } else {
            QUANT_KERNELS.iter().find(|q| q.0 == ty).unwrap_or_else(|| panic!("{}: no matvec kernel for {ty}", t.name)).4
        };
        // SAFETY: `rows` whole rows of t.dims[0] weights at wptr; x holds t.dims[0] floats, y `rows`.
        unsafe {
            self.mvp.launch(entry, ((rows as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(),
                            &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::Ptr(y), Arg::U32(rows as u32), Arg::U32(t.dims[0] as u32)])
        }
        .unwrap_or_else(|err| panic!("{}: {err}", t.name));
    }

    /// y = W x for a resident dense tensor (applying the companion `.scale` scalar when present).
    fn mv(&self, name: &str, x: u64, y: u64) {
        let (t, nbytes) = self.m.dense_meta(name);
        let rows = match t.ty.block() {
            Some((qk, qb)) => nbytes / (t.dims[0] / qk * qb) as usize,
            None => t.dims[1] as usize, // an EXL3 matrix: dims are [in, out], the bytes are one blob
        };
        let wptr = self.w.get(name).unwrap_or_else(|| panic!("{name} is not resident")).ptr;
        let s = self.m.scale(name);
        self.matvec(t, wptr, rows, x, y);
        if s != 1.0 {
            self.k1("scale_vec", rows, &[Arg::Ptr(y), Arg::U32(rows as u32), Arg::F32(s)]);
        }
    }

    /// Fuses y0 = W0 x and y1 = W1 x into a single launch when W0 and W1 share the column count, unit scale and 8-row
    /// alignment - same quant type (`PAIR_KERNELS`) or a listed pair of types (`PAIR2_KERNELS`); two `mv` otherwise.
    fn mv_pair(&self, name0: &str, y0: u64, name1: &str, y1: u64, x: u64) {
        let (t0, b0) = self.m.dense_meta(name0);
        let (t1, b1) = self.m.dense_meta(name1);
        if t0.ty.exl3().is_some() || t1.ty.exl3().is_some() {
            // an EXL3 matrix rotates the input with its own sign vector, so two matrices cannot share one pass
            self.mv(name0, x, y0);
            self.mv(name1, x, y1);
            return;
        }
        let ty = t0.ty.name();
        if self.fast_order && matches!(ty.as_str(), "BF16" | "F32") {
            // the pair kernels for these types sum in the reference order
            self.mv(name0, x, y0);
            self.mv(name1, x, y1);
            return;
        }
        let (qk, qb) = t0.ty.block().unwrap();
        let (qk1, qb1) = t1.ty.block().unwrap();
        let r0 = b0 / (t0.dims[0] / qk * qb) as usize;
        let r1 = b1 / (t1.dims[0] / qk1 * qb1) as usize;
        let ty1 = t1.ty.name();
        let fast_ok = |t: &TensorInfo| matches!(t.ty.name().as_str(), "BF16" | "F32") || t.dims[0].is_multiple_of(8);
        if t0.ty != t1.ty && t0.dims[0] == t1.dims[0] && r0.is_multiple_of(8) && t0.dims[0].is_multiple_of(8)
            && self.m.scale(name0) == 1.0 && self.m.scale(name1) == 1.0
        {
            if let Some(&(_, _, entry)) = PAIR2_KERNELS.iter().find(|q| q.0 == ty && q.1 == ty1) {
                let w0 = self.w.get(name0).unwrap_or_else(|| panic!("{name0} is not resident")).ptr;
                let w1 = self.w.get(name1).unwrap_or_else(|| panic!("{name1} is not resident")).ptr;
                unsafe {
                    self.mvp.launch(entry, (((r0 + r1) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(),
                                    &[Arg::Ptr(w0), Arg::Ptr(y0), Arg::U32(r0 as u32),
                                      Arg::Ptr(w1), Arg::Ptr(y1), Arg::U32(r1 as u32),
                                      Arg::Ptr(x), Arg::U32(t0.dims[0] as u32)])
                }
                .unwrap_or_else(|err| panic!("{name0}+{name1}: {err}"));
                return;
            }
        }
        if t0.ty == t1.ty
            && t0.dims[0] == t1.dims[0]
            && r0.is_multiple_of(8)
            && self.m.scale(name0) == 1.0
            && self.m.scale(name1) == 1.0
            && fast_ok(t0)
        {
            if let Some(&(_, entry)) = PAIR_KERNELS.iter().find(|q| q.0 == ty) {
                let w0 = self.w.get(name0).unwrap_or_else(|| panic!("{name0} is not resident")).ptr;
                let w1 = self.w.get(name1).unwrap_or_else(|| panic!("{name1} is not resident")).ptr;
                unsafe {
                    self.mvp.launch(entry, (((r0 + r1) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(),
                                    &[Arg::Ptr(w0), Arg::Ptr(y0), Arg::U32(r0 as u32),
                                      Arg::Ptr(w1), Arg::Ptr(y1), Arg::U32(r1 as u32),
                                      Arg::Ptr(x), Arg::U32(t0.dims[0] as u32)])
                }
                .unwrap_or_else(|err| panic!("{name0}+{name1}: {err}"));
                return;
            }
        }
        self.mv(name0, x, y0);
        self.mv(name1, x, y1);
    }

    fn sv(&self, name: &str) -> u64 {
        self.v.get(name).unwrap_or_else(|| panic!("{name} is not a small resident tensor")).ptr
    }

    fn rec(&mut self, name: String, buf: u64, n: usize) {
        if self.trace.is_none() {
            return;
        }
        let mut out = vec![0u8; n * 4];
        self.download(buf, &mut out);
        self.trace.as_mut().unwrap().entry(name).or_default().extend(floats(&out));
    }

    fn rec_host(&mut self, name: String, v: &[f32]) {
        if let Some(t) = self.trace.as_mut() {
            t.entry(name).or_default().extend_from_slice(v);
        }
    }

    /// Copies `out.len()` bytes from device address `ptr` (any offset into a buffer).
    /// Device floats to the host without the copy engine: a copy kernel writes each `(ptr, n)` into the mapped region
    /// (one after another), the host waits for the default stream's event and reads them back.
    fn download_mapped(&self, srcs: &[(u64, usize)]) -> Vec<Vec<f32>> {
        self.download_mapped_with(srcs, &|| {})
    }

    /// `download_mapped` for one buffer directly into `out`, reusing its capacity.
    fn download_mapped_into(&self, ptr: u64, n: usize, out: &mut Vec<f32>, between: &dyn Fn()) {
        assert!(n * 4 <= self.mapped.len(), "mapped download too big");
        self.k1("copy", n, &[Arg::Ptr(self.mapped.dev_ptr), Arg::Ptr(ptr), Arg::U32(n as u32)]);
        self.mapped_event.record(None).unwrap();
        between();
        self.mapped_event.synchronize().unwrap();
        self.stage_at.set(0);
        let base = self.mapped.as_slice().as_ptr() as *const f32;
        out.resize(n, 0.0);
        for (i, dst) in out[..n].iter_mut().enumerate() {
            // SAFETY: see `download_mapped_with`.
            *dst = unsafe { std::ptr::read_volatile(base.add(i)) };
        }
    }

    /// `download_mapped`, calling `between` once the copy kernels and the event are queued and before the host waits for it: launches queued there run on the GPU while the
    /// host is waiting (and then routing), instead of costing launch time after the wait.
    fn download_mapped_with(&self, srcs: &[(u64, usize)], between: &dyn Fn()) -> Vec<Vec<f32>> {
        let mut at = 0usize;
        for &(ptr, n) in srcs {
            assert!((at + n) * 4 <= self.mapped.len(), "mapped download too big");
            self.k1("copy", n, &[Arg::Ptr(self.mapped.dev_ptr + (at * 4) as u64), Arg::Ptr(ptr), Arg::U32(n as u32)]);
            at += n;
        }
        self.mapped_event.record(None).unwrap();
        between();
        self.mapped_event.synchronize().unwrap();
        self.stage_at.set(0); // the default stream has drained: every staged upload has been copied
        let base = self.mapped.as_slice().as_ptr() as *const f32;
        let mut at = 0usize;
        srcs.iter().map(|&(_, n)| {
            // SAFETY: the kernels above wrote n floats at base + at, and finished before the event completed; the
            // device writes nothing there now, and volatile reads keep the compiler from assuming the bytes unchanged.
            let v = (0..n).map(|i| unsafe { std::ptr::read_volatile(base.add(at + i)) }).collect();
            at += n;
            v
        }).collect()
    }

    fn download(&self, ptr: u64, out: &mut [u8]) {
        let api = self.ctx.api;
        self.ctx.bind().unwrap();
        // SAFETY: the address range lies inside a buffer of this session (the callers pass its sizes).
        let r = unsafe { (api.cuMemcpyDtoH)(out.as_mut_ptr() as *mut std::ffi::c_void, ptr, out.len()) };
        assert_eq!(r, 0, "cuMemcpyDtoH failed ({r})");
        self.stage_at.set(0); // synchronous on the default stream: everything staged before has been copied
    }

    fn upload_to(&self, ptr: u64, data: &[u8]) {
        let at = self.stage_at.get();
        if data.len().is_multiple_of(4) && !data.is_empty() && at + data.len() <= STAGE_BYTES && !self.stage_ptr.is_null() {
            // SAFETY: [at, at + len) is inside the staging region and not yet handed to a kernel since the last drain
            // (stage_at only grows until then), so nothing reads it while the host writes.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.stage_ptr.add(at), data.len()) };
            self.stage_at.set((at + data.len()).next_multiple_of(256));
            let n = data.len() / 4;
            self.k1("copy_words", n, &[Arg::Ptr(ptr), Arg::Ptr(self.stage.dev_ptr + at as u64), Arg::U32(n as u32)]);
            return;
        }
        let api = self.ctx.api;
        self.ctx.bind().unwrap();
        // SAFETY: as download.  For small buffers (<= 64 KiB: embedding row, tab, toks) cuMemcpyHtoDAsync stages into
        // the driver's command buffer and returns immediately without stalling the host on prior stream work.
        let r = unsafe { (api.cuMemcpyHtoDAsync)(ptr, data.as_ptr() as *const std::ffi::c_void, data.len(), std::ptr::null_mut()) };
        assert_eq!(r, 0, "cuMemcpyHtoDAsync failed ({r})");
    }

    /// Writes `data` into the mapped staging buffer (`self.stage`) and returns its device address without a `copy_words` launch; falls back to `upload_to(fallback, data)` when full or disabled (`SHADOWZERO_DIRECT_TAB=0`).
    fn stage_slice(&self, fallback: u64, data: &[u8]) -> u64 {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| !std::env::var("SHADOWZERO_DIRECT_TAB").is_ok_and(|v| v == "0")) {
            let at = self.stage_at.get();
            if data.len().is_multiple_of(4) && !data.is_empty() && at + data.len() <= STAGE_BYTES && !self.stage_ptr.is_null() {
                // SAFETY: [at, at + len) is inside the mapped staging region and not yet handed to a kernel since the last drain.
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.stage_ptr.add(at), data.len()) };
                self.stage_at.set((at + data.len()).next_multiple_of(256));
                return self.stage.dev_ptr + at as u64;
            }
        }
        self.upload_to(fallback, data);
        fallback
    }

    /// Asynchronous host-to-device DMA from pinned memory (`PinnedRegion`) on `stream` (null = default stream).
    /// Queues `n` copies (device `dsts`, pinned host `srcs`, `lens` bytes) on `stream`: one `cuMemcpyBatchAsync` call when the driver has it (the host
    /// time of 450 single calls was the longest step of a long prompt's layer), else one by one.
    /// `srcs` are the sources' device-mapped addresses (`PinnedRegion::dev_ptr` + offset: the batch call wants those), `host_srcs` the same bytes' host
    /// addresses (for the one-by-one fallback).
    fn upload_batch(&self, dsts: &mut [u64], srcs: &mut [u64], host_srcs: &[u64], lens: &mut [usize], stream: *mut std::ffi::c_void) {
        let api = self.ctx.api;
        if dsts.is_empty() {
            return;
        }
        self.ctx.bind().unwrap();
        static NO_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if let Some(batch) = api.cuMemcpyBatchAsync.filter(|_| {
            srcs.iter().all(|&s| s != 0)
                && !*NO_BATCH.get_or_init(|| std::env::var("SHADOWZERO_NO_BATCH_COPY").is_ok_and(|v| v == "1"))
        }) {
            // CUmemcpyAttributes: source access order (STREAM = 1), two location hints (type, id), flags
            let mut attr = [1u32, 0, 0, 0, 0, 0];
            let mut idx = 0usize;
            // SAFETY: `n` device destinations inside this session's buffers and `n` sources inside pinned regions (the callers' slices), `lens`
            // bytes each, one attribute for all of them (index 0); the sources stay put until the stream is done with them (the callers' contract).
            let r = unsafe { batch(dsts.as_mut_ptr(), srcs.as_mut_ptr(), lens.as_mut_ptr(), dsts.len(), attr.as_mut_ptr() as *mut std::ffi::c_void, &mut idx, 1, stream) };
            assert_eq!(r, 0, "cuMemcpyBatchAsync failed ({r})");
            return;
        }
        for i in 0..dsts.len() {
            // SAFETY: as `upload_pinned_on`.
            let r = unsafe { (api.cuMemcpyHtoDAsync)(dsts[i], host_srcs[i] as *const std::ffi::c_void, lens[i], stream) };
            assert_eq!(r, 0, "cuMemcpyHtoDAsync failed ({r})");
        }
    }

    fn upload_pinned_on(&self, ptr: u64, data: &[u8], stream: *mut std::ffi::c_void) {
        let api = self.ctx.api;
        self.ctx.bind().unwrap();
        // SAFETY: `data` lies inside `PinnedRegion` (registered page-locked memory), so `cuMemcpyHtoDAsync` will not
        // stage through pageable memory.
        let r = unsafe { (api.cuMemcpyHtoDAsync)(ptr, data.as_ptr() as *const std::ffi::c_void, data.len(), stream) };
        assert_eq!(r, 0, "cuMemcpyHtoDAsync failed ({r})");
    }

    // -------------------------------------------------------------------------------------------- the forward pass
    pub fn step(&mut self, token: u32) -> Vec<f32> {
        self.ram_pressure_poll();
        let draft = if self.mtp_probe.is_some() {
            self.mtp_draft(token, 1, 0.0).first().copied()
        } else {
            None
        };
        let logits = self.step_opt(token, true);
        if let (Some(d), Some(p)) = (draft, self.mtp_probe.as_mut()) {
            let top = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32);
            p.0 += 1;
            p.1 += (top == Some(d)) as u64;
        }
        logits
    }

    /// One token through this session's layers (`Tiers::stage`).  The first stage takes the token; a later one takes the previous stage's residual
    /// streams as `input` (the token again, for its position).  Returns the streams for the next stage, or the logits from the last stage.
    pub fn step_stage(&mut self, token: u32, input: Option<&[f32]>) -> Vec<f32> {
        self.layers_in = input.map(|x| x.to_vec());
        let logits = self.step_opt(token, true);
        if self.layers.1 < self.m.cfg.n_layer {
            self.layers_out.take().expect("a stage that is not the last hands its residual streams on")
        } else {
            logits
        }
    }

    /// `step_batch` through this session's layers (`Tiers::layers`), up to `batch_max` tokens: the first stage takes the tokens, a later one the previous
    /// stage's residual streams as `input` (`tokens.len() x streams x hidden` floats; the tokens again, for their positions).  A stage that is not the last
    /// returns the streams for the next (`StageOut::Streams`), the last one the logits of every row.  Needs a VRAM expert cache (a session without one steps a token at a time).
    pub fn step_batch_stage(&mut self, tokens: &[u32], input: Option<&[f32]>) -> StageOut {
        assert!(tokens.len() >= 2 && tokens.len() <= self.batch_max && self.batches(), "step_batch_stage takes 2..={} tokens and needs a VRAM expert cache", self.batch_max);
        self.layers_in = input.map(|x| x.to_vec());
        let logits = self.batch(tokens, true);
        if self.layers.1 < self.m.cfg.n_layer {
            StageOut::Streams(self.layers_out.take().expect("a stage that is not the last hands its residual streams on"))
        } else {
            StageOut::Logits(logits)
        }
    }

    /// The layers this session runs, `[lo, hi)`.
    pub fn layers(&self) -> (usize, usize) {
        self.layers
    }

    /// Makes `peer` (the session that owns the layers from where this one's end to the last: `Tiers::layers`) this session's second stage: from then on this one is
    /// the whole model to its caller (steps, batches, verify passes, rollback, snapshots, restores, resets all go through both).  Two stages only.
    pub fn attach_peer(&mut self, peer: GpuSession<'c, 'm>) -> Result<(), String> {
        let n = self.m.cfg.n_layer;
        if self.peer.is_some() {
            return Err("this session already has a second stage".into());
        }
        if self.layers.0 != 0 || self.layers.1 >= n || peer.layers != (self.layers.1, n) {
            return Err(format!("the stages do not cover the model: {:?} then {:?} of {n} layers", self.layers, peer.layers));
        }
        if self.cap != peer.cap || self.tokens != peer.tokens || peer.peer.is_some() {
            return Err("the two stages must have the same context size and the same tokens, and the second must be the last".into());
        }
        if (self.cache.slots > 0) != (peer.cache.slots > 0) {
            return Err("both stages need a VRAM expert cache, or neither (the batched path needs one)".into());
        }
        if peer.dflash.is_some() && self.tap_feat.is_none() && crate::dflash::taps().iter().any(|&t| t < self.layers.1) {
            return Err("the second stage has the drafter, so the first needs `Tiers::df_taps` to hand it the features of the taps below its end".into());
        }
        if peer.dflash.is_none() {
            // nothing to feed (the drafter did not load, or was never asked for)
            self.tap_feat = None;
        }
        self.peer = Some(Box::new(peer));
        Ok(())
    }

    /// The drafter, here or on the second stage.
    pub fn drafter(&self) -> Option<&crate::dflash::DflashModel<'c>> {
        self.dflash.as_ref().or_else(|| self.peer.as_ref().and_then(|p| p.dflash.as_ref()))
    }

    /// The second stage, when there is one.
    pub fn peer(&self) -> Option<&GpuSession<'c, 'm>> {
        self.peer.as_deref()
    }

    /// Whether a pass of `m` tokens through this pair runs as two parts (`pair_step` / `pair_batch`) rather than the first stage calling the second inside its own `step_opt` /
    /// `batch` (P0.2 of docs/PLAN_PAIR_PIPELINING_2026-11-19.md; `SHADOWZERO_PAIR_SPLIT=0`: the nested calls, as before).  The parts are the same work in the same order, so
    /// the logits do not change; what changes is that the second stage's part is a call on the second stage alone (`stage_b_*`), which a scheduler can run on its own thread.
    /// Not in the tracing / profiling / one-layer-stop modes (their hooks sit in the nested path), nor with the pipelined verify pass or the hop timer.
    fn pair_split_ok(&mut self, m: usize) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| !std::env::var("SHADOWZERO_PAIR_SPLIT").is_ok_and(|v| v == "0")) {
            return false;
        }
        if self.peer.is_none() || self.layers.0 != 0 || !hop_pinned() || hop_time() {
            return false;
        }
        if self.stop_after.is_some() || self.trace.is_some() || self.prof.is_some() || (m > 1 && self.pipeline_ok(m)) {
            return false;
        }
        self.peer.as_mut().is_some_and(|p| p.hop_ensure())
    }

    /// A pair's one-token pass: stage A's part (`step_opt` with the hand-over deferred), then stage B's.
    fn pair_step(&mut self, token: u32, with_logits: bool) -> Vec<f32> {
        self.defer_peer = true;
        let _ = self.step_opt(token, with_logits);
        self.defer_peer = false;
        let src = self.hop_src.take().expect("stage A queued a hop_src");
        let out = self.peer.as_mut().unwrap().stage_b_step(src, token, with_logits);
        self.stage_at.set(0);
        out
    }

    /// A pair's pass of several tokens: stage A's part (`batch` with the hand-over deferred), then stage B's.
    fn pair_batch(&mut self, toks: &[u32], with_logits: bool) -> Vec<Vec<f32>> {
        self.defer_peer = true;
        let _ = self.batch(toks, with_logits);
        self.defer_peer = false;
        let src = self.hop_src.take().expect("stage A queued a hop_src");
        let logits_last = self.logits_last;
        let out = self.peer.as_mut().unwrap().stage_b_batch(src, toks, with_logits, logits_last);
        self.stage_at.set(0);
        out
    }

    /// The second stage's part of a one-token pass: the first stage's hand-over, then this stage's layers and the logits.
    pub(crate) fn stage_b_step(&mut self, src: HopSrc<'c>, token: u32, with_logits: bool) -> Vec<f32> {
        self.hop_src = Some(src);
        self.step_opt(token, with_logits)
    }

    /// The second stage's part of a pass of several tokens (`logits_last`: the first stage's setting, only the last row's logits).
    pub(crate) fn stage_b_batch(&mut self, src: HopSrc<'c>, toks: &[u32], with_logits: bool, logits_last: bool) -> Vec<Vec<f32>> {
        self.hop_src = Some(src);
        self.logits_last = logits_last;
        let out = self.batch(toks, with_logits);
        self.logits_last = false;
        out
    }

    /// The start of a stage's section of a round on its own thread: binds the stage's context to this thread and, on the first stage, lets the staging cursor start again
    /// when the stream is idle (what the second stage's return used to tell it; with two requests the stream may still be running the other one's section, then the cursor
    /// just goes on, and an upload that does not fit goes the slow way).  The second stage's own syncs reset its cursor.
    pub fn section_begin(&mut self) {
        self.ctx.bind().unwrap();
        // SAFETY: a stream query on the default stream of the bound context.
        if unsafe { (self.ctx.api.cuStreamQuery)(std::ptr::null_mut()) } == 0 {
            self.stage_at.set(0);
        }
    }

    /// Whether a verify pass of `m` rows can come back as the top-64 per row (`stage_b_verify` with `top`): what `step_batch_verify_top` checks.
    pub fn top_available(&mut self, m: usize) -> bool {
        !std::env::var("SHADOWZERO_TOPK_LOGITS").is_ok_and(|v| v == "0") && self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&m) && !self.logits_last && self.top_ready()
    }

    /// The first stage's part of a verify pass (`step_batch_verify` on a pair, stage A's half): the pass is queued, what a rollback needs is recorded, the hand-over is returned.
    pub fn stage_a_verify(&mut self, tokens: &[u32]) -> HopSrc<'c> {
        let p0 = self.tokens.len();
        let keep = self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len());
        self.replay.on.set(keep);
        self.defer_peer = true;
        let _ = self.batch(tokens, false);
        self.defer_peer = false;
        self.replay.on.set(false);
        self.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        self.hop_src.take().expect("stage A queued a hop_src")
    }

    /// The second stage's part of a verify pass: the logits of every row (`top`: the top-64 of every row instead, when `top_available`; the logits are then empty).
    pub fn stage_b_verify(&mut self, src: HopSrc<'c>, tokens: &[u32], top: bool) -> (Vec<Vec<f32>>, Vec<Vec<(f32, u32)>>) {
        self.stage_b_verify_k(src, tokens, top, 64)
    }

    /// Like `stage_b_verify`, specifying the minimum exact top-k rank `need_k` for certified `HeadProxy`.
    pub fn stage_b_verify_k(&mut self, src: HopSrc<'c>, tokens: &[u32], top: bool, need_k: usize) -> (Vec<Vec<f32>>, Vec<Vec<(f32, u32)>>) {
        let p0 = self.tokens.len();
        let keep = self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len());
        self.replay.on.set(keep);
        if top {
            self.top_out.clear();
            self.set_top_k(true, need_k);
        }
        self.hop_src = Some(src);
        self.logits_last = false;
        let out = self.batch(tokens, true);
        self.replay.on.set(false);
        self.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        if top {
            self.set_top(false);
            let t = self.take_top();
            assert_eq!(t.len(), tokens.len(), "the top-64 of a verify pass came back for {} of {} rows", t.len(), tokens.len());
            return (Vec::new(), t);
        }
        (out, Vec::new())
    }

    /// Stage A half of a tree verify pass (`step_batch_verify_tree`).
    pub fn stage_a_verify_tree(&mut self, tokens: &[u32], tree: VerifyTree) -> HopSrc<'c> {
        assert_eq!(tokens.len(), tree.len, "tree length mismatch: {} tokens for {} nodes", tokens.len(), tree.len);
        assert!(tree.is_root_fork(), "unsupported verify tree topology");
        let p0 = self.tokens.len();
        let keep = self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len());
        self.replay.on.set(keep);
        self.verify_tree = Some(tree);
        self.defer_peer = true;
        let _ = self.batch(tokens, false);
        self.defer_peer = false;
        self.verify_tree = None;
        self.replay.on.set(false);
        self.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        self.hop_src.take().expect("stage A queued a hop_src")
    }

    /// Stage B half of a tree verify pass (`step_batch_verify_tree`).
    pub fn stage_b_verify_tree_k(&mut self, src: HopSrc<'c>, tokens: &[u32], tree: VerifyTree, top: bool, need_k: usize) -> (Vec<Vec<f32>>, Vec<Vec<(f32, u32)>>) {
        assert_eq!(tokens.len(), tree.len, "tree length mismatch: {} tokens for {} nodes", tokens.len(), tree.len);
        assert!(tree.is_root_fork(), "unsupported verify tree topology");
        let p0 = self.tokens.len();
        let keep = self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len());
        self.replay.on.set(keep);
        if top {
            self.top_out.clear();
            self.set_top_k(true, need_k);
        }
        self.hop_src = Some(src);
        self.logits_last = false;
        self.verify_tree = Some(tree);
        let out = self.batch(tokens, true);
        self.verify_tree = None;
        self.replay.on.set(false);
        self.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        if top {
            self.set_top(false);
            let t = self.take_top();
            assert_eq!(t.len(), tokens.len(), "the top-64 of a tree verify pass came back for {} of {} rows", t.len(), tokens.len());
            return (Vec::new(), t);
        }
        (out, Vec::new())
    }

    /// The pair taken apart for two threads (`PairParts`): makes everything the first stage's sections would otherwise reach into the second stage for (the ring, the hand-over
    /// buffers) now, so that a section touches only its own stage afterwards.  Needs a pair with conversation slots (the exact ring).
    pub fn parts(&mut self) -> Result<PairParts<'c, 'm>, String> {
        self.hop_p2p_ensure();
        let ready = self.peer.as_mut().is_some_and(|p| p.hop_ensure());
        if !ready || self.hop_ring_es != 4 || self.hop_p2p_src[0] == 0 {
            return Err("the pair cannot be taken apart: it needs the exact hop ring (conversation slots)".into());
        }
        let a: *mut GpuSession<'c, 'm> = self;
        let b: *mut GpuSession<'c, 'm> = &mut **self.peer.as_mut().unwrap();
        Ok(PairParts { a, b })
    }

    fn hop_p2p_ensure(&mut self) {
        if self.hop_p2p_init {
            return;
        }
        // `SHADOWZERO_HOP_RING=1`: the hop of a small pass (a token, a verify pass: up to `HOP_RING_ROWS` rows) goes through a ring of four mapped pinned slots as the exact FP32 it is,
        // so the first stage's scratch is free again as soon as its part of the pass is queued (the receiver reads the ring, not the scratch).  `SHADOWZERO_HOP_BF16=1`: the same
        // ring for passes up to a chunk, rounded to BF16 (inexact, off under `--exact`).
        let es = if std::env::var("SHADOWZERO_HOP_RING").is_ok_and(|v| v == "1") || self.parked.len() > 1 {
            4
        } else if std::env::var("SHADOWZERO_HOP_BF16").is_ok_and(|v| v == "1") {
            2
        } else {
            0
        };
        if !hop_pinned() || es == 0 {
            self.hop_p2p_init = true;
            return;
        }
        let src_ctx = self.ctx;
        let ch = self.m.cfg.hidden * self.m.cfg.streams;
        let rows = if es == 4 { HOP_RING_ROWS } else { hop_chunk_rows() };
        // no second stage yet (a warm-up pass before `attach_peer`): ask again at the next pass, do not give up for good
        let Some(p) = self.peer.as_mut() else { return };
        self.hop_p2p_init = true;
        if !p.hop_ensure() {
            src_ctx.bind().unwrap();
            return;
        }
        let dst_ctx = p.ctx;
        let feat_w = Self::taps_below(p.layers.0) * crate::dflash::df_hidden();
        // a slot: the residual streams of `rows` rows, then (at most) as many rows of the drafter's features
        let slot_b = (rows * (ch + feat_w) * es).next_multiple_of(4096);
        let ring = match crate::driver::PinnedHost::new(dst_ctx, 4 * slot_b) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("hop ring: {err}: the stages hand over through the pinned-buffer hop");
                src_ctx.bind().unwrap();
                return;
            }
        };
        let (mut s, mut d) = ([0u64; 4], [0u64; 4]);
        let mut mapped = true;
        for i in 0..4 {
            match (ring.dev_ptr_at(src_ctx, i * slot_b), ring.dev_ptr_at(dst_ctx, i * slot_b)) {
                (Some(a), Some(b)) => {
                    s[i] = a;
                    d[i] = b;
                }
                _ => mapped = false,
            }
        }
        if mapped {
            let hop = p.hop.as_mut().unwrap();
            self.hop_p2p_src = s;
            hop.dst_map = d;
            for i in 0..4 {
                self.hop_p2p_done_raw[i] = hop.p2p_done[i].raw();
            }
            hop.p2p_slot_bytes = slot_b;
            hop.ring = Some(ring);
            hop.ring_es = es;
            let done = std::sync::Arc::new([const { std::sync::atomic::AtomicUsize::new(0) }; 4]);
            hop.ring_done = Some(done.clone());
            self.hop_ring_done = Some(done);
            self.hop_ring_es = es;
            self.hop_ring_rows = rows;
            eprintln!("hop ring: {} through 4 mapped slots of {} KiB, passes up to {rows} rows", if es == 4 { "exact FP32" } else { "BF16 (rounded)" }, slot_b >> 10);
        } else {
            eprintln!("hop ring: the ring cannot be mapped into both cards: the stages hand over through the pinned-buffer hop");
        }
        src_ctx.bind().unwrap();
    }

    fn hop_src_make(&self, runs: Vec<(usize, usize, u64)>, feat_rows: usize) -> HopSrc<'c> {
        let use_p2p = self.hop_ring_es != 0
            && (self.hop_ring_es == 4 || self.tensor_prompt)
            && !self.in_scoped_pipe
            && self.hop_p2p_src[0] != 0
            && runs.len() == 1
            && runs[0].0 == 0
            && runs[0].1 <= self.hop_ring_rows
            && feat_rows <= self.hop_ring_rows
            && !std::env::var("SHADOWZERO_HOP_P2P").is_ok_and(|v| v == "0");
        if use_p2p {
            let seq = self.hop_p2p_slot.get();
            self.hop_p2p_slot.set(seq.wrapping_add(1));
            let slot = seq & 3;
            if seq >= 4 {
                if let Some(done) = self.hop_ring_done.as_ref() {
                    // the hop four before this one has had its unpack issued by the second stage's thread (it always has, with one thread)
                    let t0 = std::time::Instant::now();
                    while done[slot].load(std::sync::atomic::Ordering::Acquire) < seq - 3 {
                        assert!(t0.elapsed().as_secs() < 60, "hop ring: slot {slot} was never released by the second stage (hop {})", seq - 4);
                        std::thread::yield_now();
                    }
                }
                let done_ev = self.hop_p2p_done_raw[slot];
                if !done_ev.is_null() {
                    let _ = unsafe { (self.ctx.api.cuStreamWaitEvent)(std::ptr::null_mut(), done_ev, 0) };
                }
            }
            let r_rows = runs[0].1;
            let r_ptr = runs[0].2;
            let ch = self.m.cfg.hidden * self.m.cfg.streams;
            let r_elems = (r_rows * ch) as u32;
            let feat_w = self.tap_feat_width();
            let (f_ptr, f_elems, packed_feat_rows) = match self.tap_feat.as_ref() {
                Some(b) if feat_rows > 0 && feat_w > 0 => (b.ptr, (feat_rows * feat_w) as u32, feat_rows),
                _ => (r_ptr, 0u32, 0usize),
            };
            let (pack, per) = if self.hop_ring_es == 4 { ("hop_pack_f32", 4) } else { ("hop_pack_bf16", 8) };
            let blks = (r_elems + f_elems).div_ceil(256 * per);
            self.k(pack, blks, 256, &[
                Arg::Ptr(r_ptr), Arg::U32(r_elems), Arg::Ptr(f_ptr), Arg::U32(f_elems), Arg::Ptr(self.hop_p2p_src[slot]),
            ]);
            self.hop_p2p_ev[slot].record(None).unwrap();
            let _ = unsafe { (self.ctx.api.cuStreamQuery)(std::ptr::null_mut()) };
            return HopSrc {
                ctx: self.ctx,
                down_stream: self.hop_down_stream.raw(),
                compute_ev: self.hop_p2p_ev[slot].raw(),
                down_done: [self.hop_down_done[0].raw(), self.hop_down_done[1].raw()],
                runs,
                feat_ptr: self.tap_feat.as_ref().map(|b| b.ptr),
                feat_rows,
                feat_w_bytes: feat_w * 4,
                p2p_slot: Some((slot, r_rows, packed_feat_rows, feat_w, seq)),
            };
        }
        self.hop_compute_ev.record(None).unwrap();
        let _ = unsafe { (self.ctx.api.cuStreamQuery)(std::ptr::null_mut()) };
        HopSrc {
            ctx: self.ctx,
            down_stream: self.hop_down_stream.raw(),
            compute_ev: self.hop_compute_ev.raw(),
            down_done: [self.hop_down_done[0].raw(), self.hop_down_done[1].raw()],
            runs,
            feat_ptr: self.tap_feat.as_ref().map(|b| b.ptr),
            feat_rows,
            feat_w_bytes: self.tap_feat_width() * 4,
            p2p_slot: None,
        }
    }

    /// The pinned buffers of the hop, made at the first use; whether they exist.
    fn hop_ensure(&mut self) -> bool {
        if self.hop.is_none() {
            let row_b = self.m.cfg.hidden * self.m.cfg.streams * 4;
            let feat_b = Self::taps_below(self.layers.0) * crate::dflash::df_hidden() * 4;
            let bytes = HOP_CHUNK_ROWS * row_b.max(feat_b) + crate::dflash::DF_ROWS * feat_b.max(row_b);
            let b0 = match crate::driver::PinnedHost::new(self.ctx, bytes) {
                Ok(buf) => buf,
                Err(err) => {
                    eprintln!("hop: {err}: the stages hand over through host vectors");
                    return false;
                }
            };
            let b1 = if !std::env::var("SHADOWZERO_HOP_PINGPONG").is_ok_and(|v| v == "0") {
                crate::driver::PinnedHost::new(self.ctx, bytes).ok()
            } else {
                None
            };
            let (e0, e1, pe0, pe1, pe2, pe3, s) = match (
                self.ctx.event(),
                self.ctx.event(),
                self.ctx.event(),
                self.ctx.event(),
                self.ctx.event(),
                self.ctx.event(),
                self.ctx.stream(),
            ) {
                (Ok(e0), Ok(e1), Ok(pe0), Ok(pe1), Ok(pe2), Ok(pe3), Ok(s)) => (e0, e1, pe0, pe1, pe2, pe3, s),
                _ => {
                    eprintln!("hop: event/stream init failed: the stages hand over through host vectors");
                    return false;
                }
            };
            self.hop = Some(HopPipe {
                bufs: [Some(b0), b1],
                up_done: [e0, e1],
                p2p_done: [pe0, pe1, pe2, pe3],
                dst_map: [0; 4],
                p2p_slot_bytes: 0,
                ring: None,
                ring_es: 0,
                ring_done: None,
                up_stream: s,
                slot: 0,
            });
        }
        true
    }

    /// The second stage: the first one's `m` rows of residual streams (and its drafter feature rows) into this stage's row storage (`row_ptr(j)`), copied down into
    /// the double-buffered pinned host staging and up into its own row storage in chunks asynchronously.  Returns whether the feature rows were taken (`own_feat_rows` =
    /// the rows this stage's taps are about to fill: they must be the same ones).
    fn hop_pull(&mut self, src: &HopSrc<'c>, row_ptr: &dyn Fn(usize) -> u64, own_feat_rows: usize) -> bool {
        self.hop_pull_on(src, row_ptr, own_feat_rows, false)
    }

    fn hop_pull_on(&mut self, src: &HopSrc<'c>, row_ptr: &dyn Fn(usize) -> u64, own_feat_rows: usize, use_up_stream: bool) -> bool {
        let row_b = self.m.cfg.hidden * self.m.cfg.streams * 4;
        if let Some((slot, r_rows, src_feat_rows, src_feat_w, seq)) = src.p2p_slot {
            let contig = r_rows <= 1 || (0..r_rows).all(|j| row_ptr(j) == row_ptr(0) + (j * row_b) as u64);
            let dst_dptr = self.hop.as_ref().map_or(0, |h| h.dst_map[slot]);
            if contig && dst_dptr != 0 {
                let timed = hop_time();
                let t0 = timed.then(std::time::Instant::now);
                self.ctx.bind().unwrap();
                let up_s_raw = if use_up_stream {
                    self.hop.as_ref().unwrap().up_stream.raw()
                } else {
                    std::ptr::null_mut()
                };
                let wr = unsafe { (self.ctx.api.cuStreamWaitEvent)(up_s_raw, src.compute_ev, 0) };
                if wr != 0 {
                    src.ctx.bind().unwrap();
                    let r = unsafe { (src.ctx.api.cuEventSynchronize)(src.compute_ev) };
                    assert_eq!(r, 0, "hop_p2p: cuEventSynchronize failed ({r})");
                    self.ctx.bind().unwrap();
                }
                let r_elems = (r_rows * self.m.cfg.hidden * self.m.cfg.streams) as u32;
                let feat_dst_w = Self::taps_below(self.layers.0) * crate::dflash::df_hidden();
                // the answer of the chunked path: with a feature buffer on each side the rows must match to be taken; with none (a first stage below the first tap: the second
                // captures every row itself) the drafter's rows are fine as long as there are some
                let both = src.feat_ptr.is_some() && self.dflash.is_some();
                let copy_feats = both && own_feat_rows > 0 && src_feat_rows == own_feat_rows && src_feat_w > 0 && feat_dst_w >= src_feat_w;
                let feats_ok = if both { copy_feats } else { own_feat_rows > 0 };
                let (f_dst_ptr, f_elems) = if copy_feats {
                    (self.dflash.as_ref().unwrap().bufs.feat.ptr, (src_feat_rows * src_feat_w) as u32)
                } else {
                    (row_ptr(0), 0u32)
                };
                let (unpack, per) = if self.hop.as_ref().unwrap().ring_es == 4 { ("hop_unpack_f32", 4) } else { ("hop_unpack_bf16", 8) };
                let blks = (r_elems + f_elems).div_ceil(256 * per);
                let up_s_opt = if use_up_stream {
                    Some(&self.hop.as_ref().unwrap().up_stream)
                } else {
                    None
                };
                unsafe {
                    self.fw.launch(unpack, (blks, 1, 1), (256, 1, 1), 0, up_s_opt, &[
                        Arg::Ptr(dst_dptr), Arg::Ptr(row_ptr(0)), Arg::U32(r_elems),
                        Arg::Ptr(f_dst_ptr), Arg::U32(f_elems),
                      Arg::U32(src_feat_w.max(1) as u32), Arg::U32(crate::dflash::df_nfeat() as u32),
                    ]).unwrap_or_else(|e| panic!("{unpack}: {e}"));
                }
                let hop = self.hop.as_mut().unwrap();
                let r = unsafe { (self.ctx.api.cuEventRecord)(hop.p2p_done[slot].raw(), up_s_raw) };
                assert_eq!(r, 0, "hop_p2p: cuEventRecord(p2p_done) failed ({r})");
                if let Some(done) = hop.ring_done.as_ref() {
                    done[slot].store(seq + 1, std::sync::atomic::Ordering::Release);
                }
                if use_up_stream {
                    let bi = slot & 1;
                    let r = unsafe { (self.ctx.api.cuEventRecord)(hop.up_done[bi].raw(), up_s_raw) };
                    assert_eq!(r, 0, "hop_p2p: cuEventRecord(up_done) failed ({r})");
                    let _ = unsafe { (self.ctx.api.cuStreamQuery)(up_s_raw) };
                }
                if let Some(t0) = t0 {
                    hop_add(5, t0.elapsed().as_nanos() as u64);
                    hop_report();
                }
                return feats_ok;
            }
        }
        if let Some((slot, _, _, _, seq)) = src.p2p_slot {
            if let Some(done) = self.hop.as_ref().and_then(|h| h.ring_done.as_ref()) {
                done[slot].store(seq + 1, std::sync::atomic::Ordering::Release);
            }
        }
        let feat_ptr = self.dflash.as_ref().map(|d| d.bufs.feat.ptr);
        let feat_dst_w_bytes = Self::taps_below(self.layers.0) * crate::dflash::df_hidden() * 4;
        let dst_ctx = self.ctx;
        let hop = self.hop.as_mut().expect("hop_ensure first");
        hop.pull(dst_ctx, row_b, feat_ptr, feat_dst_w_bytes, src, row_ptr, own_feat_rows, use_up_stream)
    }

    pub fn step_prefill(&mut self, token: u32) {
        let prev = self.in_prefill;
        self.in_prefill = true;
        self.step_opt(token, false);
        self.in_prefill = prev;
    }

    pub fn step_opt(&mut self, token: u32, with_logits: bool) -> Vec<f32> {
        if !self.defer_peer && self.pair_split_ok(1) {
            return self.pair_step(token, with_logits);
        }
        assert!(self.tokens.len() < self.cap, "this session was made for {} positions", self.cap);
        self.tokens.push(token);
        self.routing.tokens += 1;
        self.mark("between steps (host)");
        let c = &self.m.cfg;
        let (h, cs) = (c.hidden, c.streams);

        let (lo, hi) = self.layers;
        if lo == 0 {
            let emb = match self.picture_row(self.tokens.len() - 1) {
                Some(r) => r.to_vec(),
                None => {
                    let (t, bytes) = self.m.dense("token_embd.weight");
                    let (qk, qb) = t.ty.block().unwrap();
                    let rb = (t.dims[0] / qk * qb) as usize;
                    let mut x = vec![0f32; h];
                    dequantize(t.ty, &bytes[token as usize * rb..(token as usize + 1) * rb], &mut x).unwrap();
                    x
                }
            };
            self.upload_to(self.b.e.ptr, &f32s(&emb));
            self.k1("broadcast", h * cs, &[Arg::Ptr(self.b.e.ptr), Arg::Ptr(self.b.r.ptr), Arg::U32(h as u32), Arg::U32(cs as u32)]);
            self.rec_host("embed".into(), &emb);
        } else {
            // a later stage starts from the previous one's residual streams
            if let Some(src) = self.hop_src.take() {
                let rp = self.b.r.ptr;
                self.df_feat_ok = self.hop_pull(&src, &|_| rp, 1);
            } else {
                let r = self.layers_in.take().expect("a stage after the first needs the previous stage's residual streams (step_stage)");
                assert_eq!(r.len(), h * cs, "the residual streams are {} floats", h * cs);
                let t_hop = hop_time().then(std::time::Instant::now);
                self.upload_to(self.b.r.ptr, &f32s(&r));
                self.feat_in_upload(1);
                if let Some(t) = t_hop {
                    hop_add(5, t.elapsed().as_nanos() as u64);
                    hop_report();
                }
            }
        }
        self.mark("embedding");

        let graphs = self.graphs_on && self.trace.is_none() && self.stop_after.is_none() && self.prof.is_none()
            && self.hook.is_none() && self.prefetch.is_none() && self.pregate.is_none() && self.cache.slots > 0;
        let mut rn_ready = false;
        let sched_len = self.schedule.len();
        for idx in 0..sched_len {
            let step = self.schedule[idx];
            let (l, slot) = (step.phys, step.slot);
            if self.stop_after == Some(l) {
                self.hc_read("output_hc", false, rn_ready);
                self.rec("final_u".into(), self.b.u.ptr, h);
                return vec![];
            }
            if l == c.ple_layer {
                self.ple(l);
                self.k1("add", h * cs, &[Arg::Ptr(self.b.r.ptr), Arg::Ptr(self.b.gv.ptr), Arg::U32((h * cs) as u32)]);
                self.rec(format!("layer{l}.ple"), self.b.gv.ptr, h * cs);
                rn_ready = false;
            }
            if graphs && !c.is_attention(l) && l != c.ple_layer {
                // everything up to the router read is the same launches every token: one graph
                self.graph_segment((slot, rn_ready), |s| {
                    s.hc_read(&format!("blk.{l}.hc_attn"), true, rn_ready);
                    s.delta_net(l, slot);
                    s.hc_write_norm(&format!("blk.{l}.hc_ffn_norm.weight"));
                    s.hc_read(&format!("blk.{l}.hc_ffn"), true, true);
                    s.moe_router(l);
                });
                self.moe(l, true);
            } else {
                self.hc_read(&format!("blk.{l}.hc_attn"), true, rn_ready);
                self.rec(format!("layer{l}.attn_hc_u"), self.b.u.ptr, h);
                if c.is_attention(l) {
                    self.attention(l, slot);
                } else {
                    self.delta_net(l, slot);
                }
                self.rec(format!("layer{l}.mixer"), self.b.y.ptr, h);
                self.hc_write_norm(&format!("blk.{l}.hc_ffn_norm.weight"));
                self.hc_read(&format!("blk.{l}.hc_ffn"), true, true);
                self.rec(format!("layer{l}.mlp_hc_u"), self.b.u.ptr, h);
                self.moe(l, false);
            }
            self.rec(format!("layer{l}.moe"), self.b.y.ptr, h);
            let next_step = self.schedule.get(idx + 1).copied();
            let stop_next = next_step.is_some_and(|ns| self.stop_after == Some(ns.phys));
            if next_step.is_some_and(|ns| ns.phys == c.ple_layer) || (next_step.is_none() && hi < c.n_layer) {
                // the PLE layer's input, or the end of this stage: plain write
                self.hc_write();
                rn_ready = false;
            } else if let (Some(ns), false) = (next_step, stop_next) {
                self.hc_write_norm(&format!("blk.{}.hc_attn_norm.weight", ns.phys));
                rn_ready = true;
            } else {
                self.hc_write_norm("output_hc_norm.weight");
                rn_ready = true;
            }
            self.rec(format!("layer{l}.out"), self.b.r.ptr, h * cs);
            let step_pos = self.tokens.len().saturating_sub(1);
            if self.apply_residual_hook(l, self.b.r.ptr, 1, step_pos) {
                rn_ready = false;
            }
            if self.df_feat().is_some() {
                self.df_capture(l, self.b.r.ptr, 1);
            }
        }
        if !self.in_prefill && !self.replay.on.get() {
            self.maybe_adapt(1);
        }
        if hi < c.n_layer {
            // not the last stage: the streams go to the next one (and the drafter's features of the taps in this stage's layers)
            if hop_pinned() {
                self.hop_p2p_ensure();
                let src = self.hop_src_make(vec![(0, 1, self.b.r.ptr)], 1);
                if self.defer_peer {
                    // stage A's part of a pair's pass (`pair_step`): the hand-over stays here for the second stage's part
                    self.hop_src = Some(src);
                    return vec![];
                }
                if let Some(p) = self.peer.as_mut().and_then(|p| if p.hop_ensure() { Some(p) } else { None }) {
                    if hop_time() {
                        hop_rows(1);
                        let t0 = std::time::Instant::now();
                        self.ctx.synchronize().unwrap();
                        hop_add(3, t0.elapsed().as_nanos() as u64);
                        hop_add(0, 1);
                        hop_add(1, 1);
                hop_add(2, (h * cs * 4 + src.feat_ptr.map_or(0, |_| crate::dflash::df_nfeat() * 4)) as u64);
                    }
                    p.hop_src = Some(src);
                    let out = p.step_opt(token, with_logits);
                    self.stage_at.set(0);
                    return out;
                }
            }
            let t_hop = hop_time().then(|| {
                hop_rows(1);
                let t0 = std::time::Instant::now();
                self.ctx.synchronize().unwrap();
                hop_add(3, t0.elapsed().as_nanos() as u64);
                std::time::Instant::now()
            });
            let mut out = vec![0u8; h * cs * 4];
            self.download(self.b.r.ptr, &mut out);
            let feats = self.tap_feats_out(1);
            if let Some(t) = t_hop {
                hop_add(0, 1);
                hop_add(1, 1);
                hop_add(2, (out.len() + feats.as_ref().map_or(0, |f| f.len() * 4)) as u64);
                hop_add(4, t.elapsed().as_nanos() as u64);
            }
            if let Some(p) = self.peer.as_mut() {
                p.layers_in = Some(floats(&out));
                p.feat_in = feats;
                return p.step_opt(token, with_logits);
            }
            self.layers_out = Some(floats(&out));
            return vec![];
        }
        if self.mtp.is_some() {
            self.mtp_observe(self.b.r.ptr, &[token], self.tokens.len() - 1);
        }
        if self.dflash.is_some() {
            self.dflash_observe(1, self.tokens.len() - 1);
        }
        if !with_logits {
            return vec![];
        }
        self.hc_read("output_hc", false, rn_ready);
        self.rec("final_u".into(), self.b.u.ptr, h);
        if self.top_want && self.top_ready() && self.head_top_at(self.b.u.ptr, h, self.b.logits.ptr, 1, self.top_need_k) {
            self.mark(if self.has_cert_head_proxy() { "head(q8cert) + top 64 down" } else { "head(q2p) + top 64 down" });
            return vec![];
        }
        self.mv("output.weight", self.b.u.ptr, self.b.logits.ptr);
        if self.top_want && self.topk_rows_at(self.b.logits.ptr, 1, c.vocab) {
            self.mark("head + top 64 down");
            return vec![];
        }
        let mut out = vec![0u8; c.vocab * 4];
        self.download(self.b.logits.ptr, &mut out);
        self.mark("head + logits down");
        floats(&out)
    }

    /// The hyper-connection read: u (and g, with `inject`) from the streams r.
    /// Applies opt-in residual tracing (`SHADOWZERO_TRACE_RES`) and/or additive steering (`SHADOWZERO_STEER`)
    /// after layer `l` outputs `m` rows at `r_ptr`. Returns `true` if `r_ptr` was modified.
    fn apply_residual_hook(&mut self, l: usize, r_ptr: u64, m: usize, pos0: usize) -> bool {
        let Some(mut hook) = self.hook.take() else { return false };
        let c = &self.m.cfg;
        let (h, cs) = (c.hidden, c.streams);
        if hook.traces(l) {
            if let Ok(tbuf_ptr) = hook.ensure_trace_buf(self.ctx, m) {
                self.k2(
                    "df_capture",
                    (h as u32).div_ceil(256),
                    m as u32,
                    256,
                    &[Arg::Ptr(r_ptr), Arg::Ptr(tbuf_ptr), Arg::U32(0), Arg::U32(h as u32), Arg::U32(cs as u32), Arg::U32(h as u32)],
                );
                let mut bytes = vec![0u8; m * h * 4];
                self.download(tbuf_ptr, &mut bytes);
                let vals = floats(&bytes);
                if let Some(writer) = hook.trace_out.as_mut() {
                    for j in 0..m {
                        let row_slice = &vals[j * h..(j + 1) * h];
                        let _ = writer.append(l, pos0 + j, row_slice);
                    }
                }
            }
        }
        let steered = if let Some((vec_ptr, scale)) = hook.steer_for(l) {
            self.k2(
                "steer_residual",
                (h as u32).div_ceil(256),
                m as u32,
                256,
                &[Arg::Ptr(r_ptr), Arg::Ptr(vec_ptr), Arg::F32(scale), Arg::U32(h as u32), Arg::U32(cs as u32)],
            );
            true
        } else {
            false
        };
        self.hook = Some(hook);
        steered
    }

    fn hc_read(&self, p: &str, inject: bool, skip_norm: bool) {
        let b = &self.b;
        if !skip_norm {
            self.hc_norm(p, b.r.ptr, b.rn.ptr);
        }
        let c = &self.m.cfg;
        let (h, cs) = (c.hidden as u32, c.streams as u32);
        let r_down = c.hc_rank as u32;
        let (w_inj, r_inj) = if inject {
            (self.w[&format!("{p}_inject.weight")].ptr, cs)
        } else {
            (0, 0)
        };
        if self.hc_q8 {
            unsafe {
                self.mvp.launch("hc8_down_inject_m1", ((r_down + r_inj).div_ceil(2), 1, 1), (256, 1, 1), 0, self.ls(), &[
                    Arg::Ptr(self.w[&format!("{p}_down.weight")].ptr), Arg::Ptr(b.down.ptr), Arg::U32(r_down),
                    Arg::U32(r_down), Arg::Ptr(w_inj), Arg::Ptr(b.g.ptr), Arg::U32(r_inj), Arg::U32(cs),
                    Arg::Ptr(b.rn.ptr), Arg::U32(h * cs), Arg::U32(h * cs), Arg::F32(cs as f32), Arg::U32(1),
                ]).unwrap_or_else(|err| panic!("hc8_down_inject_m1: {err}"));
            }
            self.hc_up_mix(p, b.down.ptr, c.hc_rank, b.rn.ptr, h as usize * cs as usize, b.u.ptr, h as usize, 1);
            return;
        }
        unsafe {
            let (entry, per_block) = if self.fast_order { ("hc_down_inject_fast_bf16", 2) } else { ("hc_down_inject_bf16", 8) };
            self.mvp.launch(entry, ((r_down + r_inj).div_ceil(per_block), 1, 1), (256, 1, 1), 0, self.ls(), &[
                Arg::Ptr(self.w[&format!("{p}_down.weight")].ptr), Arg::Ptr(b.down.ptr), Arg::U32(r_down),
                Arg::Ptr(w_inj), Arg::Ptr(b.g.ptr), Arg::U32(r_inj),
                Arg::Ptr(b.rn.ptr), Arg::U32(h * cs), Arg::F32(cs as f32),
            ]).unwrap_or_else(|err| panic!("hc_down_inject_bf16: {err}"));
        }
        if self.fuse & 2 != 0 && self.fast_order {
            self.hc_up_mix(p, b.down.ptr, c.hc_rank, b.rn.ptr, h as usize * cs as usize, b.u.ptr, h as usize, 1);
        } else {
            self.mv(&format!("{p}_up.weight"), b.down.ptr, b.up.ptr);
            self.hc_mix(b.rn.ptr, b.up.ptr, b.u.ptr);
        }
    }

    /// u = the hyper-connection mix of rn and sigmoid(W_up down) for m rows (`hc_up_mix_cols` / `hc8_up_mix_*`): the up-projection
    /// never leaves the kernel.  Rows are ds / rs / us floats apart.
    #[allow(clippy::too_many_arguments)]
    fn hc_up_mix(&self, p: &str, down: u64, ds: usize, rn: u64, rs: usize, u: u64, us: usize, m: usize) {
        let c = &self.m.cfg;
        let (h, cs, rank) = (c.hidden as u32, c.streams as u32, c.hc_rank as u32);
        let w = self.w[&format!("{p}_up.weight")].ptr;
        for j0 in (0..m).step_by(COLS_MAX) {
            let n = (m - j0).min(COLS_MAX) as u32;
            let entry = if self.hc_q8 {
                if n == 1 { "hc8_up_mix_m1" } else if n <= 4 { "hc8_up_mix_m4" } else { "hc8_up_mix_cols" }
            } else {
                "hc_up_mix_cols"
            };
            // SAFETY: h x streams BF16 or hc8 rows of `rank` weights; n rows of down (rank floats), rn (h * streams) and u (h).
            unsafe {
                self.mvp.launch(entry, (h.div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(), &[
                    Arg::Ptr(w), Arg::Ptr(down + (j0 * ds * 4) as u64), Arg::U32(ds as u32), Arg::Ptr(rn + (j0 * rs * 4) as u64),
                    Arg::U32(rs as u32), Arg::Ptr(u + (j0 * us * 4) as u64), Arg::U32(us as u32), Arg::U32(h), Arg::U32(cs),
                    Arg::U32(rank), Arg::U32(n)])
            }
            .unwrap_or_else(|err| panic!("{entry}: {err}"));
        }
    }

    /// The head-wise gated RMSNorm of the DeltaNet output for the batch's m rows (`bb.o` normalized in place, gated by `bb.z`): for heads of 128 a warp a (head, row) with the
    /// block tree's sum order in registers (bit for bit the same; `SHADOWZERO_GN_W=0` keeps the block-a-head kernel).
    fn gated_norm_rows(&self, weight: &str, d: usize, vh: usize, vd: usize, m: usize) {
        let bb = &self.bb;
        let eps = self.m.cfg.eps;
        if d == 128 && !std::env::var("SHADOWZERO_GN_W").is_ok_and(|v| v == "0") {
            self.k2(self.nk("gated_rmsnorm_rows_w", "gated_rmsnorm_rows_wf"), (vh as u32).div_ceil(4), m as u32, 128, &[Arg::Ptr(bb.o.ptr), Arg::Ptr(self.sv(weight)), Arg::Ptr(bb.z.ptr),
                                                                                    Arg::U32(d as u32), Arg::F32(eps), Arg::U32(vd as u32), Arg::U32(vh as u32)]);
        } else {
            self.k2("gated_rmsnorm_rows", vh as u32, m as u32, 128, &[Arg::Ptr(bb.o.ptr), Arg::Ptr(self.sv(weight)), Arg::Ptr(bb.z.ptr),
                                                                     Arg::U32(d as u32), Arg::F32(eps), Arg::U32(vd as u32)]);
        }
    }

    /// `name_f` (the float kernel, no FP64: docs/STATUS.md 2026-11-05 (37)) with `--tensor-prompt`, unless `SHADOWZERO_NORM_F32=0`; `name` otherwise.
    fn nk(&self, name: &'static str, f32name: &'static str) -> &'static str {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.tensor_prompt && *ON.get_or_init(|| !std::env::var("SHADOWZERO_NORM_F32").is_ok_and(|v| v == "0")) { f32name } else { name }
    }

    fn hc_norm(&self, p: &str, r: u64, rn: u64) {
        let c = &self.m.cfg;
        self.k("rmsnorm_groups", c.streams as u32, 256, &[Arg::Ptr(r), Arg::Ptr(self.sv(&format!("{p}_norm.weight"))),
                                                          Arg::Ptr(rn), Arg::U32(c.hidden as u32), Arg::F32(c.eps)]);
    }

    fn hc_mix(&self, rn: u64, up: u64, u: u64) {
        let c = &self.m.cfg;
        self.k1("hc_mix", c.hidden, &[Arg::Ptr(rn), Arg::Ptr(up), Arg::Ptr(u), Arg::U32(c.hidden as u32),
                                      Arg::U32(c.streams as u32)]);
    }

    fn hc_write(&self) {
        self.hc_write_at(self.b.r.ptr, self.b.g.ptr, self.b.y.ptr);
    }

    fn hc_write_at(&self, r: u64, g: u64, y: u64) {
        let c = &self.m.cfg;
        self.k1("hc_write", c.hidden * c.streams, &[Arg::Ptr(r), Arg::Ptr(g), Arg::Ptr(y), Arg::U32(c.hidden as u32),
                                                   Arg::U32(c.streams as u32)]);
    }

    fn hc_write_norm(&self, next_norm: &str) {
        self.hc_write_norm_at(next_norm, self.b.r.ptr, self.b.g.ptr, self.b.y.ptr, self.b.rn.ptr);
    }

    fn hc_write_norm_at(&self, next_norm: &str, r: u64, g: u64, y: u64, rn: u64) {
        let c = &self.m.cfg;
        self.k("hc_write_rmsnorm_groups", c.streams as u32, 256, &[
            Arg::Ptr(r), Arg::Ptr(g), Arg::Ptr(y), Arg::Ptr(self.sv(next_norm)), Arg::Ptr(rn), Arg::U32(c.hidden as u32),
            Arg::F32(c.eps)]);
    }

    fn delta_net(&self, l: usize, slot: usize) {
        let b = &self.b;
        let p = format!("blk.{l}");
        self.mv_pair(&format!("{p}.attn_qkv.weight"), b.qkv.ptr, &format!("{p}.attn_gate.weight"), b.z.ptr, b.u.ptr);
        self.mv_pair(&format!("{p}.ssm_beta.weight"), b.beta.ptr, &format!("{p}.ssm_alpha.weight"), b.alpha.ptr, b.u.ptr);
        self.delta_mid(l, slot, b.qkv.ptr, b.z.ptr, b.beta.ptr, b.alpha.ptr, b.o.ptr);
        self.mv(&format!("{p}.ssm_out.weight"), b.o.ptr, b.y.ptr);
    }

    /// DeltaNet's per-token part, in order: the conv window, the q/k norms, the state update, the gated norm into o.
    fn delta_mid(&self, l: usize, slot: usize, qkv: u64, z: u64, beta: u64, alpha: u64, o: u64) {
        let c = &self.m.cfg;
        let b = &self.b;
        let p = format!("blk.{l}");
        let (kh, vh, d) = (c.ssm_k_heads, c.ssm_v_heads, c.ssm_head_dim);
        let kd = kh * d;
        let ch = 2 * kd + vh * d;
        let (s, conv) = self.delta[slot].as_ref().unwrap();
        self.k1("conv_silu_step", ch, &[Arg::Ptr(qkv), Arg::Ptr(conv.ptr), Arg::Ptr(self.sv(&format!("{p}.ssm_conv1d.weight"))),
                                       Arg::Ptr(b.x.ptr), Arg::U32(ch as u32), Arg::U32(c.conv_k as u32)]);
        self.k("l2norm_qk_heads", (2 * kh) as u32, 128, &[
            Arg::Ptr(b.x.ptr), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32((d as f32).sqrt())]);
        self.k("delta_step", vh as u32, d as u32, &[
            Arg::Ptr(b.x.ptr), Arg::Ptr(b.x.ptr + (kd * 4) as u64), Arg::Ptr(b.x.ptr + (2 * kd * 4) as u64),
            Arg::Ptr(beta), Arg::Ptr(alpha), Arg::Ptr(self.sv(&format!("{p}.ssm_a"))),
            Arg::Ptr(self.sv(&format!("{p}.ssm_dt.bias"))), Arg::Ptr(s.ptr), Arg::Ptr(o), Arg::U32(kh as u32),
            Arg::U32(d as u32)]);
        self.k("gated_rmsnorm_heads", vh as u32, 128, &[Arg::Ptr(o), Arg::Ptr(self.sv(&format!("{p}.ssm_norm.weight"))),
                                                       Arg::Ptr(z), Arg::U32(d as u32), Arg::F32(c.eps)]);
    }

    fn attention(&mut self, l: usize, slot: usize) {
        let p = format!("blk.{l}");
        let c = &self.m.cfg;
        let (nkv, hd, id) = (c.n_kv_head, c.head_dim, c.idx_dim);
        let pos = self.tokens.len() - 1;
        let (qg, kk, iq, ao) = (self.b.qg.ptr, self.b.kk.ptr, self.b.iq.ptr, self.b.ao.ptr);
        {
            let b = &self.b;
            let at = self.attn[slot].as_ref().unwrap();
            let raw_slot = at.raw.ptr + (pos * id * 4) as u64;
            self.mv(&format!("{p}.attn_q.weight"), b.u.ptr, qg);
            if let Some(vq) = self.kv_fmt.v_quant_kernel() {
                // ao has qd >= kvd floats and is unused until attention writes outputs at the end of attention_mid
                self.mv_pair(&format!("{p}.attn_k.weight"), kk, &format!("{p}.attn_v.weight"), ao, b.u.ptr);
                self.k2(vq, nkv as u32, 1, 128, &[
                    Arg::Ptr(ao), Arg::Ptr(at.v.ptr), Arg::U32(pos as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(1)]);
            } else {
                let v_dst = at.v.ptr + (pos * nkv * hd * 4) as u64;
                self.mv_pair(&format!("{p}.attn_k.weight"), kk, &format!("{p}.attn_v.weight"), v_dst, b.u.ptr);
            }
            self.mv_pair(&format!("{p}.indexer.q_proj.weight"), iq, &format!("{p}.indexer.k_proj.weight"), raw_slot, b.u.ptr);
        }
        self.attention_mid(l, slot, pos, qg, kk, iq, ao);
        self.mv(&format!("{p}.attn_output.weight"), ao, self.b.y.ptr);
    }

    /// Attention's per-position part, once its projections are in (v and the indexer key already in the caches at
    /// `pos`): q/k norms and RoPE (k into the cache), the indexer's pooled blocks and selection, attention over the
    /// positions <= pos into ao.
    fn attention_mid(&mut self, l: usize, slot: usize, pos: usize, qg: u64, kk: u64, iq: u64, ao: u64) {
        let c = &self.m.cfg;
        let p = format!("blk.{l}");
        let (nh, nkv, hd) = (c.n_head, c.n_kv_head, c.head_dim);
        let (id, ratio) = (c.idx_dim, c.compress[l].max(1));
        let (rd, th, eps) = (c.rope_dims as u32, c.rope_theta as f32, c.eps);
        {
            let b = &self.b;
            let at = self.attn[slot].as_ref().unwrap();
            if self.kv_fmt != KvFormat::F32 {
                self.k2(self.kv_fmt.qgk_kernel(false, false), (nh + nkv) as u32, 1, 128, &[
                    Arg::Ptr(qg), Arg::Ptr(b.q.ptr), Arg::Ptr(b.gate.ptr), Arg::Ptr(self.sv(&format!("{p}.attn_q_norm.weight"))),
                    Arg::Ptr(kk), Arg::Ptr(at.k.ptr), Arg::Ptr(self.sv(&format!("{p}.attn_k_norm.weight"))),
                    Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(pos as u32), Arg::U32(rd), Arg::F32(th)]);
            } else {
                let k_off = (pos * nkv * hd * 4) as u64;
                self.k("head_norm_rope_qgk", (nh + nkv) as u32, 128, &[
                    Arg::Ptr(qg), Arg::Ptr(b.q.ptr), Arg::Ptr(b.gate.ptr), Arg::Ptr(self.sv(&format!("{p}.attn_q_norm.weight"))),
                    Arg::Ptr(kk), Arg::Ptr(at.k.ptr + k_off), Arg::Ptr(self.sv(&format!("{p}.attn_k_norm.weight"))),
                    Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(pos as u32), Arg::U32(rd), Arg::F32(th)]);
            }
        }
        // complete blocks get their pooled keys once
        let n = pos + 1;
        let nb = n / ratio;
        let done = self.attn[slot].as_ref().unwrap().nblocks;
        for blk in done..nb {
            let at = self.attn[slot].as_ref().unwrap();
            self.k("pool_block", 1, 128, &[
                Arg::Ptr(at.raw.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(self.sv(&format!("{p}.indexer.k_norm.weight"))),
                Arg::U32(blk as u32), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th)]);
        }
        self.attn[slot].as_mut().unwrap().nblocks = nb;
        let keep = c.idx_budget / ratio;
        let selected: Option<Vec<u32>> = (nb > keep).then(|| {
            let b = &self.b;
            let at = self.attn[slot].as_ref().unwrap();
            self.k("head_norm_rope", c.idx_heads as u32, 128, &[
                Arg::Ptr(iq), Arg::U32(id as u32), Arg::Ptr(b.iqn.ptr), Arg::U32(id as u32),
                Arg::Ptr(self.sv(&format!("{p}.indexer.q_norm.weight"))), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(pos as u32),
                Arg::U32(rd), Arg::F32(th)]);
            self.k1("index_scores", nb, &[Arg::Ptr(b.iqn.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(b.scores.ptr), Arg::U32(nb as u32),
                                          Arg::U32(c.idx_heads as u32), Arg::U32(id as u32)]);
            let mut sb = vec![0u8; nb * 4];
            self.download(b.scores.ptr, &mut sb);
            let mut scored: Vec<(f32, usize)> = floats(&sb).into_iter().zip(0..nb).collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            let mut toks: Vec<u32> = scored[..keep].iter().flat_map(|&(_, blk)| (blk * ratio) as u32..((blk + 1) * ratio) as u32).collect();
            toks.extend((nb * ratio) as u32..n as u32);
            toks.sort_unstable();
            toks
        });
        let (tptr, ntok) = match &selected {
            Some(t) => {
                self.upload_to(self.b.toks.ptr, &t.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                (self.b.toks.ptr, t.len())
            }
            None => (0, n),
        };
        {
            let b = &self.b;
            let at = self.attn[slot].as_ref().unwrap();
            let ak = self.kv_fmt.decode_kernel();
            self.k(ak, nh as u32, 256, &[
                Arg::Ptr(b.q.ptr), Arg::Ptr(at.k.ptr), Arg::Ptr(at.v.ptr), Arg::Ptr(tptr), Arg::U32(ntok as u32),
                Arg::Ptr(b.gate.ptr), Arg::Ptr(ao), Arg::Ptr(b.scratch.ptr), Arg::U32(self.cap as u32),
                Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32((nh / nkv) as u32)]);
        }
        if self.trace.is_some() {
            let mut row = vec![-1f32; c.idx_budget + ratio - 1];
            let all: Vec<u32> = selected.unwrap_or_else(|| (0..n as u32).collect());
            for (r, &t) in row.iter_mut().zip(&all) {
                *r = t as f32;
            }
            self.rec_host(format!("layer{l}.selected"), &row);
        }
    }

    /// Queues missing experts for layer `l`: claims and batches all pinned RAM-tier DMA transfers into a single
    /// `upload_batch` (`cuMemcpyBatchAsync`) call on `copy_stream` first (so subsequent `promote_slot` calls cannot evict
    /// experts in this batch), and queues any file-tier misses in `self.pending` for `read_drive`.
    fn fetch_experts_batch(&mut self, l: usize, items: &[(usize, usize, [u64; 3])], names: &[String; 3], sizes: &[usize]) {
        if std::env::var_os("SHADOWZERO_TIMING_NO_COPIES").is_some() || items.is_empty() {
            return;
        }
        let total = sizes[0] + sizes[1] + sizes[2];
        let part_offs = [0usize, sizes[0], sizes[0] + sizes[1]];
        let mut dsts = Vec::with_capacity(items.len() * 3);
        let mut srcs = Vec::with_capacity(items.len() * 3);
        let mut host_srcs = Vec::with_capacity(items.len() * 3);
        let mut lens = Vec::with_capacity(items.len() * 3);
        let mut misses: Vec<(usize, usize, [u64; 3])> = Vec::new();
        let mut ram_n = 0u64;
        for &(e, slot_idx, dst) in items {
            if let Some(&off) = self.ram.at.get(&(l, e)) {
                if let Some(&r_idx) = self.ram.ring_by_off.get(&off) {
                    self.ram.ring_ref[r_idx] = true;
                    self.ram.claimed.insert(off);
                }
                let region = self.ram.region.as_ref().unwrap();
                let src = region.slice(off, total);
                let src_dev = region.dev_addr(off);
                let src_host = src.as_ptr() as u64;
                let contiguous = dst[1] == dst[0] + sizes[0] as u64 && dst[2] == dst[1] + sizes[1] as u64;
                if contiguous {
                    dsts.push(dst[0]);
                    srcs.push(src_dev);
                    host_srcs.push(src_host);
                    lens.push(total);
                } else {
                    for i in 0..3 {
                        dsts.push(dst[i]);
                        srcs.push(src_dev + part_offs[i] as u64);
                        host_srcs.push(src_host + part_offs[i] as u64);
                        lens.push(sizes[i]);
                    }
                }
                ram_n += 1;
            } else {
                misses.push((e, slot_idx, dst));
            }
            self.expert_uploads += 3;
        }
        if !dsts.is_empty() {
            self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, self.copy_stream.raw());
            self.ram.served += ram_n;
            self.mark("expert upload (pinned RAM)");
        }
        for (e, slot_idx, dst) in misses {
            if let Some(off) = self.ram.promote_slot((l, e), total.next_multiple_of(256)) {
                self.pending.push(PendingRead { e, ring: true, off, dst });
            } else if self.staging.is_some() {
                self.pending.push(PendingRead { e, ring: false, off: slot_idx * self.cache.slot_bytes, dst });
            } else {
                let slices: Vec<Vec<u8>> = names.iter().map(|n| self.m.expert(n, e).1).collect();
                self.mark("expert read (file)");
                for i in 0..3 {
                    self.upload_to(dst[i], &slices[i]);
                }
                self.ram.drive += 1;
                self.mark("expert upload (pageable)");
            }
        }
    }

    /// Issues a verify/prefill group's missing experts (`copying`), syncing `copy_stream` first if file reads reuse staging
    /// while pipelining, batching RAM-tier copies on `copy_stream`, and flushing WDDM immediately. Returns `true` when all
    /// misses were uploaded directly (`self.pending` empty) and `copy_event` is recorded.
    fn issue_moe_copies(&mut self, l: usize, copying: &[(usize, u64)], names: &[String; 3], sizes: &[usize]) -> bool {
        if copying.is_empty() {
            return false;
        }
        let mut n_file = 0;
        if self.pipe_active && copying.iter().any(|&(e, _)| !self.ram.at.contains_key(&(l, e))) {
            // a file read may reuse a pinned slot an earlier group's copy is still reading
            self.copy_stream.synchronize().unwrap();
        }
        let part = [0u64, sizes[0] as u64, (sizes[0] + sizes[1]) as u64];
        let items: Vec<(usize, usize, [u64; 3])> = copying.iter().map(|&(e, base)| {
            let from_file = !self.ram.at.contains_key(&(l, e));
            let slot_idx = n_file;
            n_file += from_file as usize;
            (e, slot_idx, [base, base + part[1], base + part[2]])
        }).collect();
        self.fetch_experts_batch(l, &items, names, sizes);
        if self.pending.is_empty() {
            self.copy_event.record(Some(&self.copy_stream)).unwrap();
            self.copy_stream.flush();
            true
        } else {
            self.copy_stream.flush();
            false
        }
    }

    /// Reads every pending expert of this layer from the file at once (`Model::experts_into_many`), then queues their
    /// batched copies to the device on `copy_stream` and flushes WDDM.
    fn read_drive(&mut self, names: &[String; 3], sizes: &[usize]) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let total = sizes[0] + sizes[1] + sizes[2];
        let part_offs = [0usize, sizes[0], sizes[0] + sizes[1]];
        {
            let ring = self.ram.region.as_mut().map(|r| r.chunk_slices_mut()).unwrap_or_default();
            let staging = self.staging.as_mut().map(|r| r.chunk_slices_mut()).unwrap_or_default();
            let mut jobs: Vec<(&str, usize, &mut [u8])> = Vec::with_capacity(3 * pending.len());
            for (from_ring, chunks) in [(true, ring), (false, staging)] {
                let mut mine: Vec<&PendingRead> = pending.iter().filter(|p| p.ring == from_ring).collect();
                mine.sort_by_key(|p| p.off);
                for (c_off, mut rest) in chunks {
                    let c_end = c_off + rest.len();
                    let mut at = c_off;
                    for p in mine.iter().copied().filter(|p| p.off >= c_off && p.off < c_end) {
                        // carve the expert's bytes off the front of what is left; the offsets are distinct slots
                        let (_, tail) = std::mem::take(&mut rest).split_at_mut(p.off - at);
                        let (mut slot, tail) = tail.split_at_mut(total);
                        rest = tail;
                        at = p.off + total;
                        // file-offset order: `ffn_down_exps` @ part 2, `ffn_gate_exps` @ part 0, `ffn_up_exps` @ part 1
                        let (gate, more) = std::mem::take(&mut slot).split_at_mut(sizes[0]);
                        let (up, down) = more.split_at_mut(sizes[1]);
                        jobs.push((&names[2], p.e, down));
                        jobs.push((&names[0], p.e, gate));
                        jobs.push((&names[1], p.e, up));
                    }
                }
            }
            let t_wait = std::time::Instant::now();
            self.m.experts_into_many(&mut jobs);
            self.waits[2] += t_wait.elapsed().as_secs_f64();
        }
        self.mark("expert read (file)");
        let stream = self.copy_stream.raw();
        let mut dsts = Vec::with_capacity(pending.len() * 3);
        let mut srcs = Vec::with_capacity(pending.len() * 3);
        let mut host_srcs = Vec::with_capacity(pending.len() * 3);
        let mut lens = Vec::with_capacity(pending.len() * 3);
        for p in &pending {
            let region = if p.ring { self.ram.region.as_ref() } else { self.staging.as_ref() }.unwrap();
            let src = region.slice(p.off, total);
            let src_dev = region.dev_addr(p.off);
            let src_host = src.as_ptr() as u64;
            if p.dst[1] == p.dst[0] + sizes[0] as u64 && p.dst[2] == p.dst[1] + sizes[1] as u64 {
                dsts.push(p.dst[0]);
                srcs.push(src_dev);
                host_srcs.push(src_host);
                lens.push(total);
            } else {
                for i in 0..3 {
                    dsts.push(p.dst[i]);
                    srcs.push(src_dev + part_offs[i] as u64);
                    host_srcs.push(src_host + part_offs[i] as u64);
                    lens.push(sizes[i]);
                }
            }
            self.ram.drive += 1;
        }
        self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, stream);
        self.copy_stream.flush();
        self.mark("expert upload (pageable)");
    }

    /// Copies layer `l`'s likeliest experts (by its router's `logits` on the previous layer's input) from the RAM tier
    /// into VRAM cache slots on `copy_stream` via `upload_batch`, without waiting: the cache treats them as resident
    /// from now on, and layer l waits for `copy_event` before its experts run.
    fn prefetch_next(&mut self, l: usize, logits: &[f32]) {
        let k = self.prefetch.as_ref().unwrap().k;
        let names = ["gate", "up", "down"].map(|p| format!("blk.{l}.ffn_{p}_exps.weight"));
        let sizes: Vec<usize> = names.iter().map(|n| self.m.expert_bytes(n)).collect();
        let total: usize = sizes.iter().sum();
        let mut dsts = Vec::with_capacity(k);
        let mut srcs = Vec::with_capacity(k);
        let mut host_srcs = Vec::with_capacity(k);
        let mut lens = Vec::with_capacity(k);
        let mut n = 0u64;
        for (e, _) in route(logits, k) {
            if self.cache.map.contains_key(&(l, e)) {
                continue;
            }
            let Some(&off) = self.ram.at.get(&(l, e)) else { continue };
            if !self.cache.has_victim(l) {
                break;
            }
            if let Some(&r) = self.ram.ring_by_off.get(&off) {
                self.ram.ring_ref[r] = true;
            }
            let s = self.cache.victim(l);
            let base = self.cache.arena.as_ref().unwrap().ptr + self.cache.slot_offset[s];
            let region = self.ram.region.as_ref().unwrap();
            let src = region.slice(off, total);
            dsts.push(base);
            srcs.push(region.dev_addr(off));
            host_srcs.push(src.as_ptr() as u64);
            lens.push(total);
            self.cache.owner[s] = Some((l, e));
            self.cache.map.insert((l, e), s);
            self.cache.stamp[s] = self.cache.clock;
            self.prefetch.as_mut().unwrap().ahead.insert((l, e));
            n += 1;
        }
        if n > 0 {
            self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, self.copy_stream.raw());
            self.copy_event.record(Some(&self.copy_stream)).unwrap();
            self.copy_stream.flush();
            let pf = self.prefetch.as_mut().unwrap();
            pf.wait = true;
            pf.issued += n;
            self.ram.served += n;
            self.expert_uploads += 3 * n as usize;
        }
    }

    /// Whether layer l of an m-row pass predicts and prefetches layer l+1's experts (`VerifyPrefetch`): a verify-sized pass, the next layer in this stage, routed
    /// through the cache (not permanently resident), the RAM tier there, nothing else steering the copies or the scratch (a lent cache, the pipeline, CPU experts, profiling).
    fn vpf_target(&self, l: usize, m: usize) -> bool {
        let c = &self.m.cfg;
        self.vpf.is_some() && m <= MAX_VERIFY && l + 1 < self.layers.1 && c.is_moe(l + 1) && self.res_eaddr[l + 1].is_none()
            && self.cache.slots > 0 && self.ram.region.is_some() && self.lent.is_none() && !self.pipe_active && self.cpu.is_none()
            && !self.timing_no_sync && self.prof.is_none()
    }

    /// Queues layer l+1's router on layer l's MoE input rows (`bb.u`) and the copy of its logits into the mapped buffer, then records `ready`.
    fn vpf_launch(&self, l: usize, m: usize) {
        let v = self.vpf.as_ref().unwrap();
        let (h, ne) = (self.m.cfg.hidden, self.m.cfg.n_expert);
        self.mv_cols(&format!("blk.{}.ffn_gate_inp.weight", l + 1), self.bb.u.ptr, h, v.dev.ptr, ne, m);
        self.k1("copy", m * ne, &[Arg::Ptr(v.out.dev_ptr), Arg::Ptr(v.dev.ptr), Arg::U32((m * ne) as u32)]);
        v.ready.record(None).unwrap();
    }

    /// The layer's experts may have been copied ahead by the layer before: the default stream waits for those copies (once a layer; the host does not wait).
    fn vpf_wait(&mut self, l: usize) {
        if let Some(v) = self.vpf.as_mut() {
            if v.target == Some(l) && !v.waited {
                self.ctx.stream_wait_event(None, &v.ev).unwrap();
                v.waited = true;
            }
        }
    }

    /// Layer l is done with its prefetched experts: what was used and what was not.
    fn vpf_finish(&mut self, l: usize) {
        let misses = self.cache.misses;
        if let Some(v) = self.vpf.as_mut() {
            if v.target == Some(l) {
                v.misses_after += misses - v.miss0;
                v.ahead.clear();
                v.offs.clear();
                v.target = None;
                v.waited = false;
            }
        }
    }

    /// After layer l's own copies are queued: reads the proxy logits, takes each row's top `n` (rank by rank, row 0 first), and copies those of layer l+1's
    /// experts that only the RAM tier holds into its cache victims on `copy_stream` (at most `max`), recording `ev`.  The cache treats them as resident from now on,
    /// so layer l+1's routing (and `--tail-skip`) sees them in VRAM; its experts wait for `ev` (`vpf_wait`).
    fn vpf_issue(&mut self, l: usize, m: usize) {
        let ne = self.m.cfg.n_expert;
        let l1 = l + 1;
        let (n, max) = {
            let v = self.vpf.as_ref().unwrap();
            v.ready.synchronize().unwrap();
            (v.n, v.max)
        };
        let tops: Vec<Vec<(usize, f64)>> = {
            let base = self.vpf.as_ref().unwrap().out.as_slice().as_ptr() as *const f32;
            let mut row = vec![0f32; ne];
            (0..m).map(|j| {
                for (i, x) in row.iter_mut().enumerate() {
                    // SAFETY: the copy kernel wrote m * ne floats at base before `ready` completed; nothing writes there until the next `vpf_launch`.
                    *x = unsafe { std::ptr::read_volatile(base.add(j * ne + i)) };
                }
                route(&row, n)
            }).collect()
        };
        let sizes: Vec<usize> = match self.moe_meta[l1].as_ref() {
            Some(mt) => mt.sizes.to_vec(),
            None => ["gate", "up", "down"].iter().map(|p| self.m.expert_bytes(&format!("blk.{l1}.ffn_{p}_exps.weight"))).collect(),
        };
        let total: usize = sizes.iter().sum();
        let arena = self.cache.arena.as_ref().unwrap().ptr;
        let mut dsts = Vec::with_capacity(max);
        let mut srcs = Vec::with_capacity(max);
        let mut host_srcs = Vec::with_capacity(max);
        let mut lens = Vec::with_capacity(max);
        let mut ahead = std::mem::take(&mut self.vpf.as_mut().unwrap().ahead);
        let mut offs = std::mem::take(&mut self.vpf.as_mut().unwrap().offs);
        ahead.clear();
        offs.clear();
        'pick: for r in 0..n {
            for top in &tops {
                let Some(&(e, _)) = top.get(r) else { continue };
                if dsts.len() == max {
                    break 'pick;
                }
                if self.cache.map.contains_key(&(l1, e)) || ahead.contains(&(l1, e)) {
                    continue;
                }
                let Some(&off) = self.ram.at.get(&(l1, e)) else { continue };
                if !self.cache.has_victim(l1) {
                    break 'pick;
                }
                if let Some(&ri) = self.ram.ring_by_off.get(&off) {
                    self.ram.ring_ref[ri] = true;
                }
                let s = self.cache.victim(l1);
                self.cache.owner[s] = Some((l1, e));
                self.cache.map.insert((l1, e), s);
                self.cache.stamp[s] = self.cache.clock;
                let region = self.ram.region.as_ref().unwrap();
                dsts.push(arena + self.cache.slot_offset[s]);
                srcs.push(region.dev_addr(off));
                host_srcs.push(region.slice(off, total).as_ptr() as u64);
                lens.push(total);
                ahead.insert((l1, e));
                offs.push(off);
            }
        }
        let got = dsts.len() as u64;
        if got > 0 {
            self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, self.copy_stream.raw());
            self.vpf.as_ref().unwrap().ev.record(Some(&self.copy_stream)).unwrap();
            self.copy_stream.flush();
            self.ram.served += got;
            self.expert_uploads += 3 * got as usize;
        }
        let miss0 = self.cache.misses;
        let v = self.vpf.as_mut().unwrap();
        if got > 0 {
            v.target = Some(l1);
            v.waited = false;
            v.miss0 = miss0;
            v.copied_layers += 1;
        }
        v.layers += 1;
        v.issued += got;
        v.ahead = ahead;
        v.offs = offs;
        if v.layers % 2000 == 0 {
            // the counters so far (the engine prints the session's stats line only when it is ready), for this stage's layers
            eprintln!("verify prefetch (layers {}..{}): {} layers predicted, {} with copies, {} copied ahead, {} used ({:.1}%), {} misses left in the layers with copies",
                      self.layers.0, self.layers.1, v.layers, v.copied_layers, v.issued, v.used, 100.0 * v.used as f64 / v.issued.max(1) as f64, v.misses_after);
        }
    }

    /// Whether every MoE layer in this session's stage has all `n_expert` experts permanently resident in `cache.arena`.
    fn all_layers_resident(&self) -> bool {
        let c = &self.m.cfg;
        self.cache.slots > 0 && (self.layers.0..self.layers.1).filter(|&l| c.is_moe(l)).all(|l| self.res_eaddr[l].is_some())
    }

    /// Lends the tail of the VRAM expert cache (`SHADOWZERO_PREFILL_LEND_MIB`, else room for all of a layer's experts, at most half
    /// of it) to a long prompt as staging: a prompt chunk's whole expert union for a layer is then copied once and run in one
    /// group, instead of in groups of the few free slots.  The evicted entries come back with `restore_cache`.  False when
    /// there is nothing to lend (no cache, a pinned placement).
    /// Tokens a pass can take now: `MAX_BATCH`, more while a long prompt has the cache lent.
    pub fn batch_rows(&self) -> usize {
        self.peer.as_ref().map_or(self.batch_max, |p| {
            if self.all_layers_resident() { p.batch_rows().max(self.batch_max) } else { self.batch_max.min(p.batch_rows()) }
        })
    }

    /// The engine tells the session how many tokens the next long prompt reads (so `lend_kv` knows how much of the window it will fill).
    pub fn hint_prompt(&mut self, n: usize) {
        self.prompt_hint = n;
        if let Some(p) = self.peer.as_mut() {
            p.hint_prompt(n);
        }
    }

    /// `SHADOWZERO_KV_LEND=1`: hand the KV window's unfilled tail (past this prompt and 256 positions more) back to the driver and take it as one ordinary buffer for
    /// the prompt's batch buffers; true if there is such a buffer.  The device must be idle (it is: this runs before the prompt).
    fn lend_kv(&mut self, with_halves: bool) -> bool {
        if self.kv_regions.is_empty() || self.kv_extra.is_some() || self.prompt_hint == 0 {
            return false;
        }
        let _ = self.ctx.synchronize();
        let keep = self.tokens.len() + self.prompt_hint + 256;
        let pool_on = !std::env::var("SHADOWZERO_VMM_POOL").is_ok_and(|v| v == "0");
        let freed: usize = if pool_on {
            self.kv_regions.iter_mut().map(|r| r.release_tail_to(keep, &mut self.vmm_pool)).sum()
        } else {
            self.kv_regions.iter_mut().map(|r| r.release_tail(keep)).sum()
        };
        let rb = bb_row_floats(&self.m.cfg) * 4;
        // twice the rows when the tail is that big (a long window, a short prompt); the rows are one of two values, so the graphs captured per row count stay valid
        let halves = if with_halves { 2 * self.m.cfg.n_expert * self.cache.slot_bytes } else { 0 };
        let avail = freed.saturating_sub(halves + (1 << 16) + (8 << 20));
        let cap = std::env::var("SHADOWZERO_BIG_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(BIG_BATCH);
        // the rows are one of a few values, so the graphs captured per row count stay few
        let rows = [BIG_BATCH_MAX, 4096, BIG_BATCH, 1024, 512].into_iter().find(|&r| r <= cap.max(512) && rb * r + bb_table_extra(&self.m.cfg, r) <= avail).unwrap_or(0);
        // with the halves in the arena, a smaller batch than the arena itself can carve (1,600 rows at the 24k window) is no reason to take the KV tail
        // a tail too small for a pass alone still adds to the arena's part (`lend_cache` lends the rest of the rows' buffers from the arena)
        let rows = if !with_halves && rows < 512 { 0 } else { rows };
        let want = halves + rb * rows + if rows > 0 { bb_table_extra(&self.m.cfg, rows) } else { 0 } + (1 << 16);
        if self.kv_extra_reg.is_none() {
            let size = 2 * self.m.cfg.n_expert * self.cache.slot_bytes + rb * BIG_BATCH_MAX + (1 << 16);
            self.kv_extra_reg = crate::kvvmm::VmmRegion::new_empty(self.ctx, size).ok();
        }
        if rows > 0 {
            if let Some(reg) = self.kv_extra_reg.as_mut() {
                let mapped = if pool_on {
                    reg.map_bytes_from(want, &mut self.vmm_pool, false)
                } else {
                    reg.map_bytes(want)
                };
                if mapped.is_ok() {
                    // SAFETY: a view of the region's mapped range; the session owns the region.
                    self.kv_extra = Some(unsafe { DeviceBuffer::view(self.ctx, reg.base, want) });
                    self.kv_rows = rows;
                    return true;
                }
                if pool_on {
                    reg.release_tail_to(0, &mut self.vmm_pool);
                } else {
                    reg.release_tail(0);
                }
            }
        }
        for r in &mut self.kv_regions {
            let _ = if pool_on { r.remap_tail_from(&mut self.vmm_pool) } else { r.remap_tail() };
        }
        crate::kvvmm::VmmRegion::release_pool(self.ctx, &mut self.vmm_pool);
        false
    }

    /// Give the borrowed memory back: free the buffer, map the window's tail again (a failure here is fatal: the window would be missing memory).
    fn unlend_kv(&mut self) {
        if self.kv_regions.is_empty() || (self.kv_extra.is_none() && self.kv_regions.iter().all(|r| r.is_full())) {
            return;
        }
        let pool_on = !std::env::var("SHADOWZERO_VMM_POOL").is_ok_and(|v| v == "0");
        self.kv_extra = None;
        self.kv_halves = false;
        if let Some(reg) = self.kv_extra_reg.as_mut() {
            if pool_on {
                reg.release_tail_to(0, &mut self.vmm_pool);
            } else {
                reg.release_tail(0);
            }
        }
        for r in &mut self.kv_regions {
            let res = if pool_on { r.remap_tail_from(&mut self.vmm_pool) } else { r.remap_tail() };
            res.unwrap_or_else(|err| panic!("KV window: {err}"));
        }
        crate::kvvmm::VmmRegion::release_pool(self.ctx, &mut self.vmm_pool);
    }

    /// `long`: a prompt long enough (`LONG_PROMPT` tokens) to pay for the layer-ahead pipeline and the big batch (which allocate pinned
    /// buffers and read the evicted experts back from the file afterwards); a shorter one lends the tail only.
    pub fn lend_cache(&mut self, long: bool) -> bool {
        let peer = self.peer.as_mut().map(|p| p.lend_cache(long));
        let mine = self.lend_cache_local(long);
        mine || peer == Some(true)
    }

    fn lend_cache_local(&mut self, long: bool) -> bool {
        if self.lent.is_some() || self.cache.slots == 0 || self.cache.arena.is_none() {
            return false;
        }
        if self.all_layers_resident() {
            if !long || std::env::var("SHADOWZERO_PREFILL_BIG").is_ok_and(|v| v == "0") {
                return false;
            }
            let _ = self.lend_kv(false);
            let start = self.cache.used_bytes;
            let n = (self.cache.arena_bytes.saturating_sub(start)) / self.cache.slot_bytes.max(1);
            let ptr = self.cache.arena.as_ref().unwrap().ptr + start as u64;
            self.lent = Some(Lent { ptr, n, saved: vec![], evict_saved: self.cache.evict_range.clone() });
            if !self.big_batch_on() {
                self.lent = None;
                self.unlend_kv();
                return false;
            }
            return true;
        }
        if self.cache.layer_range != self.cache.evict_range {
            return false;
        }
        let pipe = long && !std::env::var("SHADOWZERO_PREFILL_PIPE").is_ok_and(|v| v == "0");
        let big = !std::env::var("SHADOWZERO_PREFILL_BIG").is_ok_and(|v| v == "0");
        // the staging halves (two experts-sets of slots) are lent from the arena when it is big enough, else (a long window leaves a small cache) from the KV window's tail with the batch buffers
        let (ne, sb) = (self.m.cfg.n_expert, self.cache.slot_bytes);
        let pct = std::env::var("SHADOWZERO_LEND_PCT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(99);
        let cap_bytes = (self.cache.arena_bytes / 100 * pct).min(self.cache.arena_bytes.saturating_sub(24 * sb));
        let arena_hosts = cap_bytes >= (2 * ne + 6) * sb;
        if pipe && big && !arena_hosts && self.lend_kv(true) {
            let slots = std::env::var("SHADOWZERO_PREFILL_STAGING").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256);
            let need = slots * sb;
            if self.staging.as_ref().is_some_and(|s| s.len() < need) {
                if let Ok(r) = PinnedRegion::new(self.ctx, need) {
                    self.staging = Some(r);
                }
            }
            let ptr = self.kv_extra.as_ref().unwrap().ptr;
            self.kv_halves = true;
            self.lent = Some(Lent { ptr, n: 0, saved: vec![], evict_saved: self.cache.evict_range.clone() });
            self.stage_pipe_init(ptr);
            self.big_batch_on();
            return true;
        }
        let t_lend0 = std::time::Instant::now();
        let kv_lent = pipe && big && arena_hosts && self.lend_kv(false);
        let t_lend_kv = t_lend0.elapsed().as_secs_f64();
        // more rows than the KV tail holds (`SHADOWZERO_BIG_ROWS`): the rest of their buffers from the arena, past the halves (256 MiB more for the carving's gaps)
        let extra = if kv_lent {
            (big_batch_bytes(&self.m.cfg, big_rows_cap()) + (256 << 20)).saturating_sub(self.kv_extra.as_ref().map_or(0, |x| x.bytes))
        } else { 0 };
        let want = std::env::var("SHADOWZERO_PREFILL_LEND_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20)
            .unwrap_or((self.m.cfg.n_expert * if pipe { 2 } else { 1 } + if pipe { 2 } else { 0 }) * self.cache.slot_bytes
                       + if pipe && big && !kv_lent { big_batch_bytes(&self.m.cfg, big_rows_cap()) + (1 << 16) } else { extra })
            .min((self.cache.arena_bytes / 100 * std::env::var("SHADOWZERO_LEND_PCT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(99)).min(self.cache.arena_bytes.saturating_sub(24 * self.cache.slot_bytes)));
        let target = self.cache.arena_bytes - want;
        let s0 = self.cache.slot_offset.partition_point(|&o| (o as usize) < target);
        if s0 >= self.cache.slots {
            self.unlend_kv();
            return false;
        }
        let start = self.cache.slot_offset[s0] as usize;
        let n = (self.cache.arena_bytes - start) / self.cache.slot_bytes.max(1);
        if n < 2 {
            self.unlend_kv();
            return false;
        }
        let t_lend_a = t_lend0.elapsed().as_secs_f64();
        self.ctx.synchronize().unwrap(); // nothing is still reading the entries about to go
        let t_lend_sync = t_lend0.elapsed().as_secs_f64();
        let mut saved = vec![];
        for s in s0..self.cache.slots {
            if let Some((l, e)) = self.cache.owner[s].take() {
                self.cache.map.remove(&(l, e));
                saved.push((s, l, e));
            }
        }
        let evict_saved = self.cache.evict_range.clone();
        for r in &mut self.cache.evict_range {
            if r.start >= s0 {
                *r = r.start..r.start;
            } else if r.end > s0 {
                r.end = s0;
            }
        }
        // the file reads of a layer's misses wait in the staging buffer, a slot each: room for a prompt chunk's share of them
        // (`SHADOWZERO_PREFILL_STAGING` slots), kept after the prompt
        let slots = std::env::var("SHADOWZERO_PREFILL_STAGING").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256);
        let need = slots * self.cache.slot_bytes;
        if self.staging.as_ref().is_some_and(|s| s.len() < need) {
            if let Ok(r) = PinnedRegion::new(self.ctx, need) {
                self.staging = Some(r);
            }
        }
        if stage_time_level() == 1 {
            eprintln!("LEND long {long} pipe {pipe} big {big} kv_lent {kv_lent}: {} of {} slots lent (n {n}, need {} for the pipeline), want {:.2} GiB", self.cache.slots - s0, self.cache.slots, 2 * self.m.cfg.n_expert, want as f64 / 1073741824.0);
        }
        let t_lend_pin = t_lend0.elapsed().as_secs_f64();
        let ptr = self.cache.arena.as_ref().unwrap().ptr + start as u64;
        self.lent = Some(Lent { ptr, n, saved, evict_saved });
        let mut t_lend_pipe = 0.0;
        if pipe && n >= 2 * self.m.cfg.n_expert {
            self.stage_pipe_init(ptr);
            t_lend_pipe = t_lend0.elapsed().as_secs_f64();
            if big {
                self.big_batch_on();
            }
        }
        if phases_on() {
            eprintln!("SHADOWZERO_PHASES lend_cache: KV tail {t_lend_kv:.3} s; to the evictions {t_lend_a:.3}; device drained {t_lend_sync:.3}; evictions and staging region {t_lend_pin:.3}; stage pipe (3 pinned regions) {t_lend_pipe:.3}; all {:.3} s",
                      t_lend0.elapsed().as_secs_f64());
        }
        true
    }

    /// Two pinned read-ahead buffers (a slot for the most file-only experts a layer has) and the copy events, for the lent cache at `base`.
    fn stage_pipe_init(&mut self, base: u64) {
        let ne = self.m.cfg.n_expert;
        let mut per_layer = vec![0usize; self.m.cfg.n_layer];
        for &(l, _) in self.ram.at.keys() {
            per_layer[l] += 1;
        }
        let mut slots = (self.layers.0..self.layers.1).filter(|&l| self.m.cfg.is_moe(l)).map(|l| ne.saturating_sub(per_layer[l])).max().unwrap_or(ne).max(1);
        // debugging a direct-I/O crash: `SHADOWZERO_STAGE_SLOTS=n` sizes the read-ahead buffers for n experts (512 = every expert of a layer, so no buffer is ever replaced)
        if let Some(n) = std::env::var("SHADOWZERO_STAGE_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
            slots = n.max(1);
        }
        let bytes = slots * self.cache.slot_bytes;
        if let Some(mut s) = self.sp_spare.take() {
            if s.bufs.iter().all(|b| b.len() >= bytes) {
                // the last prompt's buffers and events (all done: `restore_cache` drained the device and the copy stream), as new
                s.base = base;
                s.ready = [usize::MAX; 2];
                s.layer = [usize::MAX; 3];
                s.at = [HashMap::new(), HashMap::new(), HashMap::new()];
                s.slots = slots;
                s.pending = false;
                if phases_on() {
                    eprintln!("SHADOWZERO_PHASES stage pipe: the kept buffers again ({:.2} GiB pinned)", 3.0 * s.bufs[0].len() as f64 / 1073741824.0);
                }
                self.sp = Some(s);
                return;
            }
        }
        let (Ok(a), Ok(b), Ok(c3), Ok(e0), Ok(e1)) =
            (PinnedRegion::new(self.ctx, bytes), PinnedRegion::new(self.ctx, bytes), PinnedRegion::new(self.ctx, bytes), self.ctx.event(), self.ctx.event()) else { return };
        let (Ok(d0), Ok(d1), Ok(b0), Ok(b1), Ok(b2)) = (self.ctx.event(), self.ctx.event(), self.ctx.event(), self.ctx.event(), self.ctx.event()) else { return };
        self.sp = Some(StagePipe { base, events: [e0, e1], done: [d0, d1], ready: [usize::MAX; 2], bufs: [a, b, c3], buf_done: [b0, b1, b2], layer: [usize::MAX; 3],
                                   at: [HashMap::new(), HashMap::new(), HashMap::new()], slots, pending: false });
    }

    /// Waits for the read-ahead's file reads.
    fn stage_pipe_wait(&mut self) {
        if let Some(sp) = self.sp.as_mut() {
            if sp.pending {
                let t0 = std::time::Instant::now();
                self.m.experts_wait();
                heap_check("experts_wait (read-ahead complete)");
                self.waits[2] += t0.elapsed().as_secs_f64();
                sp.pending = false;
            }
        }
    }

    /// Starts reading schedule step `step_idx`'s file-only experts (in neither the VRAM cache nor the RAM tier) on the read pool into buffer `step_idx % 3`.
    fn stage_pipe_read(&mut self, step_idx: usize) {
        if self.sp.is_none() || step_idx >= self.schedule.len() {
            return;
        }
        let l = self.schedule[step_idx].phys;
        self.stage_pipe_wait();
        let rb = step_idx % 3;
        if self.fv_on || !self.m.cfg.is_moe(l) {
            // the file-only experts are copied from file views by `stage_copy` (or dense layer): no read-ahead
            let sp = self.sp.as_mut().unwrap();
            sp.layer[rb] = step_idx;
            sp.at[rb].clear();
            return;
        }
        let names = ["gate", "up", "down"].map(|p| format!("blk.{l}.ffn_{p}_exps.weight"));
        let sizes: Vec<usize> = names.iter().map(|n| self.m.expert_bytes(n)).collect();
        let total: usize = sizes.iter().sum();
        let stride = self.cache.slot_bytes;
        let want: Vec<usize> = (0..self.m.cfg.n_expert)
            .filter(|&e| !self.cache.map.contains_key(&(l, e)) && !self.ram.at.contains_key(&(l, e)) && !avalon_oracle_skips(e, self.m.cfg.n_expert)).collect();
        let sp = self.sp.as_mut().unwrap();
        // The buffers were sized for the file-only experts a layer had when the pipeline was set up; the RAM tier changes while a long prompt is read
        // (promotions, evictions), so a layer can have more now.  This half gets a bigger buffer (it is free: what it held was copied out, `stage_pipe_wait`
        // above); cutting `want` short would leave experts in neither place and `stage_copy` would panic.
        if want.len() * stride > sp.bufs[rb].len() {
            if let Ok(r) = PinnedRegion::new(self.ctx, want.len() * stride) {
                sp.bufs[rb] = r;
            }
        }
        let want = &want[..want.len().min(sp.bufs[rb].len() / stride)];
        sp.layer[rb] = step_idx;
        sp.at[rb] = want.iter().enumerate().map(|(s, &e)| (e, s)).collect();
        if want.is_empty() {
            return;
        }
        let mut jobs: Vec<(&str, usize, &mut [u8])> = Vec::with_capacity(3 * want.len());
        for (&e, slot) in want.iter().zip(sp.bufs[rb].as_mut_slice().chunks_mut(stride)) {
            let (gate, more) = slot[..total].split_at_mut(sizes[0]);
            let (up, down) = more.split_at_mut(sizes[1]);
            jobs.push((&names[2], e, down));
            jobs.push((&names[0], e, gate));
            jobs.push((&names[1], e, up));
        }
        if std::env::var("SHADOWZERO_STAGE_NOREAD").is_ok_and(|v| v == "1") {
            // timing experiment only (the output is wrong): the file-only experts are zeros, not read - no file or page-cache traffic beside the copies
            for (_, _, s) in jobs.iter_mut() {
                s.fill(0);
            }
            return;
        }
        // SAFETY: buffer p is not touched again until `stage_pipe_wait` (the next `stage_pipe_read`, the copies out of it in
        // `stage_copy`, `restore_cache`); its previous contents (layer l - 2's) were copied out by a transfer the caller has seen finish.
        unsafe { self.m.experts_submit(&mut jobs) };
        heap_check("experts_submit");
        sp.pending = true;
        if std::env::var("SHADOWZERO_READ_SYNC").is_ok_and(|v| v == "1") {
            // debugging a direct-I/O crash: no read in flight while other work goes on
            self.m.experts_wait();
            sp.pending = false;
        }
    }

    /// Queues the copy of all of schedule step `step_idx`'s experts that the VRAM cache does not hold into stage half `step_idx & 1` (slot = expert number), from the
    /// RAM tier or the read-ahead buffer (waiting for its reads), and records the half's event.
    fn stage_copy(&mut self, step_idx: usize) {
        let l = self.schedule[step_idx].phys;
        let t_sc = std::time::Instant::now();
        self.stage_pipe_wait();
        let t_rw = t_sc.elapsed();
        let names = ["gate", "up", "down"].map(|p| format!("blk.{l}.ffn_{p}_exps.weight"));
        let total: usize = names.iter().map(|n| self.m.expert_bytes(n)).sum();
        let stream = self.copy_stream.raw();
        let p = step_idx & 1;
        let rb = step_idx % 3;
        let half = self.sp.as_ref().unwrap().base + (p * self.m.cfg.n_expert * self.cache.slot_bytes) as u64;
        let mut n = 0u64;
        let (mut dsts, mut srcs, mut host_srcs, mut lens): (Vec<u64>, Vec<u64>, Vec<u64>, Vec<usize>) = (vec![], vec![], vec![], vec![]);
        if self.fv_on {
            // the registrations of the copy two layers back are done with (its event was waited for): release them, then register this layer's file-only pieces
            let t_fv = std::time::Instant::now();
            self.sp.as_ref().unwrap().events[p].synchronize().unwrap();
            let t_sync = t_fv.elapsed();
            self.fv_regs[p].release(self.ctx);
            let t_rel = t_fv.elapsed();
            if self.fv.is_none() {
                self.fv = Some(crate::fileview::FileMaps::open(&self.m.shard_paths()).unwrap_or_else(|e| panic!("file views: {e}")));
            }
            let mut pieces: Vec<(usize, u64, usize)> = vec![];
            for e in 0..self.m.cfg.n_expert {
                if self.cache.map.contains_key(&(l, e)) || self.ram.at.contains_key(&(l, e)) {
                    continue;
                }
                for nm in &names {
                    pieces.push(self.m.expert_file_range(nm, e));
                }
            }
            self.fv_regs[p].register(self.ctx, self.fv.as_ref().unwrap(), &pieces).unwrap_or_else(|e| panic!("file views: {e}"));
            if stage_time_level() == 1 {
                eprintln!("FV L{l}: {} pieces, event wait {:.1} ms, release {:.1} ms, map+register {:.1} ms ({} ranges)", pieces.len(), t_sync.as_secs_f64() * 1e3,
                          (t_rel - t_sync).as_secs_f64() * 1e3, (t_fv.elapsed() - t_rel).as_secs_f64() * 1e3, self.fv_regs[p].len());
            }
        }
        for e in 0..self.m.cfg.n_expert {
            if self.cache.map.contains_key(&(l, e)) {
                continue;
            }
            if avalon_oracle_skips(e, self.m.cfg.n_expert) {
                // oracle (timing only): left out of the copy (and the read), its slot stays zero
                AVALON_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            let dst = half + (e * self.cache.slot_bytes) as u64;
            if self.fv_on && !self.ram.at.contains_key(&(l, e)) {
                // a file-only expert: its gate, up and down pieces straight from the registered file view into the slot
                let mut o = 0u64;
                for nm in &names {
                    let (sh, off, len) = self.m.expert_file_range(nm, e);
                    let (dev, host) = self.fv_regs[p].locate(sh, off);
                    dsts.push(dst + o);
                    srcs.push(dev);
                    host_srcs.push(host as u64);
                    lens.push(len);
                    o += len as u64;
                }
                self.ram.drive += 1;
                n += 1;
                continue;
            }
            if let Some(&off) = self.ram.at.get(&(l, e)) {
                let region = self.ram.region.as_ref().unwrap();
                srcs.push(region.dev_addr(off));
                host_srcs.push(region.slice(off, total).as_ptr() as u64);
                self.ram.served += 1;
            } else {
                let sp = self.sp.as_ref().unwrap();
                let slot = *sp.at[rb].get(&e).expect("a staged expert in neither the RAM tier nor the read-ahead");
                debug_assert_eq!(sp.layer[rb], step_idx);
                let at = slot * self.cache.slot_bytes;
                srcs.push(sp.bufs[rb].dev_ptr + at as u64);
                host_srcs.push(sp.bufs[rb].as_slice()[at..at + total].as_ptr() as u64);
                self.ram.drive += 1;
            }
            dsts.push(dst);
            lens.push(total);
            n += 1;
        }
        static TWO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if dsts.len() >= 2 && *TWO.get_or_init(|| std::env::var("SHADOWZERO_COPY_STREAMS").is_ok_and(|v| v == "2")) {
            // half of the layer's experts on each copy stream; stream 1 then waits for stream 2, so the half's event covers both
            let h = dsts.len() / 2;
            let (mut d2, mut s2, mut l2) = (dsts.split_off(h), srcs.split_off(h), lens.split_off(h));
            let h2 = host_srcs[h..].to_vec();
            self.upload_batch(&mut dsts, &mut srcs, &host_srcs[..h], &mut lens, stream);
            self.upload_batch(&mut d2, &mut s2, &h2, &mut l2, self.copy_stream2.raw());
            self.copy_ev2.record(Some(&self.copy_stream2)).unwrap();
            self.ctx.stream_wait_event(Some(&self.copy_stream), &self.copy_ev2).unwrap();
        } else {
            let t_up = std::time::Instant::now();
            self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, stream);
            if stage_time_level() == 3 {
                eprintln!("STAGECOPY L{l}: read wait {:.1} ms, build {:.1} ms, upload_batch {:.1} ms ({} pieces, {} file experts of {} bytes)", t_rw.as_secs_f64() * 1e3,
                          (t_up - t_sc).as_secs_f64() * 1e3 - t_rw.as_secs_f64() * 1e3, t_up.elapsed().as_secs_f64() * 1e3, dsts.len(),
                          self.sp.as_ref().unwrap().at[rb].len(), total);
            }
        }
        self.expert_uploads += 3 * n as usize;
        if avalon_oracle_n() > 0 {
            use std::sync::atomic::Ordering::Relaxed;
            AVALON_LAYERS.fetch_add(1, Relaxed);
            if step_idx + 1 == self.schedule.len() {
                eprintln!("AVALON-ORACLE n={}: {:.1} experts a layer left out of the copy (mean over {} layer copies; the others were resident)", avalon_oracle_n(),
                          AVALON_SKIPPED.load(Relaxed) as f64 / AVALON_LAYERS.load(Relaxed) as f64, AVALON_LAYERS.load(Relaxed));
            }
        }
        let sp = self.sp.as_mut().unwrap();
        sp.events[p].record(Some(&self.copy_stream)).unwrap();
        sp.buf_done[rb].record(Some(&self.copy_stream)).unwrap();
        self.copy_stream.flush();
        sp.ready[p] = step_idx;
        heap_check("stage_copy");
    }

    /// Schedule step `step_idx`'s routed experts for a long prompt's m tokens, all in one group: the resident ones from the cache, the rest from stage
    /// half `step_idx & 1`, which the previous step's `moe_staged` has been copying in while it ran (the first step of a pass fills it here);
    /// then step `step_idx + 1`'s copy is queued behind the resident experts' launches and step `step_idx + 2`'s file reads started.
    fn moe_staged(&mut self, step_idx: usize, m: usize, tops: Option<&[Vec<(usize, f64)>]>, infos: &[TensorInfo], sizes: &[usize], _names: &[String; 3]) {
        let c = &self.m.cfg;
        let (h, k, ne) = (c.hidden, c.n_expert_used, c.n_expert);
        let l = self.schedule[step_idx].phys;
        let sched_len = self.schedule.len();
        let p = step_idx & 1;
        // oracle cost probe (timing only): a CPU path needs this layer's router tops on the host, so the host would wait for the GPU here, every layer, and could no longer run ahead
        if avalon_oracle_n() > 0 && std::env::var("SHADOWZERO_AVALON_ORACLE_SYNC").is_ok_and(|v| v == "1") {
            let ev = self.ctx.event().unwrap();
            ev.record(None).unwrap();
            ev.synchronize().unwrap();
        }
        let stage_time = stage_time_level() == 1;
        heap_check("moe_staged start");
        let t_start = std::time::Instant::now();
        // the copy of step `step_idx + 1` is queued behind step `step_idx`'s experts (it overlaps them); `SHADOWZERO_STAGE_LEAD=2`: step `step_idx + 2`'s is queued there instead and waits
        // for step `step_idx`'s combine, so each copy overlaps a whole step ahead of its use - a tie at 4,096 rows (docs/STATUS.md 2026-11-04), so opt-in
        let lead2 = std::env::var("SHADOWZERO_STAGE_LEAD").is_ok_and(|v| v == "2");
        let sub_fast = !std::env::var("SHADOWZERO_SUBCHUNK_FAST").is_ok_and(|v| v == "0");
        let first_of_pass = self.sp.as_ref().unwrap().ready[p] != step_idx;
        if first_of_pass {
            let on = avalon_oracle_n().min(c.n_expert);
            if on > 0 {
                // oracle (timing only): the slots of the experts it leaves out are zero for the whole pass (nothing writes them)
                let sb = self.cache.slot_bytes;
                for hp in 0..2usize {
                    let at = self.sp.as_ref().unwrap().base + ((hp * c.n_expert + c.n_expert - on) * sb) as u64;
                    // SAFETY: inside stage half hp (slots ne - on .. ne), which only `stage_copy` writes and it leaves these out.
                    unsafe { DeviceBuffer::view(self.ctx, at, on * sb) }.zero().unwrap();
                }
            }
            // the first step of a pass: Wait if a prior chunk on the same `StagePipe` still used half `p` or read buffer `step_idx % 3` / `(step_idx + 1) % 3`.
            if self.sp.as_ref().unwrap().ready[p] != usize::MAX {
                self.ctx.stream_wait_event(Some(&self.copy_stream), &self.sp.as_ref().unwrap().done[p]).unwrap();
                if !self.sp.as_ref().unwrap().at[step_idx % 3].is_empty() {
                    self.sp.as_ref().unwrap().buf_done[step_idx % 3].synchronize().unwrap();
                }
            }
            self.stage_pipe_read(step_idx);
            self.stage_copy(step_idx);
            if step_idx + 1 < sched_len {
                if self.sp.as_ref().unwrap().ready[(step_idx + 1) & 1] != usize::MAX && !self.sp.as_ref().unwrap().at[(step_idx + 1) % 3].is_empty() {
                    self.sp.as_ref().unwrap().buf_done[(step_idx + 1) % 3].synchronize().unwrap();
                }
                self.stage_pipe_read(step_idx + 1);
            }
            if lead2 && step_idx + 1 < sched_len {
                // two steps in flight: step `step_idx + 1`'s copy too (half `(step_idx + 1) & 1` is free at the start of a pass)
                if self.sp.as_ref().unwrap().ready[(step_idx + 1) & 1] != usize::MAX {
                    self.ctx.stream_wait_event(Some(&self.copy_stream), &self.sp.as_ref().unwrap().done[(step_idx + 1) & 1]).unwrap();
                }
                self.stage_copy(step_idx + 1);
            }
        }
        // the next step's copy and the read-ahead after it are queued at the start of the step (its first sub-chunk), not behind its last experts: the half the copy fills
        // was read by step `step_idx - 1`, whose combine the copy stream waits for, so the copy runs behind the whole step's mixers and experts
        // (`SHADOWZERO_STAGE_EARLY=0`: after the step, as before; on the first step of a pass with `SHADOWZERO_SUBCHUNK_FAST` on, queued after sub-chunk 0's MoE launches so `stage_pipe_read(step_idx + 1)` overlaps sub-chunk 0's GPU work)
        let early = !lead2 && !std::env::var("SHADOWZERO_STAGE_EARLY").is_ok_and(|v| v == "0");
        if early && !(first_of_pass && sub_fast) && self.sub_first && step_idx + 1 < sched_len {
            let t0 = std::time::Instant::now();
            self.ctx.stream_wait_event(Some(&self.copy_stream), &self.sp.as_ref().unwrap().done[(step_idx + 1) & 1]).unwrap();
            self.stage_copy(step_idx + 1);
            let t1 = t0.elapsed();
            if !self.sp.as_ref().unwrap().at[(step_idx + 2) % 3].is_empty() {
                self.sp.as_ref().unwrap().buf_done[(step_idx + 2) % 3].synchronize().unwrap();
            }
            let t2 = t0.elapsed();
            self.stage_pipe_read(step_idx + 2);
            if stage_time_level() == 3 {
                eprintln!("HOSTWAIT L{l}: stage_copy({}) incl. read wait {:.1} ms, buf_done wait {:.1} ms, read submit {:.1} ms", step_idx + 1, t1.as_secs_f64() * 1e3,
                          (t2 - t1).as_secs_f64() * 1e3, (t0.elapsed() - t2).as_secs_f64() * 1e3);
            }
        }
        // never past the buffer: a pass whose tables do not fit takes the fixed-width device planner instead of failing
        // an EXL3 layer planned on the device (STATUS 163) uses the fixed-width planner with groups of 64 (what `mma_grouped_exl3_pre_*` reads), not the width classes
        let exl3_dp = tops.is_none() && self.exl3_mma_experts(infos);
        let buckets = tops.is_none() && !exl3_dp && self.buckets_on(infos) && bucket_layout(m, k, ne).total <= self.bb.gtab.bytes;
        let mut blay: Option<(BucketLayout, bool)> = None;
        let (plan, n_set) = if let Some(tops) = tops {
            let mut seen = vec![false; ne];
            let mut set: Vec<usize> = Vec::new();
            for top in tops {
                for &(e, _) in top {
                    if !seen[e] {
                        seen[e] = true;
                        set.push(e);
                    }
                }
            }
            let arena = self.cache.arena.as_ref().unwrap().ptr;
            let half = self.sp.as_ref().unwrap().base + (p * ne * self.cache.slot_bytes) as u64;
            for &e in &set {
                if self.cache.touch((l, e)).is_some() {
                    self.cache.hits += 1;
                } else {
                    self.cache.misses += 1;
                }
            }
            let part = [0u64, sizes[0] as u64, (sizes[0] + sizes[1]) as u64];
            let addr = |e: usize| match self.cache.map.get(&(l, e)) {
                Some(&s) => arena + self.cache.slot_offset[s],
                None => half + (e * self.cache.slot_bytes) as u64,
            };
            let copied = |e: usize| !self.cache.map.contains_key(&(l, e));
            let chunk_n = if self.mma_experts_ok(infos) { mma_group() } else if self.exl3_mma_experts(infos) { 64 } else { 8 };
            let plan = grouped_plan(tops, 0, m, &set, k, self.rows * k, addr, copied, part, chunk_n);
            assert!(plan.bytes.len() <= self.bb.gtab.bytes, "grouped experts: {} bytes of tables", plan.bytes.len());
            self.upload_to(self.bb.gtab.ptr, &plan.bytes);
            (plan, set.len())
        } else if buckets {
            // routed and planned on the device, in width classes (`plan_fill_w`, skipped when the fused int8 path covers the layer)
            let (lay, any_res) = self.dev_plan_buckets(l, p, m, sizes, infos);
            let plan = GroupedPlan { bytes: vec![], phase: [(0, 0, 0); 2], weights: lay.weights as u64, counts: lay.counts as u64, chunk_n: 32, max_group: 32 };
            blay = Some((lay, any_res));
            (plan, 0)
        } else {
            // routed and planned on the device: nothing the host decided depends on the tokens' routing
            (self.dev_plan(l, p, m, sizes, if exl3_dp { 64 } else { mma_group() }), 0)
        };
        let t_plan = t_start.elapsed();
        match &blay {
            Some((lay, any_res)) => {
                if *any_res {
                    self.routed_buckets(lay, 0, m, infos, true);
                }
            }
            None => self.routed_grouped(&plan, 0, 0, m, infos, self.bb.gtab.ptr),
        }
        self.lt_point("staged: resident experts done");
        if self.sub_first || !sub_fast {
            self.ctx.stream_wait_event(None, &self.sp.as_ref().unwrap().events[p]).unwrap();
        }
        self.lt_point("staged: GPU stalled on the copy");
        match &blay {
            Some((lay, any_res)) => self.routed_buckets(lay, 1, m, infos, *any_res),
            None => self.routed_grouped(&plan, 1, 0, m, infos, self.bb.gtab.ptr),
        }
        self.lt_point("staged: copied experts done");
        let t_launch = t_start.elapsed();
        heap_check("moe_staged experts launched");
        let bb = &self.bb;
        self.k2("moe_combine_qwen_rows", (h as u32).div_ceil(256), m as u32, 256, &[
            Arg::Ptr(row(&bb.y, h, 0)), Arg::Ptr(row(&bb.eo, k * h, 0)), Arg::Ptr(bb.gtab.ptr + plan.weights),
            Arg::Ptr(row(&bb.so, h, 0)), Arg::Ptr(row(&bb.sgl, 1, 0)), Arg::Ptr(bb.gtab.ptr + plan.counts),
            Arg::U32(h as u32), Arg::U32(k as u32)]);
        if !self.sub_last {
            if early && first_of_pass && sub_fast && self.sub_first && step_idx + 1 < sched_len {
                self.ctx.stream_wait_event(Some(&self.copy_stream), &self.sp.as_ref().unwrap().done[(step_idx + 1) & 1]).unwrap();
                self.stage_copy(step_idx + 1);
                if !self.sp.as_ref().unwrap().at[(step_idx + 2) % 3].is_empty() {
                    self.sp.as_ref().unwrap().buf_done[(step_idx + 2) % 3].synchronize().unwrap();
                }
                self.stage_pipe_read(step_idx + 2);
            }
            // not the step's last sub-chunk: the copy pipeline moves on once, after the last one
            return;
        }
        if !lead2 {
            self.sp.as_ref().unwrap().done[p].record(None).unwrap();
        }
        if early && first_of_pass && sub_fast && self.sub_first && step_idx + 1 < sched_len {
            self.ctx.stream_wait_event(Some(&self.copy_stream), &self.sp.as_ref().unwrap().done[(step_idx + 1) & 1]).unwrap();
            self.stage_copy(step_idx + 1);
            if !self.sp.as_ref().unwrap().at[(step_idx + 2) % 3].is_empty() {
                self.sp.as_ref().unwrap().buf_done[(step_idx + 2) % 3].synchronize().unwrap();
            }
            self.stage_pipe_read(step_idx + 2);
        }
        if early {
            return;
        }
        // now the next step's copy and the read-ahead after it, behind this step's launches: the GPU runs this step while the host queues them
        if lead2 {
            self.sp.as_ref().unwrap().done[p].record(None).unwrap();
            if step_idx + 2 < sched_len {
                if self.sp.as_ref().unwrap().layer[(step_idx + 2) % 3] != step_idx + 2 {
                    // the buffer held step `step_idx - 1`'s file-only experts: their copy is done before the buffer is read into again
                    if !self.sp.as_ref().unwrap().at[(step_idx + 2) % 3].is_empty() {
                        self.sp.as_ref().unwrap().buf_done[(step_idx + 2) % 3].synchronize().unwrap();
                    }
                    self.stage_pipe_read(step_idx + 2);
                }
                // the half it fills is the one this step's experts read: wait for their combine
                self.ctx.stream_wait_event(Some(&self.copy_stream), &self.sp.as_ref().unwrap().done[p]).unwrap();
                self.stage_copy(step_idx + 2);
            }
            if step_idx + 3 < sched_len {
                // the buffer step `step_idx + 3` reads into held step `step_idx`'s file-only experts: their copy has finished
                if !self.sp.as_ref().unwrap().at[(step_idx + 3) % 3].is_empty() {
                    self.sp.as_ref().unwrap().buf_done[(step_idx + 3) % 3].synchronize().unwrap();
                }
                self.stage_pipe_read(step_idx + 3);
            }
        } else if step_idx + 1 < sched_len {
            // step `step_idx + 1`'s copy fills the half step `step_idx - 1`'s experts read: with the host running ahead of the GPU (the device planner: no wait for the router's logits) they may
            // not be done, so the copy stream waits for the event recorded after step `step_idx - 1`'s combine
            self.ctx.stream_wait_event(Some(&self.copy_stream), &self.sp.as_ref().unwrap().done[(step_idx + 1) & 1]).unwrap();
            self.stage_copy(step_idx + 1);
            let t_copyq = t_start.elapsed();
            // the buffer step `step_idx + 2` reads into held step `step_idx - 1`'s file-only experts: their copy was queued two steps ago, and is done (or soon)
            if !self.sp.as_ref().unwrap().at[(step_idx + 2) % 3].is_empty() {
                self.sp.as_ref().unwrap().buf_done[(step_idx + 2) % 3].synchronize().unwrap();
            }
            let t_sync = t_start.elapsed();
            self.stage_pipe_read(step_idx + 2);
            if stage_time {
                eprintln!("STAGE L{l} m={m} experts={} plan {:.1} launch {:.1} copy_queued {:.1} event_sync {:.1} read_started {:.1} ms (file waits so far {:.2} s)",
                          n_set, t_plan.as_secs_f64() * 1e3, t_launch.as_secs_f64() * 1e3, t_copyq.as_secs_f64() * 1e3, t_sync.as_secs_f64() * 1e3,
                          t_start.elapsed().as_secs_f64() * 1e3, self.waits[2]);
            }
        }
    }

    /// The per-token buffers for `BIG_BATCH` tokens, carved from the lent cache after the stage halves, swapped in for the ones for
    /// `MAX_BATCH` (the buffers that do not grow with the batch are shared); false if the lent room is too small.
    fn big_batch_on(&mut self) -> bool {
        let Some(lent) = self.lent.as_ref() else { return false };
        let res_mode = self.all_layers_resident();
        if self.sp.is_none() && !res_mode {
            return false;
        }
        let c = &self.m.cfg;
        let halves = if self.sp.is_some() { (2 * c.n_expert * self.cache.slot_bytes) as u64 } else { 0 };
        let sp_base = self.sp.as_ref().map_or(lent.ptr, |sp| sp.base);
        // where the buffers can go: the KV window's lent tail, and the lent part of the arena past the stage halves (both, when the lend took both)
        let ranges: Vec<(u64, u64)> = match self.kv_extra.as_ref() {
            Some(x) => {
                let mut v = vec![(x.ptr + if self.kv_halves { halves } else { 0 }, x.ptr + x.bytes as u64)];
                let (a0, a1) = (sp_base + halves, lent.ptr + (lent.n * self.cache.slot_bytes) as u64);
                if !self.kv_halves && a1 > a0 + (1 << 20) {
                    // the arena's part first: the first buffers carved are the biggest
                    v.insert(0, (a0, a1));
                }
                v
            }
            None => vec![(sp_base + halves, lent.ptr + (lent.n * self.cache.slot_bytes) as u64)],
        };
        // As many rows as the lent room holds, up to BIG_BATCH: a longer `--ctx` leaves the expert cache (and so the room) smaller, and a prompt that
        // read 2,048 tokens at a time must not drop to 256 for want of a few MiB; each pass copies a layer's experts whatever its token count.
        let env_cap = if res_mode { sub_rows_cap() } else { big_rows_cap() };
        let cap = if self.kv_halves { env_cap.min(self.kv_rows) } else { env_cap };
        let ch = c.streams * c.hidden;
        let ctx = self.ctx;
        let dummy = |ctx: &'c Context| unsafe { DeviceBuffer::view(ctx, 0, 0) };
        // the carving is first-fit over the ranges, so the rows are found by carving: the most rows (a multiple of 64) whose buffers all fit
        // `total` rows a pass: the temporaries are for `rows`, the residual streams for `total` (when that is more)
        let fits = |rows: usize, total: usize| -> bool {
            let mut cur: Vec<u64> = ranges.iter().map(|r| r.0).collect();
            let mut take = |floats: usize| -> Result<DeviceBuffer<'c>, String> {
                let bytes = (floats.max(1) * 4).next_multiple_of(256) as u64;
                let k = ranges.iter().zip(cur.iter()).position(|(r, &a)| a + bytes <= r.1).ok_or_else(|| "no room".to_string())?;
                cur[k] += bytes;
                Ok(unsafe { DeviceBuffer::view(ctx, 0, 0) })
            };
            let fixed = FixedBufs { att: dummy(ctx), sel_iqn: dummy(ctx), sel_scores: dummy(ctx), sel_toks: dummy(ctx), logits: dummy(ctx) };
            if make_bb(c, rows, &mut take, fixed).is_err() {
                return false;
            }
            total <= rows || (0..total.div_ceil(rows)).all(|_| take(rows * ch).is_ok())
        };
        // the sub-chunk rows (a multiple of 64) whose temporaries fit, and the most rows a pass can have with them (at most the cap)
        let plan = |sub: usize| -> Option<(usize, usize)> {
            let mut rows = sub.min(cap) / 64 * 64;
            while rows >= 2 * MAX_BATCH && !fits(rows, rows) {
                rows -= 64;
            }
            if rows < 2 * MAX_BATCH {
                return None;
            }
            let mut total = cap / 64 * 64;
            while total > rows && !fits(rows, total) {
                total -= 64;
            }
            Some((rows, total.max(rows)))
        };
        let Some((mut rows, mut total)) = plan(sub_rows_cap()) else { return false };
        // A prompt that does not fit one pass reads every layer's experts again for the next pass (the 15k prompt: 12,288 rows + 2,848, 2.4x the copying): smaller
        // temporaries leave room for the residual streams of the whole prompt.  Not when `SHADOWZERO_SUB_ROWS` names the size (docs/STATUS.md 2026-11-06 (45)).
        if total < self.prompt_hint && total < cap && std::env::var("SHADOWZERO_SUB_ROWS").is_err() && !std::env::var("SHADOWZERO_ONE_PASS").is_ok_and(|v| v == "0") {
            for sub in [1792, 1536, 1280, 1024, 768] {
                if let Some((r, tt)) = plan(sub) {
                    if tt > total {
                        (rows, total) = (r, tt);
                    }
                    if total >= self.prompt_hint.min(cap) {
                        break;
                    }
                }
            }
        }
        if stage_time_level() == 1 {
            eprintln!("BIGBATCH lent {} slots ({:.2} GiB), halves {:.2} GiB, ranges {} ({:.2} GiB), rows {rows} of cap {cap}, pass {total} rows",
                      lent.n, (lent.n * self.cache.slot_bytes) as f64 / 1073741824.0, halves as f64 / 1073741824.0,
                      ranges.len(), ranges.iter().map(|r| r.1 - r.0).sum::<u64>() as f64 / 1073741824.0);
            for r in &ranges {
                eprintln!("BIGBATCH range {:.3} GiB", (r.1 - r.0) as f64 / 1073741824.0);
            }
        }
        let mut cur: Vec<u64> = ranges.iter().map(|r| r.0).collect();
        let mut take = |floats: usize| -> Result<DeviceBuffer<'c>, String> {
            let bytes = floats.max(1) * 4;
            let aligned = bytes.next_multiple_of(256) as u64;
            let k = ranges.iter().zip(cur.iter()).position(|(r, &a)| a + aligned <= r.1).ok_or_else(|| "no room".to_string())?;
            let p = cur[k];
            cur[k] += aligned;
            // SAFETY: inside the lent cache or KV tail, past the stage halves: nothing else uses it until `big_batch_off`, which swaps these away.
            Ok(unsafe { DeviceBuffer::view(ctx, p, bytes) })
        };
        let fixed = FixedBufs {
            att: std::mem::replace(&mut self.bb.att, dummy(ctx)), sel_iqn: std::mem::replace(&mut self.bb.sel_iqn, dummy(ctx)),
            sel_scores: std::mem::replace(&mut self.bb.sel_scores, dummy(ctx)), sel_toks: std::mem::replace(&mut self.bb.sel_toks, dummy(ctx)),
            logits: std::mem::replace(&mut self.bb.logits, dummy(ctx)),
        };
        let built = make_bb(c, rows, &mut take, fixed);
        let rparts: Vec<DeviceBuffer<'c>> = if total > rows { (0..total.div_ceil(rows)).map_while(|_| take(rows * ch).ok()).collect() } else { Vec::new() };
        match built {
            Ok(big) => {
                self.small_bb = Some(std::mem::replace(&mut self.bb, big));
                self.rows = rows;
                self.batch_max = if !rparts.is_empty() && rparts.len() == total.div_ceil(rows) { total } else { rows };
                self.rparts = rparts;
                self.bb_sig = self.bb_signature();
                self.mmq_y_tag.set((0, 0, 0, 0, 0));
                true
            }
            Err(_) => false, // cannot happen: `take` does not fail; the fixed buffers are dropped views
        }
    }

    /// A hash of the addresses of the big batch's buffers and of the residual streams' parts (`bb_sig`).
    fn bb_signature(&self) -> u64 {
        let b = &self.bb;
        let ptrs = [b.r.ptr, b.rn.ptr, b.u.ptr, b.g.ptr, b.y.ptr, b.down.ptr, b.up.ptr, b.qkv.ptr, b.x.ptr, b.z.ptr, b.beta.ptr, b.alpha.ptr, b.o.ptr, b.qg.ptr, b.q.ptr, b.gate.ptr,
                    b.kk.ptr, b.iq.ptr, b.ao.ptr, b.att.ptr, b.rl.ptr, b.sel_iqn.ptr, b.sel_scores.ptr, b.sel_toks.ptr, b.sgl.ptr, b.sg.ptr, b.su.ptr, b.sa.ptr, b.so.ptr,
                    b.logits.ptr, b.gtab.ptr, b.eg.ptr, b.act.ptr, b.eo.ptr];
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for p in ptrs.iter().copied().chain(self.rparts.iter().map(|r| r.ptr)).chain([self.mmq_y.ptr, self.dscr.ptr]) {
            h = (h ^ p).wrapping_mul(0x0100_0000_01b3);
        }
        h | 1 // never 0, which is the small batch's
    }

    /// Back to the buffers for `MAX_BATCH` tokens (the shared ones move back).
    fn big_batch_off(&mut self) {
        let Some(mut small) = self.small_bb.take() else { return };
        for (a, b) in [(&mut small.att, &mut self.bb.att), (&mut small.sel_iqn, &mut self.bb.sel_iqn), (&mut small.sel_scores, &mut self.bb.sel_scores),
                       (&mut small.sel_toks, &mut self.bb.sel_toks), (&mut small.logits, &mut self.bb.logits)] {
            std::mem::swap(a, b);
        }
        self.bb = small;
        self.rparts = Vec::new();
        self.bb_sig = 0;
        self.rows = MAX_BATCH;
        self.batch_max = MAX_BATCH;
        self.mmq_y_tag.set((0, 0, 0, 0, 0));
    }

    /// Gives the lent cache back: the layers' ranges as they were, and the evicted entries read again from the RAM tier
    /// (the ones it holds; the rest warm up by demand).
    pub fn restore_cache(&mut self) {
        if let Some(p) = self.peer.as_mut() {
            p.restore_cache();
        }
        self.restore_cache_local();
    }

    fn restore_cache_local(&mut self) {
        let Some(lent) = self.lent.take() else { return };
        let t_restore = std::time::Instant::now();
        let n_saved = lent.saved.len();
        self.stage_pipe_wait();
        self.ctx.synchronize().unwrap();
        for r in self.fv_regs.iter_mut() {
            r.release(self.ctx);
        }
        let t_r_wait = t_restore.elapsed().as_secs_f64();
        self.big_batch_off();
        self.unlend_kv();
        let t_r_kv = t_restore.elapsed().as_secs_f64();
        self.cache.evict_range = lent.evict_saved;
        let arena = self.cache.arena.as_ref().unwrap().ptr;
        let stream = self.copy_stream.raw();
        let overlap = !std::env::var("SHADOWZERO_RESTORE_OVERLAP").is_ok_and(|v| v == "0");
        let single = std::env::var("SHADOWZERO_RESTORE_SINGLE").is_ok_and(|v| v == "1");
        // queue the RAM-tier DMA on `copy_stream` first (`SHADOWZERO_RESTORE_OVERLAP=0` waits for the file reads first, as before) so the cold file reads below overlap the ~3.2 GiB PCIe transfer
        if overlap {
            let mut dsts: Vec<u64> = Vec::with_capacity(lent.saved.len());
            let mut srcs: Vec<u64> = Vec::with_capacity(lent.saved.len());
            let mut host_srcs: Vec<u64> = Vec::with_capacity(lent.saved.len());
            let mut lens: Vec<usize> = Vec::with_capacity(lent.saved.len());
            for &(s, l, e) in &lent.saved {
                if self.cache.map.contains_key(&(l, e)) {
                    continue;
                }
                let Some(&off) = self.ram.at.get(&(l, e)) else { continue };
                let Some(region) = self.ram.region.as_ref() else { continue };
                let total: usize = ["gate", "up", "down"].iter().map(|p| self.m.expert_bytes(&format!("blk.{l}.ffn_{p}_exps.weight"))).sum();
                if let Some(&r) = self.ram.ring_by_off.get(&off) {
                    self.ram.ring_ref[r] = true;
                }
                let src = region.slice(off, total);
                if single {
                    self.upload_pinned_on(arena + self.cache.slot_offset[s], src, stream);
                } else {
                    dsts.push(arena + self.cache.slot_offset[s]);
                    srcs.push(region.dev_addr(off));
                    host_srcs.push(src.as_ptr() as u64);
                    lens.push(total);
                }
                self.cache.owner[s] = Some((l, e));
                self.cache.map.insert((l, e), s);
                self.cache.stamp[s] = 0;
            }
            if !dsts.is_empty() {
                self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, stream);
            }
        }
        // the evicted experts the RAM tier does not hold come back from the file, through the pipeline's pinned read-ahead buffer
        if let Some(mut sp) = self.sp.take() {
            let cold: Vec<(usize, usize, usize)> = lent.saved.iter().copied()
                .filter(|&(_, l, e)| !self.cache.map.contains_key(&(l, e)) && !self.ram.at.contains_key(&(l, e))).collect();
            let stride = self.cache.slot_bytes;
            for (bi, batch) in cold.chunks(sp.slots.max(1)).enumerate() {
                if bi > 0 {
                    self.copy_stream.synchronize().unwrap();
                }
                let mut sizes_of: Vec<[usize; 3]> = vec![];
                let mut names_of: Vec<[String; 3]> = vec![];
                for &(_, l, _) in batch {
                    let names = ["gate", "up", "down"].map(|p| format!("blk.{l}.ffn_{p}_exps.weight"));
                    sizes_of.push([self.m.expert_bytes(&names[0]), self.m.expert_bytes(&names[1]), self.m.expert_bytes(&names[2])]);
                    names_of.push(names);
                }
                {
                    let mut jobs: Vec<(&str, usize, &mut [u8])> = Vec::with_capacity(3 * batch.len());
                    for (((&(_, _, e), names), sz), slot) in batch.iter().zip(&names_of).zip(&sizes_of).zip(sp.bufs[0].as_mut_slice().chunks_mut(stride)) {
                        let (gate, more) = slot[..sz[0] + sz[1] + sz[2]].split_at_mut(sz[0]);
                        let (up, down) = more.split_at_mut(sz[1]);
                        jobs.push((&names[2], e, down));
                        jobs.push((&names[0], e, gate));
                        jobs.push((&names[1], e, up));
                    }
                    self.m.experts_into_many(&mut jobs);
                }
                let mut dsts: Vec<u64> = Vec::with_capacity(batch.len());
                let mut srcs: Vec<u64> = Vec::with_capacity(batch.len());
                let mut host_srcs: Vec<u64> = Vec::with_capacity(batch.len());
                let mut lens: Vec<usize> = Vec::with_capacity(batch.len());
                for (i, &(s, l, e)) in batch.iter().enumerate() {
                    let total: usize = sizes_of[i].iter().sum();
                    let at = i * stride;
                    let src = &sp.bufs[0].as_slice()[at..at + total];
                    if single {
                        self.upload_pinned_on(arena + self.cache.slot_offset[s], src, stream);
                    } else {
                        dsts.push(arena + self.cache.slot_offset[s]);
                        srcs.push(sp.bufs[0].dev_ptr + at as u64);
                        host_srcs.push(src.as_ptr() as u64);
                        lens.push(total);
                    }
                    self.cache.owner[s] = Some((l, e));
                    self.cache.map.insert((l, e), s);
                    self.cache.stamp[s] = 0;
                }
                if !dsts.is_empty() {
                    self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, stream);
                }
                if !overlap {
                    self.copy_stream.synchronize().unwrap();
                }
            }
            if overlap {
                self.copy_stream.synchronize().unwrap();
            }
            // kept for the next long prompt unless `SHADOWZERO_KEEP_PIPE=0` (if RAM falls below the floor, the watchdog shrinks the tier and logs a warning)
            if !std::env::var("SHADOWZERO_KEEP_PIPE").is_ok_and(|v| v == "0") {
                self.sp_spare = Some(sp);
            }
        }
        let t_r_cold = t_restore.elapsed().as_secs_f64();
        if !overlap {
            let mut dsts: Vec<u64> = Vec::with_capacity(lent.saved.len());
            let mut srcs: Vec<u64> = Vec::with_capacity(lent.saved.len());
            let mut host_srcs: Vec<u64> = Vec::with_capacity(lent.saved.len());
            let mut lens: Vec<usize> = Vec::with_capacity(lent.saved.len());
            for (s, l, e) in lent.saved {
                // the prompt may have loaded this expert again into another slot: one owner only
                if self.cache.map.contains_key(&(l, e)) {
                    continue;
                }
                let Some(&off) = self.ram.at.get(&(l, e)) else { continue };
                let Some(region) = self.ram.region.as_ref() else { continue };
                let total: usize = ["gate", "up", "down"].iter().map(|p| self.m.expert_bytes(&format!("blk.{l}.ffn_{p}_exps.weight"))).sum();
                if let Some(&r) = self.ram.ring_by_off.get(&off) {
                    self.ram.ring_ref[r] = true;
                }
                let src = region.slice(off, total);
                if single {
                    self.upload_pinned_on(arena + self.cache.slot_offset[s], src, stream);
                } else {
                    dsts.push(arena + self.cache.slot_offset[s]);
                    srcs.push(region.dev_addr(off));
                    host_srcs.push(src.as_ptr() as u64);
                    lens.push(total);
                }
                self.cache.owner[s] = Some((l, e));
                self.cache.map.insert((l, e), s);
                self.cache.stamp[s] = 0;
            }
            if !dsts.is_empty() {
                self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, stream);
            }
        }
        self.copy_stream.synchronize().unwrap();
        if phases_on() {
            eprintln!("SHADOWZERO_PHASES restore_cache: {:.3} s ({} evicted experts to bring back): read-ahead + device drained {t_r_wait:.3}; big batch off + KV tail {:.3}; file reads + stage pipe dropped {:.3}; RAM-tier uploads {:.3}",
                      t_restore.elapsed().as_secs_f64(), n_saved, t_r_kv - t_r_wait, t_r_cold - t_r_kv, t_restore.elapsed().as_secs_f64() - t_r_cold);
        }
    }

    /// The router's logits (and the shared expert's gate logit) for layer l into rl (and sgl).
    fn moe_router(&self, l: usize) {
        let p = format!("blk.{l}");
        self.mv_pair(&format!("{p}.ffn_gate_inp.weight"), self.b.rl.ptr,
                     &format!("{p}.ffn_gate_inp_shexp.weight"), self.b.sgl.ptr, self.b.u.ptr);
    }

    /// The MoE of layer l on u into y (`router_done`: its router already ran, in a graph).
    fn moe(&mut self, l: usize, router_done: bool) {
        self.ram.claimed.clear(); // the previous layer's copies were waited for
        let c = &self.m.cfg;
        let p = format!("blk.{l}");
        let h = c.hidden;
        let ff = c.expert_ff;
        let sff = c.shared_ff;
        let sh_g_name = format!("{p}.ffn_gate_shexp.weight");
        let sh_u_name = format!("{p}.ffn_up_shexp.weight");
        self.mark("mixers, norms, hc glue, ple");
        if !router_done {
            self.moe_router(l);
        }
        let pf_next = self.cache.slots > 0 && l + 1 < c.n_layer && c.is_moe(l + 1) && self.prefetch.is_some();
        if pf_next {
            let buf = self.prefetch.as_ref().unwrap().buf.ptr;
            self.mv(&format!("blk.{}.ffn_gate_inp.weight", l + 1), self.b.u.ptr, buf);
        }
        let mut srcs = vec![(self.b.rl.ptr, c.n_expert)];
        if pf_next {
            srcs.push((self.prefetch.as_ref().unwrap().buf.ptr, c.n_expert));
        }
        let cpu_on = self.cpu.is_some() && self.cache.slots > 0;
        if cpu_on {
            srcs.push((self.b.u.ptr, h)); // the CPU experts' input, in the same read
        }
        let t_wait = std::time::Instant::now();
        let mut got = self.download_mapped(&srcs).into_iter();
        self.waits[0] += t_wait.elapsed().as_secs_f64();
        let mut logits = got.next().unwrap();
        self.mask_logits(l, &mut logits);
        let next_logits = if pf_next { got.next() } else { None };
        let u_host = if cpu_on { got.next() } else { None };
        // Launch Qwen's shared expert on stream 0 immediately so the GPU SMs compute it while the CPU runs `route`
        // and `copy_stream` DMAs any missing routed experts.
        let sh_launched_early = self.prof.is_none();
        if sh_launched_early {
            let k = c.n_expert_used;
            let sh_eg = self.b.eg.ptr + (2 * k * ff * 4) as u64;
            let sh_eu = self.b.eu.ptr + (k * ff * 4) as u64;
            let sh_act = self.b.act.ptr + (k * ff * 4) as u64;
            let sh_out = self.b.eo.ptr + (k * h * 4) as u64;
            self.mv_pair(&sh_g_name, sh_eg, &sh_u_name, sh_eu, self.b.u.ptr);
            self.k1("swiglu", sff, &[Arg::Ptr(sh_eg), Arg::Ptr(sh_eu), Arg::Ptr(sh_act), Arg::U32(sff as u32)]);
            self.mv(&format!("{p}.ffn_down_shexp.weight"), sh_act, sh_out);
        }
        let top = if self.router_bias != 0.0 {
            route_biased(&logits, &|e| if self.cache.map.contains_key(&(l, e)) { self.router_bias } else { 0.0 }, c.n_expert_used)
        } else {
            route(&logits, c.n_expert_used)
        };
        self.mark("router (logits down, top-10)");
        for &(e, _) in &top {
            self.routing.add(l, e);
            if self.in_prefill {
                self.cache.record_prompt(l, e);
            } else {
                self.cache.record_decode(l, e);
            }
        }
        if let Some((_, log)) = self.route_log.as_mut() {
            log.push(l as u16);
            log.extend(top.iter().map(|&(e, _)| e as u16));
        }
        self.rec_host(format!("layer{l}.route_idx"), &top.iter().map(|&(e, _)| e as f32).collect::<Vec<_>>());
        self.rec_host(format!("layer{l}.route_w"), &top.iter().map(|&(_, w)| w as f32).collect::<Vec<_>>());
        let names = [format!("{p}.ffn_gate_exps.weight"), format!("{p}.ffn_up_exps.weight"), format!("{p}.ffn_down_exps.weight")];
        let infos: Vec<TensorInfo> = names.iter().map(|n| self.expert_info(n)).collect();
        let sizes: Vec<usize> = names.iter().map(|n| {
            let t = self.m.g.tensor(n).unwrap();
            (t.nbytes() / t.dims[2]) as usize
        }).collect();
        if let Some(pred) = self.pregate.as_ref().and_then(|pg| pg.pred[l].clone()) {
            let real: Vec<usize> = top.iter().map(|&(e, _)| e).collect();
            let misses: Vec<usize> = real.iter().copied().filter(|e| !self.cache.map.contains_key(&(l, *e))).collect();
            if let Some(pg) = self.pregate.as_mut() {
                let k = &mut pg.counts[l];
                k[0] += real.len() as u64;
                k[1] += real.iter().filter(|e| pred[..10].contains(e)).count() as u64;
                k[2] += real.iter().filter(|e| pred.contains(e)).count() as u64;
                k[3] += misses.len() as u64;
                k[4] += misses.iter().filter(|e| pred.contains(e)).count() as u64;
            }
        }
        if let Some(buf) = self.pregate.as_ref().map(|pg| pg.buf.ptr).filter(|_| l + 1 < c.n_layer && c.is_moe(l + 1)) {
            self.mv(&format!("blk.{}.ffn_gate_inp.weight", l + 1), self.b.u.ptr, buf);
            let mut pb = vec![0u8; c.n_expert * 4];
            self.download(buf, &mut pb);
            let pred: Vec<usize> = route(&floats(&pb), 16).into_iter().map(|(e, _)| e).collect();
            if let Some(pg) = self.pregate.as_mut() {
                pg.pred[l + 1] = Some(pred);
            }
        }
    
        // --tail-skip: the low-ranked experts that are not in VRAM drop out (zero contribution, weights unchanged)
        let mut top = top;
        if self.tail_skip > 0 && self.cache.slots > 0 {
            let before = top.len();
            let mut i = 0;
            top.retain(|&(e, _)| {
                i += 1;
                i <= self.tail_skip || self.cache.map.contains_key(&(l, e))
            });
            self.tail_skipped += (before - top.len()) as u64;
        }
        // Hybrid MoE: up to `cpu_experts` of the lowest-weight misses that the RAM tier holds are computed on the CPU,
        // from the pinned bytes, while the GPU copies and runs the rest.  `top` becomes [GPU experts.., CPU experts..].
        let mut cpu_offs: Vec<usize> = vec![];
        if let Some(&(_, max)) = self.cpu.as_ref().filter(|_| self.cache.slots > 0 && cpu_expert_types_ok(&infos)) {
            let mut cpu_set: Vec<(usize, f64, usize)> = vec![];
            for &(e, w) in top.iter().rev() {
                if cpu_set.len() == max {
                    break;
                }
                if !self.cache.map.contains_key(&(l, e)) {
                    if let Some(&off) = self.ram.at.get(&(l, e)) {
                        cpu_set.push((e, w, off));
                    }
                }
            }
            if !cpu_set.is_empty() {
                let ub = u_host.clone().expect("the MoE input comes down with the router logits");
                let region = self.ram.region.as_ref().unwrap();
                let refs: Vec<shadowzero_model::cpu_expert::ExpertRef> = cpu_set.iter().map(|&(_, _, off)| {
                    let base = region.slice(off, sizes[0] + sizes[1] + sizes[2]).as_ptr();
                    // SAFETY: the RAM tier holds this expert's [gate | up | down] at off, inside the region.
                    unsafe {
                        shadowzero_model::cpu_expert::ExpertRef { gate: base, up: base.add(sizes[0]),
                                                              down: base.add(sizes[0] + sizes[1]) }
                    }
                }).collect();
                for &(_, _, off) in &cpu_set {
                    if let Some(&r) = self.ram.ring_by_off.get(&off) {
                        self.ram.ring_ref[r] = true; // keep the Clock hand off it this layer
                        self.ram.claimed.insert(off); // and this layer's file reads off its slot
                    }
                }
                let shape = shadowzero_model::cpu_expert::ExpertShape {
                    hidden: h, ff, gate_ty: infos[0].ty.name(), up_ty: infos[1].ty.name(), down_ty: infos[2].ty.name(),
                };
                let pool = &mut self.cpu.as_mut().unwrap().0;
                // SAFETY: the region lives as long as the session, and nothing rewrites these experts' bytes before
                // `wait` below: read_drive waits first if it is about to reuse one of their ring slots.
                unsafe { pool.submit(&shape, refs, &ub) };
                self.cpu_served += cpu_set.len() as u64;
                top.retain(|&(e, _)| !cpu_set.iter().any(|c| c.0 == e));
                top.extend(cpu_set.iter().map(|&(e, w, _)| (e, w)));
                cpu_offs = cpu_set.iter().map(|c| c.2).collect();
            }
        }
        if sh_launched_early && self.cache.slots > 0 && self.prefetch.is_none()
            && infos[0].ty == infos[1].ty && infos[0].dims == infos[1].dims && self.overlap
        {
            self.routed_overlapped(l, &top, cpu_offs.len(), &names, &infos, &sizes);
            return;
        }
        let ng = top.len() - cpu_offs.len();
        let mut cpu_out: Option<Vec<f32>> = None;
        // where each expert's three slices are on the device this time
        let mut at: Vec<[u64; 3]> = Vec::with_capacity(top.len());
        let mut layer_misses = 0usize;
        let mut copy_items: Vec<(usize, usize, [u64; 3])> = Vec::new();
        if self.cache.slots > 0 {
            self.cache.clock += 1;
            for &(e, _) in &top[..ng] {
                self.cache.touch((l, e)); // protect this token's resident experts from its own misses
            }
            for (i, &(e, _)) in top[..ng].iter().enumerate() {
                let slot = match self.cache.touch((l, e)) {
                    Some(s) => {
                        self.cache.hits += 1;
                        if let Some(pf) = self.prefetch.as_mut() {
                            pf.used += pf.ahead.remove(&(l, e)) as u64;
                        }
                        s
                    }
                    None => {
                        self.cache.misses += 1;
                        layer_misses += 1;
                        let s = self.cache.victim(l);
                        let base = self.cache.arena.as_ref().unwrap().ptr + self.cache.slot_offset[s];
                        let dst = [base, base + sizes[0] as u64, base + (sizes[0] + sizes[1]) as u64];
                        copy_items.push((e, i, dst));
                        self.cache.owner[s] = Some((l, e));
                        self.cache.map.insert((l, e), s);
                        self.cache.stamp[s] = self.cache.clock;
                        s
                    }
                };
                let base = self.cache.arena.as_ref().unwrap().ptr + self.cache.slot_offset[slot];
                at.push([base, base + sizes[0] as u64, base + (sizes[0] + sizes[1]) as u64]);
            }
        }
        if self.cache.slots == 0 {
            // no cache: each routed expert into its own row of the scratch buffers, every time
            let stride = (self.b.wg.bytes / c.n_expert_used) as u64;
            for (i, &(e, _)) in top.iter().enumerate() {
                layer_misses += 1;
                let dst = [self.b.wg.ptr + i as u64 * stride, self.b.wu.ptr + i as u64 * stride,
                           self.b.wd.ptr + i as u64 * stride];
                copy_items.push((e, i, dst));
                at.push(dst);
            }
        }
        if !copy_items.is_empty() {
            self.fetch_experts_batch(l, &copy_items, &names, &sizes);
        }
        if self.pending.iter().any(|p| p.ring && cpu_offs.contains(&p.off)) {
            cpu_out = Some(self.cpu.as_mut().unwrap().0.wait());
        }
        self.read_drive(&names, &sizes);
        if layer_misses > 0 {
            self.copy_stream.flush();
            let t_wait = std::time::Instant::now();
            self.copy_stream.synchronize().unwrap();
            self.waits[1] += t_wait.elapsed().as_secs_f64();
        } else if self.prefetch.as_ref().is_some_and(|p| p.wait) {
            // this layer's experts may have been copied ahead: the GPU waits for those copies, the host does not
            self.ctx.stream_wait_event(None, &self.copy_event).unwrap();
        }
        if let Some(pf) = self.prefetch.as_mut() {
            pf.wait = false;
            pf.ahead.retain(|&(pl, _)| pl > l);
        }
        if let Some(nl) = next_logits {
            self.prefetch_next(l + 1, &nl);
        }
        // one table per layer - every expert's gate, up and down address, then the weights - and one launch per
        // projection for all of them (with gate+up fused)
        let n = top.len();
        let mut tab = Vec::with_capacity(ng * 40);
        for part in 0..2 {
            for a in &at {
                tab.extend_from_slice(&a[part].to_le_bytes());
            }
        }
        for a in &at {
            tab.extend_from_slice(&a[2].to_le_bytes());
        }
        for &(_, wgt) in &top {
            tab.extend_from_slice(&(wgt as f32).to_le_bytes());
        }
        self.upload_to(self.b.tab.ptr, &tab);
        let b = &self.b;
        let batch = |t: &TensorInfo, tab_off: u64, count: usize, x: u64, xs: usize, y: u64, ys: usize| {
            self.mv_batch(t, self.b.tab.ptr + tab_off, count, x, xs, y, ys)
        };
        let down_tab_off = 16 * ng as u64;
        let w_off = down_tab_off + 8 * ng as u64;
        if ng > 0 {
            let eu_ptr = if infos[0].ty == infos[1].ty && infos[0].dims == infos[1].dims {
                // gate and up share the same input vector u and have identical type/dimensions: launch all 2 * ng at once
                batch(&infos[0], 0, 2 * ng, b.u.ptr, 0, b.eg.ptr, ff);
                b.eg.ptr + (ng * ff * 4) as u64
            } else {
                batch(&infos[0], 0, ng, b.u.ptr, 0, b.eg.ptr, ff);
                batch(&infos[1], 8 * ng as u64, ng, b.u.ptr, 0, b.eu.ptr, ff);
                b.eu.ptr
            };
            self.k1("swiglu", ng * ff, &[Arg::Ptr(b.eg.ptr), Arg::Ptr(eu_ptr), Arg::Ptr(b.act.ptr), Arg::U32((ng * ff) as u32)]);
            batch(&infos[2], down_tab_off, ng, b.act.ptr, ff, b.eo.ptr, h);
        }
        if ng < n {
            // the CPU's experts, unweighted, into eo's rows after the GPU's
            let out = cpu_out.take().unwrap_or_else(|| self.cpu.as_mut().unwrap().0.wait());
            self.upload_to(self.b.eo.ptr + (ng * h * 4) as u64, &f32s(&out));
        }
        self.mark("routed expert matvecs");
        let b = &self.b;
        let sh_out_ptr = b.eo.ptr + ((if sh_launched_early { c.n_expert_used } else { n }) * h * 4) as u64;
        if !sh_launched_early {
            self.mv_pair(&sh_g_name, b.eg.ptr, &sh_u_name, b.eu.ptr, b.u.ptr);
            self.k1("swiglu", sff, &[Arg::Ptr(b.eg.ptr), Arg::Ptr(b.eu.ptr), Arg::Ptr(b.act.ptr), Arg::U32(sff as u32)]);
            self.mv(&format!("{p}.ffn_down_shexp.weight"), b.act.ptr, sh_out_ptr);
        }
        self.k1("moe_combine_qwen", h, &[
            Arg::Ptr(b.y.ptr), Arg::Ptr(b.eo.ptr), Arg::Ptr(b.tab.ptr + w_off),
            Arg::Ptr(sh_out_ptr), Arg::Ptr(b.sgl.ptr), Arg::U32(h as u32), Arg::U32(n as u32)]);
        self.mark("shared expert + combine");
    }

    // -------------------------------------------------------------------------------------------- the batched step
    /// Up to `MAX_BATCH` tokens at a time through the model layer-major, and each one's logits: the same numbers, bit
    /// for bit, as `step` on each in turn (tests/reference.rs).  Per layer the projections the tokens share run once for
    /// all of them (`mv_cols`), the recurrences, the KV writes and attention run per token in order, and the MoE
    /// fetches the union of their experts once.  What it does not cover (tracing, no expert cache, the hybrid
    /// and prefetch experiments) steps one token at a time.
    pub fn step_batch(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.step_batch_opt(tokens, true)
    }

    /// `step_batch` for a caller that uses only the last row's logits (the end of a prompt): the output projection of the rows before it is skipped (they come back empty;
    /// `SHADOWZERO_LOGITS_LAST=0` computes them).  The 1,024 rows of a last sub-chunk were 130 launches of 2.7 ms, 352 ms of a 15k prompt.
    pub fn step_batch_last(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.logits_last = !std::env::var("SHADOWZERO_LOGITS_LAST").is_ok_and(|v| v == "0");
        let out = self.step_batch(tokens);
        self.logits_last = false;
        out
    }

    /// `step_batch` without the logits (reading a prompt).
    pub fn prefill_batch(&mut self, tokens: &[u32]) {
        self.step_batch_opt(tokens, false);
    }

    /// Whether `step_batch` takes this session's tokens through the layers together (else one at a time).
    fn batches(&self) -> bool {
        !(self.trace.is_some() || self.stop_after.is_some() || self.cache.slots == 0
          || self.prefetch.is_some() || self.pregate.is_some() || self.mtp_probe.is_some())
    }

    /// Whether the stage that ends the stack can reduce logits on the device: a buffer for the slice winners and the rows (kept), and a vocabulary of at most 64 slices of 4,096.
    fn top_ready(&mut self) -> bool {
        if let Some(p) = self.peer.as_mut() {
            return p.top_ready();
        }
        let nb = self.m.cfg.vocab.div_ceil(4096);
        if nb > 64 {
            return false;
        }
        if self.top_buf.is_none() {
            self.top_buf = self.ctx.alloc(COLS_MAX * (64 * 64 * 8 + 128 * 4)).ok();
        }
        self.top_buf.is_some()
    }

    /// Whether this stage or its second stage owns a Cauchy-Schwarz certified `HeadProxy`.
    pub fn has_cert_head_proxy(&self) -> bool {
        self.head_proxy.as_ref().is_some_and(HeadProxy::is_cert)
            || self.peer.as_ref().is_some_and(|p| p.head_proxy.as_ref().is_some_and(HeadProxy::is_cert))
    }

    fn set_top(&mut self, on: bool) {
        self.set_top_k(on, 64);
    }

    fn set_top_k(&mut self, on: bool, need_k: usize) {
        self.top_want = on;
        self.top_need_k = need_k.clamp(1, 64);
        if let Some(p) = self.peer.as_mut() {
            p.set_top_k(on, need_k);
        }
    }

    fn take_top(&mut self) -> Vec<Vec<(f32, u32)>> {
        match self.peer.as_mut() {
            Some(p) => p.take_top(),
            None => std::mem::take(&mut self.top_out),
        }
    }

    /// The 64 largest logits of `n` rows of `bb.logits` (`topk_slices` then `topk_merge`), downloaded into `top_out`: 2 KiB a row instead of the 1 MiB vocabulary.  False when this
    /// stage cannot (no buffer): the caller then downloads the logits.
    fn topk_rows(&mut self, n: usize, vocab: usize) -> bool {
        self.topk_rows_at(self.bb.logits.ptr, n, vocab)
    }

    /// Screens `output.weight` with the Q2_P or certified Q8_P dp4a proxy and evaluates selected 128-row EXL3 blocks per input.
    /// Writes packed selected logits (`max_sel * 128` stride) into `y_logits` and returns `(max_sel, sparse_ls, sel_blks.ptr, use_4k)`.
    pub(crate) fn mv_head_proxy_sparse(
        &self,
        x: u64,
        xs: usize,
        y_logits: u64,
        n: usize,
        need_k: usize,
        for_dflash: bool,
    ) -> Option<(usize, usize, u64, bool)> {
        let hp = self.head_proxy.as_ref()?;
        let p3 = self.ex3.as_ref()?;
        let (rot, maxc) = self.exl3_rot.as_ref()?;
        match hp {
            HeadProxy::Q2 {
                w_q2, w_sc, xq, x_sc, x_corr, bmax, seen, sel_blks, bits, rows, cols, k_blk,
            } => {
                if self.pipe_active || !(1..=COLS_MAX).contains(&n) || *cols > *maxc || n * *cols * 4 > rot.bytes {
                    return None;
                }
                let w_out = self.w.get("output.weight")?;
                let n_ob = *rows / 128;
                let n_b = *cols / 128;
                let k_use = if for_dflash { (*k_blk * 3 / 4).max(64).min(*k_blk) } else { *k_blk };
                let max_sel = (n * k_use).min(n_ob);
                let sparse_ls = max_sel * 128;
                let proxy_k = if n == 1 { "proxy_q2_dp4a_bmax_m1" } else if n <= 4 { "proxy_q2_dp4a_bmax_m4" } else { "proxy_q2_dp4a_bmax_m8" };
                let rescore_k = if n <= 4 {
                    format!("matvec_cols_exl3_pre_sparse_m4s1_{bits}")
                } else {
                    format!("matvec_cols_exl3_pre_sparse_m8s1_{bits}")
                };
                unsafe {
                    p3.launch("exl3_rotate_rows_f32", (((n * n_b) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(w_out.ptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(rot.ptr), Arg::U32(*cols as u32), Arg::U32(n as u32),
                    ])
                    .and_then(|_| self.fw.launch("proxy_q2_quant_x", (n_b as u32, n as u32, 1), (128, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(rot.ptr), Arg::U32(*cols as u32), Arg::Ptr(xq.ptr), Arg::Ptr(x_sc.ptr), Arg::Ptr(x_corr.ptr), Arg::U32(*cols as u32),
                    ]))
                    .and_then(|_| self.fw.launch(proxy_k, (n_ob as u32, 1, 1), (128, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(w_q2.ptr), Arg::Ptr(w_sc.ptr), Arg::Ptr(xq.ptr), Arg::Ptr(x_sc.ptr), Arg::Ptr(x_corr.ptr),
                        Arg::Ptr(bmax.ptr), Arg::U32(n_ob as u32), Arg::U32(*cols as u32), Arg::U32(n as u32),
                    ]))
                    .and_then(|_| self.fw.launch("proxy_pick_rows", (n as u32, 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(bmax.ptr), Arg::U32(n_ob as u32), Arg::U32(k_use as u32), Arg::Ptr(seen.ptr),
                    ]))
                    .and_then(|_| self.fw.launch("proxy_compact_seen", (1, 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(seen.ptr), Arg::U32(n_ob as u32), Arg::U32(max_sel as u32), Arg::Ptr(sel_blks.ptr),
                    ]))
                    .and_then(|_| p3.launch(&rescore_k, (max_sel as u32, 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(w_out.ptr), Arg::Ptr(rot.ptr), Arg::Ptr(y_logits), Arg::U32(sparse_ls as u32),
                        Arg::U32(*rows as u32), Arg::U32(*cols as u32), Arg::U32(n as u32), Arg::Ptr(sel_blks.ptr),
                    ]))
                }
                .unwrap_or_else(|err| panic!("mv_head_proxy_sparse(q2): {err}"));
                Some((max_sel, sparse_ls, sel_blks.ptr, false))
            }
            HeadProxy::Cert {
                w_q8, w_sc, coef, qn, xq_hi, x_sc_hi, xq_lo, x_sc_lo, h2, d2, best_lb_key, tau,
                blk_lb, blk_ub, sel_blks, bits, rows, cols,
            } => {
                if self.pipe_active || !(1..=COLS_MAX).contains(&n) || *cols > *maxc || n * *cols * 4 > rot.bytes {
                    return None;
                }
                let w_out = self.w.get("output.weight")?;
                let n_ob = *rows / 128;
                let n_b = *cols / 128;
                let max_sel = n_ob;
                let sparse_ls = max_sel * 128;
                let cert_k = if n == 1 { "proxy_q8_dp4a_cert_m1" } else if n <= 4 { "proxy_q8_dp4a_cert_m4" } else { "proxy_q8_dp4a_cert_m8" };
                let rescore_k = if n <= 4 {
                    format!("matvec_cols_exl3_pre_sparse_m4s1_{bits}")
                } else {
                    format!("matvec_cols_exl3_pre_sparse_m8s1_{bits}")
                };
                unsafe {
                    p3.launch("exl3_rotate_rows_f32", (((n * n_b) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(w_out.ptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(rot.ptr), Arg::U32(*cols as u32), Arg::U32(n as u32),
                    ])
                    .and_then(|_| self.fw.launch("proxy_q8_init", (1, 1, 1), (32, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(h2.ptr), Arg::Ptr(d2.ptr), Arg::Ptr(best_lb_key.ptr), Arg::U32(n as u32),
                    ]))
                    .and_then(|_| self.fw.launch("proxy_q8_quant_x", (n_b as u32, n as u32, 1), (128, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(rot.ptr), Arg::U32(*cols as u32), Arg::Ptr(xq_hi.ptr), Arg::Ptr(x_sc_hi.ptr),
                        Arg::Ptr(xq_lo.ptr), Arg::Ptr(x_sc_lo.ptr), Arg::Ptr(h2.ptr), Arg::Ptr(d2.ptr), Arg::U32(*cols as u32),
                    ]))
                    .and_then(|_| self.fw.launch(cert_k, (n_ob as u32, 1, 1), (128, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(w_q8.ptr), Arg::Ptr(w_sc.ptr), Arg::Ptr(coef.ptr), Arg::Ptr(qn.ptr),
                        Arg::Ptr(xq_hi.ptr), Arg::Ptr(x_sc_hi.ptr), Arg::Ptr(xq_lo.ptr), Arg::Ptr(x_sc_lo.ptr),
                        Arg::Ptr(h2.ptr), Arg::Ptr(d2.ptr), Arg::Ptr(blk_lb.ptr), Arg::Ptr(blk_ub.ptr), Arg::Ptr(best_lb_key.ptr),
                        Arg::U32(n_ob as u32), Arg::U32(*cols as u32), Arg::U32(n as u32),
                    ]))
                    .and_then(|_| self.fw.launch("proxy_cert_tau", (n as u32, 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(blk_lb.ptr), Arg::Ptr(best_lb_key.ptr), Arg::U32(n_ob as u32), Arg::U32(need_k.clamp(1, 64) as u32), Arg::Ptr(tau.ptr),
                    ]))
                    .and_then(|_| self.fw.launch("proxy_cert_select", (1, 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(blk_ub.ptr), Arg::Ptr(tau.ptr), Arg::U32(n_ob as u32), Arg::U32(n as u32), Arg::Ptr(sel_blks.ptr),
                    ]))
                    .and_then(|_| p3.launch(&rescore_k, (max_sel as u32, 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(w_out.ptr), Arg::Ptr(rot.ptr), Arg::Ptr(y_logits), Arg::U32(sparse_ls as u32),
                        Arg::U32(*rows as u32), Arg::U32(*cols as u32), Arg::U32(n as u32), Arg::Ptr(sel_blks.ptr),
                    ]))
                }
                .unwrap_or_else(|err| panic!("mv_head_proxy_sparse(cert): {err}"));
                static STATS_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *STATS_ON.get_or_init(|| std::env::var("SHADOWZERO_HEAD_CERT_STATS").is_ok_and(|v| v == "1")) && !self.capturing.get() {
                    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
                    static CALLS: AtomicU64 = AtomicU64::new(0);
                    static SUM_SURV: AtomicU64 = AtomicU64::new(0);
                    static SUM_TOT: AtomicU64 = AtomicU64::new(0);
                    let mut cnt_b = [0u8; 4];
                    self.download(sel_blks.ptr, &mut cnt_b);
                    let surv = u32::from_le_bytes(cnt_b) as u64;
                    let c = CALLS.fetch_add(1, Relaxed) + 1;
                    let ss = SUM_SURV.fetch_add(surv, Relaxed) + surv;
                    let st = SUM_TOT.fetch_add(n_ob as u64, Relaxed) + n_ob as u64;
                    if c == 1 || c.is_multiple_of(32) {
                        eprintln!(
                            "head_proxy(q8cert): call={c} n={n} need_k={} dflash={for_dflash} surv={surv}/{n_ob} ({:.2}%) avg={:.2}/{n_ob} ({:.2}%)",
                            need_k.clamp(1, 64),
                            100.0 * surv as f64 / n_ob as f64,
                            ss as f64 / c as f64,
                            100.0 * ss as f64 / st.max(1) as f64
                        );
                    }
                }
                Some((max_sel, sparse_ls, sel_blks.ptr, true))
            }
        }
    }

    fn head_top_at(&mut self, x: u64, xs: usize, logits: u64, n: usize, need_k: usize) -> bool {
        if self.top_buf.is_none() {
            return false;
        }
        let Some((max_sel, sparse_ls, sel_ptr, use_4k)) = self.mv_head_proxy_sparse(x, xs, logits, n, need_k, false) else {
            return false;
        };
        let nb_sp = if use_4k { max_sel.div_ceil(32) } else { max_sel.div_ceil(16) };
        if nb_sp > 64 {
            return false;
        }
        let Some(buf) = self.top_buf.as_ref() else { return false };
        let (slices_v, slices_i, fin) = (buf.ptr, buf.ptr + (COLS_MAX * 64 * 64 * 4) as u64, buf.ptr + (COLS_MAX * 64 * 64 * 8) as u64);
        let slice_k = if use_4k { "topk_slices_blks4k" } else { "topk_slices_blks" };
        self.k(slice_k, (n * nb_sp) as u32, 256, &[
            Arg::Ptr(logits), Arg::U32(sparse_ls as u32), Arg::Ptr(sel_ptr), Arg::U32(nb_sp as u32),
            Arg::Ptr(slices_v), Arg::Ptr(slices_i),
        ]);
        self.k("topk_merge_blks", n as u32, 256, &[Arg::Ptr(slices_v), Arg::Ptr(slices_i), Arg::U32(nb_sp as u32), Arg::Ptr(fin)]);
        let mut bytes = vec![0u8; n * 128 * 4];
        self.download(fin, &mut bytes);
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        for r in 0..n {
            self.top_out.push((0..64).map(|t| (f32::from_bits(words[r * 128 + t]), words[r * 128 + 64 + t])).collect());
        }
        true
    }

    /// `topk_rows` over `n` rows of `vocab` logits at `logits` (the batch buffers' or the single-token step's).
    fn topk_rows_at(&mut self, logits: u64, n: usize, vocab: usize) -> bool {
        let nb = vocab.div_ceil(4096);
        if nb > 64 {
            return false;
        }
        let Some(buf) = self.top_buf.as_ref() else { return false };
        let (slices_v, slices_i, fin) = (buf.ptr, buf.ptr + (COLS_MAX * 64 * 64 * 4) as u64, buf.ptr + (COLS_MAX * 64 * 64 * 8) as u64);
        self.k("topk_slices", (n * nb) as u32, 256, &[Arg::Ptr(logits), Arg::U32(vocab as u32), Arg::U32(vocab as u32), Arg::U32(nb as u32), Arg::Ptr(slices_v), Arg::Ptr(slices_i)]);
        self.k("topk_merge", n as u32, 256, &[Arg::Ptr(slices_v), Arg::Ptr(slices_i), Arg::U32(nb as u32), Arg::Ptr(fin)]);
        let mut bytes = vec![0u8; n * 128 * 4];
        self.download(fin, &mut bytes);
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        for r in 0..n {
            self.top_out.push((0..64).map(|t| (f32::from_bits(words[r * 128 + t]), words[r * 128 + 64 + t])).collect());
        }
        true
    }

    /// `step` for a caller that needs only the 64 largest logits of the position (largest first, ties to the lower token), picked on the device: 2 KiB come back, not the 1 MiB vocabulary
    /// (`SHADOWZERO_TOPK_LOGITS=0`: not used).  None, with nothing run, when this session cannot (the MTP probe, no buffer): use `step`.
    pub fn step_top(&mut self, token: u32) -> Option<Vec<(f32, u32)>> {
        self.step_top_k(token, 64)
    }

    /// Like `step_top`, specifying the minimum exact top-k rank `need_k` for certified `HeadProxy`.
    pub fn step_top_k(&mut self, token: u32, need_k: usize) -> Option<Vec<(f32, u32)>> {
        if std::env::var("SHADOWZERO_TOPK_LOGITS").is_ok_and(|v| v == "0") || std::env::var("SHADOWZERO_TOPK_STEP").is_ok_and(|v| v == "0") || self.mtp_probe.is_some() || !self.top_ready() {
            return None;
        }
        self.ram_pressure_poll();
        self.top_out.clear();
        self.set_top_k(true, need_k);
        let _ = self.step_opt(token, true);
        self.set_top(false);
        let mut out = self.take_top();
        assert_eq!(out.len(), 1, "the top-64 of a step came back for {} rows", out.len());
        out.pop()
    }

    /// `step_batch_verify` for a caller that needs each row's 64 largest logits (a draw with top_k <= 64, or an argmax): the rows come back as (logit, token) pairs, largest first, ties to the
    /// lower token, from the device (`SHADOWZERO_TOPK_LOGITS=0`: not used).  None, with nothing run, when this pass cannot (not a batched verify pass, or no buffer): use `step_batch_verify`.
    pub fn step_batch_verify_top(&mut self, tokens: &[u32]) -> Option<Vec<Vec<(f32, u32)>>> {
        self.step_batch_verify_top_k(tokens, 64)
    }

    /// Like `step_batch_verify_top`, specifying the minimum exact top-k rank `need_k` for certified `HeadProxy`.
    pub fn step_batch_verify_top_k(&mut self, tokens: &[u32], need_k: usize) -> Option<Vec<Vec<(f32, u32)>>> {
        if std::env::var("SHADOWZERO_TOPK_LOGITS").is_ok_and(|v| v == "0") || !self.batches() || !(2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len()) || self.logits_last || !self.top_ready() {
            return None;
        }
        self.top_out.clear();
        self.set_top_k(true, need_k);
        let _ = self.step_batch_verify(tokens);
        self.set_top(false);
        let out = self.take_top();
        assert_eq!(out.len(), tokens.len(), "the top-64 of a verify pass came back for {} of {} rows", out.len(), tokens.len());
        Some(out)
    }

    /// Whether this stage can execute a tree verify pass (`step_batch_verify_tree*`) of `m` nodes.
    pub fn tree_verify_available(&self, m: usize) -> bool {
        let c = &self.m.cfg;
        self.batches()
            && self.tensor_prompt
            && (2..=MAX_VERIFY.min(self.batch_max)).contains(&m)
            && c.ssm_head_dim == 128
            && (c.ssm_v_heads == 3 * c.ssm_k_heads || c.ssm_v_heads == 2 * c.ssm_k_heads)
            && (self.fuse & 4) == 0
            && att_f32_on()
            && !sel_cpu_on()
            && !std::env::var("SHADOWZERO_PLE_BATCH").is_ok_and(|v| v == "0")
    }

    /// Tree verify pass returning top-K per row when `top_available(tokens.len())`.
    pub fn step_batch_verify_tree_top_k(&mut self, tokens: &[u32], tree: VerifyTree, need_k: usize) -> Option<Vec<Vec<(f32, u32)>>> {
        if std::env::var("SHADOWZERO_TOPK_LOGITS").is_ok_and(|v| v == "0")
            || !self.tree_verify_available(tokens.len())
            || !(2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len())
            || self.logits_last
            || !self.top_ready()
        {
            return None;
        }
        self.top_out.clear();
        self.set_top_k(true, need_k);
        let _ = self.step_batch_verify_tree(tokens, tree);
        self.set_top(false);
        let out = self.take_top();
        assert_eq!(out.len(), tokens.len(), "the top-64 of a tree verify pass came back for {} of {} rows", out.len(), tokens.len());
        Some(out)
    }

    /// Tree verify pass (`2..=MAX_VERIFY` nodes) without mutating persistent DeltaNet, PLE, or indexer block caches.
    /// Must always be followed by `rollback_tree` to compact kept rows and advance recurrent state.
    pub fn step_batch_verify_tree(&mut self, tokens: &[u32], tree: VerifyTree) -> Vec<Vec<f32>> {
        assert_eq!(tokens.len(), tree.len, "tree length mismatch: {} tokens for {} nodes", tokens.len(), tree.len);
        assert!(tree.is_root_fork(), "unsupported verify tree topology");
        let p0 = self.tokens.len();
        let keep = self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len());
        self.replay.on.set(keep);
        if let Some(p) = self.peer.as_mut() {
            p.replay.on.set(keep);
        }
        self.verify_tree = Some(tree);
        let (t0, w0) = (std::time::Instant::now(), self.waits);
        let (n0, ns0) = {
            use std::sync::atomic::Ordering::Relaxed;
            (crate::kernels::LAUNCHES.0.load(Relaxed), crate::kernels::LAUNCHES.1.load(Relaxed))
        };
        let out = self.step_batch(tokens);
        self.verify_tree = None;
        {
            use std::sync::atomic::Ordering::Relaxed;
            let v = &mut self.verify_stats;
            v[0] += 1.0;
            v[1] += tokens.len() as f64;
            v[2] += t0.elapsed().as_secs_f64();
            v[3] += self.waits[0] - w0[0];
            v[4] += self.waits[2] - w0[2];
            v[5] += (crate::kernels::LAUNCHES.1.load(Relaxed) - ns0) as f64 * 1e-9;
            v[6] += (crate::kernels::LAUNCHES.0.load(Relaxed) - n0) as f64;
        }
        self.replay.on.set(false);
        self.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        if let Some(p) = self.peer.as_mut() {
            p.replay.on.set(false);
            p.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        }
        out
    }

    /// `step_batch` for a speculative verify pass (2..=MAX_VERIFY tokens): it also keeps what `rollback` needs to
    /// keep a prefix of them without reading it again.
    pub fn step_batch_verify(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let p0 = self.tokens.len();
        let keep = self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len());
        self.replay.on.set(keep);
        if let Some(p) = self.peer.as_mut() {
            p.replay.on.set(keep);
        }
        let (t0, w0) = (std::time::Instant::now(), self.waits);
        let (n0, ns0) = {
            use std::sync::atomic::Ordering::Relaxed;
            (crate::kernels::LAUNCHES.0.load(Relaxed), crate::kernels::LAUNCHES.1.load(Relaxed))
        };
        let out = self.step_batch(tokens);
        {
            use std::sync::atomic::Ordering::Relaxed;
            let v = &mut self.verify_stats;
            v[0] += 1.0;
            v[1] += tokens.len() as f64;
            v[2] += t0.elapsed().as_secs_f64();
            v[3] += self.waits[0] - w0[0];
            v[4] += self.waits[2] - w0[2];
            v[5] += (crate::kernels::LAUNCHES.1.load(Relaxed) - ns0) as f64 * 1e-9;
            v[6] += (crate::kernels::LAUNCHES.0.load(Relaxed) - n0) as f64;
        }
        self.replay.on.set(false);
        self.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        if let Some(p) = self.peer.as_mut() {
            p.replay.on.set(false);
            p.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        }
        out
    }

    /// Back to `snap` (taken just before the last `step_batch_verify`) plus the first tokens of that pass (`kept`):
    /// the recurrent states restored and only their updates for those tokens redone, from what the pass kept (the KV
    /// of those positions, the drafter cells and the final residuals are still the ones the pass wrote).  Without
    /// such a pass, restore and read the tokens again.
    /// The engine's word on a verify pass of `m` positions (the anchor and m - 1 drafts) of which `keep` were kept: the
    /// marginal commitment probability of each draft position (`--accept-moe`).
    pub fn note_verify(&mut self, keep: usize, m: usize) {
        if let Some(sb) = self.spec_bytes.as_mut() {
            sb.passes += 1;
            sb.rows += m as u64;
            sb.kept += keep as u64;
            for j in 0..8 {
                let rejected = j >= keep;
                for f in 0..2 {
                    sb.tot[j][f] += sb.pass[j][f];
                    if rejected {
                        sb.waste[j] += sb.pass[j][f];
                    }
                }
                for d in 0..3 {
                    sb.cf[d][0] += sb.cf_pass[d][j];
                    if rejected {
                        sb.cf[d][1] += sb.cf_pass[d][j];
                    }
                }
            }
            sb.pass = Default::default();
            sb.cf_pass = Default::default();
            if sb.passes % 100 == 0 {
                eprintln!("{}", sb.report());
            }
        }
        if self.commit.len() < m {
            self.commit.resize(m, (0, 0));
        }
        for j in 1..m {
            self.commit[j].1 += 1;
            if keep > j {
                self.commit[j].0 += 1;
            }
        }
    }

    /// AcceptMoE's marginal probability that draft position j (1-based) reaches the output: the observed rate, with a
    /// prior (0.75, 0.56, 0.47, ... what the first runs measured) worth 8 passes.
    fn commit_prob(&self, j: usize) -> f64 {
        const PRIOR: [f64; 7] = [0.75, 0.56, 0.47, 0.39, 0.32, 0.27, 0.22];
        let p = PRIOR[(j - 1).min(PRIOR.len() - 1)];
        let (c, n) = self.commit.get(j).copied().unwrap_or((0, 0));
        (c as f64 + 8.0 * p) / (n as f64 + 8.0)
    }

    /// `--accept-moe` for one MoE layer of a verify pass: tops[0] (the anchor) stays natural; positions 1.. are re-routed
    /// through the block's eligible expert set.
    fn accept_route(&mut self, l: usize, logits: &[Vec<f32>], tops: &mut [Vec<(usize, f64)>]) {
        let k = self.m.cfg.n_expert_used;
        let m = tops.len();
        let nat: Vec<Vec<(usize, f64)>> = tops.to_vec();
        // commitment-weighted demand (a chain: one node a position, so the width discount is 1)
        let mut u: HashMap<usize, f64> = HashMap::new();
        for (j, top) in nat.iter().enumerate() {
            let alpha = if j == 0 { 1.0 } else { self.commit_prob(j + self.row_shift).powf(self.accept_beta) };
            for &(e, w) in top {
                *u.entry(e).or_insert(0.0) += alpha * w;
            }
        }
        let anchor: Vec<usize> = nat[0].iter().map(|&(e, _)| e).collect();
        let mut rest: Vec<(usize, f64)> = u.iter().filter(|(e, _)| !anchor.contains(e)).map(|(&e, &v)| (e, v)).collect();
        rest.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        let z: f64 = rest.iter().map(|r| r.1).sum();
        let n_er = if z > 0.0 {
            let h: f64 = -rest.iter().map(|r| r.1 / z).filter(|&q| q > 0.0).map(|q| q * q.ln()).sum::<f64>();
            (self.accept_scale * h.exp()).ceil() as usize
        } else {
            0
        };
        let mut set: Vec<usize> = anchor.clone();
        set.extend(rest.iter().take(n_er.max(k.saturating_sub(set.len()))).map(|r| r.0));
        // residency-aware pruning: non-resident members, lowest demand first, within the rerouting budget
        let votes = |e: usize| nat.iter().filter(|t| t.iter().any(|&(x, _)| x == e)).count();
        let displaced: usize = (self.accept_budget * u.keys().filter(|e| !set.contains(e)).map(|&e| votes(e)).sum::<usize>() as f64).ceil() as usize;
        let mut cand: Vec<usize> = set.iter().copied().filter(|e| !self.cache.map.contains_key(&(l, *e))).collect();
        cand.sort_by(|a, b| u.get(a).unwrap_or(&0.0).partial_cmp(u.get(b).unwrap_or(&0.0)).unwrap().then(a.cmp(b)));
        let (mut spent, mut removed) = (0usize, vec![]);
        for e in cand {
            let v = votes(e);
            if spent + v > displaced || set.len() - removed.len() <= k {
                break;
            }
            spent += v;
            removed.push(e);
        }
        set.retain(|e| !removed.contains(e));
        let mut masked = vec![f32::NEG_INFINITY; logits[0].len()];
        for j in 1..m {
            for v in masked.iter_mut() {
                *v = f32::NEG_INFINITY;
            }
            for &e in &set {
                masked[e] = logits[j][e];
            }
            let before = tops[j].len();
            tops[j] = route(&masked, k);
            let _ = before;
        }
        self.tail_skipped += removed.len() as u64;
    }

    pub fn rollback(&mut self, snap: &Snapshot<'c>, kept: &[u32]) -> Result<(), String> {
        if !self.rollback_replay(snap, kept)? {
            self.prefill_batch(kept);
        }
        Ok(())
    }

    /// The part of `rollback` that needs nothing from other stages: back to `snap`, then this session's layers' recurrent states advanced over the first
    /// `kept` tokens of the last verify pass from what that pass recorded.  `Ok(false)`: the pass did not record them (the kept tokens are not a prefix of
    /// it, or it was not a verify pass), so the session is at `snap` and the caller reads `kept` again (through every stage, for a session with a layer range).
    pub fn rollback_replay(&mut self, snap: &Snapshot<'c>, kept: &[u32]) -> Result<bool, String> {
        self.rollback_replay_inner(snap, kept, true)
    }

    /// `rollback_replay` of this stage only (a pair's stage on its own thread): the second stage's rollback is its own call.
    pub fn rollback_replay_local(&mut self, snap: &Snapshot<'c>, kept: &[u32]) -> Result<bool, String> {
        self.rollback_replay_inner(snap, kept, false)
    }

    /// Compacts accepted non-contiguous tree rows (`kept_rows` strictly increasing, starting at `0`), restores `snap`,
    /// replays DeltaNet/PLE recurrences, pools newly completed indexer blocks, and updates DFlash context K/V.
    pub fn rollback_tree(&mut self, snap: &Snapshot<'c>, kept_rows: &[usize], kept_toks: &[u32]) -> Result<(), String> {
        if !self.rollback_replay_tree_inner(snap, kept_rows, kept_toks, true)? {
            self.prefill_batch(kept_toks);
        }
        Ok(())
    }

    /// Stage-local counterpart of `rollback_tree` for 2-GPU `SlotHandle` deferred rollback.
    pub fn rollback_replay_tree_local(&mut self, snap: &Snapshot<'c>, kept_rows: &[usize], kept_toks: &[u32]) -> Result<bool, String> {
        self.rollback_replay_tree_inner(snap, kept_rows, kept_toks, false)
    }

    fn rollback_replay_tree_inner(&mut self, snap: &Snapshot<'c>, kept_rows: &[usize], kept_toks: &[u32], with_peer: bool) -> Result<bool, String> {
        let pass = self.replay.pass.take();
        let df_ok = self.replay.df_ok.replace(false);
        let p0 = snap.tokens.len();
        let valid_rows = !kept_rows.is_empty()
            && kept_rows.len() == kept_toks.len()
            && kept_rows[0] == 0
            && kept_rows.windows(2).all(|w| w[0] < w[1]);
        let fits = valid_rows
            && pass.as_ref().is_some_and(|(rp0, toks)| {
                *rp0 == p0
                    && self.tokens.len() == p0 + toks.len()
                    && kept_rows.iter().enumerate().all(|(i, &r)| r < toks.len() && toks[r] == kept_toks[i])
            });
        if !fits {
            self.restore_local(snap)?;
            if with_peer {
                if let (Some(p), Some(ps)) = (self.peer.as_mut(), snap.peer.as_ref()) {
                    let _ = p.rollback_replay_tree_inner(ps, kept_rows, kept_toks, true)?;
                }
            }
            return Ok(false);
        }
        let keep = kept_rows.len();
        let c = &self.m.cfg;
        let (kd, vh) = (c.ssm_k_heads * c.ssm_head_dim, c.ssm_v_heads);
        let chd = 2 * kd + vh * c.ssm_head_dim;
        let ch = c.hidden * c.streams;
        let id = c.idx_dim;
        let needs_compact = kept_rows.iter().enumerate().any(|(i, &r)| i != r);
        if needs_compact {
            let src_packed: u32 = kept_rows.iter().enumerate().fold(0u32, |acc, (k, &r)| acc | (((r as u32) & 0xf) << (4 * k)));
            let k_words = self.k_row_bytes / 4;
            let v_words = self.v_row_bytes / 4;
            for &step in &self.schedule {
                let (l, slot) = (step.phys, step.slot);
                if let Some(at) = self.attn[slot].as_ref() {
                    let k_off = (p0 * self.k_row_bytes) as u64;
                    let v_off = (p0 * self.v_row_bytes) as u64;
                    let raw_off = (p0 * id * 4) as u64;
                    self.k1("compact_rows_u32", k_words, &[Arg::Ptr(at.k.ptr + k_off), Arg::U32(k_words as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                    self.k1("compact_rows_u32", v_words, &[Arg::Ptr(at.v.ptr + v_off), Arg::U32(v_words as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                    self.k1("compact_rows_u32", id, &[Arg::Ptr(at.raw.ptr + raw_off), Arg::U32(id as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                } else {
                    let qkv = self.replay.qkv.ptr + (slot * MAX_VERIFY * chd * 4) as u64;
                    let ba = self.replay.ba.ptr + (slot * MAX_VERIFY * 2 * vh * 4) as u64;
                    self.k1("compact_rows_u32", chd, &[Arg::Ptr(qkv), Arg::U32(chd as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                    self.k1("compact_rows_u32", vh, &[Arg::Ptr(ba), Arg::U32(vh as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                    self.k1("compact_rows_u32", vh, &[Arg::Ptr(ba + (MAX_VERIFY * vh * 4) as u64), Arg::U32(vh as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                }
                if l == c.ple_layer {
                    self.k1("compact_rows_u32", ch, &[Arg::Ptr(self.replay.ple.ptr), Arg::U32(ch as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                }
            }
            if df_ok {
                if let Some(df) = self.dflash.as_ref() {
        let nfeat = crate::dflash::df_nfeat();
                    self.k1("compact_rows_u32", nfeat, &[Arg::Ptr(df.bufs.feat.ptr), Arg::U32(nfeat as u32), Arg::U32(src_packed), Arg::U32(keep as u32)]);
                }
            }
        }
        self.restore_local(snap)?;
        let peer_fits = match (with_peer, self.peer.as_mut(), snap.peer.as_ref()) {
            (false, _, _) => None,
            (true, Some(p), Some(ps)) => Some(p.rollback_replay_tree_inner(ps, kept_rows, kept_toks, true)?),
            (true, None, None) => None,
            _ => return Err("rollback_tree: the snapshot and the session do not both have a second stage".into()),
        };
        if peer_fits.is_some_and(|pf| !pf) {
            return Err("rollback_tree: the two stages disagree whether the tree verify pass recorded the kept tokens".into());
        }
        let fast_replay = self.tensor_prompt && replay_fast_on()
            && c.ssm_head_dim == 128 && (vh == 3 * c.ssm_k_heads || vh == 2 * c.ssm_k_heads) && self.bb.x.bytes >= keep * chd * 4
            && !std::env::var("SHADOWZERO_DELTA_F32").is_ok_and(|v| v == "0")
            && !std::env::var("SHADOWZERO_DELTA_F4").is_ok_and(|v| v == "0")
            && !std::env::var("SHADOWZERO_DELTA_KH").is_ok_and(|v| v == "0");
        if fast_replay {
            let graphs = self.graphs_on && verify_graphs()
                && self.trace.is_none() && self.stop_after.is_none() && self.prof.is_none();
            if graphs {
                if self.replay_graphs.len() > 64 {
                    self.replay_graphs.clear();
                }
                let key = (keep, self.bb.x.ptr.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ self.bb_sig);
                if !self.replay_graphs.contains_key(&key) {
                    self.gstream.begin_capture().unwrap();
                    self.capturing.set(true);
                    self.emit_fast_replay(keep);
                    self.capturing.set(false);
                    let g = self.gstream.end_capture().unwrap_or_else(|e| panic!("replay graph capture x {keep}: {e}"));
                    self.replay_graphs.insert(key, g);
                }
                if let Err(e) = self.replay_graphs[&key].launch(&self.gstream) {
                    panic!("replay graph (m_keep {keep}): {e}");
                }
            } else {
                self.emit_fast_replay(keep);
            }
        } else {
            for &step in &self.schedule {
                let (l, slot) = (step.phys, step.slot);
                if l == c.ple_layer {
                    let p = format!("blk.{l}");
                    for j in 0..keep {
                        self.k1("ple_conv_step", ch, &[
                            Arg::Ptr(self.replay.ple.ptr + (j * ch * 4) as u64), Arg::Ptr(self.ple_state.ptr),
                            Arg::Ptr(self.sv(&format!("{p}.ple_conv1d.weight"))), Arg::Ptr(self.b.gv.ptr),
                            Arg::U32(ch as u32), Arg::U32(c.ple_conv_k as u32), Arg::U32(c.ple_ngram as u32),
                        ]);
                    }
                }
                if c.is_attention(l) {
                    continue;
                }
                let qkv = self.replay.qkv.ptr + (slot * MAX_VERIFY * chd * 4) as u64;
                let ba = self.replay.ba.ptr + (slot * MAX_VERIFY * 2 * vh * 4) as u64;
                for j in 0..keep {
                    self.delta_mid(l, slot, qkv + (j * chd * 4) as u64, self.b.z.ptr, ba + (j * vh * 4) as u64,
                                   ba + ((MAX_VERIFY + j) * vh * 4) as u64, self.b.o.ptr);
                }
            }
        }
        let (rd, th, eps) = (c.rope_dims as u32, c.rope_theta as f32, c.eps);
        for &step in &self.schedule {
            let (l, slot) = (step.phys, step.slot);
            if !c.is_attention(l) {
                continue;
            }
            let ratio = c.compress[l].max(1);
            let target_nb = (p0 + keep) / ratio;
            let done = self.attn[slot].as_ref().unwrap().nblocks;
            if target_nb > done {
                let p = format!("blk.{l}");
                let at = self.attn[slot].as_ref().unwrap();
                self.k("pool_blocks", (target_nb - done) as u32, 128, &[
                    Arg::Ptr(at.raw.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(self.sv(&format!("{p}.indexer.k_norm.weight"))),
                    Arg::U32(done as u32), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th),
                ]);
                self.attn[slot].as_mut().unwrap().nblocks = target_nb;
            }
        }
        self.tokens.extend_from_slice(kept_toks);
        if self.dflash.is_some() && df_ok {
            self.dflash_observe(keep, p0);
        }
        if let Some(mt) = self.mtp.as_mut() {
            let last = mt.bufs.last_r.ptr;
            mt.pending = true;
            self.k1("copy", ch, &[Arg::Ptr(last), Arg::Ptr(row(&self.bb.r, ch, *kept_rows.last().unwrap())), Arg::U32(ch as u32)]);
        }
        Ok(true)
    }

    fn rollback_replay_inner(&mut self, snap: &Snapshot<'c>, kept: &[u32], with_peer: bool) -> Result<bool, String> {
        let pass = self.replay.pass.take();
        let fits = pass.as_ref().is_some_and(|(p0, toks)| {
            *p0 == snap.tokens.len() && !kept.is_empty() && kept.len() <= toks.len() && toks[..kept.len()] == *kept
                && self.tokens.len() == p0 + toks.len()
        });
        self.restore_local(snap)?;
        let peer_fits = match (with_peer, self.peer.as_mut(), snap.peer.as_ref()) {
            (false, _, _) => None,
            (true, Some(p), Some(ps)) => Some(p.rollback_replay(ps, kept)?),
            (true, None, None) => None,
            _ => return Err("rollback: the snapshot and the session do not both have a second stage".into()),
        };
        if peer_fits.is_some_and(|pf| pf != fits) {
            return Err("rollback: the two stages disagree whether the verify pass recorded the kept tokens".into());
        }
        if !fits {
            return Ok(false);
        }
        let c = &self.m.cfg;
        let (kd, vh) = (c.ssm_k_heads * c.ssm_head_dim, c.ssm_v_heads);
        let chd = 2 * kd + vh * c.ssm_head_dim;
        let ch = c.hidden * c.streams;
        let m_keep = kept.len();
        let fast_replay = self.tensor_prompt && replay_fast_on()
            && c.ssm_head_dim == 128 && (vh == 3 * c.ssm_k_heads || vh == 2 * c.ssm_k_heads) && self.bb.x.bytes >= m_keep * chd * 4
            && !std::env::var("SHADOWZERO_DELTA_F32").is_ok_and(|v| v == "0")
            && !std::env::var("SHADOWZERO_DELTA_F4").is_ok_and(|v| v == "0")
            && !std::env::var("SHADOWZERO_DELTA_KH").is_ok_and(|v| v == "0");
        if fast_replay {
            let graphs = self.graphs_on && verify_graphs()
                && self.trace.is_none() && self.stop_after.is_none() && self.prof.is_none();
            if graphs {
                if self.replay_graphs.len() > 64 {
                    self.replay_graphs.clear();
                }
                let key = (m_keep, self.bb.x.ptr.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ self.bb_sig);
                if !self.replay_graphs.contains_key(&key) {
                    self.gstream.begin_capture().unwrap();
                    self.capturing.set(true);
                    self.emit_fast_replay(m_keep);
                    self.capturing.set(false);
                    let g = self.gstream.end_capture().unwrap_or_else(|e| panic!("replay graph capture x {m_keep}: {e}"));
                    self.replay_graphs.insert(key, g);
                }
                if let Err(e) = self.replay_graphs[&key].launch(&self.gstream) {
                    panic!("replay graph (m_keep {m_keep}): {e}");
                }
            } else {
                self.emit_fast_replay(m_keep);
            }
        } else {
            for &step in &self.schedule {
                let (l, slot) = (step.phys, step.slot);
                if l == c.ple_layer {
                    let p = format!("blk.{l}");
                    for j in 0..kept.len() {
                        self.k1("ple_conv_step", ch, &[Arg::Ptr(self.replay.ple.ptr + (j * ch * 4) as u64), Arg::Ptr(self.ple_state.ptr),
                                                      Arg::Ptr(self.sv(&format!("{p}.ple_conv1d.weight"))), Arg::Ptr(self.b.gv.ptr),
                                                      Arg::U32(ch as u32), Arg::U32(c.ple_conv_k as u32), Arg::U32(c.ple_ngram as u32)]);
                    }
                }
                if c.is_attention(l) {
                    continue;
                }
                let qkv = self.replay.qkv.ptr + (slot * MAX_VERIFY * chd * 4) as u64;
                let ba = self.replay.ba.ptr + (slot * MAX_VERIFY * 2 * vh * 4) as u64;
                for j in 0..kept.len() {
                    self.delta_mid(l, slot, qkv + (j * chd * 4) as u64, self.b.z.ptr, ba + (j * vh * 4) as u64,
                                   ba + ((MAX_VERIFY + j) * vh * 4) as u64, self.b.o.ptr);
                }
            }
        }
        self.tokens.extend_from_slice(kept);
        if let Some(mt) = self.mtp.as_mut() {
            let last = mt.bufs.last_r.ptr;
            mt.pending = true;
            self.k1("copy", ch, &[Arg::Ptr(last), Arg::Ptr(row(&self.bb.r, ch, kept.len() - 1)), Arg::U32(ch as u32)]);
        }
        Ok(true)
    }

    /// Batched state-only replay across this stage's layers (`m_keep <= MAX_VERIFY`): updates PLE conv history via
    /// `ple_state_update` and DeltaNet recurrent/conv states via `conv_silu_steps_kv_f` -> K-only `l2norm_qk_rows_f` ->
    /// `delta_replay128_kh2` without computing unused `q`, `S·q`, `o`, or gated RMSNorm.
    fn emit_fast_replay(&self, m_keep: usize) {
        let c = &self.m.cfg;
        let (kh, vh, d) = (c.ssm_k_heads, c.ssm_v_heads, c.ssm_head_dim);
        let kd = kh * d;
        let chd = 2 * kd + vh * d;
        let ch = c.hidden * c.streams;
        for &step in &self.schedule {
            let (l, slot) = (step.phys, step.slot);
            if l == c.ple_layer {
                let hist = c.ple_conv_k.saturating_sub(1) * c.ple_ngram;
                if hist > 0 {
                    self.k1("ple_state_update", ch, &[
                        Arg::Ptr(self.replay.ple.ptr),
                        Arg::Ptr(self.ple_state.ptr),
                        Arg::U32(ch as u32),
                        Arg::U32(hist as u32),
                        Arg::U32(m_keep as u32),
                    ]);
                }
            }
            if c.is_attention(l) {
                continue;
            }
            let p = format!("blk.{l}");
            let (s, conv) = self.delta[slot].as_ref().unwrap();
            let qkv = self.replay.qkv.ptr + (slot * MAX_VERIFY * chd * 4) as u64;
            let ba = self.replay.ba.ptr + (slot * MAX_VERIFY * 2 * vh * 4) as u64;
            let beta = ba;
            let alpha = ba + (MAX_VERIFY * vh * 4) as u64;
            self.k1("conv_silu_steps_kv_f", chd, &[
                Arg::Ptr(qkv),
                Arg::Ptr(conv.ptr),
                Arg::Ptr(self.sv(&format!("{p}.ssm_conv1d.weight"))),
                Arg::Ptr(self.bb.x.ptr),
                Arg::U32(chd as u32),
                Arg::U32(kd as u32),
                Arg::U32(c.conv_k as u32),
                Arg::U32(m_keep as u32),
            ]);
            self.k2("l2norm_qk_rows_f", kh as u32, m_keep as u32, 128, &[
                Arg::Ptr(self.bb.x.ptr + (kd * 4) as u64),
                Arg::U32(kh as u32),
                Arg::U32(d as u32),
                Arg::F32(1.0),
                Arg::U32(chd as u32),
            ]);
            // the `_j2` twin stages 2 value heads per key head (Qwen4-35B-A3B); the family's 3x replay is untouched.
            let replay_kname = if vh == 2 * kh { "delta_replay128_kh2_j2" } else { "delta_replay128_kh2" };
            self.k(replay_kname, (kh * 8) as u32, 64, &[
                Arg::Ptr(self.bb.x.ptr + (kd * 4) as u64),
                Arg::Ptr(self.bb.x.ptr + (2 * kd * 4) as u64),
                Arg::U32(chd as u32),
                Arg::Ptr(beta),
                Arg::Ptr(alpha),
                Arg::U32(vh as u32),
                Arg::Ptr(self.sv(&format!("{p}.ssm_a"))),
                Arg::Ptr(self.sv(&format!("{p}.ssm_dt.bias"))),
                Arg::Ptr(s.ptr),
                Arg::U32(kh as u32),
                Arg::U32(m_keep as u32),
            ]);
        }
    }

    /// `step_batch_verify` through this session's layers (`step_batch_stage`): the pass also records what `rollback_replay` needs.
    pub fn step_batch_verify_stage(&mut self, tokens: &[u32], input: Option<&[f32]>) -> StageOut {
        let p0 = self.tokens.len();
        let keep = self.batches() && (2..=MAX_VERIFY.min(self.batch_max)).contains(&tokens.len());
        self.replay.on.set(keep);
        let out = self.step_batch_stage(tokens, input);
        self.replay.on.set(false);
        self.replay.pass = keep.then(|| (p0, tokens.to_vec()));
        out
    }

    pub fn step_batch_opt(&mut self, tokens: &[u32], with_logits: bool) -> Vec<Vec<f32>> {
        if self.batches() && self.peer.is_some() && self.all_layers_resident() && hop_pinned()
            && !std::env::var("SHADOWZERO_PAIR_PIPE").is_ok_and(|v| v == "0")
        {
            let (p_rows, p_bmax, p_rparts_len) = {
                let p = self.peer.as_ref().unwrap();
                (p.rows, p.batch_max, p.rparts.len())
            };
            let chunk_sz = self.batch_max.min(p_rows);
            if tokens.len() > chunk_sz && chunk_sz > MAX_VERIFY && self.peer.as_mut().unwrap().hop_ensure() {
                let ch = self.m.cfg.hidden * self.m.cfg.streams;
                let (subs, _) = prompt_subchunks(tokens.len(), chunk_sz);
                let rem_m = tokens.len() - subs[0].1;
                let mid = subs.len() / 2;
                let use_single_pass = !std::env::var("SHADOWZERO_PAIR_SINGLE_PASS").is_ok_and(|v| v == "0")
                    && subs.len() >= 2
                    && subs.len() <= 4
                    && chunk_sz == p_rows
                    && p_rparts_len >= subs.len()
                    && tokens.len() <= p_bmax
                    && subs.iter().all(|&(_, l)| l <= p_rows)
                    && !self.peer.as_ref().unwrap().pipeline_ok(tokens.len());
                let use_two_halves = !use_single_pass
                    && subs.len() >= 4
                    && mid >= 2
                    && chunk_sz == p_rows
                    && p_rparts_len >= subs.len()
                    && subs[1..].iter().all(|&(_, l)| l == p_rows)
                    && {
                        let split_tok = subs[mid].0;
                        let half_b = tokens.len() - split_tok;
                        let p = self.peer.as_ref().unwrap();
                        split_tok > p_rows
                            && half_b > p_rows
                            && split_tok <= p_bmax
                            && half_b <= p_bmax
                            && !p.pipeline_ok(split_tok)
                            && !p.pipeline_ok(half_b)
                    };
                let use_rparts_pass = !use_single_pass
                    && !use_two_halves
                    && subs.len() >= 2
                    && chunk_sz == p_rows
                    && !self.peer.as_ref().unwrap().rparts.is_empty()
                    && rem_m >= p_rows
                    && rem_m <= p_bmax
                    && rem_m.is_multiple_of(p_rows)
                    && subs.len() - 1 <= p_rparts_len
                    && !self.peer.as_ref().unwrap().pipeline_ok(rem_m);
                self.defer_peer = true;
                self.ple_tickets.clear();
                let ple_async_prompt = !std::env::var("SHADOWZERO_PLE_PROMPT_ASYNC").is_ok_and(|v| v == "0");
                // the tickets go to the session that runs the PLE layer, one per sub-chunk *that session* actually runs:
                // enqueued per the pair path's own `chunk_sz` chunks they misaligned with the exec session's split (made at
                // 9072-9073 per its own rows) whenever `chunk_sz` differed from those rows, and the exec's last sub-chunks
                // found the queue drained and read their rows inline on the main thread (STATUS 283's probe: seq5 waited
                // 0 ms, then read 1,380 ms on main; STATUS 285)
                if ple_async_prompt && (self.layers.0..self.layers.1).contains(&self.m.cfg.ple_layer) {
                    let c = &self.m.cfg;
                    let p0_base = self.tokens.len();
                    let hist = {
                        let mut h = self.tokens.clone();
                        h.extend_from_slice(tokens);
                        h
                    };
                    // every sub-chunk main's own `batch` calls will run, in the order those calls come: each pair mode runs
                    // all the pair sub-chunks on main (the halves mode's first ones before the pipe, the generic mode's last
                    // one too), each in its own call, and every call splits again per main's own rows (the test at 9072)
                    let align = !std::env::var("SHADOWZERO_PLE_ALIGN").is_ok_and(|v| v == "0");
                    let (rows, rparts_len) = (self.rows, self.rparts.len());
                    let mut chunks: Vec<(usize, usize)> = Vec::new();
                    for &(s_cur, ms_cur) in &subs {
                        if align && ms_cur > rows && rparts_len > 0 && !self.pipeline_ok(ms_cur) {
                            chunks.extend(prompt_subchunks(ms_cur, rows).0.iter().map(|&(s0, l)| (s_cur + s0, l)));
                        } else {
                            chunks.push((s_cur, ms_cur));
                        }
                    }
                    for (s0, ms) in chunks {
                        let rows: Vec<i64> = (0..ms)
                            .flat_map(|j| shadowzero_model::forward::ple_rows(c, &hist[..p0_base + s0 + j + 1]))
                            .collect();
                        self.ple_tickets.push_back(self.m.ple_prefetch_enqueue(rows));
                    }
                }
                // when the PLE layer is the peer's, its own `batch` enqueues per its own sub-chunks at the fallback
                // (9089-9102): the same split its join pops against, aligned by construction - leave its queue empty for that
                if use_single_pass {
                    let pad_a = (p_rows - subs[0].1) % p_rows;
                    let mut last_feat_ok = false;
                    for (idx, &(s_cur, ms_cur)) in subs.iter().enumerate() {
                        let is_last = idx + 1 == subs.len();
                        self.df_feat_ok = is_last;
                        let _ = self.batch(&tokens[s_cur..s_cur + ms_cur], false);
                        let src = self.hop_src.take().expect("stage 0 queued hop_src");
                        let p = self.peer.as_mut().unwrap();
                        let slot = s_cur + pad_a;
                        let part_ptr = p.rparts[slot / p_rows].ptr;
                        let off_rows = slot % p_rows;
                        let f_rows = if is_last { ms_cur.min(crate::dflash::DF_ROWS) } else { 0 };
                        let ok = p.hop_pull_on(&src, &|j| part_ptr + ((j + off_rows) * ch * 4) as u64, f_rows, true);
                        if is_last {
                            last_feat_ok = ok;
                        }
                        self.stage_at.set(0);
                    }
                    self.defer_peer = false;
                    self.df_feat_ok = true;
                    let p = self.peer.as_mut().unwrap();
                    p.hop.as_ref().unwrap().sync_up();
                    p.hop_pulled = true;
                    p.stage_at.set(0);
                    p.df_feat_ok = last_feat_ok;
                    p.logits_last = self.logits_last;
                    let out = p.batch(tokens, with_logits);
                    p.logits_last = false;
                    return out;
                }
                if use_two_halves {
                    let split_tok = subs[mid].0;
                    let pad_a = (p_rows - subs[0].1) % p_rows;
                    for (idx, &(s_cur, ms_cur)) in subs[..mid].iter().enumerate() {
                        self.df_feat_ok = false;
                        let _ = self.batch(&tokens[s_cur..s_cur + ms_cur], false);
                        let src = self.hop_src.take().expect("stage 0 queued hop_src");
                        let p = self.peer.as_mut().unwrap();
                        let part_ptr = p.rparts[idx].ptr;
                        let off_rows = if idx == 0 { pad_a } else { 0 };
                        let _ = p.hop_pull_on(&src, &|j| part_ptr + ((j + off_rows) * ch * 4) as u64, 0, true);
                        self.stage_at.set(0);
                    }
                    {
                        let p = self.peer.as_mut().unwrap();
                        p.hop.as_ref().unwrap().sync_up();
                        p.hop_pulled = true;
                    }
                    let mut peer = self.peer.take().unwrap();
                    let mut hop = peer.hop.take().unwrap();
                    let p_ctx = peer.ctx;
                    let p_feat = peer.dflash.as_ref().map(|d| d.bufs.feat.ptr);
                    let p_feat_w = Self::taps_below(peer.layers.0) * crate::dflash::df_hidden() * 4;
                    let p_part_ptrs: Vec<u64> = peer.rparts.iter().map(|r| r.ptr).collect();
                    peer.logits_last = false;
                    peer.df_feat_ok = false;
                    let row_b = ch * 4;
                    let mut last_feat_ok = false;
                    self.in_scoped_pipe = true;
                    std::thread::scope(|sc| {
                        let p_wrap = SendMut(&mut peer);
                        let h1 = sc.spawn(move || {
                            let p_wrap = p_wrap;
                            let p = p_wrap.0;
                            let _ = p.batch(&tokens[..split_tok], false);
                            p.ctx.bind().unwrap();
                            let _ = unsafe { (p.ctx.api.cuStreamQuery)(std::ptr::null_mut()) };
                        });
                        let (s_mid, ms_mid) = subs[mid];
                        self.df_feat_ok = subs.len() == mid + 1;
                        let _ = self.batch(&tokens[s_mid..s_mid + ms_mid], false);
                        for idx in mid..subs.len() {
                            let (_s_cur, ms_cur) = subs[idx];
                            let is_last = idx + 1 == subs.len();
                            let src = self.hop_src.take().expect("stage 0 queued hop_src");
                            let part_ptr = p_part_ptrs[idx];
                            let f_rows = if is_last { ms_cur.min(crate::dflash::DF_ROWS) } else { 0 };
                            let ok = hop.pull(p_ctx, row_b, p_feat, p_feat_w, &src, &|j| part_ptr + (j * row_b) as u64, f_rows, true);
                            if is_last {
                                last_feat_ok = ok;
                            }
                            self.stage_at.set(0);
                            if !is_last {
                                let (s_nx, ms_nx) = subs[idx + 1];
                                self.df_feat_ok = idx + 2 == subs.len();
                                let _ = self.batch(&tokens[s_nx..s_nx + ms_nx], false);
                            }
                        }
                        h1.join().unwrap();
                    });
                    self.in_scoped_pipe = false;
                    self.defer_peer = false;
                    self.df_feat_ok = true;
                    hop.sync_up();
                    peer.hop = Some(hop);
                    peer.ctx.synchronize().unwrap();
                    peer.stage_at.set(0);
                    peer.rparts.rotate_left(mid);
                    peer.hop_pulled = true;
                    peer.df_feat_ok = last_feat_ok;
                    peer.logits_last = self.logits_last;
                    let mut part = peer.batch(&tokens[split_tok..], with_logits);
                    peer.rparts.rotate_right(mid);
                    peer.logits_last = false;
                    self.peer = Some(peer);
                    let mut out = Vec::new();
                    if with_logits {
                        out.extend(std::iter::repeat_n(vec![], split_tok));
                        out.append(&mut part);
                    }
                    return out;
                }
                if use_rparts_pass {
                    let (s0, ms0) = subs[0];
                    self.df_feat_ok = false;
                    let _ = self.batch(&tokens[s0..s0 + ms0], false);
                    {
                        let src = self.hop_src.take().expect("stage 0 queued hop_src");
                        let p = self.peer.as_mut().unwrap();
                        let rp = p.bb.r.ptr;
                        let _ = p.hop_pull_on(&src, &|j| rp + (j * ch * 4) as u64, 0, true);
                        p.hop.as_ref().unwrap().sync_up();
                        p.hop_pulled = true;
                        self.stage_at.set(0);
                    }
                    let (s1, ms1) = subs[1];
                    let mut peer = self.peer.take().unwrap();
                    let mut hop = peer.hop.take().unwrap();
                    let p_ctx = peer.ctx;
                    let p_feat = peer.dflash.as_ref().map(|d| d.bufs.feat.ptr);
                    let p_feat_w = Self::taps_below(peer.layers.0) * crate::dflash::df_hidden() * 4;
                    let p_part_ptrs: Vec<u64> = peer.rparts.iter().map(|r| r.ptr).collect();
                    peer.logits_last = false;
                    peer.df_feat_ok = false;
                    let row_b = ch * 4;
                    let mut last_feat_ok = false;
                    self.in_scoped_pipe = true;
                    std::thread::scope(|sc| {
                        let p_wrap = SendMut(&mut peer);
                        let h1 = sc.spawn(move || {
                            let p_wrap = p_wrap;
                            let p = p_wrap.0;
                            let _ = p.batch(&tokens[s0..s0 + ms0], false);
                            p.ctx.bind().unwrap();
                            let _ = unsafe { (p.ctx.api.cuStreamQuery)(std::ptr::null_mut()) };
                        });
                        self.df_feat_ok = subs.len() == 2;
                        let _ = self.batch(&tokens[s1..s1 + ms1], false);
                        for idx in 1..subs.len() {
                            let (_s_cur, ms_cur) = subs[idx];
                            let is_last = idx + 1 == subs.len();
                            let src = self.hop_src.take().expect("stage 0 queued hop_src");
                            let part_ptr = p_part_ptrs[idx - 1];
                            let f_rows = if is_last { ms_cur.min(crate::dflash::DF_ROWS) } else { 0 };
                            let ok = hop.pull(p_ctx, row_b, p_feat, p_feat_w, &src, &|j| part_ptr + (j * row_b) as u64, f_rows, true);
                            if is_last {
                                last_feat_ok = ok;
                            }
                            self.stage_at.set(0);
                            if !is_last {
                                let (s_nx, ms_nx) = subs[idx + 1];
                                self.df_feat_ok = idx + 2 == subs.len();
                                let _ = self.batch(&tokens[s_nx..s_nx + ms_nx], false);
                            }
                        }
                        h1.join().unwrap();
                    });
                    self.in_scoped_pipe = false;
                    self.defer_peer = false;
                    self.df_feat_ok = true;
                    hop.sync_up();
                    peer.hop = Some(hop);
                    peer.ctx.synchronize().unwrap();
                    if subs.len() == 2 {
                        let r = unsafe { (peer.ctx.api.cuMemcpyDtoDAsync)(peer.bb.r.ptr, peer.rparts[0].ptr, ms1 * row_b, std::ptr::null_mut()) };
                        assert_eq!(r, 0, "hop: cuMemcpyDtoDAsync (subs2) failed ({r})");
                    }
                    peer.stage_at.set(0);
                    peer.hop_pulled = true;
                    peer.df_feat_ok = last_feat_ok;
                    peer.logits_last = self.logits_last;
                    let mut part = peer.batch(&tokens[s1..], with_logits);
                    peer.logits_last = false;
                    self.peer = Some(peer);
                    let mut out = Vec::new();
                    if with_logits {
                        out.extend(std::iter::repeat_n(vec![], ms0));
                        out.append(&mut part);
                    }
                    return out;
                }
                let skip_early_df = subs.last().unwrap().1 >= crate::dflash::DF_ROWS;
                let (s0, ms0) = subs[0];
                self.df_feat_ok = !skip_early_df;
                let _ = self.batch(&tokens[s0..s0 + ms0], false);
                let mut out = Vec::new();
                for idx in 0..subs.len() {
                    let (s_cur, ms_cur) = subs[idx];
                    let is_last = idx + 1 == subs.len();
                    {
                        let src = self.hop_src.take().expect("stage 0 queued hop_src");
                        let p = self.peer.as_mut().unwrap();
                        let rp = p.bb.r.ptr;
                        let f_rows = if is_last || !skip_early_df { ms_cur.min(crate::dflash::DF_ROWS) } else { 0 };
                        p.df_feat_ok = p.hop_pull_on(&src, &|j| rp + (j * ch * 4) as u64, f_rows, false);
                        p.hop_pulled = true;
                        self.stage_at.set(0);
                    }
                    if !is_last {
                        let (s_nx, ms_nx) = subs[idx + 1];
                        self.df_feat_ok = !skip_early_df || idx + 2 == subs.len();
                        let _ = self.batch(&tokens[s_nx..s_nx + ms_nx], false);
                    }
                    let p = self.peer.as_mut().unwrap();
                    p.hop.as_ref().unwrap().sync_up();
                    let want_l = with_logits && (!self.logits_last || is_last);
                    p.logits_last = self.logits_last && is_last;
                    let mut part = p.batch(&tokens[s_cur..s_cur + ms_cur], want_l);
                    p.logits_last = false;
                    if with_logits {
                        if want_l {
                            out.append(&mut part);
                        } else {
                            out.extend(std::iter::repeat_n(vec![], ms_cur));
                        }
                    }
                }
                self.defer_peer = false;
                self.df_feat_ok = true;
                return out;
            }
        }
        let per_token = !self.batches();
        let mut out = Vec::new();
        for chunk in tokens.chunks(self.batch_max) {
            if per_token || chunk.len() == 1 {
                for &t in chunk {
                    let logits = self.step_opt(t, with_logits);
                    if with_logits {
                        out.push(logits);
                    }
                }
            } else {
                out.extend(self.batch(chunk, with_logits));
            }
        }
        out
    }

    fn batch(&mut self, toks: &[u32], with_logits: bool) -> Vec<Vec<f32>> {
        if !self.defer_peer && self.pair_split_ok(toks.len()) {
            return self.pair_batch(toks, with_logits);
        }
        self.ram_pressure_poll();
        #[cfg(windows)]
        {
            // `SHADOWZERO_MAIN_PRIO=N`: the thread that queues a long prompt's kernels runs at THREAD_PRIORITY N (1 above normal, 2 highest), so the read workers' memcpys do not
            // keep it waiting for a core (a launch is 5 us, but 1,000 a prompt took one scheduler quantum, ~16 ms)
            extern "system" {
                fn GetCurrentThread() -> isize;
                fn SetThreadPriority(h: isize, p: i32) -> i32;
            }
            #[link(name = "winmm")]
            extern "system" {
                fn timeBeginPeriod(ms: u32) -> u32;
            }
            static TIMER: std::sync::Once = std::sync::Once::new();
            // `SHADOWZERO_TIMER_MS=N`: the Windows timer resolution (default tick 15.6 ms), for any wait the driver or OS makes in whole ticks
            TIMER.call_once(|| {
                if let Some(ms) = std::env::var("SHADOWZERO_TIMER_MS").ok().and_then(|v| v.parse::<u32>().ok()) {
                    // SAFETY: winmm's timeBeginPeriod, a resolution in milliseconds.
                    unsafe { timeBeginPeriod(ms) };
                }
            });
            static PRIO: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
            if let Some(p) = *PRIO.get_or_init(|| std::env::var("SHADOWZERO_MAIN_PRIO").ok().and_then(|v| v.parse::<i32>().ok())) {
                // SAFETY: the pseudo-handle of this thread; a priority between -2 and 2.
                unsafe { SetThreadPriority(GetCurrentThread(), p.clamp(-2, 2)) };
            }
        }
        let t_pass = std::time::Instant::now();
        let m = toks.len();
        ncu_pass(self.ctx, m);
        let p0 = self.tokens.len();
        assert!(p0 + m <= self.cap, "this session was made for {} positions", self.cap);
        self.tokens.extend_from_slice(toks);
        self.routing.tokens += m as u64;
        let c = &self.m.cfg;
        let (h, cs) = (c.hidden, c.streams);
        let ch = h * cs;
        let (lo, hi) = self.layers;
        // a verify pass asks for its n-gram rows now, on the model's background thread, and joins at the PLE layer (STATUS 162; `SHADOWZERO_PLE_ASYNC=0`: at the layer, as before)
        let ple_async = m <= MAX_VERIFY && (lo..hi).contains(&c.ple_layer) && !std::env::var("SHADOWZERO_PLE_ASYNC").is_ok_and(|v| v == "0");
        if ple_async {
            let rows: Vec<i64> = if let Some(tree) = self.verify_tree {
                (0..m).flat_map(|j| ple_rows_tree(c, &self.tokens[..p0], &self.tokens[p0..p0 + m], tree, j)).collect()
            } else {
                (0..m).flat_map(|j| ple_rows(c, &self.tokens[..p0 + j + 1])).collect()
            };
            self.m.ple_prefetch_start(rows);
        }
        // a pass bigger than the temporaries' rows runs layer by layer in sub-chunks (the first takes the remainder, so the last is a full one), the residual streams
        // of every row in `rbig`; `bb.r` is a view of the sub-chunk being run
        let sub_mode = m > self.rows && !self.rparts.is_empty() && !self.pipeline_ok(m);
        let (subs, first_rows): (Vec<(usize, usize)>, usize) = if sub_mode { prompt_subchunks(m, self.rows) } else { (vec![(0, m)], 0) };
        assert!(sub_mode || m <= self.rows, "a pass of {m} rows with temporaries for {}", self.rows);
        if self.ple_tickets.is_empty() && !ple_async && (lo..hi).contains(&c.ple_layer)
            && !std::env::var("SHADOWZERO_PLE_PROMPT_ASYNC").is_ok_and(|v| v == "0")
        {
            for &(s0, ms) in &subs {
                let rows: Vec<i64> = if let Some(tree) = self.verify_tree {
                    (0..ms).flat_map(|j| ple_rows_tree(c, &self.tokens[..p0], &self.tokens[p0 + s0..p0 + s0 + ms], tree, j)).collect()
                } else {
                    (0..ms).flat_map(|j| ple_rows(c, &self.tokens[..p0 + s0 + j + 1])).collect()
                };
                self.ple_tickets.push_back(self.m.ple_prefetch_enqueue(rows));
            }
        }
        // row j's residual streams are at storage row j + pad (the first sub-chunk, the remainder, ends part 0): a sub-chunk is inside one part
        let pad = if sub_mode { (self.rows - first_rows) % self.rows } else { 0 };
        let pulled = std::mem::replace(&mut self.hop_pulled, false);
        let hop = if lo > 0 && !pulled { self.hop_src.take() } else { None };
        let stage_in = if lo > 0 && !pulled && hop.is_none() { Some(self.layers_in.take().expect("a stage after the first needs the previous stage's residual streams (step_batch_stage)")) } else { None };
        let row_ptr = |j: usize| -> u64 {
            if sub_mode { self.rparts[(j + pad) / self.rows].ptr + (((j + pad) % self.rows) * ch * 4) as u64 } else { self.bb.r.ptr + (j * ch * 4) as u64 }
        };
        if let Some(src) = hop.as_ref() {
            // the rows this stage's own taps will fill are the last ones of the pass's last sub-chunk (`df_capture`)
            let last = *subs.last().unwrap();
            let part_ptrs: Vec<u64> = self.rparts.iter().map(|r| r.ptr).collect();
            let (bb_r_ptr, n_rows) = (self.bb.r.ptr, self.rows);
            self.df_feat_ok = self.hop_pull(src, &|j| {
                if sub_mode { part_ptrs[(j + pad) / n_rows] + (((j + pad) % n_rows) * ch * 4) as u64 } else { bb_r_ptr + (j * ch * 4) as u64 }
            }, last.1.min(crate::dflash::DF_ROWS));
        } else if let Some(r) = stage_in.as_ref() {
            // a stage after the first starts from the previous stage's residual streams, one row of `ch` floats a token
            assert_eq!(r.len(), m * ch, "{m} tokens' residual streams are {} floats", m * ch);
            let t_hop = hop_time().then(std::time::Instant::now);
            for j in 0..m {
                self.upload_to(row_ptr(j), &f32s(&r[j * ch..(j + 1) * ch]));
            }
            // the rows this stage's own taps will fill are the last ones of the pass's last sub-chunk (`df_capture`)
            let last = *subs.last().unwrap();
            self.feat_in_upload(last.1.min(crate::dflash::DF_ROWS));
            if let Some(t) = t_hop {
                hop_add(5, t.elapsed().as_nanos() as u64);
                hop_report();
            }
        } else if lo == 0 {
            let (t, bytes) = self.m.dense("token_embd.weight");
            let (qk, qb) = t.ty.block().unwrap();
            let rb = (t.dims[0] / qk * qb) as usize;
            let fill = |this: &Self, j: usize, x: &mut [f32]| match this.picture_row(p0 + j) {
                Some(r) => x.copy_from_slice(r),
                None => dequantize(t.ty, &bytes[toks[j] as usize * rb..(toks[j] as usize + 1) * rb], x).unwrap(),
            };
            // the scratch for a group of rows is `bb.rn` (the normalized rows, not written before layer 0): an allocation here failed with out-of-memory on a 20k-token prompt, when the
            // big batch has taken nearly all of the VRAM
            let g_rows = (self.bb.rn.bytes / (h * 4)).min(512);
            if m < 64 || g_rows < 64 || std::env::var("SHADOWZERO_EMBED_ROWS").is_ok_and(|v| v == "0") {
                for j in 0..m {
                    let mut x = vec![0f32; h];
                    fill(self, j, &mut x);
                    self.upload_to(self.b.e.ptr, &f32s(&x));
                    self.k1("broadcast", ch, &[Arg::Ptr(self.b.e.ptr), Arg::Ptr(row_ptr(j)), Arg::U32(h as u32),
                                               Arg::U32(cs as u32)]);
                }
            } else {
                // groups of rows: one upload and one launch each (a launch and a copy a token took 0.27 s for 15k tokens); a group ends where the residual storage moves to the next part
                let scratch_ptr = self.bb.rn.ptr;
                let half_rows = self.mapped.len() / (2 * h * 4);
                let use_pinned = half_rows >= 64;
                let g_rows = if use_pinned { g_rows.min(half_rows) } else { g_rows };
                let mut host = vec![0f32; g_rows * h];
                let par = self.pictures.is_empty() && !std::env::var("SHADOWZERO_EMBED_PAR").is_ok_and(|v| v == "0");
                let mut j0 = 0;
                let mut chunk_idx = 0usize;
                while j0 < m {
                    let boundary = if sub_mode { (j0 + pad) / self.rows * self.rows + self.rows - pad } else { m };
                    let j1 = (j0 + g_rows).min(m).min(boundary);
                    let n_rows = j1 - j0;
                    if par && n_rows >= 64 {
                        let ty = t.ty;
                        let chunk_rows = n_rows.div_ceil(8).max(16);
                        std::thread::scope(|s| {
                            for (ci, slice) in host[..n_rows * h].chunks_mut(chunk_rows * h).enumerate() {
                                let r0 = j0 + ci * chunk_rows;
                                let r_cnt = slice.len() / h;
                                s.spawn(move || {
                                    for r in 0..r_cnt {
                                        let tok = toks[r0 + r] as usize;
                                        dequantize(ty, &bytes[tok * rb..(tok + 1) * rb], &mut slice[r * h..(r + 1) * h]).unwrap();
                                    }
                                });
                            }
                        });
                    } else {
                        for j in j0..j1 {
                            fill(self, j, &mut host[(j - j0) * h..(j - j0 + 1) * h]);
                        }
                    }
                    // one stream (the default): the next group's upload waits for this group's launch
                    if use_pinned {
                        let slot = chunk_idx & 1;
                        let off = slot * g_rows * h * 4;
                        let n_bytes = n_rows * h * 4;
                        if chunk_idx >= 2 {
                            let ev = if slot == 0 { &self.mapped_event } else { &self.mapped_event2 };
                            ev.synchronize().unwrap();
                        }
                        {
                            let dst = &mut self.mapped.as_mut_slice()[off..off + n_bytes];
                            // SAFETY: `host` is `n_rows * h` initialized f32 values and `dst` has `n_bytes = n_rows * h * 4` bytes.
                            unsafe {
                                std::ptr::copy_nonoverlapping(host.as_ptr() as *const u8, dst.as_mut_ptr(), n_bytes);
                            }
                        }
                        self.upload_pinned_on(scratch_ptr, &self.mapped.as_slice()[off..off + n_bytes], std::ptr::null_mut());
                        let ev = if slot == 0 { &self.mapped_event } else { &self.mapped_event2 };
                        ev.record(None).unwrap();
                    } else {
                        self.upload_to(scratch_ptr, &f32s(&host[..n_rows * h]));
                    }
                    self.k1("broadcast_rows", n_rows * ch, &[Arg::Ptr(scratch_ptr), Arg::Ptr(row_ptr(j0)), Arg::U32(h as u32), Arg::U32(cs as u32), Arg::U32(n_rows as u32)]);
                    j0 = j1;
                    chunk_idx += 1;
                }
                if use_pinned && chunk_idx > 0 {
                    for s in 0..chunk_idx.min(2) {
                        let ev = if s == 0 { &self.mapped_event } else { &self.mapped_event2 };
                        ev.synchronize().unwrap();
                    }
                }
            }
        }
        let t_embed = t_pass.elapsed().as_secs_f64();
        let mut logs: Vec<Vec<u16>> = vec![vec![]; m];
        let graphs = self.graphs_on && self.trace.is_none() && self.stop_after.is_none() && self.prof.is_none()
            && self.hook.is_none() && self.prefetch.is_none() && self.pregate.is_none() && self.cache.slots > 0
            // `SHADOWZERO_BATCH_GRAPHS=1`: CUDA graphs for the prompt path (off by default since 2026-11-07).  A graph is keyed by buffer addresses and row counts, which a new prompt mostly
            // changes, so a long prompt instantiates ~500 (18 ms each) and a repeated shape then runs 10% faster (follow-up of 5,609 tokens: 481-509 against 444-451 tok/s,
            // docs/STATUS.md 2026-11-05 (30)); a new prompt ties at 0.5k-9.6k tokens and loses 10% at 15k (A-B-B-A, STATUS 58).
            && (std::env::var("SHADOWZERO_BATCH_GRAPHS").is_ok_and(|v| v == "1") || (m <= MAX_VERIFY && verify_graphs()));
        if self.batch_graphs.len() > 4000 {
            // the cache would grow with every new prompt shape
            self.batch_graphs.clear();
        }
        let mut rn_ready = false;
        self.lt_point("(start)");
        let piped = self.verify_tree.is_none() && self.pipeline_ok(m);
        if piped {
            rn_ready = self.layers_pipelined(m, p0, &mut logs, graphs);
        }
        let saved_r = if sub_mode { Some(std::mem::replace(&mut self.bb.r, unsafe { self.rparts[0].subview(0, 0) })) } else { None };
        // whether each row's normalized input to the layer is in `rn`; a sub-chunked pass keeps only the residual streams between sub-chunks, so each sub-chunk
        // normalizes its own at the start (`rmsnorm_groups_rows`, 0.2 ms) and `rn` is the sub-chunk's scratch
        let mut rn_layer = rn_ready;
        let sched_len = if piped { 0 } else { self.schedule.len() };
        for idx in 0..sched_len {
            let step = self.schedule[idx];
            let (l, slot) = (step.phys, step.slot);
            for (si, &(s0, ms)) in subs.iter().enumerate() {
                rn_ready = rn_layer && !sub_mode;
                if sub_mode {
                    // SAFETY: rows s0 .. s0 + ms of the residual streams, used by this sub-chunk only until the next view
                    self.bb.r = unsafe { self.rparts[(s0 + pad) / self.rows].subview(((s0 + pad) % self.rows) * ch * 4, ms * ch * 4) };
                    self.sub_last = si + 1 == subs.len();
                    self.sub_first = si == 0;
                }
                let (m, p0) = (ms, p0 + s0);
                if l == c.ple_layer {
                    // every position's rows at once, in parallel
                    let ple_probe = std::env::var("SHADOWZERO_PLE_TIME").is_ok_and(|v| v == "1");
                    if ple_probe {
                        self.ctx.synchronize().unwrap();
                    }
                    let t_ple_block = std::time::Instant::now();
                    if ple_async {
                        self.m.ple_prefetch_wait();
                    } else if let Some(seq) = self.ple_tickets.pop_front() {
                        self.m.ple_prefetch_wait_seq(seq);
                    } else {
                        let all: Vec<i64> = if let Some(tree) = self.verify_tree {
                            (0..m).flat_map(|j| ple_rows_tree(c, &self.tokens[..p0], &self.tokens[p0..p0 + m], tree, j)).collect()
                        } else {
                            (0..m).flat_map(|j| ple_rows(c, &self.tokens[..p0 + j + 1])).collect()
                        };
                        self.m.ple_prefetch(&all);
                    }
                    let t_pref = t_ple_block.elapsed().as_secs_f64();
                    // the whole batch at once with `--tensor-prompt` (`SHADOWZERO_PLE_BATCH=0`: token by token)
                    let batched = self.tensor_prompt && m >= 2 && (!self.replay.on.get() || m <= MAX_VERIFY) && !std::env::var("SHADOWZERO_PLE_BATCH").is_ok_and(|v| v == "0") && self.ple_batch(l, p0, m);
                    if self.verify_tree.is_some() {
                        assert!(batched, "tree verify requires batched PLE execution");
                    }
                    for j in (if batched { m } else { 0 })..m {
                        let r = row(&self.bb.r, ch, j);
                        self.ple_at(l, p0 + j + 1, r);
                        if self.replay.on.get() {
                            self.k1("copy", ch, &[Arg::Ptr(self.replay.ple.ptr + (j * ch * 4) as u64), Arg::Ptr(self.b.gvn.ptr),
                                                  Arg::U32(ch as u32)]);
                        }
                        self.k1("add", ch, &[Arg::Ptr(r), Arg::Ptr(self.b.gv.ptr), Arg::U32(ch as u32)]);
                    }
                    rn_ready = false;
                    if ple_probe {
                        let t_host = t_ple_block.elapsed().as_secs_f64();
                        self.ctx.synchronize().unwrap();
                        eprintln!("SHADOWZERO_PLE_TIME m={m}: prefetch {:.2} ms, host to queued {:.2} ms, with the GPU done {:.2} ms",
                                  1e3 * t_pref, 1e3 * t_host, 1e3 * t_ple_block.elapsed().as_secs_f64());
                    }
                }
                {
                    let on = self.replay.on.get();
                    if !c.is_attention(l) {
                        self.ensure_multi(l, slot, 0, on);
                    }
                    self.ensure_multi(l, l, 1, false);
                    self.ensure_multi(l, l, 2, false);
                }
                heap_check("layer loop top");
                let next_step = self.schedule.get(idx + 1).copied();
                let next = if next_step.is_some_and(|ns| ns.phys == c.ple_layer) || (next_step.is_none() && hi < c.n_layer) {
                    None // the PLE layer's input, or the end of this stage
                } else if let Some(ns) = next_step {
                    Some(format!("blk.{}.hc_attn_norm.weight", ns.phys))
                } else {
                    Some("output_hc_norm.weight".to_string())
                };
                let mut wrote_hc = false;
                if graphs && !c.is_attention(l) && l != c.ple_layer {
                    let on = self.replay.on.get();
                    if let Some(infos) = self.res_infos_if_ok(l, m) {
                        self.clear_dp_copied_if_dirty();
                        let next_ref = next.as_deref();
                        // the key holds where the batch buffers are (the graph's launches carry their addresses): the same row count at another address - a prompt that lent another stretch of the KV window - is another graph
                        self.batch_graph_segment((slot, rn_ready, m, on, self.rows, self.bb.r.ptr), |s| {
                            s.hc_read_batch(&format!("blk.{l}.hc_attn"), true, rn_ready, m);
                            s.delta_batch(l, slot, m);
                            s.hc_write_batch(Some(&format!("blk.{l}.hc_ffn_norm.weight")), m);
                            s.hc_read_batch(&format!("blk.{l}.hc_ffn"), true, true, m);
                            s.moe_router_batch(l, m);
                            s.moe_batch_resident(l, m, &infos);
                            s.hc_write_batch(next_ref, m);
                        });
                        self.cache.hits += (m * c.n_expert_used) as u64;
                        wrote_hc = true;
                        self.lt_point("delta full layer (graph)");
                        heap_check("delta full layer (graph) queued");
                    } else {
                        // a DeltaNet layer up to its router is the same launches for every batch of m: one graph
                        // the key holds where the batch buffers are (the graph's launches carry their addresses): the same row count at another address - a prompt that lent another stretch of the KV window - is another graph
                        self.batch_graph_segment((slot, rn_ready, m, on, self.rows, self.bb.r.ptr), |s| {
                            s.hc_read_batch(&format!("blk.{l}.hc_attn"), true, rn_ready, m);
                            s.delta_batch(l, slot, m);
                            s.hc_write_batch(Some(&format!("blk.{l}.hc_ffn_norm.weight")), m);
                            s.hc_read_batch(&format!("blk.{l}.hc_ffn"), true, true, m);
                            s.moe_router_batch(l, m);
                        });
                        self.lt_point(if graphs { "delta segment (graph)" } else { "delta segment" });
                        heap_check("delta segment (graph) queued");
                        self.moe_batch(idx, l, m, &mut logs[s0..s0 + m], true, None);
                        heap_check("moe_batch after a graph segment");
                        self.lt_point("moe (router wait, fetch, experts)");
                    }
                } else if graphs && self.tensor_prompt && c.is_attention(l) && l != c.ple_layer && attn_ffn_graphs_on() {
                    heap_check("attention start (eager)");
                    self.hc_read_batch(&format!("blk.{l}.hc_attn"), true, rn_ready, m);
                    self.attention_batch(l, slot, p0, m);
                    self.mark("batch: mixers, norms, hc glue");
                    self.lt_point("attention layer");
                    heap_check("attention layer queued");
                    if let Some(infos) = self.res_infos_if_ok(l, m) {
                        self.clear_dp_copied_if_dirty();
                        let next_ref = next.as_deref();
                        self.batch_graph_segment((slot, false, m, false, self.rows, self.bb.r.ptr), |s| {
                            s.hc_write_batch(Some(&format!("blk.{l}.hc_ffn_norm.weight")), m);
                            s.hc_read_batch(&format!("blk.{l}.hc_ffn"), true, true, m);
                            s.moe_router_batch(l, m);
                            s.moe_batch_resident(l, m, &infos);
                            s.hc_write_batch(next_ref, m);
                        });
                        self.cache.hits += (m * c.n_expert_used) as u64;
                        wrote_hc = true;
                        self.lt_point("attn ffn (graph)");
                        heap_check("attn ffn (graph) queued");
                    } else {
                        self.batch_graph_segment((slot, false, m, false, self.rows, self.bb.r.ptr), |s| {
                            s.hc_write_batch(Some(&format!("blk.{l}.hc_ffn_norm.weight")), m);
                            s.hc_read_batch(&format!("blk.{l}.hc_ffn"), true, true, m);
                            s.moe_router_batch(l, m);
                        });
                        self.lt_point("attn ffn router (graph)");
                        heap_check("attn ffn router (graph) queued");
                        self.moe_batch(idx, l, m, &mut logs[s0..s0 + m], true, None);
                        heap_check("moe_batch after attn ffn graph");
                        self.lt_point("moe (router wait, fetch, experts)");
                    }
                } else {
                    heap_check("layer start (eager)");
                    self.hc_read_batch(&format!("blk.{l}.hc_attn"), true, rn_ready, m);
                    if c.is_attention(l) {
                        self.attention_batch(l, slot, p0, m);
                    } else {
                        self.delta_batch(l, slot, m);
                    }
                    self.hc_write_batch(Some(&format!("blk.{l}.hc_ffn_norm.weight")), m);
                    self.hc_read_batch(&format!("blk.{l}.hc_ffn"), true, true, m);
                    self.mark("batch: mixers, norms, hc glue");
                    self.lt_point(if c.is_attention(l) { "attention layer" } else { "delta segment" });
                    heap_check(if c.is_attention(l) { "attention layer queued" } else { "delta segment queued" });
                    self.moe_batch(idx, l, m, &mut logs[s0..s0 + m], false, None);
                    heap_check("moe_batch (eager)");
                    self.lt_point("moe (router wait, fetch, experts)");
                }
                self.mark("batch: routed experts + combine");
                if !wrote_hc {
                    self.hc_write_batch(next.as_deref(), m);
                }
                rn_ready = next.is_some();
                if self.apply_residual_hook(l, self.bb.r.ptr, m, p0) {
                    rn_ready = false;
                }
                if self.df_feat().is_some() && self.df_feat_ok && (!sub_mode || si + 1 == subs.len()) {
                    // the drafter looks back 2,048 positions: the last sub-chunk's features are the ones kept
                    self.df_capture(l, self.bb.r.ptr, m);
                }
            }
            rn_layer = rn_ready;
        }
        let t_layers_queued = t_pass.elapsed().as_secs_f64();
        if phases_on() {
            self.ctx.synchronize().unwrap();
        }
        let t_layers = t_pass.elapsed().as_secs_f64();
        let (m_obs, p0_obs) = { let &(s0, ms) = subs.last().unwrap(); (ms, p0 + s0) };
        if with_logits && hi == c.n_layer {
            // the last sub-chunk's output rows (a sub-chunked pass gives logits for its last rows only; the rows before come back empty)
            self.hc_read_batch("output_hc", false, rn_ready, m_obs);
        }
        if let Some(r) = saved_r {
            // the view of the last sub-chunk goes with the buffers: the saved one is `bb.r` again
            let _ = std::mem::replace(&mut self.bb.r, r);
        }
        self.sub_last = true;
        self.sub_first = true;
        if m > MAX_VERIFY || self.in_prefill {
            let mode = std::env::var("SHADOWZERO_PREFILL_PROTECT").unwrap_or_default();
            self.cache.settle_prefill(&mode);
        } else if self.verify_tree.is_none() {
            self.maybe_adapt(m);
        }
        if hi < c.n_layer {
            if hop_pinned() {
                self.hop_p2p_ensure();
            }
            // not the last stage: every token's residual streams go to the next one
            let rp = |j: usize| -> u64 {
                if sub_mode { self.rparts[(j + pad) / self.rows].ptr + (((j + pad) % self.rows) * ch * 4) as u64 } else { self.bb.r.ptr + (j * ch * 4) as u64 }
            };
            if hop_pinned() {
                // consecutive rows of this stage's storage go as one run (a sub-chunked pass has one per part)
                let mut runs: Vec<(usize, usize, u64)> = vec![];
                for j in 0..m {
                    match runs.last_mut() {
                        Some((j0, n, dev)) if *dev + (*n * ch * 4) as u64 == rp(j) && *j0 + *n == j => *n += 1,
                        _ => runs.push((j, 1, rp(j))),
                    }
                }
                let feat_rows = m_obs.min(crate::dflash::DF_ROWS);
                let src = self.hop_src_make(runs, feat_rows);
                if self.defer_peer {
                    self.ctx.bind().unwrap();
                    let _ = unsafe { (self.ctx.api.cuStreamQuery)(std::ptr::null_mut()) };
                    self.hop_src = Some(src);
                    return vec![];
                }
                if let Some(p) = self.peer.as_mut().and_then(|p| if p.hop_ensure() { Some(p) } else { None }) {
                    if hop_time() {
                        hop_rows(m);
                        let t0 = std::time::Instant::now();
                        self.ctx.synchronize().unwrap();
                        hop_add(3, t0.elapsed().as_nanos() as u64);
                        hop_add(0, 1);
                        hop_add(1, m as u64);
                    hop_add(2, (m * ch * 4 + src.feat_ptr.map_or(0, |_| feat_rows * crate::dflash::df_nfeat() * 4)) as u64);
                    }
                    p.hop_src = Some(src);
                    p.logits_last = self.logits_last;
                    p.verify_tree = self.verify_tree;
                    let logits = p.batch(toks, with_logits);
                    p.verify_tree = None;
                    p.logits_last = false;
                    self.stage_at.set(0);
                    return logits;
                }
            }
            let t_hop = hop_time().then(|| {
                hop_rows(m);
                let t0 = std::time::Instant::now();
                self.ctx.synchronize().unwrap();
                hop_add(3, t0.elapsed().as_nanos() as u64);
                std::time::Instant::now()
            });
            let mut out = Vec::with_capacity(m * ch);
            for j in 0..m {
                let mut bytes = vec![0u8; ch * 4];
                self.download(rp(j), &mut bytes);
                out.extend(floats(&bytes));
            }
            let feats = self.tap_feats_out(m_obs.min(crate::dflash::DF_ROWS));
            if let Some(t) = t_hop {
                hop_add(0, 1);
                hop_add(1, m as u64);
                hop_add(2, ((out.len() + feats.as_ref().map_or(0, |f| f.len())) * 4) as u64);
                hop_add(4, t.elapsed().as_nanos() as u64);
            }
            if let Some(p) = self.peer.as_mut() {
                p.layers_in = Some(out);
                p.feat_in = feats;
                p.logits_last = self.logits_last;
                p.verify_tree = self.verify_tree;
                let logits = p.batch(toks, with_logits);
                p.verify_tree = None;
                p.logits_last = false;
                return logits;
            }
            self.layers_out = Some(out);
            return vec![];
        }
        if let Some((_, log)) = self.route_log.as_mut() {
            log.extend(logs.into_iter().flatten());
        }
        if self.mtp.is_some() && self.verify_tree.is_none() {
            self.mtp_observe(self.bb.r.ptr, toks, p0);
        }
        if self.verify_tree.is_some() {
            self.replay.df_ok.set(self.df_feat_ok);
        } else if self.dflash.is_some() && self.df_feat_ok {
            self.dflash_observe(m_obs, p0_obs);
        }
        self.df_feat_ok = true;
        if phases_on() {
            self.ctx.synchronize().unwrap();
            eprintln!("SHADOWZERO_PHASES pass m={m} (graphs {graphs}): embed rows {:.3} s, layers queued by {:.3} s, device drained at {:.3} s (so {:.3} s waiting after the last launch), observers {:.3} s",
                      t_embed, t_layers_queued - t_embed, t_layers - t_embed, t_layers - t_layers_queued, t_pass.elapsed().as_secs_f64() - t_layers);
        }
        if !with_logits {
            return vec![];
        }
        let mut logits = Vec::with_capacity(m);
        let first = if self.logits_last { m_obs - 1 } else { 0 };
        logits.resize(m - m_obs + first, vec![]);
        for j0 in (first..m_obs).step_by(COLS_MAX) {
            let n = (m_obs - j0).min(COLS_MAX);
            if self.top_want && self.top_ready() && self.head_top_at(row(&self.bb.u, h, j0), h, self.bb.logits.ptr, n, self.top_need_k) {
                logits.extend(std::iter::repeat_n(vec![], n));
                continue;
            }
            self.mv_cols("output.weight", row(&self.bb.u, h, j0), h, self.bb.logits.ptr, c.vocab, n);
            if self.top_want && self.topk_rows(n, c.vocab) {
                logits.extend(std::iter::repeat_n(vec![], n));
                continue;
            }
            let mut out = vec![0u8; n * c.vocab * 4];
            self.download(self.bb.logits.ptr, &mut out);
            logits.extend(out.chunks(c.vocab * 4).map(floats));
        }
        logits
    }

    /// `mv_cols` for a verify pass's 2..=8 inputs on the native int8 kernels (see `int8_decode`); false when this projection / buffer does not qualify (the float kernels then run).
    #[allow(clippy::too_many_arguments)]
    fn int8_small_cols(&self, name: &str, ty: &str, wptr: u64, rows: usize, k: usize, x: u64, xs: usize, y: u64, ys: usize, m: usize) -> bool {
        let Some(mq) = self.mmq.as_ref() else { return false };
        if !self.tensor_prompt || !(2..=8).contains(&m) || !int8_decode() || xs % 4 != 0 || x % 16 != 0 || k % 32 != 0 || ys < rows {
            return false;
        }
        let mmq_ty = crate::mmq::Mmq::ggml_type(ty).filter(|_| k % 256 == 0);
        let mmvq_ty = if mq.has_mmvq() { crate::mmq::Mmq::mmvq_type(ty) } else { None };
        let use_mmvq = mmvq_ty.is_some() && (m <= 3 || mmq_ty.is_none());
        if !use_mmvq && mmq_ty.is_none() {
            return false;
        }
        // the plain-q8_1 layout of `mmvq` is its own class of what `mmq_y` holds (the MMQ layouts are 0 and 1)
        let (layout, bytes) = if use_mmvq { (2u8, mq.mmvq_y_bytes(k, m)) } else { (crate::mmq::Mmq::ds_layout(mmq_ty.unwrap()), mq.y_bytes(k, m)) };
        if bytes > self.mmq_y.bytes {
            return false;
        }
        static REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let reuse = *REUSE.get_or_init(|| !std::env::var("SHADOWZERO_MMQ_REUSE").is_ok_and(|v| v == "0"));
        let stream = self.ls().map_or(0, |s| s.raw() as u64);
        let tag = (x, k, m, xs, layout);
        // SAFETY: x holds m rows of k floats xs apart (the caller's buffers), the quantized copy fits mmq_y (checked), the weights are `rows` rows of k values in their GGUF layout, y holds m rows
        // of `rows` floats ys apart (ys >= rows, checked).
        unsafe {
            if !reuse || self.capturing.get() || self.mmq_y_tag.get() != tag {
                let q = if use_mmvq { mq.mmvq_quantize(x, self.mmq_y.ptr, k, m, xs, stream) } else { mq.quantize(x, self.mmq_y.ptr, k, m, xs, mmq_ty.unwrap(), stream) };
                q.unwrap_or_else(|e| panic!("{name}: {e}"));
                if !self.capturing.get() {
                    self.mmq_y_tag.set(tag);
                }
            }
            let r = if use_mmvq { mq.mmvq(mmvq_ty.unwrap(), wptr, self.mmq_y.ptr, y, rows, k, m, ys, stream) } else { mq.gemm(mmq_ty.unwrap(), wptr, self.mmq_y.ptr, y, rows, k, m, ys, stream) };
            r.unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        if y == x {
            self.mmq_y_tag.set((0, 0, 0, 0, 0));
        }
        true
    }

    /// y_j = W x_j for j < m (x_j at x + j * xs floats, y_j at y + j * ys): bit for bit what `mv` gives each input,
    /// in one launch where a matvec_cols kernel computes the same sums (`mv` per input otherwise).
    fn mv_cols(&self, name: &str, x: u64, xs: usize, y: u64, ys: usize, m: usize) {
        let (t, nbytes) = self.m.dense_meta(name);
        if let Some((p, bits)) = self.exl3_prog(t) {
            let (rows, cols) = (t.dims[1] as usize, t.dims[0] as u32);
            let wptr = self.w.get(name).unwrap_or_else(|| panic!("{name} is not resident")).ptr;
            if self.tensor_prompt && m >= 24 && cols % 128 == 0 && rows % 128 == 0 && exl3_mma_on() {
                // a long prompt's rows on the tensor cores: 64 tokens a block, f16 rotated activations, f32 sums (STATUS 140; inexact, so not under --exact)
                if let Some((rot, maxc)) = self.exl3_rot.as_ref().filter(|(_, maxc)| cols as usize <= *maxc && !self.pipe_active && exl3_pre_on()) {
                    // the input rotation once a matrix (`exl3_rotate_rows`) instead of in each of its 128-output blocks, then `mma_cols_exl3_pre_*` (STATUS 143); the scratch holds
                    // EXL3_ROT_ROWS rows, so a bigger m goes in slices; both launches are on this stream, so the next matrix's pre-pass waits for this one's products
                    let _ = maxc;
                    for j0 in (0..m).step_by(EXL3_ROT_ROWS) {
                        let n = (m - j0).min(EXL3_ROT_ROWS);
                        // SAFETY: a blob of cols x rows weights at wptr; n inputs of `cols` floats xs apart from row j0, the scratch holds n rotated rows of `cols` f16 (n <= EXL3_ROT_ROWS,
                        // cols <= maxc), n outputs of `rows` floats ys apart.
                        unsafe {
                            p.launch("exl3_rotate_rows", (((n * (cols as usize / 128)) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(),
                                     &[Arg::Ptr(wptr), Arg::Ptr(x + (j0 * xs * 4) as u64), Arg::U32(xs as u32), Arg::Ptr(rot.ptr), Arg::U32(cols), Arg::U32(n as u32)])
                                .and_then(|_| p.launch(&format!("mma_cols_exl3_pre_{bits}"), ((rows / 128) as u32, n.div_ceil(64) as u32, 1), (256, 1, 1), 0, self.ls(),
                                                       &[Arg::Ptr(wptr), Arg::Ptr(rot.ptr), Arg::U32(0), Arg::Ptr(y + (j0 * ys * 4) as u64), Arg::U32(ys as u32), Arg::U32(rows as u32),
                                                         Arg::U32(cols), Arg::U32(n as u32)]))
                        }
                        .unwrap_or_else(|err| panic!("{name}: {err}"));
                    }
                    return;
                }
                // SAFETY: a blob of cols x rows weights at wptr; m inputs of `cols` floats xs apart, m outputs of `rows` floats ys apart.
                unsafe {
                    p.launch(&format!("mma_cols_exl3_{bits}"), ((rows / 128) as u32, m.div_ceil(64) as u32, 1), (256, 1, 1), 0, self.ls(),
                             &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows as u32), Arg::U32(cols), Arg::U32(m as u32)])
                }
                .unwrap_or_else(|err| panic!("{name}: {err}"));
                return;
            }
            // a projection with few 128-output blocks (a 20-block output projection, the 4-block k / v) split along its input over several blocks (`matvec_cols_exl3_sk4_*`: partial sums in the
            // scratch, then `exl3_splitk_combine` adds them in order and rotates the outputs; STATUS 144; `SHADOWZERO_EXL3_SK=0` off)
            let blocks = (rows / 128).max(1);
            let nsplit = if rows % 128 == 0 && cols % 128 == 0 && blocks <= 24 && cols >= 2048 && exl3_sk_on() && !self.pipe_active && self.exl3_rot.is_some() {
                (64 / blocks).min(8).min((cols as usize / 128).div_ceil(4)).max(1)
            } else {
                1
            };
            static EXL3_M4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_m4 = *EXL3_M4.get_or_init(|| !std::env::var("SHADOWZERO_EXL3_M4").is_ok_and(|v| v == "0"));
            static EXL3_V1: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_v1 = *EXL3_V1.get_or_init(|| std::env::var("SHADOWZERO_EXL3_V1").is_ok_and(|v| v == "1"));
            static EXL3_SK4_M4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_sk4_m4 = *EXL3_SK4_M4.get_or_init(|| !std::env::var("SHADOWZERO_EXL3_SK4_M4").is_ok_and(|v| v == "0"));
            static EXL3_HEAD_PRE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_head_pre = *EXL3_HEAD_PRE.get_or_init(|| !std::env::var("SHADOWZERO_EXL3_HEAD_PRE").is_ok_and(|v| v == "0"));
            for j0 in (0..m).step_by(COLS_MAX) {
                let (x, y, n) = (x + (j0 * xs * 4) as u64, y + (j0 * ys * 4) as u64, (m - j0).min(COLS_MAX));
                if nsplit > 1 {
                    let part = self.exl3_rot.as_ref().map_or(0, |r| r.0.ptr);
                    let sk_kname = if use_sk4_m4 && use_m4 && !use_v1 && n <= 4 {
                        format!("matvec_cols_exl3_sk4_m4_{bits}")
                    } else {
                        format!("matvec_cols_exl3_sk4_{bits}")
                    };
                    // SAFETY: a blob of cols x rows weights at wptr; n inputs of `cols` floats xs apart; the scratch holds nsplit x 8 x rows floats (rows <= 24 x 128, nsplit <= 8);
                    // n outputs of `rows` floats ys apart.  Both launches are on this stream, so the next matrix's partials wait for this combine.
                    unsafe {
                        p.launch(&sk_kname, ((rows / 128) as u32, nsplit as u32, 1), (1024, 1, 1), 0, self.ls(),
                                 &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(part), Arg::U32(rows as u32), Arg::U32(cols), Arg::U32(n as u32)])
                            .and_then(|_| p.launch("exl3_splitk_combine", ((rows / 128) as u32, 1, 1), (256, 1, 1), 0, self.ls(),
                                                   &[Arg::Ptr(wptr), Arg::Ptr(part), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows as u32), Arg::U32(cols), Arg::U32(n as u32),
                                                     Arg::U32(nsplit as u32)]))
                    }
                    .unwrap_or_else(|err| panic!("{name}: {err}"));
                    continue;
                }
                // SAFETY: a blob of cols x rows weights at wptr; n inputs of `cols` floats xs apart, n outputs of `rows` floats ys apart.
                unsafe {
                    if use_m4 && n == 1 && !use_v1 && cols % 128 == 0 && (cols as usize) * 4 <= 48 * 1024 && rows % 128 == 0 {
                        let (kname, threads, shared) = if rows >= 131072 {
                            (format!("matvec_exl3_s1_{bits}"), 256u32, cols * 4)
                        } else {
                            exl3_kernel("matvec_exl3", &bits, cols as usize, false)
                        };
                        p.launch(&kname, ((rows as u32).div_ceil(128), 1, 1), (threads, 1, 1), shared, self.ls(),
                                 &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::Ptr(y), Arg::U32(rows as u32), Arg::U32(cols)])
                    } else if use_head_pre && use_m4 && !use_v1 && !self.pipe_active && rows >= 131072 && (3..=4).contains(&n)
                        && cols % 128 == 0 && rows % 128 == 0
                        && self.exl3_rot.as_ref().is_some_and(|(r, maxc)| (cols as usize) <= *maxc && n * (cols as usize) * 4 <= r.bytes)
                    {
                        let rot_ptr = self.exl3_rot.as_ref().unwrap().0.ptr;
                        p.launch("exl3_rotate_rows_f32", (((n * (cols as usize / 128)) as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, self.ls(),
                                 &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(rot_ptr), Arg::U32(cols), Arg::U32(n as u32)])
                            .and_then(|_| p.launch(&format!("matvec_cols_exl3_pre_m4s1_{bits}"), ((rows as u32).div_ceil(128), 1, 1), (256, 1, 1), 0, self.ls(),
                                                   &[Arg::Ptr(wptr), Arg::Ptr(rot_ptr), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows as u32), Arg::U32(cols), Arg::U32(n as u32)]))
                    } else if use_m4 && (2..=4).contains(&n) && !use_v1 && cols % 128 == 0 {
                        p.launch(&format!("matvec_cols_exl3_m4s4_{bits}"), ((rows as u32).div_ceil(128), 1, 1), (1024, 1, 1), 0, self.ls(),
                                 &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows as u32), Arg::U32(cols), Arg::U32(n as u32)])
                    } else {
                        let (kname, threads, shared) = exl3_kernel("matvec_cols_exl3", &bits, cols as usize, false);
                        p.launch(&kname, ((rows as u32).div_ceil(128), 1, 1), (threads, 1, 1), shared, self.ls(),
                                 &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows as u32), Arg::U32(cols), Arg::U32(n as u32)])
                    }
                }
                .unwrap_or_else(|err| panic!("{name}: {err}"));
            }
            return;
        }
        let (qk, qb) = t.ty.block().unwrap();
        let rows = nbytes / (t.dims[0] / qk * qb) as usize;
        let ty = t.ty.name();
        let entry = match ty.as_str() {
            _ if self.m.scale(name) != 1.0 => None,
            // `mv` runs these in the reference order, and so do the _ref kernels
            "BF16" | "F32" if !self.fast_order => Some(format!("matvec_cols_ref_{}", ty.to_lowercase())),
            _ if t.dims[0].is_multiple_of(8) && xs.is_multiple_of(4) && x.is_multiple_of(16) => {
                Some(format!("matvec_cols_{}", ty.to_lowercase()))
            }
            _ => None,
        };
        let Some(entry) = entry else {
            for j in 0..m {
                self.mv(name, x + (j * xs * 4) as u64, y + (j * ys * 4) as u64);
            }
            return;
        };
        let wptr = self.w.get(name).unwrap_or_else(|| panic!("{name} is not resident")).ptr;
        if ty == "F32" && m >= 16 && stage_time_level() == 1 {
            eprintln!("F32 mv_cols {name} rows {rows} cols {} m {m}", t.dims[0]);
        }
        static MMA_BF16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mma_bf16 = ty == "BF16" && *MMA_BF16.get_or_init(|| !std::env::var("SHADOWZERO_MMA_BF16").is_ok_and(|v| v == "0"));
        static MMA_F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if ty == "F32" && !entry.starts_with("matvec_cols_ref_") && self.tensor_prompt && m >= 16 && t.dims[0].is_multiple_of(64) && *MMA_F32.get_or_init(|| !std::env::var("SHADOWZERO_MMA_F32").is_ok_and(|v| v == "0")) {
            // SAFETY: as the mma_cols launch below: `rows` rows of t.dims[0] f32 weights, m inputs of t.dims[0] floats at x + j * xs, m outputs of `rows` floats at y + j * ys.
            unsafe {
                self.mvp.launch("mma_cols_f32x3", ((rows as u32).div_ceil(64), (m as u32).div_ceil(32), 1), (128, 1, 1), 0,
                                self.ls(), &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32),
                                             Arg::U32(rows as u32), Arg::U32(t.dims[0] as u32), Arg::U32(m as u32)])
            }
            .unwrap_or_else(|err| panic!("{name}: {err}"));
            return;
        }
        // llama.cpp's int8 MMQ for the K-quants and IQ4_XS with enough rows to pay for the quantization (`mmq.rs`)
        if let (Some(mq), true) = (self.mmq.as_ref(), self.tensor_prompt && m >= 128 && entry.starts_with("matvec_cols_") && !entry.starts_with("matvec_cols_ref_")) {
            if let Some(gty) = crate::mmq::Mmq::ggml_type(&ty) {
                let k = t.dims[0] as usize;
                if k % 256 == 0 && xs % 4 == 0 && x % 16 == 0 && mq.y_bytes(k, m) <= self.mmq_y.bytes {
                    static MMQ_REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let reuse = *MMQ_REUSE.get_or_init(|| !std::env::var("SHADOWZERO_MMQ_REUSE").is_ok_and(|v| v == "0"));
                    let stream = self.ls().map_or(0, |s| s.raw() as u64);
                    let tag = (x, k, m, xs, crate::mmq::Mmq::ds_layout(gty));
                    // SAFETY: x holds m rows of k floats xs apart (the caller's buffers), the quantized copy fits mmq_y (checked), the weights are `rows` rows of k values in their GGUF
                    // layout, y holds m rows of `rows` floats ys apart.
                    unsafe {
                        if !reuse || self.capturing.get() || self.mmq_y_tag.get() != tag {
                            mq.quantize(x, self.mmq_y.ptr, k, m, xs, gty, stream).unwrap_or_else(|e| panic!("{name}: {e}"));
                            if !self.capturing.get() {
                                self.mmq_y_tag.set(tag);
                            }
                        }
                        mq.gemm(gty, wptr, self.mmq_y.ptr, y, rows, k, m, ys, stream).unwrap_or_else(|e| panic!("{name}: {e}"));
                    }
                    if y == x {
                        self.mmq_y_tag.set((0, 0, 0, 0, 0));
                    }
                    return;
                }
            }
        }
        if entry.starts_with("matvec_cols_") && !entry.starts_with("matvec_cols_ref_") && self.int8_small_cols(name, &ty, wptr, rows, t.dims[0] as usize, x, xs, y, ys, m) {
            return;
        }
        static MMA_NL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // on since the device planner (the pass is no longer paced by the copies: the shared experts' IQ4_NL down projection took 331 ms of a 3.5 s kernel window as 8-column launches); `SHADOWZERO_MMA_NL=0` off
        let mma_nl = ty == "IQ4_NL" && *MMA_NL.get_or_init(|| !std::env::var("SHADOWZERO_MMA_NL").is_ok_and(|v| v == "0"));
        static MMA_QK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mma_qk = matches!(ty.as_str(), "Q4_K" | "Q5_K") && *MMA_QK.get_or_init(|| !std::env::var("SHADOWZERO_MMA_QK").is_ok_and(|v| v == "0"));
        if self.tensor_prompt && m >= 16 && (matches!(ty.as_str(), "Q6_K" | "IQ4_XS") || mma_bf16 || mma_qk || mma_nl) && t.dims[0].is_multiple_of(64)
            && entry.starts_with("matvec_cols_") && !entry.starts_with("matvec_cols_ref_") {
            // SAFETY: as the launches below: `rows` rows of t.dims[0] weights, m inputs of t.dims[0] floats at x + j * xs, m outputs of `rows`
            // floats at y + j * ys; the kernel reads 16-byte groups of the inputs (x and xs checked above) and guards the last tiles.
            unsafe {
                self.mvp.launch(&format!("mma_cols{}_{}", if cols_tok() == 64 { "64" } else { "" }, ty.to_lowercase()), ((rows as u32).div_ceil(64), (m as u32).div_ceil(cols_tok() as u32), 1), (128, 1, 1), 0,
                                self.ls(), &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32),
                                             Arg::U32(rows as u32), Arg::U32(t.dims[0] as u32), Arg::U32(m as u32)])
            }
            .unwrap_or_else(|err| panic!("{name}: {err}"));
            return;
        }
        if !entry.starts_with("matvec_cols_ref_") {
            // SAFETY: as the loop below, with `blockIdx.y` stepping `x` / `y` in 8-token groups across all `m` tokens.
            unsafe {
                self.mvp.launch(&entry, ((rows as u32).div_ceil(cols_rows_per_block(&entry, rows)), (m as u32).div_ceil(COLS_MAX as u32), 1), (256, 1, 1), 0, self.ls(),
                                &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32),
                                  Arg::U32(rows as u32), Arg::U32(t.dims[0] as u32), Arg::U32(m as u32)])
            }
            .unwrap_or_else(|err| panic!("{name}: {err}"));
            return;
        }
        for j0 in (0..m).step_by(COLS_MAX) {
            let (x, y, n) = (x + (j0 * xs * 4) as u64, y + (j0 * ys * 4) as u64, (m - j0).min(COLS_MAX));
            // SAFETY: `rows` whole rows of t.dims[0] weights at wptr; n inputs of t.dims[0] floats at x + j * xs and n
            // outputs of `rows` floats at y + j * ys, inside this session's buffers (the callers' strides are their
            // sizes).
            unsafe {
                self.mvp.launch(&entry, ((rows as u32).div_ceil(cols_rows_per_block(&entry, rows)), 1, 1), (256, 1, 1), 0, self.ls(),
                                &[Arg::Ptr(wptr), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32),
                                  Arg::U32(rows as u32), Arg::U32(t.dims[0] as u32), Arg::U32(n as u32)])
            }
            .unwrap_or_else(|err| panic!("{name}: {err}"));
        }
    }

    /// The job table of a group of projections of one input (see `matvec_cols_multi`), or None when a tensor is not
    /// one the kernel covers (then the callers launch them one by one).
    fn multi_jobs(&self, jobs: &[(String, u64, usize)], cols: usize) -> Option<(Vec<u8>, u32)> {
        let mut bytes = Vec::with_capacity(jobs.len() * 32);
        let mut first = 0u32;
        for (name, y, ys) in jobs {
            let (t, b) = self.m.dense_meta(name);
            let (qk, qb) = t.ty.block()?;
            let rows = b / (t.dims[0] / qk * qb) as usize;
            let ty = match t.ty.name().as_str() {
                "Q4_K" => 0u32, "Q5_K" => 1, "Q6_K" => 2, "IQ4_XS" => 3, "BF16" => 4, "F32" => 5, "IQ4_NL" => 6,
                _ => return None,
            };
            if t.dims[0] as usize != cols || !cols.is_multiple_of(8) || self.m.scale(name) != 1.0 || !self.w.contains_key(name) {
                return None;
            }
            bytes.extend_from_slice(&self.w[name].ptr.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
            for v in [*ys as u32, rows as u32, ty, first] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            first += (rows as u32).div_ceil(COLS_PLAIN_ROWS);
        }
        Some((bytes, first))
    }

    /// Makes sure the table for (slot/layer, group, rollback) exists (before a graph capture needs it).
    pub(super) fn ensure_multi(&mut self, l: usize, slot: usize, group: u8, on: bool) {
        let key_idx = if group == 0 { slot } else { l };
        if self.multi.contains_key(&(key_idx, group, on)) || self.fuse & 1 == 0 || !self.fast_order {
            return;
        }
        let jobs = self.multi_group(l, slot, group, on);
        if let Some((bytes, _)) = self.multi_jobs(&jobs, self.m.cfg.hidden) {
            let d = self.ctx.alloc(bytes.len()).unwrap();
            d.upload(&bytes).unwrap();
            self.multi.insert((key_idx, group, on), d);
        }
    }

    /// Group 0: a DeltaNet layer's qkv, gate, beta, alpha (outputs: the rollback's slots when `on`).  Group 1: the
    /// router and the shared expert's gate logit (before the host reads the logits).  Group 2: the shared expert's
    /// gate and up (after the read, while the host routes and the copies run).
    fn multi_group(&self, l: usize, slot: usize, group: u8, on: bool) -> Vec<(String, u64, usize)> {
        let c = &self.m.cfg;
        let p = format!("blk.{l}");
        let bb = &self.bb;
        if group == 0 {
            let (vh, d) = (c.ssm_v_heads, c.ssm_head_dim);
            let (kd, vd) = (c.ssm_k_heads * d, vh * d);
            let ch = 2 * kd + vd;
            let (qkv_p, beta_p, alpha_p) = if on {
                let ba = self.replay.ba.ptr + (slot * MAX_VERIFY * 2 * vh * 4) as u64;
                (self.replay.qkv.ptr + (slot * MAX_VERIFY * ch * 4) as u64, ba, ba + (MAX_VERIFY * vh * 4) as u64)
            } else {
                (bb.qkv.ptr, bb.beta.ptr, bb.alpha.ptr)
            };
            vec![(format!("{p}.attn_qkv.weight"), qkv_p, ch), (format!("{p}.attn_gate.weight"), bb.z.ptr, vd),
                 (format!("{p}.ssm_beta.weight"), beta_p, vh), (format!("{p}.ssm_alpha.weight"), alpha_p, vh)]
        } else {
            if group == 1 {
                vec![(format!("{p}.ffn_gate_inp.weight"), bb.rl.ptr, c.n_expert),
                     (format!("{p}.ffn_gate_inp_shexp.weight"), bb.sgl.ptr, 1)]
            } else {
                vec![(format!("{p}.ffn_gate_shexp.weight"), bb.sg.ptr, c.shared_ff),
                     (format!("{p}.ffn_up_shexp.weight"), bb.su.ptr, c.shared_ff)]
            }
        }
    }

    /// The group's projections of bb.u for the batch's m tokens: one launch per chunk of 8, or one by one.
    fn multi_cols(&self, l: usize, slot: usize, group: u8, on: bool, m: usize) {
        let h = self.m.cfg.hidden;
        let u = self.bb.u.ptr;
        let key_idx = if group == 0 { slot } else { l };
        if let Some(tab) = self.multi.get(&(key_idx, group, on)) {
            let jobs = self.multi_group(l, slot, group, on);
            let (_, blocks) = self.multi_jobs(&jobs, h).unwrap();
            for j0 in (0..m).step_by(COLS_MAX) {
                let n = (m - j0).min(COLS_MAX) as u32;
                // SAFETY: the table's jobs are resident matrices of h columns and outputs inside bb / replay.
                unsafe {
                    self.mvp.launch("matvec_cols_multi", (blocks, 1, 1), (256, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(tab.ptr), Arg::U32(jobs.len() as u32), Arg::Ptr(u + (j0 * h * 4) as u64), Arg::U32(h as u32),
                        Arg::U32(h as u32), Arg::U32(n), Arg::U32(j0 as u32)])
                }
                .unwrap_or_else(|err| panic!("matvec_cols_multi: {err}"));
            }
            return;
        }
        for (name, y, ys) in self.multi_group(l, slot, group, on) {
            self.mv_cols(&name, u, h, y, ys, m);
        }
    }

    /// `count` matrices of t's shape from the device table at `tab`, one per blockIdx.y, on inputs x + n * xs
    /// (xs = 0: shared) into y + n * ys.
    #[allow(clippy::too_many_arguments)]
    fn mv_batch(&self, t: &TensorInfo, tab: u64, count: usize, x: u64, xs: usize, y: u64, ys: usize) {
        if let Some((p, bits)) = self.exl3_prog(t) {
            let (rows, cols) = (t.dims[1] as u32, t.dims[0] as u32);
            // SAFETY: `count` blobs of cols x rows weights from the table at `tab`; `count` inputs of `cols` floats (stride xs, or 0 when shared)
            // and `count` outputs of `rows` floats (stride ys) inside this session's buffers.
            unsafe {
                let (name, threads, shared) = exl3_kernel("matvec_batch_exl3", &bits, t.dims[0] as usize, true);
                p.launch(&name, (rows.div_ceil(128), count as u32, 1), (threads, 1, 1), shared, self.ls(),
                         &[Arg::Ptr(tab), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows), Arg::U32(cols)])
            }
            .unwrap_or_else(|err| panic!("{}: {err}", t.name));
            return;
        }
        let ty = t.ty.name();
        let entry = FAST_KERNELS.iter().find(|q| q.0 == ty).unwrap_or_else(|| panic!("{}: no batched kernel", t.name)).2;
        let (rows, cols) = (t.dims[1] as u32, t.dims[0] as u32);
        assert_eq!(cols % 8, 0, "{}: the batched kernel needs whole chunks of 8", t.name);
        // SAFETY: `count` table entries from tab, each a rows x cols matrix as stored; `count` inputs of
        // cols floats (stride xs, or 0 when shared) and `count` outputs of rows floats (stride ys) inside this
        // session's buffers.
        unsafe {
            self.mvp.launch(entry, (rows.div_ceil(8), count as u32, 1), (256, 1, 1), 0, self.ls(),
                            &[Arg::Ptr(tab), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y),
                              Arg::U32(ys as u32), Arg::U32(rows), Arg::U32(cols)])
        }
        .unwrap_or_else(|err| panic!("{}: {err}", t.name));
    }

    /// `hc_read` for the batch's m tokens.
    fn hc_read_batch(&self, p: &str, inject: bool, skip_norm: bool, m: usize) {
        self.mmq_y_tag.set((0, 0, 0, 0, 0));
        let c = &self.m.cfg;
        let (h, cs, rank) = (c.hidden, c.streams, c.hc_rank);
        let ch = h * cs;
        let bb = &self.bb;
        if !skip_norm && m >= 2 {
            // one launch for all rows (the same arithmetic as a launch a row)
            self.k2(self.nk("rmsnorm_groups_rows", "rmsnorm_groups_rows_f"), cs as u32, m as u32, 256, &[Arg::Ptr(bb.r.ptr), Arg::Ptr(self.sv(&format!("{p}_norm.weight"))), Arg::Ptr(bb.rn.ptr),
                                                                       Arg::U32(h as u32), Arg::F32(c.eps), Arg::U32(cs as u32)]);
        } else if !skip_norm {
            for j in 0..m {
                self.hc_norm(p, row(&bb.r, ch, j), row(&bb.rn, ch, j));
            }
        }
        let (w_inj, r_inj) = if inject { (self.w[&format!("{p}_inject.weight")].ptr, cs as u32) } else { (0, 0) };
        static MMA_HC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mma_hc = self.tensor_prompt && self.fast_order && m >= 16 && ch.is_multiple_of(64) && *MMA_HC.get_or_init(|| !std::env::var("SHADOWZERO_MMA_HC").is_ok_and(|v| v == "0"));
        if self.hc_q8 {
            if mma_hc {
                unsafe {
                    self.mvp.launch("mma_hc8_down_inject", ((rank as u32 + r_inj).div_ceil(64), (m as u32).div_ceil(32), 1), (128, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(self.w[&format!("{p}_down.weight")].ptr), Arg::Ptr(bb.down.ptr), Arg::U32(rank as u32),
                        Arg::U32(rank as u32), Arg::Ptr(w_inj), Arg::Ptr(bb.g.ptr), Arg::U32(r_inj), Arg::U32(cs as u32),
                        Arg::Ptr(bb.rn.ptr), Arg::U32(ch as u32), Arg::U32(ch as u32), Arg::F32(cs as f32), Arg::U32(m as u32),
                    ]).unwrap_or_else(|err| panic!("mma_hc8_down_inject: {err}"));
                }
            } else {
                for j0 in (0..m).step_by(COLS_MAX) {
                    let n = (m - j0).min(COLS_MAX) as u32;
                    let entry = if n == 1 { "hc8_down_inject_m1" } else if n <= 4 { "hc8_down_inject_m4" } else { "hc8_down_inject_cols" };
                    unsafe {
                        self.mvp.launch(entry, ((rank as u32 + r_inj).div_ceil(2), 1, 1), (256, 1, 1), 0, self.ls(), &[
                            Arg::Ptr(self.w[&format!("{p}_down.weight")].ptr), Arg::Ptr(row(&bb.down, rank, j0)), Arg::U32(rank as u32),
                            Arg::U32(rank as u32), Arg::Ptr(w_inj), Arg::Ptr(row(&bb.g, cs, j0)), Arg::U32(r_inj), Arg::U32(cs as u32),
                            Arg::Ptr(row(&bb.rn, ch, j0)), Arg::U32(ch as u32), Arg::U32(ch as u32), Arg::F32(cs as f32),
                            Arg::U32(n),
                        ]).unwrap_or_else(|err| panic!("{entry}: {err}"));
                    }
                }
            }
            if m >= 16 && self.tensor_prompt && rank.is_multiple_of(64) && ch.is_multiple_of(64) {
                unsafe {
                    self.mvp.launch("mma_hc8_cols", ((ch as u32).div_ceil(64), (m as u32).div_ceil(32), 1), (128, 1, 1), 0, self.ls(), &[
                        Arg::Ptr(self.w[&format!("{p}_up.weight")].ptr), Arg::Ptr(bb.down.ptr), Arg::U32(rank as u32),
                        Arg::Ptr(bb.up.ptr), Arg::U32(ch as u32), Arg::U32(ch as u32), Arg::U32(rank as u32), Arg::U32(m as u32),
                    ]).unwrap_or_else(|err| panic!("mma_hc8_cols: {err}"));
                }
                self.k2("hc_mix_rows", (h as u32).div_ceil(256), m as u32, 256, &[Arg::Ptr(bb.rn.ptr), Arg::Ptr(bb.up.ptr), Arg::Ptr(bb.u.ptr),
                                                                                 Arg::U32(h as u32), Arg::U32(cs as u32)]);
            } else {
                self.hc_up_mix(p, bb.down.ptr, rank, bb.rn.ptr, ch, bb.u.ptr, h, m);
            }
            return;
        }
        if mma_hc {
            // SAFETY: as the launch below, for all m inputs at once; the kernel guards the last row and token tiles.
            unsafe {
                self.mvp.launch("mma_hc_down_inject_bf16", ((rank as u32 + r_inj).div_ceil(64), (m as u32).div_ceil(32), 1), (128, 1, 1), 0, self.ls(), &[
                    Arg::Ptr(self.w[&format!("{p}_down.weight")].ptr), Arg::Ptr(bb.down.ptr), Arg::U32(rank as u32),
                    Arg::U32(rank as u32), Arg::Ptr(w_inj), Arg::Ptr(bb.g.ptr), Arg::U32(r_inj), Arg::U32(cs as u32),
                    Arg::Ptr(bb.rn.ptr), Arg::U32(ch as u32), Arg::U32(ch as u32), Arg::F32(cs as f32), Arg::U32(m as u32),
                ]).unwrap_or_else(|err| panic!("mma_hc_down_inject_bf16: {err}"));
            }
        }
        for j0 in (0..m).step_by(COLS_MAX).filter(|_| !mma_hc) {
            // SAFETY: rank + r_inj rows of ch BF16 weights; n inputs of ch floats in rn, n outputs of rank (down) and
            // cs (g) floats, from row j0.
            unsafe {
                let (entry, per_block) = if self.fast_order {
                    ("hc_down_inject_cols_fast_bf16", 2)
                } else {
                    ("hc_down_inject_cols_bf16", cols_rows_per_block("hc_down_inject_cols_bf16", rank + r_inj as usize))
                };
                self.mvp.launch(entry, ((rank as u32 + r_inj).div_ceil(per_block), 1, 1), (256, 1, 1), 0, self.ls(), &[
                    Arg::Ptr(self.w[&format!("{p}_down.weight")].ptr), Arg::Ptr(row(&bb.down, rank, j0)), Arg::U32(rank as u32),
                    Arg::U32(rank as u32), Arg::Ptr(w_inj), Arg::Ptr(row(&bb.g, cs, j0)), Arg::U32(r_inj), Arg::U32(cs as u32),
                    Arg::Ptr(row(&bb.rn, ch, j0)), Arg::U32(ch as u32), Arg::U32(ch as u32), Arg::F32(cs as f32),
                    Arg::U32((m - j0).min(COLS_MAX) as u32),
                ]).unwrap_or_else(|err| panic!("hc_down_inject_cols_bf16: {err}"));
            }
        }
        if self.fuse & 2 != 0 && self.fast_order {
            self.hc_up_mix(p, bb.down.ptr, rank, bb.rn.ptr, ch, bb.u.ptr, h, m);
            return;
        }
        self.mv_cols(&format!("{p}_up.weight"), bb.down.ptr, rank, bb.up.ptr, ch, m);
        self.k2("hc_mix_rows", (h as u32).div_ceil(256), m as u32, 256, &[Arg::Ptr(bb.rn.ptr), Arg::Ptr(bb.up.ptr), Arg::Ptr(bb.u.ptr),
                                                                         Arg::U32(h as u32), Arg::U32(cs as u32)]);
    }

    /// `hc_write_norm` (with the next norm) or `hc_write` (without) for the batch's m tokens.
    fn hc_write_batch(&self, next_norm: Option<&str>, m: usize) {
        let c = &self.m.cfg;
        let (h, cs) = (c.hidden, c.streams);
        let bb = &self.bb;
        if let Some(n) = next_norm {
            self.k2(self.nk("hc_write_rmsnorm_rows", "hc_write_rmsnorm_rows_f"), cs as u32, m as u32, 256, &[
                Arg::Ptr(bb.r.ptr), Arg::Ptr(bb.g.ptr), Arg::Ptr(bb.y.ptr), Arg::Ptr(self.sv(n)), Arg::Ptr(bb.rn.ptr),
                Arg::U32(h as u32), Arg::F32(c.eps), Arg::U32(cs as u32)]);
            return;
        }
        self.k2("hc_write", ((h * cs) as u32).div_ceil(256), m as u32, 256, &[
            Arg::Ptr(bb.r.ptr), Arg::Ptr(bb.g.ptr), Arg::Ptr(bb.y.ptr), Arg::U32(h as u32), Arg::U32(cs as u32)]);
    }

    pub(super) fn delta_batch(&self, l: usize, slot: usize, m: usize) {
        let c = &self.m.cfg;
        let p = format!("blk.{l}");
        let (h, vh, d) = (c.hidden, c.ssm_v_heads, c.ssm_head_dim);
        let (kd, vd) = (c.ssm_k_heads * d, vh * d);
        let ch = 2 * kd + vd;
        let bb = &self.bb;
        // a verify pass writes the recurrence's inputs straight into the rollback's slots for this state slot
        let on = self.replay.on.get();
        let (qkv_p, beta_p, alpha_p) = if on {
            let ba = self.replay.ba.ptr + (slot * MAX_VERIFY * 2 * vh * 4) as u64;
            (self.replay.qkv.ptr + (slot * MAX_VERIFY * ch * 4) as u64, ba, ba + (MAX_VERIFY * vh * 4) as u64)
        } else {
            (bb.qkv.ptr, bb.beta.ptr, bb.alpha.ptr)
        };
        self.multi_cols(l, slot, 0, on, m);
        if let Some(tree) = self.verify_tree {
            assert!(d == 128 && (vh == 3 * c.ssm_k_heads || vh == 2 * c.ssm_k_heads) && vd == vh * d, "tree verify requires DeltaNet d=128 and kh*3 (family) or kh*2 (Qwen4) = vh");
            let (s, conv) = self.delta[slot].as_ref().unwrap();
            let kh = c.ssm_k_heads;
            let parents = tree.parents_packed();
            self.k2("conv_silu_steps_tree_f", (ch as u32).div_ceil(256), m as u32, 256, &[
                Arg::Ptr(qkv_p), Arg::Ptr(conv.ptr), Arg::Ptr(self.sv(&format!("{p}.ssm_conv1d.weight"))),
                Arg::Ptr(bb.x.ptr), Arg::U32(ch as u32), Arg::U32(c.conv_k as u32), Arg::U32(parents),
            ]);
            self.k2("l2norm_qk_rows_f", (2 * kh) as u32, m as u32, 128, &[
                Arg::Ptr(bb.x.ptr), Arg::U32(kh as u32), Arg::U32(d as u32),
                Arg::F32((d as f32).sqrt()), Arg::U32(ch as u32),
            ]);
            // 3 value heads per key head on the family, 2 on Qwen4: the `_j2` twin stages J=2 and is otherwise identical.
            let tree_kname = if vh == 2 * kh { "delta_steps128_tree_kh2_j2" } else { "delta_steps128_tree_kh2" };
            self.k(tree_kname, (kh * 8) as u32, 64, &[
                // the tree kernel takes the convolved q/k/v rows from bb.x (the conv kernel above writes them) like its 3x twin did
                Arg::Ptr(bb.x.ptr), Arg::Ptr(bb.x.ptr + (kd * 4) as u64), Arg::Ptr(bb.x.ptr + (2 * kd * 4) as u64),
                Arg::U32(ch as u32), Arg::Ptr(beta_p), Arg::Ptr(alpha_p), Arg::U32(vh as u32),
                Arg::Ptr(self.sv(&format!("{p}.ssm_a"))), Arg::Ptr(self.sv(&format!("{p}.ssm_dt.bias"))), Arg::Ptr(s.ptr),
                Arg::Ptr(bb.o.ptr), Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(m as u32), Arg::U32(parents),
            ]);
            self.gated_norm_rows(&format!("{p}.ssm_norm.weight"), d, vh, vd, m);
        } else if d == 128 {
            // conv and norms token by token (the conv window moves), then the recurrence for all of them at once
            let (s, conv) = self.delta[slot].as_ref().unwrap();
            let kh = c.ssm_k_heads;
            // every (token, channel) its own thread, the same sums in the same order (`SHADOWZERO_CONV_PAR=0`: one thread a channel walking the tokens)
            if m >= 8 && !std::env::var("SHADOWZERO_CONV_PAR").is_ok_and(|v| v == "0") {
                self.k2(self.nk("conv_silu_steps_par", "conv_silu_steps_par_f"), (ch as u32).div_ceil(256), m as u32, 256, &[Arg::Ptr(qkv_p), Arg::Ptr(conv.ptr),
                                            Arg::Ptr(self.sv(&format!("{p}.ssm_conv1d.weight"))), Arg::Ptr(bb.x.ptr),
                                            Arg::U32(ch as u32), Arg::U32(c.conv_k as u32), Arg::U32(m as u32)]);
                self.k1("conv_state_update", ch, &[Arg::Ptr(qkv_p), Arg::Ptr(conv.ptr), Arg::U32(ch as u32), Arg::U32(c.conv_k as u32), Arg::U32(m as u32)]);
            } else {
                let conv_k = if self.tensor_prompt && conv_f32_on() { "conv_silu_steps_f" } else { "conv_silu_steps" };
                self.k1(conv_k, ch, &[Arg::Ptr(qkv_p), Arg::Ptr(conv.ptr),
                                      Arg::Ptr(self.sv(&format!("{p}.ssm_conv1d.weight"))), Arg::Ptr(bb.x.ptr),
                                      Arg::U32(ch as u32), Arg::U32(c.conv_k as u32), Arg::U32(m as u32)]);
            }
            self.k2(self.nk("l2norm_qk_rows", "l2norm_qk_rows_f"), (2 * kh) as u32, m as u32, 128, &[Arg::Ptr(bb.x.ptr), Arg::U32(kh as u32), Arg::U32(d as u32),
                                                                       Arg::F32((d as f32).sqrt()), Arg::U32(ch as u32)]);
            if self.fuse & 4 != 0 {
                // the recurrence and the head's gated RMSNorm in one kernel
                self.k("delta_steps128_gn", vh as u32, 128, &[
                    Arg::Ptr(bb.x.ptr), Arg::Ptr(bb.x.ptr + (kd * 4) as u64), Arg::Ptr(bb.x.ptr + (2 * kd * 4) as u64),
                    Arg::U32(ch as u32), Arg::Ptr(beta_p), Arg::Ptr(alpha_p), Arg::U32(vh as u32),
                    Arg::Ptr(self.sv(&format!("{p}.ssm_a"))), Arg::Ptr(self.sv(&format!("{p}.ssm_dt.bias"))), Arg::Ptr(s.ptr),
                    Arg::Ptr(bb.o.ptr), Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(m as u32), Arg::Ptr(bb.z.ptr),
                    Arg::Ptr(self.sv(&format!("{p}.ssm_norm.weight"))), Arg::F32(c.eps)]);
            } else {
                static DELTA_CHUNK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if m >= 64 && m <= BIG_BATCH && *DELTA_CHUNK.get_or_init(|| std::env::var("SHADOWZERO_DELTA_CHUNK").is_ok_and(|v| v == "1")) {
                    let nch = m.div_ceil(64) as u32;
                    self.k2("delta_chunk_prep", nch, vh as u32, 256, &[
                        Arg::Ptr(bb.x.ptr), Arg::Ptr(bb.x.ptr + (kd * 4) as u64), Arg::Ptr(beta_p), Arg::Ptr(alpha_p),
                        Arg::Ptr(self.sv(&format!("{p}.ssm_a"))), Arg::Ptr(self.sv(&format!("{p}.ssm_dt.bias"))), Arg::Ptr(self.dscr.ptr),
                        Arg::U32(ch as u32), Arg::U32(vh as u32), Arg::U32(kh as u32), Arg::U32(vh as u32), Arg::U32(m as u32)]);
                    self.k2("delta_chunk_run", vh as u32, (d / 16) as u32, 256, &[
                        Arg::Ptr(bb.x.ptr), Arg::Ptr(bb.x.ptr + (kd * 4) as u64), Arg::Ptr(bb.x.ptr + (2 * kd * 4) as u64), Arg::Ptr(self.dscr.ptr),
                        Arg::Ptr(s.ptr), Arg::Ptr(bb.o.ptr), Arg::U32(ch as u32), Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(vh as u32), Arg::U32(m as u32)]);
                    self.gated_norm_rows(&format!("{p}.ssm_norm.weight"), d, vh, vd, m);
                } else {
                static DELTA_X8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let x8 = m >= 16 && *DELTA_X8.get_or_init(|| std::env::var("SHADOWZERO_DELTA_X8").is_ok_and(|v| v == "1"));
                // the float recurrence on 512 threads, four to a column of the state (`delta_steps128_f4`, bit-identical; `SHADOWZERO_DELTA_F4=0` keeps the 128-thread kernel)
                let kname = if x8 { "delta_steps128_x8" } else if std::env::var("SHADOWZERO_DELTA_F32").is_ok_and(|v| v == "0") { "delta_steps128" } else if std::env::var("SHADOWZERO_DELTA_PF").is_ok_and(|v| v == "1") { self.nk("delta_steps128", "delta_steps128_fp") } else { self.nk("delta_steps128", "delta_steps128_f") };
                static DELTA_F4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let (kname, kthreads) = if kname == "delta_steps128_f" && *DELTA_F4.get_or_init(|| !std::env::var("SHADOWZERO_DELTA_F4").is_ok_and(|v| v == "0")) { ("delta_steps128_f4", 512) } else { (kname, if x8 { 1024 } else { 128 }) };
                // the value heads of a key head in one thread, 8 tokens' inputs copied ahead (`delta_steps128_kh2`, bit-identical to f4, 1.08x standalone; `SHADOWZERO_DELTA_KH=0` keeps f4).
                // A model with two value heads per key head (Qwen4-35B-A3B) gets the `_j2` kernels, which stage J=2 instead of 3; the family's 3x path keeps its exact kernels.
                static DELTA_KH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let kh_ratio = if vh == 3 * kh { 3 } else if vh == 2 * kh { 2 } else { 0 };
                let kh_ok = kname == "delta_steps128_f4" && kh_ratio != 0 && d == 128 && vd == vh * d && *DELTA_KH.get_or_init(|| !std::env::var("SHADOWZERO_DELTA_KH").is_ok_and(|v| v == "0"));
                let (kname, kgrid, kthreads) = if kh_ok { (if kh_ratio == 3 { "delta_steps128_kh2" } else { "delta_steps128_kh2_j2" }, (kh * 8) as u32, 64) } else { (kname, vh as u32, kthreads) };
                self.k(kname, kgrid, kthreads, &[
                    Arg::Ptr(bb.x.ptr), Arg::Ptr(bb.x.ptr + (kd * 4) as u64), Arg::Ptr(bb.x.ptr + (2 * kd * 4) as u64),
                    Arg::U32(ch as u32), Arg::Ptr(beta_p), Arg::Ptr(alpha_p), Arg::U32(vh as u32),
                    Arg::Ptr(self.sv(&format!("{p}.ssm_a"))), Arg::Ptr(self.sv(&format!("{p}.ssm_dt.bias"))), Arg::Ptr(s.ptr),
                    Arg::Ptr(bb.o.ptr), Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(m as u32)]);
                self.gated_norm_rows(&format!("{p}.ssm_norm.weight"), d, vh, vd, m);
                }
            }
        } else {
            for j in 0..m {
                self.delta_mid(l, slot, qkv_p + (j * ch * 4) as u64, row(&bb.z, vd, j), beta_p + (j * vh * 4) as u64,
                               alpha_p + (j * vh * 4) as u64, row(&bb.o, vd, j));
            }
        }
        self.mv_cols(&format!("{p}.ssm_out.weight"), bb.o.ptr, vd, bb.y.ptr, h, m);
    }

    /// Attention for the batch's tokens at positions p0..p0 + m: v and the indexer keys go straight into the caches
    /// (consecutive positions are consecutive rows), then each token attends over the positions up to its own.
    pub(super) fn attention_batch(&mut self, l: usize, slot: usize, p0: usize, m: usize) {
        let c = &self.m.cfg;
        let p = format!("blk.{l}");
        let h = c.hidden;
        let (qd, kvd, id) = (c.n_head * c.head_dim, c.n_kv_head * c.head_dim, c.idx_dim);
        let iqd = c.idx_heads * id;
        {
            let bb = &self.bb;
            let at = self.attn[slot].as_ref().unwrap();
            self.mv_cols(&format!("{p}.attn_q.weight"), bb.u.ptr, h, bb.qg.ptr, 2 * qd, m);
            self.mv_cols(&format!("{p}.attn_k.weight"), bb.u.ptr, h, bb.kk.ptr, kvd, m);
            if let Some(vq) = self.kv_fmt.v_quant_kernel() {
                // bb.ao holds m * qd >= m * kvd floats and is unused until attention writes outputs after V is quantized
                self.mv_cols(&format!("{p}.attn_v.weight"), bb.u.ptr, h, bb.ao.ptr, kvd, m);
                self.k2(vq, c.n_kv_head as u32, m as u32, 128, &[
                    Arg::Ptr(bb.ao.ptr), Arg::Ptr(at.v.ptr), Arg::U32(p0 as u32),
                    Arg::U32(c.n_kv_head as u32), Arg::U32(c.head_dim as u32), Arg::U32(m as u32)]);
            } else {
                let v_dst = at.v.ptr + (p0 * kvd * 4) as u64;
                self.mv_cols(&format!("{p}.attn_v.weight"), bb.u.ptr, h, v_dst, kvd, m);
            }
            self.mv_cols(&format!("{p}.indexer.q_proj.weight"), bb.u.ptr, h, bb.iq.ptr, iqd, m);
            self.mv_cols(&format!("{p}.indexer.k_proj.weight"), bb.u.ptr, h, at.raw.ptr + (p0 * id * 4) as u64, id, m);
        }
        let ratio = c.compress[l].max(1);
        if let Some(tree) = self.verify_tree {
            assert!(self.trace.is_none(), "tree verify cannot run with trace enabled");
            let (nh, nkv, hd) = (c.n_head, c.n_kv_head, c.head_dim);
            let (rd, th, eps) = (c.rope_dims as u32, c.rope_theta as f32, c.eps);
            let at = self.attn[slot].as_ref().unwrap();
            let bb = &self.bb;
            let exact_k = self.kv_fmt.qgk_kernel(false, true);
            let fast_k = self.kv_fmt.qgk_kernel(true, true);
            let qgk = if !rope_f32_on() { exact_k } else { self.nk(exact_k, fast_k) };
            if qgk == fast_k {
                self.k("rope_pow_table", 1, 128, &[Arg::F32(th), Arg::U32(rd)]);
            }
            let depths = tree.depths_packed();
            self.k2(qgk, (nh + nkv) as u32, m as u32, 128, &[
                Arg::Ptr(bb.qg.ptr), Arg::Ptr(bb.q.ptr), Arg::Ptr(bb.gate.ptr), Arg::Ptr(self.sv(&format!("{p}.attn_q_norm.weight"))),
                Arg::Ptr(bb.kk.ptr), Arg::Ptr(at.k.ptr), Arg::Ptr(self.sv(&format!("{p}.attn_k_norm.weight"))),
                Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                Arg::U32(rd), Arg::F32(th), Arg::U32(depths),
            ]);
            let keep = c.idx_budget / ratio;
            let (anc_lo, anc_hi) = tree.anc_masks();
            if p0 / ratio <= keep {
                let dense_f32 = self.tensor_prompt && att_f32_on();
                assert!(dense_f32 && m <= 2 * ATT_ROWS, "tree verify dense attention requires tensor_prompt + att_f32_on");
                let group = nh / nkv;
                let tcd = self.kv_fmt.supports_tc_k() && hd % 16 == 0 && hd <= 256 && att_tcd_on();
                let hb = if tcd { 8.min(group) } else { att_hb().min(group) };
                let dk = self.kv_fmt.dense_rows_kernel(tcd, true);
                self.k2(dk, (nkv * group.div_ceil(hb)) as u32, m as u32, 256, &[
                    Arg::Ptr(bb.q.ptr), Arg::Ptr(at.k.ptr), Arg::Ptr(at.v.ptr), Arg::U32((p0 + m) as u32),
                    Arg::Ptr(bb.gate.ptr), Arg::Ptr(bb.ao.ptr), Arg::Ptr(bb.att.ptr),
                    Arg::U32(self.cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32),
                    Arg::U32(nh as u32), Arg::U32(hb as u32), Arg::U32(p0 as u32), Arg::U32(anc_lo), Arg::U32(anc_hi),
                ]);
            } else {
                assert!(!sel_cpu_on() && m <= sel_rows(), "tree verify sparse attention requires GPU block selection");
                let sstride = self.cap / ratio + 1;
                let tstride_eff = c.idx_budget + ratio + m;
                let idx_heads = c.idx_heads;
                self.k2("head_norm_rope_rows_tree", idx_heads as u32, m as u32, 128, &[
                    Arg::Ptr(bb.iq.ptr), Arg::U32(id as u32), Arg::U32(iqd as u32), Arg::Ptr(bb.sel_iqn.ptr), Arg::U32(id as u32),
                    Arg::U32(iqd as u32), Arg::Ptr(self.sv(&format!("{p}.indexer.q_norm.weight"))), Arg::U32(id as u32), Arg::F32(eps),
                    Arg::U32(p0 as u32), Arg::U32(rd), Arg::F32(th), Arg::U32(depths),
                ]);
                let max_nb = p0 / ratio;
                let n0_aligned = (max_nb * ratio) as u32;
                let idx_kernel = if self.tensor_prompt && idx_f32_on() { "index_scores_rows_f32" } else { "index_scores_rows" };
                if idx_kernel == "index_scores_rows_f32" && idx_heads <= 4 && id % 4 == 0 && id <= 256 && idx_v2_on() {
                    self.k2("index_scores_rows_f32v2", (max_nb as u32).div_ceil(256), m.div_ceil(4) as u32, 128, &[
                        Arg::Ptr(bb.sel_iqn.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(bb.sel_scores.ptr), Arg::U32(n0_aligned),
                        Arg::U32(ratio as u32), Arg::U32(idx_heads as u32), Arg::U32(id as u32), Arg::U32(iqd as u32),
                        Arg::U32(sstride as u32), Arg::U32(m as u32),
                    ]);
                } else {
                    self.k2(idx_kernel, (max_nb as u32).div_ceil(256), m as u32, 256, &[
                        Arg::Ptr(bb.sel_iqn.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(bb.sel_scores.ptr), Arg::U32(n0_aligned),
                        Arg::U32(ratio as u32), Arg::U32(idx_heads as u32), Arg::U32(id as u32), Arg::U32(iqd as u32),
                        Arg::U32(sstride as u32),
                    ]);
                }
                let lens = bb.sel_toks.ptr + (sel_rows() * tstride_eff * 4) as u64;
                self.k2("select_blocks_tree_rows", m as u32, 1, 256, &[
                    Arg::Ptr(bb.sel_scores.ptr), Arg::Ptr(bb.sel_toks.ptr), Arg::Ptr(lens), Arg::U32(sstride as u32),
                    Arg::U32(tstride_eff as u32), Arg::U32(p0 as u32), Arg::U32(ratio as u32), Arg::U32(keep as u32),
                    Arg::U32(anc_lo), Arg::U32(anc_hi),
                ]);
                let per_launch = (ATT_ROWS * self.cap / tstride_eff).clamp(1, sel_rows());
                for r0 in (0..m).step_by(per_launch) {
                    let n = (m - r0).min(per_launch);
                    let group = nh / nkv;
                    let args = [
                        Arg::Ptr(row(&bb.q, qd, r0)), Arg::Ptr(at.k.ptr), Arg::Ptr(at.v.ptr), Arg::Ptr(row(&bb.sel_toks, tstride_eff, r0)),
                        Arg::U32(tstride_eff as u32), Arg::Ptr(lens + (r0 * 4) as u64), Arg::Ptr(row(&bb.gate, qd, r0)),
                        Arg::Ptr(row(&bb.ao, qd, r0)), Arg::Ptr(bb.att.ptr), Arg::U32(tstride_eff as u32), Arg::U32(nkv as u32),
                        Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32),
                    ];
                    if hd % 16 == 0 && hd <= 256 {
                        let hb = att_hb().min(group);
                        let f32_on = self.tensor_prompt && att_f32_on();
                        let v2 = f32_on && att_v2_on();
                        let v3 = v2 && group <= 12 && att_v3_on();
                        let tc_mode = att_tc_mode();
                        let tc = self.kv_fmt.supports_tc_k() && v3 && tc_mode != 0;
                        if self.kv_fmt != KvFormat::F32 {
                            if v3 {
                                let mut a = args.to_vec();
                                a.push(Arg::U32(group as u32));
                                self.k2(self.kv_fmt.group_sel_v3_kernel(tc), nkv as u32, n as u32, 256, &a);
                            } else {
                                self.k2(self.kv_fmt.sel_rows_kernel(), nh as u32, n as u32, 256, &args);
                            }
                        } else {
                            let mut a = args.to_vec();
                            a.push(Arg::U32(hb as u32));
                            let tc2 = tc && hd == 256 && tc_mode == 2;
                            let kernel = if tc2 { "attention_group_sel_rows_tc2" } else if tc { "attention_group_sel_rows_tc" } else if v3 { "attention_group_sel_rows_v3" } else if v2 { "attention_group_sel_rows_v2" } else if f32_on { "attention_group_sel_rows_f32" } else { "attention_group_sel_rows" };
                            let hb = if v3 { group } else if v2 { 4 } else { hb };
                            self.k2(kernel, (nkv * group.div_ceil(hb)) as u32, n as u32, 256, &a);
                        }
                    } else {
                        self.k2(self.kv_fmt.sel_rows_kernel(), nh as u32, n as u32, 256, &args);
                    }
                }
            }
        } else if self.trace.is_none() {
            // the tokens before the first one that needs the sparse selection: everything per token in one launch per step, in
            // token order; the rest select their positions sel_rows() at a time (one scores download for each group)
            let (nh, nkv, hd) = (c.n_head, c.n_kv_head, c.head_dim);
            let (rd, th, eps) = (c.rope_dims as u32, c.rope_theta as f32, c.eps);
            let done = self.attn[slot].as_ref().unwrap().nblocks;
            static ONE_LAUNCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let one = *ONE_LAUNCH.get_or_init(|| !std::env::var("SHADOWZERO_POOL_BATCH").is_ok_and(|v| v == "0"));
            if !one {
                for blk in done..(p0 + m) / ratio {
                    let at = self.attn[slot].as_ref().unwrap();
                    self.k("pool_block", 1, 128, &[
                        Arg::Ptr(at.raw.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(self.sv(&format!("{p}.indexer.k_norm.weight"))),
                        Arg::U32(blk as u32), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th)]);
                }
            } else if (p0 + m) / ratio > done {
                // one launch for all the blocks this pass completes (it was one each)
                let at = self.attn[slot].as_ref().unwrap();
                self.k("pool_blocks", ((p0 + m) / ratio - done) as u32, 128, &[
                    Arg::Ptr(at.raw.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(self.sv(&format!("{p}.indexer.k_norm.weight"))),
                    Arg::U32(done as u32), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th)]);
            }
            self.attn[slot].as_mut().unwrap().nblocks = (p0 + m) / ratio;
            let bb = &self.bb;
            let at = self.attn[slot].as_ref().unwrap();
            let exact_k = self.kv_fmt.qgk_kernel(false, false);
            let fast_k = self.kv_fmt.qgk_kernel(true, false);
            let qgk = if !rope_f32_on() { exact_k } else { self.nk(exact_k, fast_k) };
            if qgk == fast_k {
                // the float kernel reads base^(2i / dims) from a table made here (a one-block launch)
                self.k("rope_pow_table", 1, 128, &[Arg::F32(th), Arg::U32(rd)]);
            }
            self.k2(qgk, (nh + nkv) as u32, m as u32, 128, &[
                Arg::Ptr(bb.qg.ptr), Arg::Ptr(bb.q.ptr), Arg::Ptr(bb.gate.ptr), Arg::Ptr(self.sv(&format!("{p}.attn_q_norm.weight"))),
                Arg::Ptr(bb.kk.ptr), Arg::Ptr(at.k.ptr), Arg::Ptr(self.sv(&format!("{p}.attn_k_norm.weight"))),
                Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                Arg::U32(rd), Arg::F32(th)]);
            let keep = c.idx_budget / ratio;
            // the first token with more complete blocks than the budget keeps
            let jt = (0..m).find(|&j| (p0 + j + 1) / ratio > keep).unwrap_or(m);
            // the first positions attend every earlier token: float scores and sums with the key loads shared over `hb` heads a block (`SHADOWZERO_ATT_F32=0`: the double kernel,
            // a block a head); the float scratch holds twice the rows
            let dense_f32 = self.tensor_prompt && att_f32_on();
            let dense_rows = if dense_f32 { 2 * ATT_ROWS } else { ATT_ROWS };
            for j0 in (0..jt).step_by(dense_rows) {
                let n = (jt - j0).min(dense_rows);
                if dense_f32 {
                    let group = nh / nkv;
                    // the scores on the tensor cores (`SHADOWZERO_ATT_TCD=1`, fp16 inputs; the block's heads are the product's 8 columns): docs/STATUS.md 2026-11-06 (52)
                    let tcd = self.kv_fmt.supports_tc_k() && hd % 16 == 0 && hd <= 256 && att_tcd_on();
                    let hb = if tcd { 8.min(group) } else { att_hb().min(group) };
                    let dk = self.kv_fmt.dense_rows_kernel(tcd, false);
                    self.k2(dk, (nkv * group.div_ceil(hb)) as u32, n as u32, 256, &[
                        Arg::Ptr(row(&bb.q, qd, j0)), Arg::Ptr(at.k.ptr), Arg::Ptr(at.v.ptr), Arg::U32((p0 + j0 + 1) as u32),
                        Arg::Ptr(row(&bb.gate, qd, j0)), Arg::Ptr(row(&bb.ao, qd, j0)), Arg::Ptr(bb.att.ptr),
                        Arg::U32(self.cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32),
                        Arg::U32(nh as u32), Arg::U32(hb as u32)]);
                    continue;
                }
                self.k2(self.kv_fmt.rows_kernel(), nh as u32, n as u32, 256, &[
                    Arg::Ptr(row(&bb.q, qd, j0)), Arg::Ptr(at.k.ptr), Arg::Ptr(at.v.ptr), Arg::U32((p0 + j0 + 1) as u32),
                    Arg::Ptr(row(&bb.gate, qd, j0)), Arg::Ptr(row(&bb.ao, qd, j0)), Arg::Ptr(bb.att.ptr),
                    Arg::U32(self.cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32((nh / nkv) as u32),
                    Arg::U32(nh as u32)]);
            }
            // the same kernels, inputs and tie-breaking as `attention_mid`, so the same numbers: per token the indexer's query and
            // block scores, then (after one download for the group) the selection, then attention over the selected positions
            let sstride = self.cap / ratio + 1;
            let tstride = c.idx_budget + ratio;
            let idx_heads = c.idx_heads;
            let sel_time = sel_time_on();
            // `SHADOWZERO_SEL_CPU=1`: the host selects (download, select_nth, upload per group), as before
            let sel_cpu = sel_cpu_on();
            let (mut t_launch, mut t_down, mut t_cpu, mut t_up, mut groups) = (0f64, 0f64, 0f64, 0f64, 0usize);
            let t_all = std::time::Instant::now();
            let mut j = jt;
            while j < m {
                let tg = std::time::Instant::now();
                let e = (j + sel_rows()).min(m);
                // the group's rows in two launches: the indexer queries, then every row's block scores
                self.k2("head_norm_rope_rows", idx_heads as u32, (e - j) as u32, 128, &[
                    Arg::Ptr(row(&bb.iq, iqd, j)), Arg::U32(id as u32), Arg::U32(iqd as u32), Arg::Ptr(bb.sel_iqn.ptr), Arg::U32(id as u32),
                    Arg::U32(iqd as u32), Arg::Ptr(self.sv(&format!("{p}.indexer.q_norm.weight"))), Arg::U32(id as u32), Arg::F32(eps),
                    Arg::U32((p0 + j) as u32), Arg::U32(rd), Arg::F32(th)]);
                let max_nb = (p0 + e) / ratio;
                // float dot products (with `--tensor-prompt`; `SHADOWZERO_IDX_F32=0` keeps the double ones that the card's FP64 rate bounds): a tie while the copies paced the
                // pass, +2-7% with the device planner (docs/STATUS.md 2026-11-04), at the cost of a different (not a worse) reply
                let idx_kernel = if self.tensor_prompt && idx_f32_on() { "index_scores_rows_f32" } else { "index_scores_rows" };
                // register-blocked (4 rows, 2 key blocks a thread; the same scores bit for bit): `SHADOWZERO_IDX_V2=0` keeps the one-thread-a-block kernel
                if idx_kernel == "index_scores_rows_f32" && idx_heads <= 4 && id % 4 == 0 && id <= 256 && idx_v2_on() {
                    self.k2("index_scores_rows_f32v2", (max_nb as u32).div_ceil(256), (e - j).div_ceil(4) as u32, 128, &[
                        Arg::Ptr(bb.sel_iqn.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(bb.sel_scores.ptr), Arg::U32((p0 + j + 1) as u32),
                        Arg::U32(ratio as u32), Arg::U32(idx_heads as u32), Arg::U32(id as u32), Arg::U32(iqd as u32),
                        Arg::U32(sstride as u32), Arg::U32((e - j) as u32)]);
                } else {
                self.k2(idx_kernel, (max_nb as u32).div_ceil(256), (e - j) as u32, 256, &[
                    Arg::Ptr(bb.sel_iqn.ptr), Arg::Ptr(at.blocks.ptr), Arg::Ptr(bb.sel_scores.ptr), Arg::U32((p0 + j + 1) as u32),
                    Arg::U32(ratio as u32), Arg::U32(idx_heads as u32), Arg::U32(id as u32), Arg::U32(iqd as u32),
                    Arg::U32(sstride as u32)]);
                }
                let lens = bb.sel_toks.ptr + (sel_rows() * tstride * 4) as u64;
                if !sel_cpu {
                    // the selection on the GPU (the same choice as the host's below): no download, no host work, the group's launches queue behind each other
                    self.k2("select_blocks_rows", (e - j) as u32, 1, 256, &[
                        Arg::Ptr(bb.sel_scores.ptr), Arg::Ptr(bb.sel_toks.ptr), Arg::Ptr(lens), Arg::U32(sstride as u32), Arg::U32(tstride as u32),
                        Arg::U32((p0 + j + 1) as u32), Arg::U32(ratio as u32), Arg::U32(keep as u32)]);
                } else {
                let mut sb = vec![0u8; (e - j) * sstride * 4];
                t_launch += tg.elapsed().as_secs_f64();
                let td = std::time::Instant::now();
                self.download(bb.sel_scores.ptr, &mut sb);
                t_down += td.elapsed().as_secs_f64();
                let tc = std::time::Instant::now();
                let all = floats(&sb);
                let mut toks_host = vec![0u32; (e - j) * tstride];
                let mut ntoks = Vec::with_capacity(e - j);
                for jj in j..e {
                    let r = jj - j;
                    let n = p0 + jj + 1;
                    let nb = n / ratio;
                    let mut scored: Vec<(f32, usize)> = all[r * sstride..r * sstride + nb].iter().copied().zip(0..nb).collect();
                    let by_score = |a: &(f32, usize), b: &(f32, usize)| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1));
                    // the `keep` best blocks, by score then block number: a total order, so the set is the full sort's
                    scored.select_nth_unstable_by(keep - 1, by_score);
                    let mut toks: Vec<u32> = scored[..keep].iter().flat_map(|&(_, blk)| (blk * ratio) as u32..((blk + 1) * ratio) as u32).collect();
                    toks.extend((nb * ratio) as u32..n as u32);
                    toks.sort_unstable();
                    toks_host[r * tstride..r * tstride + toks.len()].copy_from_slice(&toks);
                    ntoks.push(toks.len());
                }
                // the selections, then their lengths (one word each) after the sel_rows() rows
                t_cpu += tc.elapsed().as_secs_f64();
                let tu = std::time::Instant::now();
                toks_host.resize(sel_rows() * tstride + sel_rows(), 0);
                for (r, &n) in ntoks.iter().enumerate() {
                    toks_host[sel_rows() * tstride + r] = n as u32;
                }
                self.upload_to(bb.sel_toks.ptr, &toks_host.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                t_up += tu.elapsed().as_secs_f64();
                }
                groups += 1;
                // a row needs only its selection's length of scratch (tstride), not the context's (cap): more rows a launch
                let per_launch = (ATT_ROWS * self.cap / tstride).clamp(1, sel_rows());
                for r0 in (0..e - j).step_by(per_launch) {
                    let n = (e - j - r0).min(per_launch);
                    let group = nh / nkv;
                    let args = [
                        Arg::Ptr(row(&bb.q, qd, j + r0)), Arg::Ptr(at.k.ptr), Arg::Ptr(at.v.ptr), Arg::Ptr(row(&bb.sel_toks, tstride, r0)),
                        Arg::U32(tstride as u32), Arg::Ptr(lens + (r0 * 4) as u64), Arg::Ptr(row(&bb.gate, qd, j + r0)),
                        Arg::Ptr(row(&bb.ao, qd, j + r0)), Arg::Ptr(bb.att.ptr), Arg::U32(tstride as u32), Arg::U32(nkv as u32),
                        Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32)];
                    if hd % 16 == 0 && hd <= 256 {
                        // the heads of a GQA group share each position's K and V reads, `hb` of them a block
                        let hb = att_hb().min(group);
                        // float scores, softmax and weighted sum (with `--tensor-prompt`; `SHADOWZERO_ATT_F32=0` keeps the double kernel, FP64-bound at 74% of the pipe): a tie while the
                        // copies paced the pass, +2-7% with the device planner (docs/STATUS.md 2026-11-04)
                        let f32_on = self.tensor_prompt && att_f32_on();
                        // the profile-built kernel (4 heads a block, 4 tokens a thread, shuffles, exp folded into the weighted sum): `SHADOWZERO_ATT_V2=0` keeps the first float kernel
                        let v2 = f32_on && att_v2_on();
                        // all of the KV group's heads in one block: K and V are read once for the group, not once for each 4 heads (`SHADOWZERO_ATT_V3=0` off): +3.2-3.8%
                        let v3 = v2 && group <= 12 && att_v3_on();
                        // the scores on the tensor cores (fp16 inputs, fp32 sums; `SHADOWZERO_ATT_TC=0` keeps the fp32 FMA scores): docs/STATUS.md 2026-11-06 (50)
                        let tc_mode = att_tc_mode();
                        let tc = self.kv_fmt.supports_tc_k() && v3 && tc_mode != 0;
                        if self.kv_fmt != KvFormat::F32 {
                            if v3 {
                                let mut a = args.to_vec();
                                a.push(Arg::U32(group as u32));
                                self.k2(self.kv_fmt.group_sel_v3_kernel(tc), nkv as u32, n as u32, 256, &a);
                            } else {
                                self.k2(self.kv_fmt.sel_rows_kernel(), nh as u32, n as u32, 256, &args);
                            }
                        } else {
                            let mut a = args.to_vec();
                            a.push(Arg::U32(hb as u32));
                            // `SHADOWZERO_ATT_TC=2`: the weighted sum on the tensor cores as well (STATUS 2026-11-06 (51))
                            let tc2 = tc && hd == 256 && tc_mode == 2;
                            let kernel = if tc2 { "attention_group_sel_rows_tc2" } else if tc { "attention_group_sel_rows_tc" } else if v3 { "attention_group_sel_rows_v3" } else if v2 { "attention_group_sel_rows_v2" } else if f32_on { "attention_group_sel_rows_f32" } else { "attention_group_sel_rows" };
                            let hb = if v3 { group } else if v2 { 4 } else { hb };
                            self.k2(kernel, (nkv * group.div_ceil(hb)) as u32, n as u32, 256, &a);
                        }
                    } else {
                        self.k2(self.kv_fmt.sel_rows_kernel(), nh as u32, n as u32, 256, &args);
                    }
                }
                j = e;
            }
            if sel_time {
                eprintln!("SEL L{l} m={m} groups {groups}: total {:.1} ms = launch {:.1} + download(wait) {:.1} + cpu select {:.1} + upload {:.1} (rest = attention launches)",
                          t_all.elapsed().as_secs_f64() * 1e3, t_launch * 1e3, t_down * 1e3, t_cpu * 1e3, t_up * 1e3);
            }
        } else {
            for j in 0..m {
                let bb = &self.bb;
                let (qg, kk, iq, ao) = (row(&bb.qg, 2 * qd, j), row(&bb.kk, kvd, j), row(&bb.iq, iqd, j), row(&bb.ao, qd, j));
                self.attention_mid(l, slot, p0 + j, qg, kk, iq, ao);
            }
        }
        self.mv_cols(&format!("{p}.attn_output.weight"), self.bb.ao.ptr, qd, self.bb.y.ptr, h, m);
    }

    /// The MoE for the batch's m tokens: the router and the shared expert for all of them at once, one read of their
    /// router logits, then the union of their routed experts into the VRAM cache (the misses beyond the layer's free
    /// slots into `batch_scratch`) - in groups of consecutive tokens whose misses fit together - and each token's
    /// routed experts and combine.
    /// The router (and the shared expert's gate logit) for the batch's m tokens.
    fn moe_router_batch(&self, l: usize, m: usize) {
        // the router and the shared expert's gate logit: one launch
        self.multi_cols(l, l, 1, false, m);
    }

    /// Whether this pass's MoE is routed and planned on the device (`SHADOWZERO_PREFILL_DEVPLAN=1`): a long prompt's staged pass, plain routing, the tensor-core expert kernels.
    fn dev_plan_ok(&self, m: usize, infos: &[TensorInfo]) -> bool {
        if stage_time_level() == 2 {
            eprintln!("DEVPLAN? devplan {} sp {} m {} bias {} cpu {} pipe {} accept {} vres {} replay {} rlog {} mma {}", self.devplan, self.sp.is_some(), m, self.router_bias, self.cpu.is_some(),
                      self.pipe_active, self.accept_moe, self.verify_resident, self.replay.on.get(), self.route_log.is_some(), self.mma_experts_ok(infos));
        }
        self.devplan && self.sp.is_some() && m > MAX_VERIFY && m <= BIG_BATCH_MAX && self.router_bias == 0.0 && self.cpu.is_none() && !self.pipe_active
            && !self.replay.on.get() && self.route_log.is_none() && (self.mma_experts_ok(infos) || (self.exl3_mma_experts(infos) && exl3_devplan_on()))
            && self.m.cfg.n_expert <= 512 && self.m.cfg.n_expert_used <= 16
    }

    /// Dispatches the device top-k MoE router for `m` rows: uses `route_topk_rows_f32` in fast mode (`--tensor-prompt`)
    /// unless disabled (`SHADOWZERO_ROUTE_F32=0`) or checking bit-exact routing parity (`SHADOWZERO_DEVPLAN_CHECK`).
    fn launch_route_topk(&self, m: usize, tidx_ptr: u64, weights_ptr: u64, cnt_ptr: u64) {
        let c = &self.m.cfg;
        let (k, ne) = (c.n_expert_used, c.n_expert);
        assert!(ne <= 512 && k <= 16, "route_topk_rows: {ne} experts, top {k}");
        let route_args = [
            Arg::Ptr(self.bb.rl.ptr), Arg::Ptr(tidx_ptr), Arg::Ptr(weights_ptr), Arg::Ptr(cnt_ptr),
            Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32),
        ];
        if route_uniform_on() {
            self.k1("route_uniform_rows", m * k, &route_args);
        } else if route_1t_on() {
            self.k1("route_topk_rows_1t", m, &route_args);
        } else if self.tensor_prompt && route_f32_on() && devplan_check_mode() == 0 {
            self.k("route_topk_rows_f32", m.div_ceil(8) as u32, 256, &route_args);
        } else {
            self.k("route_topk_rows", m.div_ceil(8) as u32, 256, &route_args);
        }
    }

    /// Routes (`route_topk_rows`) and plans (`plan_scan`, `plan_fill`) layer l's m tokens on the device, into `bb.gtab` in the layout `routed_grouped` reads, with room
    /// for the most groups a phase can have; the host sends only the per-expert tables (where each expert is, and whether it is resident), which do not depend on the routing.
    fn dev_plan(&mut self, l: usize, half_idx: usize, m: usize, sizes: &[usize], chunk_n: usize) -> GroupedPlan {
        let c = &self.m.cfg;
        let (k, ne) = (c.n_expert_used, c.n_expert);
        let g = ne + (m * k).div_ceil(chunk_n);
        let rec = 4 * (1 + 2 * chunk_n);
        let (a0, a1) = (0usize, 3 * g * 8);
        let (r0, r1) = (a1 + 3 * g * 8, a1 + 3 * g * 8 + 3 * g * rec);
        let w = r1 + 3 * g * rec;
        let counts = w + m * k * 4;
        assert!(counts + m * 4 <= self.bb.gtab.bytes, "device plan: {} bytes of tables", counts + m * 4);
        let p = half_idx & 1;
        let arena = self.cache.arena.as_ref().unwrap().ptr;
        let half = self.sp.as_ref().unwrap().base + (p * ne * self.cache.slot_bytes) as u64;
        let part = [0u64, sizes[0] as u64, (sizes[0] + sizes[1]) as u64];
        let mut eaddr: Vec<u8> = Vec::with_capacity(3 * ne * 8);
        let mut copied = vec![0u8; ne.next_multiple_of(4)];
        for pt in 0..3 {
            for e in 0..ne {
                let base = match self.cache.map.get(&(l, e)) {
                    Some(&s) => arena + self.cache.slot_offset[s],
                    None => half + (e * self.cache.slot_bytes) as u64,
                };
                eaddr.extend_from_slice(&(base + part[pt]).to_le_bytes());
            }
        }
        for e in 0..ne {
            copied[e] = !self.cache.map.contains_key(&(l, e)) as u8;
        }
        self.upload_to(self.dp_eaddr.ptr, &eaddr);
        self.upload_to(self.dp_copied.ptr, &copied);
        self.dp_copied_dirty = true;
        let (gt, rl) = (self.bb.gtab.ptr, self.bb.rl.ptr);
        let nrec = 2 * 3 * g * (1 + 2 * chunk_n);
        self.k1("zero_words", ne, &[Arg::Ptr(self.dp_cnt.ptr), Arg::U32(ne as u32)]);
        self.k1("zero_words", nrec, &[Arg::Ptr(gt + r0 as u64), Arg::U32(nrec as u32)]);
        if let Some(mask) = self.expert_mask_dev.as_ref() {
            self.k1("add_mask_rows", m * ne, &[Arg::Ptr(rl), Arg::Ptr(mask.ptr + (l * ne * 4) as u64), Arg::U32(ne as u32), Arg::U32((m * ne) as u32)]);
        }
        self.launch_route_topk(m, self.dp_tidx.ptr, gt + w as u64, self.dp_cnt.ptr);

        self.k("plan_scan", 1, 1024, &[Arg::Ptr(self.dp_cnt.ptr), Arg::Ptr(self.dp_copied.ptr), Arg::Ptr(self.dp_gstart.ptr), Arg::U32(ne as u32), Arg::U32(chunk_n as u32)]);
        self.k("plan_fill", ne as u32, 256, &[Arg::Ptr(self.dp_tidx.ptr), Arg::Ptr(self.dp_cnt.ptr), Arg::Ptr(self.dp_gstart.ptr), Arg::Ptr(self.dp_copied.ptr), Arg::Ptr(self.dp_eaddr.ptr),
                                              Arg::Ptr(gt), Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32(g as u32), Arg::U32((self.rows * k) as u32),
                                              Arg::U32(a0 as u32), Arg::U32(a1 as u32), Arg::U32(r0 as u32), Arg::U32(r1 as u32), Arg::U32(chunk_n as u32)]);
        if moe_stats_on() {
            // debugging: the pass's per-expert token counts and what they make of the groups (one line a layer)
            self.ctx.synchronize().unwrap();
            let mut cb = vec![0u8; ne * 4];
            self.download(self.dp_cnt.ptr, &mut cb);
            let cnt: Vec<usize> = (0..ne).map(|e| u32::from_le_bytes(cb[e * 4..e * 4 + 4].try_into().unwrap()) as usize).collect();
            let mut sorted = cnt.clone();
            sorted.sort_unstable();
            let active = cnt.iter().filter(|&&n| n > 0).count();
            let groups: usize = cnt.iter().map(|&n| n.div_ceil(chunk_n)).sum();
            let res_groups: usize = (0..ne).filter(|&e| self.cache.map.contains_key(&(l, e))).map(|e| cnt[e].div_ceil(chunk_n)).sum();
            let padded: usize = groups * chunk_n;
            eprintln!("MOE-STATS L{l} m={m}: pairs {} active {active} groups {groups} (resident {res_groups}) fill {:.0}% count min/p25/p50/p75/max {}/{}/{}/{}/{}",
                      m * k, 100.0 * (m * k) as f64 / padded.max(1) as f64, sorted[0], sorted[ne / 4], sorted[ne / 2], sorted[3 * ne / 4], sorted[ne - 1]);
        }
        if devplan_check_mode() == 2 {
            // debugging: the host's routing of the same logits against the device's
            self.ctx.synchronize().unwrap();
            let mut lb = vec![0u8; m * ne * 4];
            self.download(rl, &mut lb);
            let logits = floats(&lb);
            let mut tb = vec![0u8; m * k * 4];
            self.download(self.dp_tidx.ptr, &mut tb);
            let mut wb = vec![0u8; m * k * 4];
            self.download(gt + w as u64, &mut wb);
            let (dw, mut bad_e, mut bad_w) = (floats(&wb), 0usize, 0usize);
            let mut hist = vec![0u32; ne];
            for j in 0..m {
                let top = route(&logits[j * ne..(j + 1) * ne], k);
                for (i, &(e, wt)) in top.iter().enumerate() {
                    let de = u32::from_le_bytes(tb[(j * k + i) * 4..(j * k + i) * 4 + 4].try_into().unwrap()) as usize;
                    hist[e] += 1;
                    bad_e += (de != e) as usize;
                    bad_w += (dw[j * k + i] != wt as f32) as usize;
                }
            }
            let mut cb = vec![0u8; ne * 4];
            self.download(self.dp_cnt.ptr, &mut cb);
            let bad_c = (0..ne).filter(|&e| u32::from_le_bytes(cb[e * 4..e * 4 + 4].try_into().unwrap()) != hist[e]).count();
            eprintln!("DEVPLAN-CHECK L{l} m={m}: experts differing {bad_e}, weights differing {bad_w} of {}, histogram entries differing {bad_c} of {ne}", m * k);
        }
        // the combine's per-token expert counts: all k
        let nc = m;
        self.k1("fill_words", nc, &[Arg::Ptr(gt + counts as u64), Arg::U32(nc as u32), Arg::U32(k as u32)]);
        GroupedPlan { bytes: vec![], phase: [(g, a0 as u64, r0 as u64), (g, a1 as u64, r1 as u64)], weights: w as u64, counts: counts as u64, chunk_n, max_group: chunk_n }
    }

    /// Whether `fused_experts` covers this layer's formats, shapes and scratch buffers for `m` rows.
    fn fused_covers(&self, m: usize, infos: &[TensorInfo]) -> bool {
        let Some(fu) = self.fused.as_ref() else { return false };
        let c = &self.m.cfg;
        let (h, ff, k, ne) = (c.hidden, c.expert_ff, c.n_expert_used, c.n_expert);
        let (gate, up, down) = (&infos[0], &infos[1], &infos[2]);
        let (Some(gt), Some(dt)) = (crate::fused::Fused::gu_type(&gate.ty.name()), crate::fused::Fused::d_type(&down.ty.name())) else { return false };
        if gate.ty != up.ty || gate.dims != up.dims || h != 2560 || ff != 640 || gate.dims[0] as usize != h || gate.dims[1] as usize != ff || down.dims[0] as usize != ff
            || down.dims[1] as usize != h || !fu.supported(gt, dt) || gate.ty.block().is_none() || down.ty.block().is_none() {
            return false;
        }
        let n = m * k;
        let al = |x: usize| x.next_multiple_of(256);
        let (xa_b, sc_b, id_b) = (al(fu.act_bytes(m, h)), al(fu.group_bytes(n, ne)), al(n * 4));
        xa_b + sc_b + 3 * id_b <= self.bb.eg.bytes && fu.act_bytes(n, ff) <= self.bb.act.bytes
    }

    /// The width-class planner's `dev_plan`: routes layer l's m tokens (`route_topk_rows`) and plans them (`plan_scan_w`, `plan_fill_w`) on the device into `bb.gtab` as `bucket_layout` says;
    /// the second value is whether any of the layer's experts is resident in the VRAM cache (else phase 0 is empty and is not launched).
    fn dev_plan_buckets(&mut self, l: usize, half_idx: usize, m: usize, sizes: &[usize], infos: &[TensorInfo]) -> (BucketLayout, bool) {
        let c = &self.m.cfg;
        let (k, ne) = (c.n_expert_used, c.n_expert);
        let lay = bucket_layout(m, k, ne);
        assert!(lay.total <= self.bb.gtab.bytes, "width-class plan: {} bytes of tables for {} ({} rows)", lay.total, self.bb.gtab.bytes, m);
        static FAST_PLAN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fused_only = *FAST_PLAN.get_or_init(|| !std::env::var("SHADOWZERO_FUSED_FAST_PLAN").is_ok_and(|v| v == "0")) && self.fused_covers(m, infos);
        let sub_fast = !std::env::var("SHADOWZERO_SUBCHUNK_FAST").is_ok_and(|v| v == "0");
        let any_res = if fused_only && sub_fast && !self.sub_first {
            // sub-chunk 0 already uploaded `dp_eaddr` for layer l and waited on `sp.events[p]`, so all 512 experts of layer l are in VRAM at `dp_eaddr`
            false
        } else {
            let p = half_idx & 1;
            let arena = self.cache.arena.as_ref().unwrap().ptr;
            let half = self.sp.as_ref().unwrap().base + (p * ne * self.cache.slot_bytes) as u64;
            let part = [0u64, sizes[0] as u64, (sizes[0] + sizes[1]) as u64];
            let nparts = if fused_only { 1 } else { 3 };
            let mut eaddr: Vec<u8> = Vec::with_capacity(nparts * ne * 8);
            let mut copied = vec![0u8; ne.next_multiple_of(4)];
            for pt in 0..nparts {
                for e in 0..ne {
                    let base = match self.cache.map.get(&(l, e)) {
                        Some(&s) => arena + self.cache.slot_offset[s],
                        None => half + (e * self.cache.slot_bytes) as u64,
                    };
                    eaddr.extend_from_slice(&(base + part[pt]).to_le_bytes());
                }
            }
            let mut any_res = false;
            for e in 0..ne {
                let res = self.cache.map.contains_key(&(l, e));
                copied[e] = !res as u8;
                any_res |= res;
            }
            self.upload_to(self.dp_eaddr.ptr, &eaddr);
            if !fused_only || any_res {
                self.upload_to(self.dp_copied.ptr, &copied);
                self.dp_copied_dirty = true;
            }
            if !fused_only {
                self.upload_to(self.dp_lay.ptr, &lay.lay_words());
            }
            any_res
        };
        let gt = self.bb.gtab.ptr;
        if !fused_only {
            let nrec = (lay.weights - lay.roff[0][0]) / 4;
            self.k1("zero_words", ne, &[Arg::Ptr(self.dp_cnt.ptr), Arg::U32(ne as u32)]);
            self.k1("zero_words", nrec, &[Arg::Ptr(gt + lay.roff[0][0] as u64), Arg::U32(nrec as u32)]);
        }
        self.launch_route_topk(m, self.dp_tidx.ptr, gt + lay.weights as u64, self.dp_cnt.ptr);
        if !fused_only {
            self.k("plan_scan_w", 1, 1024, &[Arg::Ptr(self.dp_cnt.ptr), Arg::Ptr(self.dp_copied.ptr), Arg::Ptr(self.dp_gstart.ptr), Arg::U32(ne as u32)]);
            self.k("plan_fill_w", ne as u32, 256, &[Arg::Ptr(self.dp_tidx.ptr), Arg::Ptr(self.dp_cnt.ptr), Arg::Ptr(self.dp_gstart.ptr), Arg::Ptr(self.dp_copied.ptr), Arg::Ptr(self.dp_eaddr.ptr),
                                                    Arg::Ptr(gt), Arg::Ptr(self.dp_lay.ptr), Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32((self.rows * k) as u32)]);
        }
        self.k1("fill_words", m, &[Arg::Ptr(gt + lay.counts as u64), Arg::U32(m as u32), Arg::U32(k as u32)]);
        (lay, any_res)
    }

    /// Whether layer l's routed experts use the width-class planner: `SHADOWZERO_MMA_BUCKETS=0` off; not with the opt-in int8 gate/up, the fused gate/up kernel or a fixed `SHADOWZERO_MMA_GROUP`.
    fn buckets_on(&self, infos: &[TensorInfo]) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !std::env::var("SHADOWZERO_MMA_BUCKETS").is_ok_and(|v| v == "0") && !std::env::var("SHADOWZERO_GU_SWIGLU").is_ok_and(|v| v == "1") && std::env::var("SHADOWZERO_MMA_GROUP").is_err())
            && infos[0].ty == infos[1].ty
            && infos[0].dims == infos[1].dims
            && !self.moe_gate_up_wanted(&infos[0])
    }

    /// Phase `ph` (0: the resident experts, 1: the copied ones) of the layer's routed experts on Strata's fused int8 kernels (`fused.rs`, `SHADOWZERO_FUSED_MOE=0` turns it off) instead of the grouped
    /// gate/up, SwiGLU and grouped down launches: the layer's input quantized to int8, the routing ids masked to this phase's experts, grouped on the device (`sf_group`), then one
    /// set of launches per 128 experts reading each expert's blob through the planner's address table (`dp_eaddr`: gate rows, up rows, down rows are one blob in a cache slot or a
    /// stage half) and storing the down products at their pairs' rows of `bb.eo`, where the combine reads them.  False when the layer is not covered (formats, shapes, buffers).
    fn fused_experts(&self, ph: usize, m: usize, infos: &[TensorInfo], any_res: bool) -> bool {
        let Some(fu) = self.fused.as_ref() else { return false };
        let c = &self.m.cfg;
        let (h, ff, k, ne) = (c.hidden, c.expert_ff, c.n_expert_used, c.n_expert);
        let (gate, up, down) = (&infos[0], &infos[1], &infos[2]);
        // what the fused kernels did, once per kind of layer: taken, or why not (printed when the fused kernels are loaded)
        static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let note = |what: String| {
            let mut s = SEEN.lock().unwrap();
            if !s.contains(&what) {
                eprintln!("fused experts: {what}");
                s.push(what);
            }
        };
        let (Some(gt), Some(dt)) = (crate::fused::Fused::gu_type(&gate.ty.name()), crate::fused::Fused::d_type(&down.ty.name())) else {
            note(format!("not taken: gate/up {} + down {} (phase {ph})", gate.ty.name(), down.ty.name()));
            return false;
        };
        if gate.ty != up.ty || gate.dims != up.dims || h != 2560 || ff != 640 || gate.dims[0] as usize != h || gate.dims[1] as usize != ff || down.dims[0] as usize != ff
            || down.dims[1] as usize != h || !fu.supported(gt, dt) {
            note(format!("not taken: shapes/support for {} + {}", gate.ty.name(), down.ty.name()));
            return false;
        }
        let (Some((gqk, gqb)), Some((dqk, dqb))) = (gate.ty.block(), down.ty.block()) else { return false };
        let (gu_row, d_row) = (h as u64 / gqk * gqb, ff as u64 / dqk * dqb);
        let geom = crate::fused::Geom { gu_type: gt, d_type: dt, gu_row, d_row, up_off: gu_row * ff as u64, down_off: 2 * gu_row * ff as u64 };
        let bb = &self.bb;
        let n = m * k;
        let al = |x: usize| x.next_multiple_of(256);
        let (xa_b, sc_b, id_b) = (al(fu.act_bytes(m, h)), al(fu.group_bytes(n, ne)), al(n * 4));
        // the quantized input, the grouping tables and the id lists live in bb.eg (the gate/up outputs, dead here), the int8 H in bb.act (the SwiGLU output, dead here)
        if xa_b + sc_b + 3 * id_b > bb.eg.bytes || fu.act_bytes(n, ff) > bb.act.bytes {
            note(format!("not taken: {m} rows need {} bytes in bb.eg ({}) and {} in bb.act ({})", xa_b + sc_b + 3 * id_b, bb.eg.bytes, fu.act_bytes(n, ff), bb.act.bytes));
            return false;
        }
        note(format!("taken: gate/up {} + down {}, phase {ph}", gate.ty.name(), down.ty.name()));
        let (xa, sc) = (bb.eg.ptr, bb.eg.ptr + xa_b as u64);
        let (ids2, slot, src) = (sc + sc_b as u64, sc + (sc_b + id_b) as u64, sc + (sc_b + 2 * id_b) as u64);
        let stream = self.ls().map_or(0, |s| s.raw() as u64);
        static FAST_PLAN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fast = *FAST_PLAN.get_or_init(|| !std::env::var("SHADOWZERO_FUSED_FAST_PLAN").is_ok_and(|v| v == "0"));
        // SAFETY: every address is inside this session's buffers with the sizes checked above (`dp_tidx`: m * k expert ids, `dp_copied`: a byte an expert, `dp_eaddr`: ne blob addresses
        // first); `bb.eo` holds `rows * k` rows of `hidden` floats, 256-aligned, and the down products go to the rows of the pairs they belong to.
        unsafe {
            if !fast || ph == 0 || !any_res {
                fu.quantize(bb.u.ptr, m, h, xa, stream);
            }
            let ids_in = if fast && ph == 1 && !any_res {
                self.dp_tidx.ptr
            } else {
                fu.mask(self.dp_tidx.ptr, n, self.dp_copied.ptr, ph as i32, ids2, stream);
                ids2
            };
            fu.group(ids_in, n, k, ne, sc, slot, src, stream);
            fu.experts(self.dp_eaddr.ptr, &geom, ne, n, sc, xa, src, bb.act.ptr, bb.eo.ptr, stream);
        }
        true
    }

    /// Phase `ph` of the width-class plan (0: the resident experts, 1: the copied ones) for the pass's m rows: per class gate + up grouped, then SwiGLU over the rows, then per class
    /// down into bb.eo row (token, rank).  A class's grid holds its capacity of groups; the empty ones (count 0) leave at once.
    fn routed_buckets(&self, lay: &BucketLayout, ph: usize, m: usize, infos: &[TensorInfo], any_res: bool) {
        if self.fused_experts(ph, m, infos, any_res) {
            return;
        }
        let c = &self.m.cfg;
        let (h, ff, k) = (c.hidden, c.expert_ff, c.n_expert_used);
        let bb = &self.bb;
        let up = (self.rows * k * ff * 4) as u64;
        let grouped = |t: &TensorInfo, cl: usize, wt: usize, gt: usize, count: usize, x: u64, xs: usize, y: u64, ys: usize| {
            let ty = t.ty.name().to_lowercase();
            let (rows, cols) = (t.dims[1] as u32, t.dims[0] as u32);
            let kernel = match cl {
                0 => format!("mma_grouped16_{ty}"),
                1 => format!("mma_grouped_{ty}"),
                _ => format!("mma_grouped64_{ty}"),
            };
            // SAFETY: `count` table entries at gtab + wt (matrix addresses in the cache or the stage halves) and their records (1 + 2 W u32 each: count, W input rows, W output rows) at
            // gtab + gt, laid out by `bucket_layout`; the rows they name are inside the batch's buffers at the strides given.
            unsafe {
                self.mvp.launch(&kernel, (rows.div_ceil(64), count as u32, 1), (128, 1, 1), 0, self.ls(),
                                &[Arg::Ptr(bb.gtab.ptr + wt as u64), Arg::Ptr(bb.gtab.ptr + gt as u64), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows), Arg::U32(cols)])
            }
            .unwrap_or_else(|err| panic!("{}: {err}", t.name));
        };
        for cl in 0..3 {
            grouped(&infos[0], cl, lay.aoff[ph][cl], lay.roff[ph][cl], 2 * lay.caps[cl], bb.u.ptr, h, bb.eg.ptr, ff);
        }
        let len = m * k * ff;
        self.k1("swiglu", len, &[Arg::Ptr(bb.eg.ptr), Arg::Ptr(bb.eg.ptr + up), Arg::Ptr(bb.act.ptr), Arg::U32(len as u32)]);
        for cl in 0..3 {
            let cap = lay.caps[cl];
            grouped(&infos[2], cl, lay.aoff[ph][cl] + 2 * cap * 8, lay.roff[ph][cl] + 2 * cap * (1 + 2 * BUCKET_W[cl]) * 4, cap, bb.act.ptr, ff, bb.eo.ptr, h);
        }
    }

    /// `router_done`: `moe_router_batch` already ran (in a graph).
    /// The shared expert of layer `l` for the batch's m rows (gate / up projections, SwiGLU, down projection into `bb.so`).
    fn shared_expert_batch(&self, l: usize, m: usize) {
        let c = &self.m.cfg;
        let (h, sff) = (c.hidden, c.shared_ff);
        let bb = &self.bb;
        self.multi_cols(l, l, 2, false, m);
        self.k1("swiglu", m * sff, &[Arg::Ptr(bb.sg.ptr), Arg::Ptr(bb.su.ptr), Arg::Ptr(bb.sa.ptr), Arg::U32((m * sff) as u32)]);
        self.mv_cols(&format!("blk.{l}.ffn_down_shexp.weight"), bb.sa.ptr, sff, bb.so.ptr, h, m);
    }

    fn res_infos_if_ok(&self, l: usize, m: usize) -> Option<Vec<TensorInfo>> {
        if self.res_eaddr.get(l).and_then(|x| x.as_ref()).is_none() {
            return None;
        }
        let names = [format!("blk.{l}.ffn_gate_exps.weight"), format!("blk.{l}.ffn_up_exps.weight"), format!("blk.{l}.ffn_down_exps.weight")];
        let infos: Vec<TensorInfo> = names.iter().map(|n| self.expert_info(n)).collect();
        self.resident_dev_plan_ok(l, m, &infos).then_some(infos)
    }

    fn resident_dev_plan_ok(&self, l: usize, m: usize, infos: &[TensorInfo]) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("SHADOWZERO_RESIDENT_DEVPLAN").map_or(true, |v| v != "0"));
        on && self.tensor_prompt
            && self.res_eaddr.get(l).and_then(|x| x.as_ref()).is_some()
            && m >= 2 && m <= BIG_BATCH_MAX
            && self.router_bias == 0.0 && self.cpu.is_none() && !self.pipe_active
            && !self.accept_moe && self.route_log.is_none() && self.trace.is_none()
            && std::env::var_os("SHADOWZERO_RECORD_ROUTING").is_none()
            && infos[0].ty == infos[1].ty && infos[0].dims == infos[1].dims
            && (infos[0].ty.exl3().is_none() || exl3_groups_on())
            && self.m.cfg.n_expert <= 512 && self.m.cfg.n_expert_used <= 16
    }

    fn clear_dp_copied_if_dirty(&mut self) {
        if self.dp_copied_dirty {
            let nw = self.m.cfg.n_expert.div_ceil(4);
            self.k1("zero_words", nw, &[Arg::Ptr(self.dp_copied.ptr), Arg::U32(nw as u32)]);
            self.dp_copied_dirty = false;
        }
    }

    fn resident_chunk_n(&self, m: usize, infos: &[TensorInfo]) -> usize {
        if m >= 64 && self.exl3_mma_experts(infos) {
            64
        } else if m >= 64 && self.mma_experts_ok(infos) {
            mma_group()
        } else {
            8
        }
    }

    fn moe_batch_resident(&self, l: usize, m: usize, infos: &[TensorInfo]) {
        let c = &self.m.cfg;
        let (h, k) = (c.hidden, c.n_expert_used);
        let chunk_n = self.resident_chunk_n(m, infos);
        self.shared_expert_batch(l, m);
        let plan = self.dev_plan_resident(l, m, chunk_n);
        self.routed_grouped(&plan, 0, 0, m, infos, self.bb.gtab.ptr);
        let bb = &self.bb;
        self.k2("moe_combine_qwen_rows", (h as u32).div_ceil(256), m as u32, 256, &[
            Arg::Ptr(row(&bb.y, h, 0)), Arg::Ptr(row(&bb.eo, k * h, 0)), Arg::Ptr(bb.gtab.ptr + plan.weights),
            Arg::Ptr(row(&bb.so, h, 0)), Arg::Ptr(row(&bb.sgl, 1, 0)), Arg::Ptr(bb.gtab.ptr + plan.counts),
            Arg::U32(h as u32), Arg::U32(k as u32)]);
    }

    fn dev_plan_resident(&self, l: usize, m: usize, chunk_n: usize) -> GroupedPlan {
        let c = &self.m.cfg;
        let (k, ne) = (c.n_expert_used, c.n_expert);
        static SMALL_PLAN_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let small_plan = m <= MAX_VERIFY && m * k <= 128 && chunk_n == 8
            && !route_uniform_on()
            && !route_1t_on()
            && *SMALL_PLAN_ON.get_or_init(|| !std::env::var("SHADOWZERO_RES_SMALL_PLAN").is_ok_and(|v| v == "0"));
        let g = if small_plan { m * k } else { (m * k).min(ne + (m * k).div_ceil(chunk_n)).max(1) };
        let rec = 4 * (1 + 2 * chunk_n);
        let a0 = 0usize;
        let r0 = 3 * g * 8;
        let w = r0 + 3 * g * rec;
        let counts = w + m * k * 4;
        assert!(counts + m * 4 <= self.bb.gtab.bytes, "resident device plan: {} bytes of tables for {} rows", counts + m * 4, m);
        let eaddr_ptr = self.res_eaddr[l].as_ref().unwrap().ptr;
        let (gt, rl) = (self.bb.gtab.ptr, self.bb.rl.ptr);
        if small_plan {
            if let Some(mask) = self.expert_mask_dev.as_ref() {
                self.k1("add_mask_rows", m * ne, &[Arg::Ptr(rl), Arg::Ptr(mask.ptr + (l * ne * 4) as u64), Arg::U32(ne as u32), Arg::U32((m * ne) as u32)]);
            }
            static RES_BITMASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_bitmask = *RES_BITMASK.get_or_init(|| !std::env::var("SHADOWZERO_RES_SMALL_BITMASK").is_ok_and(|v| v == "0"));
            let res_small_k = if self.tensor_prompt && route_f32_on() && use_bitmask { "route_plan_res_small_f32" } else { "route_plan_res_small" };
            self.k(res_small_k, 1, 256, &[
                Arg::Ptr(rl), Arg::Ptr(eaddr_ptr), Arg::Ptr(gt),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32(g as u32),
                Arg::U32((self.rows * k) as u32), Arg::U32(a0 as u32), Arg::U32(r0 as u32),
                Arg::U32(w as u32), Arg::U32(counts as u32),
            ]);
            return GroupedPlan { bytes: vec![], phase: [(g, a0 as u64, r0 as u64), (0, 0, 0)], weights: w as u64, counts: counts as u64, chunk_n: 8, max_group: m.min(4) };
        }
        let nrec = 3 * g * (1 + 2 * chunk_n);
        self.k1("zero_words", ne, &[Arg::Ptr(self.dp_cnt.ptr), Arg::U32(ne as u32)]);
        self.k1("zero_words", nrec, &[Arg::Ptr(gt + r0 as u64), Arg::U32(nrec as u32)]);
        if let Some(mask) = self.expert_mask_dev.as_ref() {
            self.k1("add_mask_rows", m * ne, &[Arg::Ptr(rl), Arg::Ptr(mask.ptr + (l * ne * 4) as u64), Arg::U32(ne as u32), Arg::U32((m * ne) as u32)]);
        }
        self.launch_route_topk(m, self.dp_tidx.ptr, gt + w as u64, self.dp_cnt.ptr);
        self.k("plan_scan", 1, 1024, &[Arg::Ptr(self.dp_cnt.ptr), Arg::Ptr(self.dp_copied.ptr), Arg::Ptr(self.dp_gstart.ptr), Arg::U32(ne as u32), Arg::U32(chunk_n as u32)]);
        self.k("plan_fill", ne as u32, 256, &[Arg::Ptr(self.dp_tidx.ptr), Arg::Ptr(self.dp_cnt.ptr), Arg::Ptr(self.dp_gstart.ptr), Arg::Ptr(self.dp_copied.ptr), Arg::Ptr(eaddr_ptr),
                                              Arg::Ptr(gt), Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32(g as u32), Arg::U32((self.rows * k) as u32),
                                              Arg::U32(a0 as u32), Arg::U32(a0 as u32), Arg::U32(r0 as u32), Arg::U32(r0 as u32), Arg::U32(chunk_n as u32)]);
        self.k1("fill_words", m, &[Arg::Ptr(gt + counts as u64), Arg::U32(m as u32), Arg::U32(k as u32)]);
        GroupedPlan { bytes: vec![], phase: [(g, a0 as u64, r0 as u64), (0, 0, 0)], weights: w as u64, counts: counts as u64, chunk_n, max_group: m.min(chunk_n) }
    }

    fn moe_batch(&mut self, step_idx: usize, l: usize, m: usize, logs: &mut [Vec<u16>], router_done: bool, ticket: Option<usize>) {
        let meta = self.moe_meta[l].clone();
        let (h, sff, k, ne) = {
            let c = &self.m.cfg;
            (c.hidden, c.shared_ff, c.n_expert_used, c.n_expert)
        };
        if !router_done {
            self.moe_router_batch(l, m);
        }
        if self.res_eaddr[l].is_some() {
            if let Some(ref mt) = meta {
                if self.resident_dev_plan_ok(l, m, &mt.infos) {
                    self.clear_dp_copied_if_dirty();
                    self.moe_batch_resident(l, m, &mt.infos);
                    self.cache.hits += (m * k) as u64;
                    let _ = (logs, ticket, sff);
                    return;
                }
            } else {
                let p = format!("blk.{l}");
                let names = [format!("{p}.ffn_gate_exps.weight"), format!("{p}.ffn_up_exps.weight"), format!("{p}.ffn_down_exps.weight")];
                let infos: Vec<TensorInfo> = names.iter().map(|n| self.expert_info(n)).collect();
                if self.resident_dev_plan_ok(l, m, &infos) {
                    self.clear_dp_copied_if_dirty();
                    self.moe_batch_resident(l, m, &infos);
                    self.cache.hits += (m * k) as u64;
                    let _ = (logs, ticket, sff);
                    return;
                }
            }
        }
        if self.devplan && self.sp.is_some() && m > MAX_VERIFY {
            let p = format!("blk.{l}");
            let names_v: [String; 3];
            let infos_v: Vec<TensorInfo>;
            let sizes_v: Vec<usize>;
            let (names, infos, sizes): (&[String; 3], &[TensorInfo], &[usize]) = if let Some(ref mt) = meta {
                (&mt.names, &mt.infos, &mt.sizes)
            } else {
                names_v = [format!("{p}.ffn_gate_exps.weight"), format!("{p}.ffn_up_exps.weight"), format!("{p}.ffn_down_exps.weight")];
                infos_v = names_v.iter().map(|n| self.expert_info(n)).collect();
                sizes_v = names_v.iter().map(|n| self.m.expert_bytes(n)).collect();
                (&names_v, &infos_v, &sizes_v)
            };
            if self.dev_plan_ok(m, infos) {
                {
                    // the shared expert
                    self.shared_expert_batch(l, m);
                }
                self.moe_staged(step_idx, m, None, infos, sizes, names);
                let _ = (logs, ticket, k, ne, sff);
                return;
            }
        }
        // SHADOWZERO_VERIFY_PREFETCH: layer l+1's proxy router is queued with this layer's logits read, its copies after this layer's
        let pf_l = ticket.is_none() && self.vpf_target(l, m);
        let t_wait = std::time::Instant::now();
        let mut vt = (vtime_on() && self.replay.on.get() && m <= MAX_VERIFY).then(std::time::Instant::now);
        // SHADOWZERO_TIMING_NO_SYNC=1 (timing only, wrong output): last time's router logits, no wait for the GPU
        let stale = self.timing_no_sync && self.stale_logits.get(&(l, m)).is_some();
        // the hybrid's CPU experts in a verify pass need the MoE input on the host
        let want_u = self.want_u_rows(m) && !stale;
        let mut u_host: Option<Vec<f32>> = None;
        if self.pipe_active {
            // the copies below reuse slots the previous group's experts may still be reading: the copy stream waits for them
            self.ctx.stream_wait_event(Some(&self.copy_stream), &self.group_event).unwrap();
        }
        let host_fast = moe_host_fast_on();
        let mut sc = std::mem::take(&mut self.moe_scratch);
        let direct_fast = host_fast && ticket.is_none() && !stale && !want_u && shared_early()
            && self.expert_mask.is_none() && self.router_bias == 0.0 && !self.accept_moe;
        let mut tops: Vec<Vec<(usize, f64)>>;
        let t_woke: std::time::Instant;
        let t_routed0: std::time::Duration;
        if direct_fast {
            self.download_mapped_into(self.bb.rl.ptr, m * ne, &mut sc.logits_flat, &|| {
                if pf_l {
                    self.vpf_launch(l, m);
                }
                self.shared_expert_batch(l, m)
            });
            self.waits[0] += t_wait.elapsed().as_secs_f64();
            t_woke = std::time::Instant::now();
            vt_lap(&mut vt, 1);
            self.mark("batch: router + logits down");
            vt_lap(&mut vt, 11);
            t_routed0 = t_woke.elapsed();
            tops = std::mem::take(&mut sc.tops);
            if tops.len() < m {
                tops.resize_with(m, Vec::new);
            }
            tops.truncate(m);
            let use_fast = self.tensor_prompt && route_f32_on();
            for j in 0..m {
                let row = &sc.logits_flat[j * ne..(j + 1) * ne];
                if use_fast {
                    route_fast_into(row, k, &mut tops[j]);
                } else {
                    route_into(row, k, &mut tops[j]);
                }
            }
            vt_lap(&mut vt, 2);
        } else {
            let mut shared_done = false;
            let mut logits = if let Some(slot) = ticket {
                let (lg, u) = self.wait_router_read(slot, m, want_u);
                u_host = u;
                lg
            } else if stale {
                self.stale_logits[&(l, m)].clone()
            } else {
                let mut srcs = vec![(self.bb.rl.ptr, m * ne)];
                if want_u {
                    srcs.push((self.bb.u.ptr, m * h));
                }
                // the shared expert does not depend on the routing: queued behind the copy, it runs on the GPU while the host waits and routes (`SHADOWZERO_SHARED_EARLY=0`: after the wait)
                let early = shared_early();
                let mut got = if early {
                    shared_done = true;
                    self.download_mapped_with(&srcs, &|| {
                        if pf_l {
                            self.vpf_launch(l, m);
                        }
                        self.shared_expert_batch(l, m)
                    })
                } else {
                    let got = self.download_mapped(&srcs);
                    if pf_l {
                        self.vpf_launch(l, m);
                    }
                    got
                };
                if want_u {
                    u_host = Some(got.remove(1));
                }
                let all = got.remove(0);
                let lg: Vec<Vec<f32>> = all.chunks(ne).map(|c| c.to_vec()).collect();
                if self.timing_no_sync {
                    self.stale_logits.insert((l, m), lg.clone());
                }
                lg
            };
            if self.expert_mask.is_some() {
                for row in logits.iter_mut() {
                    self.mask_logits(l, row);
                }
            }
            self.waits[0] += t_wait.elapsed().as_secs_f64();
            t_woke = std::time::Instant::now();
            vt_lap(&mut vt, 1);
            self.mark("batch: router + logits down");
            if !shared_done {
                // the shared expert, on the GPU while the host routes and the copies run
                self.shared_expert_batch(l, m);
            }
            vt_lap(&mut vt, 11);
            t_routed0 = t_woke.elapsed();
            tops = route_all(&logits, k, if self.router_bias != 0.0 { Some((&self.cache.map, l, self.router_bias)) } else { None });
            vt_lap(&mut vt, 2);
            if self.accept_moe && self.replay.on.get() && m >= 2 {
                self.accept_route(l, &logits, &mut tops);
            }
        }
        let is_prefill = m > MAX_VERIFY || self.in_prefill;
        for (j, top) in tops.iter().enumerate() {
            for &(e, _) in top {
                self.routing.add(l, e);
                if is_prefill {
                    self.cache.record_prompt(l, e);
                } else {
                    self.cache.record_decode(l, e);
                }
            }
            if self.route_log.is_some() {
                logs[j].push(l as u16);
                logs[j].extend(top.iter().map(|&(e, _)| e as u16));
            }
        }
        if self.verify_resident && !self.accept_moe && self.replay.on.get() {
            // a verify pass: the drafted positions keep only their resident experts
            for top in tops.iter_mut().skip(1) {
                let before = top.len();
                let mut rank = 0;
                top.retain(|&(e, _)| {
                    rank += 1;
                    rank <= self.verify_rank || self.cache.map.contains_key(&(l, e))
                });
                self.tail_skipped += (before - top.len()) as u64;
            }
        }
        if self.tail_skip > 0 && m <= MAX_VERIFY {
            // --tail-skip over the whole pass: an expert not in VRAM that every token routes only at rank >= R
            if ne <= 512 {
                let mut has_head = [0u64; 8];
                for top in &tops {
                    for (i, &(e, _)) in top.iter().enumerate() {
                        if i < self.tail_skip {
                            has_head[e >> 6] |= 1u64 << (e & 63);
                        }
                    }
                }
                for top in tops.iter_mut() {
                    let before = top.len();
                    top.retain(|&(e, _)| (has_head[e >> 6] >> (e & 63)) & 1 == 1 || self.cache.map.contains_key(&(l, e)));
                    self.tail_skipped += (before - top.len()) as u64;
                }
            } else {
                let mut low: HashMap<usize, bool> = HashMap::new();
                for top in &tops {
                    for (i, &(e, _)) in top.iter().enumerate() {
                        let tail = low.entry(e).or_insert(true);
                        *tail &= i >= self.tail_skip;
                    }
                }
                for top in tops.iter_mut() {
                    let before = top.len();
                    top.retain(|&(e, _)| !low[&e] || self.cache.map.contains_key(&(l, e)));
                    self.tail_skipped += (before - top.len()) as u64;
                }
            }
        }
        vt_lap(&mut vt, 3);
        let names_fb: [String; 3];
        let infos_fb: Vec<TensorInfo>;
        let sizes_fb: Vec<usize>;
        let (names, infos, sizes): (&[String; 3], &[TensorInfo], &[usize]) = if let Some(ref mt) = meta {
            (&mt.names, &mt.infos, &mt.sizes)
        } else {
            let p = format!("blk.{l}");
            names_fb = [format!("{p}.ffn_gate_exps.weight"), format!("{p}.ffn_up_exps.weight"), format!("{p}.ffn_down_exps.weight")];
            infos_fb = names_fb.iter().map(|n| self.expert_info(n)).collect();
            sizes_fb = names_fb.iter().map(|n| self.m.expert_bytes(n)).collect();
            (&names_fb, &infos_fb, &sizes_fb)
        };
        if self.replay.on.get() {
            if let Some(sb) = self.spec_bytes.as_mut() {
                let bytes = sizes.iter().sum::<usize>() as u64;
                // every expert this pass copies: its lowest row, and whether every row routing to it is at depth >= d + 1 with it at rank 2 or lower
                let mut seen: HashMap<usize, (usize, [bool; 3])> = HashMap::new();
                for (j, top) in tops.iter().enumerate() {
                    for (i, &(e, _)) in top.iter().enumerate() {
                        if self.cache.map.contains_key(&(l, e)) {
                            continue;
                        }
                        let ent = seen.entry(e).or_insert((j, [true; 3]));
                        ent.0 = ent.0.min(j);
                        for (d, f) in ent.1.iter_mut().enumerate() {
                            *f &= j > d && i >= 1;
                        }
                    }
                }
                for (e, (j, cf)) in seen {
                    let jj = j.min(7);
                    sb.pass[jj][!self.ram.at.contains_key(&(l, e)) as usize] += bytes;
                    for d in 0..3 {
                        if cf[d] {
                            sb.cf_pass[d][jj] += bytes;
                        }
                    }
                }
            }
        }
        vt_lap(&mut vt, 4);
        // Hybrid MoE in a verify pass: up to `cpu_experts` of the layer's cache misses that the RAM tier holds and that
        // ONE token routes to (the CPU computes an expert per token; a copy serves every token that uses it) are computed
        // on the CPU from the pinned bytes while the GPU runs the resident experts and the copies run.  Their rank rows of
        // eo are filled from the host before the combine; tops keeps them, so the combine weights them as usual.
        let mut cpu_skip: Vec<usize> = vec![];
        let mut cpu_pairs: Vec<(usize, usize)> = vec![];
        let mut cpu_offs: Vec<usize> = vec![];
        let mut cpu_pending = false;
        let t_plan = std::time::Instant::now();
        let mut cpu_submit = std::time::Instant::now();
        if let (Some(ub), Some(max)) = (u_host.as_ref(), self.cpu.as_ref().map(|c| c.1)) {
            if infos[0].ty == infos[1].ty && infos[0].dims == infos[1].dims && self.ram.region.is_some() && cpu_expert_types_ok(&infos) {
                let mut users: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
                for (j, top) in tops.iter().enumerate() {
                    for (i, &(e, w)) in top.iter().enumerate() {
                        users.entry(e).or_default().push((j, i, w));
                    }
                }
                // (weight, expert, token, rank, offset in the RAM tier), lowest weight first
                let mut cand: Vec<(f64, usize, usize, usize, usize)> = vec![];
                for (&e, us) in &users {
                    if us.len() == 1 && !self.cache.map.contains_key(&(l, e)) {
                        if let Some(&off) = self.ram.at.get(&(l, e)) {
                            cand.push((us[0].2, e, us[0].0, us[0].1, off));
                        }
                    }
                }
                cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
                cand.truncate(max);
                if !cand.is_empty() {
                    let toks: Vec<usize> = cand.iter().map(|c| c.2).collect();
                    let mut uniq_toks = toks;
                    uniq_toks.sort_unstable();
                    uniq_toks.dedup();
                    let xs: Vec<f32> = uniq_toks.iter().flat_map(|&j| ub[j * h..(j + 1) * h].iter().copied()).collect();
                    let xidx: Vec<usize> = cand.iter().map(|c| uniq_toks.iter().position(|&j| j == c.2).unwrap()).collect();
                    let region = self.ram.region.as_ref().unwrap();
                    let refs: Vec<shadowzero_model::cpu_expert::ExpertRef> = cand.iter().map(|c| {
                        let base = region.slice(c.4, sizes[0] + sizes[1] + sizes[2]).as_ptr();
                        // SAFETY: the RAM tier holds this expert's [gate | up | down] at its offset, inside the region.
                        unsafe {
                            shadowzero_model::cpu_expert::ExpertRef { gate: base, up: base.add(sizes[0]),
                                                                  down: base.add(sizes[0] + sizes[1]) }
                        }
                    }).collect();
                    for c in &cand {
                        cpu_skip.push(c.1);
                        cpu_pairs.push((c.2, c.3));
                        cpu_offs.push(c.4);
                    }
                    let shape = shadowzero_model::cpu_expert::ExpertShape {
                        hidden: h, ff: self.m.cfg.expert_ff, gate_ty: infos[0].ty.name(), up_ty: infos[1].ty.name(),
                        down_ty: infos[2].ty.name(),
                    };
                    // SAFETY: the region lives as long as the session, and nothing rewrites these experts' bytes before
                    // the `wait` below: the group loop re-claims their ring slots after every `claimed.clear()`.
                    unsafe { self.cpu.as_mut().unwrap().0.submit_multi(&shape, refs, xidx, &xs) };
                    self.cpu_served += cpu_pairs.len() as u64;
                    cpu_pending = true;
                    cpu_submit = std::time::Instant::now();
                }
            }
        }
        if cpu_pending {
            self.cpu_host.0 += t_plan.elapsed().as_secs_f64();
        }
        if self.sp.is_some() && m > MAX_VERIFY && !cpu_pending && (infos[0].ty.exl3().is_none() || exl3_groups_on()) {
            let t_pre = t_woke.elapsed();
            self.moe_staged(step_idx, m, Some(&tops), infos, sizes, names);
            if m >= 2048 && stage_time_level() == 1 {
                eprintln!("HOST L{l} m={m}: after the logits arrived: conversion {:.1} ms, route+bookkeeping+plan prep {:.1} ms, moe_staged {:.1} ms (GPU has only the shared expert meanwhile)",
                          t_routed0.as_secs_f64() * 1e3, (t_pre - t_routed0).as_secs_f64() * 1e3, (t_woke.elapsed() - t_pre).as_secs_f64() * 1e3);
            }
            if direct_fast {
                sc.tops = tops;
            }
            self.moe_scratch = sc;
            return;
        }
        // misses read from the file may wait in the staging buffer, a slot each
        let max_file = self.staging.as_ref().map_or(usize::MAX, |s| s.len() / self.cache.slot_bytes.max(1));
        let scratch = match self.lent.as_ref() {
            Some(l) => (l.ptr, l.n),
            None => self.batch_scratch.as_ref().map_or((0, 0), |(b, n)| (b.ptr, *n)),
        };
        let arena = self.cache.arena.as_ref().unwrap().ptr;
        let mut start = 0;
        let mut set = std::mem::take(&mut sc.set);
        let mut copying = std::mem::take(&mut sc.copying);
        let mut extra = std::mem::take(&mut sc.extra);
        while start < m {
            set.clear();
            let mut end = start;
            if host_fast && ne <= 512 {
                let evict_r = &self.cache.evict_range[l];
                let evict_len = evict_r.len();
                let mut seen = [0u64; 8];
                let mut miss_cnt = 0usize;
                let mut file_cnt = 0usize;
                let mut res_in_evict = 0usize;
                while end < m {
                    let prev_len = set.len();
                    let prev_miss = miss_cnt;
                    let prev_file = file_cnt;
                    for &(e, _) in &tops[end] {
                        if (seen[e >> 6] >> (e & 63)) & 1 == 0 && !cpu_skip.contains(&e) {
                            seen[e >> 6] |= 1u64 << (e & 63);
                            set.push(e);
                            if let Some(&s) = self.cache.map.get(&(l, e)) {
                                if evict_r.contains(&s) {
                                    res_in_evict += 1;
                                }
                            } else {
                                miss_cnt += 1;
                                if !self.ram.at.contains_key(&(l, e)) {
                                    file_cnt += 1;
                                }
                            }
                        }
                    }
                    let free = evict_len - res_in_evict;
                    if end > start && (miss_cnt > free + scratch.1 || file_cnt > max_file) {
                        for &e in &set[prev_len..] {
                            seen[e >> 6] &= !(1u64 << (e & 63));
                        }
                        set.truncate(prev_len);
                        miss_cnt = prev_miss;
                        file_cnt = prev_file;
                        break;
                    }
                    end += 1;
                }
                let _ = (miss_cnt, file_cnt);
            } else {
                while end < m {
                    let mut cand = set.clone();
                    for &(e, _) in &tops[end] {
                        if !cand.contains(&e) && !cpu_skip.contains(&e) {
                            cand.push(e);
                        }
                    }
                    let missing = || cand.iter().filter(|&&e| !self.cache.map.contains_key(&(l, e)));
                    let file = missing().filter(|&&e| !self.ram.at.contains_key(&(l, e))).count();
                    let free = self.cache.evict_range[l].clone()
                        .filter(|&i| self.cache.owner[i].is_none_or(|(ol, oe)| ol != l || !cand.contains(&oe)))
                        .count();
                    if end > start && (missing().count() > free + scratch.1 || file > max_file) {
                        break;
                    }
                    set = cand;
                    end += 1;
                }
            }
            vt_lap(&mut vt, 5);
            if start > 0 {
                // the previous group's matvecs may still be reading slots this group's misses take
                self.ctx.synchronize().unwrap();
            }
            self.ram.claimed.clear(); // the previous group's copies were waited for
            if let Some(v) = self.vpf.as_ref().filter(|v| v.target == Some(l)) {
                // the copies the layer before queued for this one may still be reading their RAM-tier slots: no file read takes them
                self.ram.claimed.extend(v.offs.iter().copied());
            }
            if cpu_pending {
                for &off in &cpu_offs {
                    if let Some(&r) = self.ram.ring_by_off.get(&off) {
                        self.ram.ring_ref[r] = true; // keep the Clock hand off the CPU's experts
                    }
                    self.ram.claimed.insert(off);
                }
            }
            self.cache.clock += 1;
            for &e in &set {
                self.cache.touch((l, e));
            }
            // the group's misses get their slots (cache victims, else scratch) first
            copying.clear();
            extra.clear();
            let mut rem_misses = set.iter().filter(|&&e| !self.cache.map.contains_key(&(l, e))).count();
            for &e in &set {
                if self.cache.map.contains_key(&(l, e)) {
                    self.cache.hits += 1;
                    if let Some(v) = self.vpf.as_mut().filter(|v| v.target == Some(l)) {
                        v.used += v.ahead.remove(&(l, e)) as u64;
                    }
                    continue;
                }
                self.cache.misses += 1;
                rem_misses -= 1;
                let times = if self.cache.admit_after > 0 {
                    let n = self.cache.seen.entry((l, e)).or_insert(0);
                    *n += 1;
                    *n as usize
                } else {
                    usize::MAX
                };
                let cold = times <= self.cache.admit_after && extra.len() < scratch.1;
                if cold {
                    self.cache.scratch_reads += 1;
                }
                let scratch_left = scratch.1.saturating_sub(extra.len());
                let free_slots = self.cache.free_evictable_count(l);
                let allow_scratch = scratch_left > 0 && rem_misses <= free_slots + (scratch_left - 1);
                let base = if !cold {
                    if let Some(s) = self.cache.victim_for(l, e, allow_scratch) {
                        self.cache.owner[s] = Some((l, e));
                        self.cache.map.insert((l, e), s);
                        self.cache.stamp[s] = self.cache.clock;
                        arena + self.cache.slot_offset[s]
                    } else {
                        let b = scratch.0 + (extra.len() * self.cache.slot_bytes) as u64;
                        extra.push((e, b));
                        b
                    }
                } else {
                    let b = scratch.0 + (extra.len() * self.cache.slot_bytes) as u64;
                    extra.push((e, b));
                    b
                };
                copying.push((e, base));
            }
            vt_lap(&mut vt, 6);
            // the experts the layer before copied ahead for this one: their kernels wait for those copies on the GPU
            self.vpf_wait(l);
            // grouped and overlapped: each union expert once, on all of the group's tokens that route to it - the
            // resident ones while the misses copy, then (the GPU waiting for the copies) the copied ones
            // (an EXL3 matrix: `matvec_grouped_exl3_*`; `SHADOWZERO_EXL3_GROUPED=0`: its tokens go through `routed_qwen`, one token at a time)
            let overlap = self.overlap && self.prof.is_none() && infos[0].ty == infos[1].ty && infos[0].dims == infos[1].dims && (infos[0].ty.exl3().is_none() || exl3_groups_on());
            let part = [0u64, sizes[0] as u64, (sizes[0] + sizes[1]) as u64];
            let mut plan = None;
            // the copies are the long pole of a layer with misses: their calls go out before the plan is built and the resident experts are launched (`SHADOWZERO_FETCH_FIRST=0`: after, as
            // before STATUS 107); the resident experts' kernels run while the copies do either way
            let fetch_first = fetch_first();
            let mut copy_ev_ready = if fetch_first {
                self.issue_moe_copies(l, &copying, names, sizes)
            } else {
                false
            };
            if overlap {
                let addr = |e: usize| match self.cache.map.get(&(l, e)) {
                    Some(&s) => arena + self.cache.slot_offset[s],
                    None => extra.iter().find(|x| x.0 == e).expect("a routed expert neither cached nor fetched").1,
                };
                let copied = |e: usize| copying.iter().any(|c| c.0 == e);
                let chunk_n = if end - start >= 64 && self.mma_experts_ok(infos) { mma_group() } else if end - start >= 64 && self.exl3_mma_experts(infos) { 64 } else { 8 };
                let (p, gtab_ptr) = if host_fast {
                    let p = grouped_plan_into(&tops, start, end, &set, ne, k, self.rows * k, addr, copied, part, chunk_n, &mut sc);
                    assert!(sc.plan_bytes.len() <= self.bb.gtab.bytes, "grouped experts: {} bytes of tables", sc.plan_bytes.len());
                    self.upload_to(self.bb.gtab.ptr, &sc.plan_bytes);
                    (p, self.bb.gtab.ptr)
                } else {
                    let p = grouped_plan(&tops, start, end, &set, k, self.rows * k, addr, copied, part, chunk_n);
                    assert!(p.bytes.len() <= self.bb.gtab.bytes, "grouped experts: {} bytes of tables", p.bytes.len());
                    self.upload_to(self.bb.gtab.ptr, &p.bytes);
                    (p, self.bb.gtab.ptr)
                };
                if start == 0 {
                    self.plan_lat.0 += 1;
                    self.plan_lat.1 += t_woke.elapsed().as_secs_f64();
                }
                vt_lap(&mut vt, 7);
                self.routed_grouped(&p, 0, start, end, infos, gtab_ptr);
                plan = Some((p, gtab_ptr));
            }
            vt_lap(&mut vt, 8);
            if !fetch_first {
                copy_ev_ready = self.issue_moe_copies(l, &copying, names, sizes);
            }
            let had_pending = !self.pending.is_empty();
            self.read_drive(names, sizes);
            if cpu_pending {
                let t_join = std::time::Instant::now();
                let out = self.cpu.as_mut().unwrap().0.wait();
                self.cpu_join.0 += 1;
                self.cpu_join.1 += t_join.elapsed().as_secs_f64();
                self.cpu_join.2 += cpu_submit.elapsed().as_secs_f64();
                let t_up = std::time::Instant::now();
                for (n, &(j, i)) in cpu_pairs.iter().enumerate() {
                    self.upload_to(row(&self.bb.eo, k * h, j) + (i * h * 4) as u64, &f32s(&out[n * h..(n + 1) * h]));
                }
                self.cpu_host.1 += t_up.elapsed().as_secs_f64();
                cpu_pending = false;
            }
            vt_lap(&mut vt, 9);
            if let Some((p, gtab_ptr)) = plan.as_ref() {
                if !copying.is_empty() {
                    if !copy_ev_ready || had_pending {
                        self.copy_event.record(Some(&self.copy_stream)).unwrap();
                        self.copy_stream.flush();
                    }
                    self.ctx.stream_wait_event(None, &self.copy_event).unwrap();
                }
                self.routed_grouped(p, 1, start, end, infos, *gtab_ptr);
                let bb = &self.bb;
                self.k2("moe_combine_qwen_rows", (h as u32).div_ceil(256), (end - start) as u32, 256, &[
                    Arg::Ptr(row(&bb.y, h, start)), Arg::Ptr(row(&bb.eo, k * h, start)),
                    Arg::Ptr(*gtab_ptr + p.weights + (start * k * 4) as u64), Arg::Ptr(row(&bb.so, h, start)),
                    Arg::Ptr(row(&bb.sgl, 1, start)), Arg::Ptr(*gtab_ptr + p.counts + (start * 4) as u64),
                    Arg::U32(h as u32), Arg::U32(k as u32)]);
            } else {
                if !copying.is_empty() {
                    let t_wait = std::time::Instant::now();
                    self.copy_stream.synchronize().unwrap();
                    self.waits[1] += t_wait.elapsed().as_secs_f64();
                }
                self.mark("batch: shared expert + expert fetch");
                for (j, top) in tops.iter().enumerate().take(end).skip(start) {
                    self.routed_qwen(l, j, top, &extra, infos, sizes);
                }
            }
            start = end;
            vt_lap(&mut vt, 10);
            if vt.is_some() && start == m {
                host_spin(&vt);
                VT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                vt_report();
            }
        }
        self.vpf_finish(l);
        if pf_l {
            // this layer's copies are queued: layer l+1's likeliest misses go out behind them, while this layer's copied experts and the next layer's mixer run
            self.vpf_issue(l, m);
        }
        if self.pipe_active {
            self.group_event.record(None).unwrap();
        }
        sc.set = set;
        sc.copying = copying;
        sc.extra = extra;
        if direct_fast {
            sc.tops = tops;
        }
        self.moe_scratch = sc;
    }

    /// Whether a layer's expert matrices are EXL3 ones the tensor-core group kernel (`mma_grouped_exl3_*`, 64 tokens a group) can take (`--tensor-prompt`, whole 128-blocks;
    /// `SHADOWZERO_EXL3_MMA=0` off; STATUS 140).
    fn exl3_mma_experts(&self, infos: &[TensorInfo]) -> bool {
        self.tensor_prompt && exl3_mma_on() && infos.iter().all(|t| t.ty.exl3().is_some() && t.dims[0] % 128 == 0 && t.dims[1] % 128 == 0)
    }

    /// Whether a layer's three expert matrices can run on the tensor cores (`--tensor-prompt`: types with an FP16 decode, columns a multiple of 64).
    fn mma_experts_ok(&self, infos: &[TensorInfo]) -> bool {
        self.tensor_prompt
            && infos.iter().all(|t| matches!(t.ty.name().as_str(), "Q6_K" | "IQ4_XS" | "IQ4_NL" | "Q2_0" | "IQ2_S" | "IQ2_XXS" | "IQ2_XS" | "IQ3_XXS" | "IQ3_S")
                                    && t.dims[0] % 64 == 0 && t.dims[1] % 8 == 0)
    }

    /// Phase `ph` (0: the resident experts, 1: the copied ones) of `grouped_plan`'s routed experts for tokens
    /// start..end: gate+up grouped, swiglu over the tokens' rows, down grouped, into bb.eo row (token, rank).
    fn routed_grouped(&self, p: &GroupedPlan, ph: usize, start: usize, end: usize, infos: &[TensorInfo], gtab_ptr: u64) {
        let c = &self.m.cfg;
        let (h, ff, k) = (c.hidden, c.expert_ff, c.n_expert_used);
        let bb = &self.bb;
        let (n, w, g) = p.phase[ph];
        if n == 0 {
            return;
        }
        let up = (self.rows * k * ff * 4) as u64;
        let grouped = |t: &TensorInfo, wt: u64, gt: u64, count: usize, x: u64, xs: usize, y: u64, ys: usize| {
            let (rows, cols) = (t.dims[1] as u32, t.dims[0] as u32);
            if let Some((p3, bits)) = self.exl3_prog(t) {
                // an EXL3 expert: groups of up to 8 tokens (STATUS 140), 1,024 threads a 128-output slice
                assert!((p.chunk_n == 8 || p.chunk_n == 64) && cols % 128 == 0, "{}: EXL3 groups hold 8 or 64 tokens and whole 128-blocks", t.name);
                if let Some((rot, _)) = self.exl3_rot.as_ref().filter(|_| p.chunk_n == 64 && !self.pipe_active && exl3_pre_on()) {
                    // each expert has its own suh: the group's rows are rotated once (`exl3_rotate_groups`) into the scratch, a slice of groups at a time, then
                    // `mma_grouped_exl3_pre_*` (STATUS 143); the rotation done in each of a matrix's 128-output blocks was ~40% of the kernel
                    let per_group = 64 * cols as usize * 2;
                    let slice = (rot.bytes / per_group).clamp(1, 256);
                    for g0 in (0..count).step_by(slice) {
                        let ng = (count - g0).min(slice);
                        let (wtab, gtab) = (gtab_ptr + wt + (g0 * 8) as u64, gtab_ptr + gt + (g0 * 4 * (1 + 2 * 64)) as u64);
                        // SAFETY: `ng` table entries from g0 (matrix addresses at wtab, 129-u32 records at gtab) as the launches below; the scratch holds `slice` groups of 64 rotated rows of
                        // `cols` f16; the rows the records name are inside the batch's buffers at the strides given.
                        unsafe {
                            p3.launch("exl3_rotate_groups", ((64 * (cols / 128)).div_ceil(8), ng as u32, 1), (256, 1, 1), 0, self.ls(),
                                      &[Arg::Ptr(wtab), Arg::Ptr(gtab), Arg::Ptr(x), Arg::U32(xs as u32), Arg::Ptr(rot.ptr), Arg::U32(cols)])
                                .and_then(|_| p3.launch(&format!("mma_grouped_exl3_pre_{bits}"), (rows.div_ceil(128), ng as u32, 1), (256, 1, 1), 0, self.ls(),
                                                        &[Arg::Ptr(wtab), Arg::Ptr(gtab), Arg::Ptr(rot.ptr), Arg::U32(0), Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows), Arg::U32(cols)]))
                        }
                        .unwrap_or_else(|err| panic!("{}: {err}", t.name));
                    }
                    return;
                }
                let gm_mode = match (exl3_gm_on(), p.max_group) {
                    (true, 0..=2) => 2u8,
                    (true, 3..=4) => 4u8,
                    _ => 0u8,
                };
                let (kernel, block) = if p.chunk_n == 64 {
                    (exl3_grouped_kernel(64, 0, &bits), 256)
                } else {
                    (exl3_grouped_kernel(8, gm_mode, &bits), 1024)
                };
                // SAFETY: as the launches below, with `exl3.cu`'s grouped kernel (the same tables and 17-u32 records).
                unsafe {
                    p3.launch(&kernel, (rows.div_ceil(128), count as u32, 1), (block, 1, 1), 0, self.ls(),
                              &[Arg::Ptr(gtab_ptr + wt), Arg::Ptr(gtab_ptr + gt), Arg::Ptr(x), Arg::U32(xs as u32),
                                Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows), Arg::U32(cols)])
                }
                .unwrap_or_else(|err| panic!("{}: {err}", t.name));
                return;
            }
            let ty = ty_lower_static(&t.ty);
            // SAFETY: `count` table entries at gtab + wt (matrix addresses) and + gt (17 u32 each: count, input rows,
            // output rows; 65 for the 32-token records), each a rows x cols matrix in the cache or the scratch slots; the rows
            // they name are inside the batch's buffers at the strides given.
            let (kernel, grid, block): (std::borrow::Cow<'static, str>, _, _) = if p.chunk_n >= 32 {
                (match p.chunk_n { 64 => format!("mma_grouped64_{ty}"), 48 => format!("mma_grouped48_{ty}"), _ => format!("mma_grouped_{ty}") }.into(), (rows.div_ceil(64), count as u32, 1), 128)
            } else {
                // 8 rows a block: matvec.cu's GROUPED_RW = 1
                (format!("matvec_grouped_{ty}").into(), (rows.div_ceil(8), count as u32, 1), 256)
            };
            unsafe {
                self.mvp.launch(&kernel, grid, (block, 1, 1), 0, self.ls(),
                                &[Arg::Ptr(gtab_ptr + wt), Arg::Ptr(gtab_ptr + gt), Arg::Ptr(x), Arg::U32(xs as u32),
                                  Arg::Ptr(y), Arg::U32(ys as u32), Arg::U32(rows), Arg::U32(cols)])
            }
            .unwrap_or_else(|err| panic!("{}: {err}", t.name));
        };
        if self.gate_up_swiglu(p, &infos[0], &infos[1], w, g, n, gtab_ptr) {
            // gate, up and SwiGLU in one kernel: bb.act is written, bb.eg / bb.eu are not
        } else {
            if !self.moe_gate_up(p, &infos[0], &infos[1], w, g, n, gtab_ptr) {
                grouped(&infos[0], w, g, 2 * n, bb.u.ptr, h, bb.eg.ptr, ff);
            }
            let rows = (start * k * ff * 4) as u64;
            let len = (end - start) * k * ff;
            self.k1("swiglu", len, &[Arg::Ptr(bb.eg.ptr + rows), Arg::Ptr(bb.eg.ptr + up + rows), Arg::Ptr(bb.act.ptr + rows),
                                     Arg::U32(len as u32)]);
        }
        grouped(&infos[2], w + 16 * n as u64, g + (2 * n * 4 * (1 + 2 * p.chunk_n)) as u64, n, bb.act.ptr, ff, bb.eo.ptr, h);
    }

    /// The gate and up projections of a phase's n groups and SwiGLU in one kernel (`mma_grouped_gu_*`, `matvec.cu`; opt-in with `SHADOWZERO_GU_SWIGLU=1`: slower, docs/STATUS.md 2026-11-06 (47)): the same arithmetic as the
    /// two products and `swiglu`, so bit-identical; false when the layer's matrices are not the tensor-core kinds with a shared type and shape.
    #[allow(clippy::too_many_arguments)]
    fn gate_up_swiglu(&self, p: &GroupedPlan, gate: &TensorInfo, up: &TensorInfo, w: u64, g: u64, n: usize, gtab_ptr: u64) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("SHADOWZERO_GU_SWIGLU").is_ok_and(|v| v == "1")) || p.chunk_n < 32 || gate.ty != up.ty || gate.dims != up.dims {
            return false;
        }
        if self.moe_gate_up_wanted(gate) {
            return false;
        }
        let ty = gate.ty.name().to_lowercase();
        let kernel = if p.chunk_n == 64 { format!("mma_grouped64_gu_{ty}") } else { format!("mma_grouped_gu_{ty}") };
        let (rows, cols) = (gate.dims[1] as u32, gate.dims[0] as u32);
        let (h, ff) = (self.m.cfg.hidden, self.m.cfg.expert_ff);
        let bb = &self.bb;
        // SAFETY: as `routed_grouped`'s grouped launches: n table entries for the gate matrices then n for the up matrices at gtab + w, the gate part's n records at gtab + g, rows
        // inside bb.u (h floats a row) and bb.act (expert_ff floats a row).
        unsafe {
            self.mvp.launch(&kernel, (rows.div_ceil(64), n as u32, 1), (128, 1, 1), 0, self.ls(),
                            &[Arg::Ptr(gtab_ptr + w), Arg::Ptr(gtab_ptr + g), Arg::Ptr(bb.u.ptr), Arg::U32(h as u32),
                              Arg::Ptr(bb.act.ptr), Arg::U32(ff as u32), Arg::U32(rows), Arg::U32(cols)])
        }
        .unwrap_or_else(|err| panic!("{}: {err}", gate.name));
        true
    }

    /// Whether `moe_gate_up` (opt-in `SHADOWZERO_MMQ_MOE=1`) would take this layer's gate / up matrices.
    fn moe_gate_up_wanted(&self, gate: &TensorInfo) -> bool {
        self.mmq.as_ref().is_some_and(|mq| mq.moe_type(&gate.ty.name()).is_some())
    }

    /// The gate and up projections of a phase's groups (2 * n of them: gate then up, at `w` / `g` in the plan tables) on llama.cpp's int8 tensor-core kernels (`mmq.rs`
    /// `moe`; IQ2_S, IQ3_XXS, IQ3_S; opt-in with `SHADOWZERO_MMQ_MOE=1`): false when they cannot take them and the caller runs `mma_grouped_*`.  The quantized activations and the gather
    /// list go in the layer's aliased attention / DeltaNet region, which is dead while the experts run.
    #[allow(clippy::too_many_arguments)]
    fn moe_gate_up(&self, p: &GroupedPlan, gate: &TensorInfo, up: &TensorInfo, w: u64, g: u64, n: usize, gtab_ptr: u64) -> bool {
        let (Some(mq), Some(region)) = (self.mmq.as_ref(), self.bb._region.as_ref()) else { return false };
        let Some(gty) = mq.moe_type(&gate.ty.name()) else { return false };
        let (k, rows) = (gate.dims[0] as usize, gate.dims[1] as usize);
        if gate.ty != up.ty || gate.dims != up.dims || !self.tensor_prompt || !matches!(p.chunk_n, 32 | 48 | 64) || k % 256 != 0 || k != self.m.cfg.hidden {
            return false;
        }
        if mq.moe_bytes(k, n, p.chunk_n) > region.bytes {
            return false;
        }
        let bb = &self.bb;
        let stream = self.ls().map_or(0, |s| s.raw() as u64);
        // SAFETY: `n` groups' addresses at gtab + w (three parts of them: gate, up, down) and their records at gtab + g, each a rows x k matrix of this type in the cache or the
        // stage halves; the records' rows are inside bb.u (k floats a row) and bb.eg (expert_ff floats a row); the region is dead during the experts (`alias_rows`).
        unsafe {
            mq.moe(gty, gtab_ptr + w, gtab_ptr + g, 2 * n, n, p.chunk_n, bb.u.ptr, k, k, rows, bb.eg.ptr, self.m.cfg.expert_ff, region.ptr, stream)
        }
        .unwrap_or_else(|err| panic!("{}: {err}", gate.name));
        true
    }

    /// Token j's routed experts (resident in the cache, or at `extra`'s scratch addresses) and the combine with its
    /// shared expert, into its row of y.
    #[allow(clippy::too_many_arguments)]
    fn routed_qwen(&self, l: usize, j: usize, top: &[(usize, f64)], extra: &[(usize, u64)], infos: &[TensorInfo],
                   sizes: &[usize]) {
        let c = &self.m.cfg;
        let (h, ff) = (c.hidden, c.expert_ff);
        let n = top.len();
        let arena = self.cache.arena.as_ref().unwrap().ptr;
        let at: Vec<[u64; 3]> = top.iter().map(|&(e, _)| {
            let base = match self.cache.map.get(&(l, e)) {
                Some(&s) => arena + self.cache.slot_offset[s],
                None => extra.iter().find(|x| x.0 == e).expect("a routed expert neither cached nor fetched").1,
            };
            [base, base + sizes[0] as u64, base + (sizes[0] + sizes[1]) as u64]
        }).collect();
        // the layout `moe` uses: gate, up and down addresses, then the weights
        let mut tab = Vec::with_capacity(n * 28);
        for part in 0..3 {
            for a in &at {
                tab.extend_from_slice(&a[part].to_le_bytes());
            }
        }
        for &(_, w) in top {
            tab.extend_from_slice(&(w as f32).to_le_bytes());
        }
        let tab_ptr = self.stage_slice(self.b.tab.ptr, &tab);
        let b = &self.b;
        let u = row(&self.bb.u, h, j);
        let eu = if infos[0].ty == infos[1].ty && infos[0].dims == infos[1].dims {
            self.mv_batch(&infos[0], tab_ptr, 2 * n, u, 0, b.eg.ptr, ff);
            b.eg.ptr + (n * ff * 4) as u64
        } else {
            self.mv_batch(&infos[0], tab_ptr, n, u, 0, b.eg.ptr, ff);
            self.mv_batch(&infos[1], tab_ptr + 8 * n as u64, n, u, 0, b.eu.ptr, ff);
            b.eu.ptr
        };
        self.k1("swiglu", n * ff, &[Arg::Ptr(b.eg.ptr), Arg::Ptr(eu), Arg::Ptr(b.act.ptr), Arg::U32((n * ff) as u32)]);
        self.mv_batch(&infos[2], tab_ptr + 16 * n as u64, n, b.act.ptr, ff, b.eo.ptr, h);
        self.k1("moe_combine_qwen", h, &[
            Arg::Ptr(row(&self.bb.y, h, j)), Arg::Ptr(b.eo.ptr), Arg::Ptr(tab_ptr + 24 * n as u64),
            Arg::Ptr(row(&self.bb.so, h, j)), Arg::Ptr(row(&self.bb.sgl, 1, j)), Arg::U32(h as u32), Arg::U32(n as u32)]);
    }

    /// One token's routed experts with their copies overlapped: the resident ones run at once, the misses' copies go
    /// out on copy_stream, and the default stream - not the host - waits for them before the misses run, so the host
    /// goes on queueing the layer meanwhile.  eo's rows come out resident first; the combine reads them in routing
    /// order (`perm`), so y is `moe`'s to the bit.
    /// The last `ncpu` entries of `top` are the CPU's (submitted to the pool): their outputs come into eo after the
    /// GPU's, before the combine.
    fn routed_overlapped(&mut self, l: usize, top: &[(usize, f64)], ncpu: usize, names: &[String; 3], infos: &[TensorInfo],
                         sizes: &[usize]) {
        let all = top;
        let top = &all[..all.len() - ncpu];
        let c = &self.m.cfg;
        let (h, ff, n) = (c.hidden, c.expert_ff, top.len());
        let arena = self.cache.arena.as_ref().unwrap().ptr;
        self.cache.clock += 1;
        for &(e, _) in top {
            self.cache.touch((l, e)); // protect this token's resident experts from its own misses
        }
        // (rank in `top`, expert, slot address)
        let (mut hits, mut misses): (Vec<(usize, usize, u64)>, Vec<(usize, usize, u64)>) = (vec![], vec![]);
        for (i, &(e, _)) in top.iter().enumerate() {
            match self.cache.touch((l, e)) {
                Some(s) => {
                    self.cache.hits += 1;
                    hits.push((i, e, arena + self.cache.slot_offset[s]));
                }
                None if self.zero_copy && self.ram.at.contains_key(&(l, e)) => {
                    // read in place over PCIe by the matvec kernels: no copy, no cache slot
                    let off = self.ram.at[&(l, e)];
                    self.ram.zc_reads += 1;
                    if let Some(&r) = self.ram.ring_by_off.get(&off) {
                        self.ram.ring_ref[r] = true;
                    }
                    self.ram.claimed.insert(off);
                    hits.push((i, e, self.ram.region.as_ref().unwrap().dev_addr(off)));
                }
                None => {
                    self.cache.misses += 1;
                    let s = self.cache.victim(l);
                    self.cache.owner[s] = Some((l, e));
                    self.cache.map.insert((l, e), s);
                    self.cache.stamp[s] = self.cache.clock;
                    misses.push((i, e, arena + self.cache.slot_offset[s]));
                }
            }
        }
        let nh = hits.len();
        let part = [0u64, sizes[0] as u64, (sizes[0] + sizes[1]) as u64];
        // [gate, up] of the resident ones, [gate, up] of the misses, down in that order, weights in routing order, perm
        let mut tab = Vec::with_capacity(n * 32);
        for group in [&hits, &misses] {
            for p in &part[..2] {
                for x in group.iter() {
                    tab.extend_from_slice(&(x.2 + p).to_le_bytes());
                }
            }
        }
        let mut perm: Vec<u32> = (0..all.len() as u32).collect(); // the CPU's rows follow the GPU's, in their order
        for (row, x) in hits.iter().chain(&misses).enumerate() {
            tab.extend_from_slice(&(x.2 + part[2]).to_le_bytes());
            perm[x.0] = row as u32;
        }
        let na = all.len();
        for &(_, w) in all {
            tab.extend_from_slice(&(w as f32).to_le_bytes());
        }
        tab.extend(perm.iter().flat_map(|p| p.to_le_bytes()));
        let tab_ptr = self.stage_slice(self.b.tab.ptr, &tab);
        // rows first..first + cnt of eo: gate+up, swiglu, down
        let run = |s: &Self, first: usize, cnt: usize| {
            if cnt == 0 {
                return;
            }
            let b = &s.b;
            let eg = b.eg.ptr + (2 * first * ff * 4) as u64;
            let act = b.act.ptr + (first * ff * 4) as u64;
            s.mv_batch(&infos[0], tab_ptr + 16 * first as u64, 2 * cnt, b.u.ptr, 0, eg, ff);
            s.k1("swiglu", cnt * ff, &[Arg::Ptr(eg), Arg::Ptr(eg + (cnt * ff * 4) as u64), Arg::Ptr(act),
                                      Arg::U32((cnt * ff) as u32)]);
            s.mv_batch(&infos[2], tab_ptr + (16 * n + 8 * first) as u64, cnt, act, ff, b.eo.ptr + (first * h * 4) as u64, h);
        };
        run(self, 0, nh);
        if !misses.is_empty() {
            let items: Vec<(usize, usize, [u64; 3])> = misses.iter()
                .map(|&(i, e, base)| (e, i, [base, base + part[1], base + part[2]]))
                .collect();
            self.fetch_experts_batch(l, &items, names, sizes);
            self.read_drive(names, sizes);
            self.copy_event.record(Some(&self.copy_stream)).unwrap();
            self.copy_stream.flush();
            self.ctx.stream_wait_event(None, &self.copy_event).unwrap();
        }
        run(self, nh, misses.len());
        if ncpu > 0 {
            let out = self.cpu.as_mut().unwrap().0.wait();
            self.upload_to(self.b.eo.ptr + ((na - ncpu) * h * 4) as u64, &f32s(&out));
        }
        let b = &self.b;
        self.k1("moe_combine_qwen_perm", h, &[
            Arg::Ptr(b.y.ptr), Arg::Ptr(b.eo.ptr), Arg::Ptr(tab_ptr + 24 * n as u64), Arg::Ptr(tab_ptr + (24 * n + 4 * na) as u64),
            // the shared expert's output is row n_expert_used of eo (`moe` launches it there), whatever n is
            Arg::Ptr(b.eo.ptr + (c.n_expert_used * h * 4) as u64), Arg::Ptr(b.sgl.ptr), Arg::U32(h as u32), Arg::U32(na as u32)]);
    }

    /// The n-gram memory at layer l, into gv (the caller adds it to r).
    fn ple(&self, l: usize) {
        self.ple_at(l, self.tokens.len(), self.b.r.ptr);
    }

    /// The n-gram memory at layer l for the token at position n - 1 with streams r, into gv.
    /// The per-layer-embedding step of layer `l` for the batch's m tokens (positions p0 .. p0 + m) in a handful of launches: one upload of every token's n-gram rows, the key and
    /// value projections as `mv_cols` (tensor cores), the norms / gate / dilated convolution as row kernels, `r += gv + silu(conv)`.  Four of the batch's per-row buffers that are
    /// idle here (`rn`, `up`, `qkv`, `x`) and `u` hold the intermediates.  False (nothing done) when they are too small.
    fn ple_batch(&self, l: usize, p0: usize, m: usize) -> bool {
        let c = &self.m.cfg;
        let p = format!("blk.{l}");
        let (h, cs) = (c.hidden, c.streams);
        let ch = h * cs;
        let mut e: Vec<f32> = Vec::new();
        let mut width = 0usize;
        if !std::env::var("SHADOWZERO_PLE_FIFO").is_ok_and(|v| v == "0") {
            let mut all_rows: Vec<i64> = Vec::new();
            let mut per_tok = 0usize;
            for j in 0..m {
                let rows = if let Some(tree) = self.verify_tree {
                    ple_rows_tree(c, &self.tokens[..p0], &self.tokens[p0..p0 + m], tree, j)
                } else {
                    ple_rows(c, &self.tokens[..p0 + j + 1])
                };
                if j == 0 {
                    per_tok = rows.len();
                } else if rows.len() != per_tok {
                    all_rows.clear();
                    break;
                }
                all_rows.extend_from_slice(&rows);
            }
            if !all_rows.is_empty() {
                self.m.ple_extend_rows(&all_rows, &mut e);
                if e.len().is_multiple_of(m) {
                    width = e.len() / m;
                } else {
                    return false;
                }
            }
        }
        if e.is_empty() {
            for j in 0..m {
                let rows = if let Some(tree) = self.verify_tree {
                    ple_rows_tree(c, &self.tokens[..p0], &self.tokens[p0..p0 + m], tree, j)
                } else {
                    ple_rows(c, &self.tokens[..p0 + j + 1])
                };
                for row in rows {
                    e.extend(self.m.ple_row(row));
                }
                if j == 0 {
                    width = e.len();
                } else if e.len() != width * (j + 1) {
                    return false;
                }
            }
        }
        let bb = &self.bb;
        let need = m * ch * 4;
        if width == 0 || width % 4 != 0 || m * width * 4 > bb.qkv.bytes || [&bb.rn, &bb.up, &bb.qkv, &bb.x].iter().any(|b| b.bytes < need) || bb.u.bytes < m * h * 4 {
            return false;
        }
        let (a_key, b_qry, c_gv, d_gvn, u_val) = (bb.rn.ptr, bb.up.ptr, bb.qkv.ptr, bb.x.ptr, bb.u.ptr);
        self.mmq_y_tag.set((0, 0, 0, 0, 0));
        self.upload_to(c_gv, &f32s(&e));
        self.mv_cols(&format!("{p}.ple_key.weight"), c_gv, width, a_key, ch, m);
        self.mv_cols(&format!("{p}.ple_value.weight"), c_gv, width, u_val, h, m);
        let (rn_rows, groups) = ("rmsnorm_groups_rows_f", cs as u32);
        self.k2(rn_rows, groups, m as u32, 256, &[Arg::Ptr(a_key), Arg::Ptr(self.sv(&format!("{p}.ple_norm_key.weight"))), Arg::Ptr(a_key), Arg::U32(h as u32), Arg::F32(c.eps), Arg::U32(cs as u32)]);
        self.k2(rn_rows, groups, m as u32, 256, &[Arg::Ptr(bb.r.ptr), Arg::Ptr(self.sv(&format!("{p}.ple_norm_query.weight"))), Arg::Ptr(b_qry), Arg::U32(h as u32), Arg::F32(c.eps), Arg::U32(cs as u32)]);
        self.k2("ple_gate_rows_f", cs as u32, m as u32, 256, &[Arg::Ptr(a_key), Arg::Ptr(b_qry), Arg::Ptr(u_val), Arg::Ptr(c_gv), Arg::U32(h as u32), Arg::U32(ch as u32)]);
        self.k2(rn_rows, groups, m as u32, 256, &[Arg::Ptr(c_gv), Arg::Ptr(self.sv(&format!("{p}.ple_norm_conv.weight"))), Arg::Ptr(d_gvn), Arg::U32(h as u32), Arg::F32(c.eps), Arg::U32(cs as u32)]);
        if self.replay.on.get() {
            self.k1("copy", m * ch, &[Arg::Ptr(self.replay.ple.ptr), Arg::Ptr(d_gvn), Arg::U32((m * ch) as u32)]);
        }
        let (k, dil) = (c.ple_conv_k as u32, c.ple_ngram as u32);
        if let Some(tree) = self.verify_tree {
            self.k2("ple_conv_rows_tree_f", (ch as u32).div_ceil(256), m as u32, 256, &[
                Arg::Ptr(d_gvn), Arg::Ptr(self.ple_state.ptr), Arg::Ptr(self.sv(&format!("{p}.ple_conv1d.weight"))),
                Arg::Ptr(c_gv), Arg::Ptr(bb.r.ptr), Arg::U32(ch as u32), Arg::U32(k), Arg::U32(dil), Arg::U32(tree.parents_packed()),
            ]);
        } else {
            self.k2("ple_conv_rows_f", (ch as u32).div_ceil(256), m as u32, 256, &[
                Arg::Ptr(d_gvn), Arg::Ptr(self.ple_state.ptr), Arg::Ptr(self.sv(&format!("{p}.ple_conv1d.weight"))),
                Arg::Ptr(c_gv), Arg::Ptr(bb.r.ptr), Arg::U32(ch as u32), Arg::U32(k), Arg::U32(dil),
            ]);
            self.k1("ple_state_update", ch, &[Arg::Ptr(d_gvn), Arg::Ptr(self.ple_state.ptr), Arg::U32(ch as u32), Arg::U32((k - 1) * dil), Arg::U32(m as u32)]);
        }
        true
    }

    fn ple_at(&self, l: usize, n: usize, r: u64) {
        let c = &self.m.cfg;
        let p = format!("blk.{l}");
        let (h, cs) = (c.hidden, c.streams);
        let ch = h * cs;
        let t_ple = std::time::Instant::now();
        let rows = ple_rows(c, &self.tokens[..n]);
        self.m.ple_prefetch(&rows);
        let e: Vec<f32> = rows.into_iter().flat_map(|row| self.m.ple_row(row)).collect();
        self.ple_host.set(self.ple_host.get() + t_ple.elapsed().as_secs_f64());
        self.ple_calls.set(self.ple_calls.get() + 1);
        let b = &self.b;
        self.upload_to(b.pe.ptr, &f32s(&e));
        self.mv_pair(&format!("{p}.ple_key.weight"), b.key.ptr, &format!("{p}.ple_value.weight"), b.val.ptr, b.pe.ptr);
        self.k("rmsnorm_groups", cs as u32, 256, &[Arg::Ptr(b.key.ptr), Arg::Ptr(self.sv(&format!("{p}.ple_norm_key.weight"))),
                                                  Arg::Ptr(b.keyn.ptr), Arg::U32(h as u32), Arg::F32(c.eps)]);
        self.k("rmsnorm_groups", cs as u32, 256, &[Arg::Ptr(r), Arg::Ptr(self.sv(&format!("{p}.ple_norm_query.weight"))),
                                                  Arg::Ptr(b.qry.ptr), Arg::U32(h as u32), Arg::F32(c.eps)]);
        self.k("ple_gate", cs as u32, 256, &[Arg::Ptr(b.keyn.ptr), Arg::Ptr(b.qry.ptr), Arg::Ptr(b.val.ptr), Arg::Ptr(b.gv.ptr),
                                            Arg::U32(h as u32)]);
        self.k("rmsnorm_groups", cs as u32, 256, &[Arg::Ptr(b.gv.ptr), Arg::Ptr(self.sv(&format!("{p}.ple_norm_conv.weight"))),
                                                  Arg::Ptr(b.gvn.ptr), Arg::U32(h as u32), Arg::F32(c.eps)]);
        self.k1("ple_conv_step", ch, &[Arg::Ptr(b.gvn.ptr), Arg::Ptr(self.ple_state.ptr),
                                      Arg::Ptr(self.sv(&format!("{p}.ple_conv1d.weight"))), Arg::Ptr(b.gv.ptr), Arg::U32(ch as u32),
                                      Arg::U32(c.ple_conv_k as u32), Arg::U32(c.ple_ngram as u32)]);
    }
}

impl GpuSession<'_, '_> {
    /// Decays short/long EMAs every `adapt_every` decode tokens and proactively swaps cold evictable
    /// VRAM slots with hotter RAM-tier experts (`short_ema >= 1.5 * cold + 2.0`) on `copy_stream`.
    fn maybe_adapt(&mut self, decode_tokens: usize) {
        if !self.cache.adapt_on || self.cache.slots == 0 {
            return;
        }
        self.cache.decode_tokens_total += decode_tokens as u64;
        self.cache.decode_steps += decode_tokens;
        if self.cache.decode_steps < self.cache.adapt_every {
            return;
        }
        self.cache.decode_steps = 0;
        self.cache.decay_tick();
        if self.lent.is_some() || self.pipe_active || self.ram.region.is_none() || self.cache.adapt_swaps_cap == 0 {
            return;
        }
        let swaps = self.cache.plan_adapt_swaps(
            self.layers.0..self.layers.1,
            |l, e| self.ram.at.contains_key(&(l, e)),
            self.cache.adapt_swaps_cap,
        );
        if swaps.is_empty() {
            return;
        }
        self.ctx.bind().unwrap();
        self.adapt_ev.record(None).unwrap();
        self.ctx.stream_wait_event(Some(&self.copy_stream), &self.adapt_ev).unwrap();
        let arena = self.cache.arena.as_ref().unwrap().ptr;
        let region = self.ram.region.as_ref().unwrap();
        let stream = self.copy_stream.raw();
        let mut dsts = Vec::with_capacity(swaps.len());
        let mut srcs = Vec::with_capacity(swaps.len());
        let mut host_srcs = Vec::with_capacity(swaps.len());
        let mut lens = Vec::with_capacity(swaps.len());
        let mut actual = 0u64;
        for (l, e, s) in swaps {
            let Some(&off) = self.ram.at.get(&(l, e)) else { continue };
            let total = self.moe_meta[l].as_ref().map_or_else(
                || ["gate", "up", "down"].iter().map(|p| self.m.expert_bytes(&format!("blk.{l}.ffn_{p}_exps.weight"))).sum(),
                |mt| mt.sizes.iter().sum(),
            );
            if let Some(&r) = self.ram.ring_by_off.get(&off) {
                self.ram.ring_ref[r] = true;
            }
            if let Some(old) = self.cache.owner[s].take() {
                self.cache.map.remove(&old);
            }
            self.cache.owner[s] = Some((l, e));
            self.cache.map.insert((l, e), s);
            self.cache.stamp[s] = self.cache.clock;
            let src = region.slice(off, total);
            dsts.push(arena + self.cache.slot_offset[s]);
            srcs.push(region.dev_addr(off));
            host_srcs.push(src.as_ptr() as u64);
            lens.push(total);
            actual += 1;
        }
        if !dsts.is_empty() {
            self.upload_batch(&mut dsts, &mut srcs, &host_srcs, &mut lens, stream);
            self.copy_event.record(Some(&self.copy_stream)).unwrap();
            self.copy_stream.flush();
            self.ctx.stream_wait_event(None, &self.copy_event).unwrap();
            self.ram.served += actual;
            self.expert_uploads += 3 * actual as usize;
            self.cache.adapt_swaps += actual;
        }
    }

    /// Total decode tokens observed by adaptive EMA tracking across this session (and peer if paired).
    pub fn decode_tokens_total(&self) -> u64 {
        self.cache.decode_tokens_total.max(self.peer.as_deref().map_or(0, |p| p.decode_tokens_total()))
    }

    /// Exports the dual-timescale `long_ema` profile across this session and any attached peer stage.
    pub fn export_profile(&self) -> RoutingProfile {
        let (nl, ne) = (self.m.cfg.n_layer, self.m.cfg.n_expert);
        let mut out = RoutingProfile::new(nl, ne);
        if self.cache.long_ema.len() == nl * ne {
            let local = RoutingProfile {
                n_layer: nl,
                n_expert: ne,
                decode_tokens: self.cache.decode_tokens_total,
                long_ema: self.cache.long_ema.clone(),
            };
            let _ = out.merge_layers(&local, self.layers.0..self.layers.1);
        }
        if let Some(p) = self.peer.as_deref() {
            let pr = p.export_profile();
            let _ = out.merge_layers(&pr, p.layers.0..p.layers.1);
        }
        out
    }

    /// Combines routing counts across this session and any peer GPU stages without double-counting `tokens`.
    pub fn routing_merged(&self) -> RoutingCounts {
        let mut out = self.routing.clone();
        if let Some(p) = self.peer.as_deref() {
            let pr = p.routing_merged();
            for (dst, src) in out.count.iter_mut().zip(&pr.count) {
                *dst += *src;
            }
        }
        out
    }
}

impl Drop for GpuSession<'_, '_> {
    fn drop(&mut self) {
        crate::kvvmm::VmmRegion::release_pool(self.ctx, &mut self.vmm_pool);
        // little-endian: u32 token count, the tokens (u32), u32 record width k, then (layer, k expert ids) as u16s
        if let Some((path, log)) = self.route_log.take() {
            let k = self.m.cfg.n_expert_used as u32;
            let mut b: Vec<u8> = (self.tokens.len() as u32).to_le_bytes().to_vec();
            b.extend(self.tokens.iter().flat_map(|t| t.to_le_bytes()));
            b.extend(k.to_le_bytes());
            b.extend(log.iter().flat_map(|v| v.to_le_bytes()));
            if let Err(e) = std::fs::write(&path, b) {
                eprintln!("SHADOWZERO_ROUTE_LOG {path}: {e}");
            }
        }
    }
}

impl Stepper for GpuSession<'_, '_> {
    fn step(&mut self, token: u32) -> Vec<f32> {
        GpuSession::step(self, token)
    }
    fn step_prefill(&mut self, token: u32) {
        GpuSession::step_prefill(self, token);
    }
    fn prefill(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.logits_last = !std::env::var("SHADOWZERO_LOGITS_LAST").is_ok_and(|v| v == "0");
        let out = self.step_batch(tokens).pop().unwrap_or_default();
        self.logits_last = false;
        out
    }
    fn start_trace(&mut self) {
        self.trace = Some(BTreeMap::new());
    }
    fn take_trace(&mut self) -> Option<BTreeMap<String, Vec<f32>>> {
        self.trace.take()
    }
    fn set_stop_after(&mut self, n: Option<usize>) {
        self.stop_after = n;
    }
    fn routing(&self) -> Option<&RoutingCounts> {
        Some(&self.routing)
    }
    fn report(&self) -> String {
        GpuSession::report(self)
    }
}

impl<'m, 'c> GpuSession<'m, 'c> {
    /// Active KV cache quantization format for this session.
    pub fn kv_format(&self) -> KvFormat {
        self.kv_fmt
    }

    pub fn report(&self) -> String {
        let (slots, bytes, hits, misses) = self.cache_stats();
        let (ram_exp, ram_bytes, ram_serv, file_serv) = self.ram_tier_stats();
        let arena_bytes = self.cache.arena_bytes + self.peer.as_ref().map_or(0, |p| p.cache.arena_bytes);
        let arena_gib = arena_bytes as f64 / (1u64 << 30) as f64;
        let avg_mib = if slots > 0 { (arena_bytes as f64 / slots as f64) / (1u64 << 20) as f64 } else { bytes as f64 / (1u64 << 20) as f64 };
        let fill_secs = self.ram.fill_secs + self.peer.as_ref().map_or(0.0, |p| p.ram.fill_secs);
        let head_kind = if self.has_cert_head_proxy() {
            "q8cert"
        } else if self.head_proxy.is_some() || self.peer.as_ref().is_some_and(|p| p.head_proxy.is_some()) {
            "q2p"
        } else {
            "exl3"
        };
        let pdl_on = self.ctx.cc.0 >= 9 && crate::driver::pdl_enabled() && self.ctx.api.cuLaunchKernelEx.is_some();
        format!("expert cache: {slots} slots x {avg_mib:.2} MiB = {arena_gib:.2} GiB; {hits} hits, {misses} misses ({:.1}% hits); {} slice uploads; kv: {}, hc: {}, head: {}, pdl: {}",
                100.0 * hits as f64 / (hits + misses).max(1) as f64, self.expert_uploads + self.peer.as_ref().map_or(0, |p| p.expert_uploads),
                self.kv_fmt.name(),
                if self.hc_q8 { "q8" } else { "bf16" },
                head_kind,
                if pdl_on { "on" } else { "off" })
            + &(if std::env::var("SHADOWZERO_VRAM_MAP").is_ok() { format!("; vram free now {} MiB", self.mem_info().0 >> 20) } else { String::new() })
            + &(if self.cache.adapt_on {
                let swaps = self.cache.adapt_swaps + self.peer.as_ref().map_or(0, |p| p.cache.adapt_swaps);
                let skips = self.cache.hysteresis_skips + self.peer.as_ref().map_or(0, |p| p.cache.hysteresis_skips);
                format!("; expert adapt: {swaps} swaps, {skips} hysteresis skips")
            } else {
                String::new()
            })
            + &(if self.cache.admit_after > 0 { format!("; admit-after {}: {} misses kept out of the cache", self.cache.admit_after, self.cache.scratch_reads) } else { String::new() })
            + &format!("; RAM tier: {ram_exp} experts, {:.2} GiB pinned (filled in {:.1} s), misses served {ram_serv} from RAM, {file_serv} from the file",
                       ram_bytes as f64 / (1u64 << 30) as f64, fill_secs)
            + &self.cpu.as_ref().map(|c| format!("; CPU experts: up to {} per layer, {} computed", c.1, self.cpu_served))
                .unwrap_or_default()
            + &(if self.pipeline { format!("; pipelined verify passes: {}", self.pipelined_passes) } else { String::new() })
            + &(if self.plan_lat.0 > 0 {
                format!("; MoE host latency, router logits received to first expert kernel queued: {:.0} us a layer",
                        1e6 * self.plan_lat.1 / self.plan_lat.0 as f64)
            } else { String::new() })
            + &self.cpu.as_ref().filter(|_| self.cpu_join.0 > 0).map(|_| {
                let (n, join, job) = self.cpu_join;
                format!("; verify-pass CPU joins: {n}, host waited {:.0} us each, submit-to-result {:.0} us each, choosing and submitting {:.0} us, uploading the outputs {:.0} us",
                        1e6 * join / n as f64, 1e6 * job / n as f64, 1e6 * self.cpu_host.0 / n as f64,
                        1e6 * self.cpu_host.1 / n as f64)
            }).unwrap_or_default()
            + &{
                let v = &self.verify_stats;
                if v[0] > 0.0 {
                    let n = v[0];
                    format!("; verify passes {:.0} ({:.1} tokens): {:.1} ms each, GPU waits {:.1} ms, file {:.1} ms, launches {:.0}                              ({:.1} ms of host)", n, v[1] / n, 1e3 * v[2] / n, 1e3 * v[3] / n, 1e3 * v[4] / n, v[6] / n, 1e3 * v[5] / n)
                } else {
                    String::new()
                }
            }
            + &{
                match self.ltime.as_ref() {
                    Some(l) if l.borrow().len() > 1 => {
                        let _ = self.ctx.synchronize();
                        let v = l.borrow();
                        let mut sum: Vec<(&str, f64, usize)> = vec![];
                        for w in v.windows(2) {
                            if w[1].0 == "(start)" {
                                continue;
                            }
                            let ms = w[1].1.since(&w[0].1).unwrap_or(0.0) as f64;
                            match sum.iter_mut().find(|x| x.0 == w[1].0) {
                                Some(x) => { x.1 += ms; x.2 += 1; }
                                None => sum.push((w[1].0, ms, 1)),
                            }
                        }
                        let passes = v.iter().filter(|x| x.0 == "(start)").count().max(1) as f64;
                        format!("; per batched pass: {}", sum.iter().map(|(n, ms, c)| format!("{n} {:.1} ms ({:.0}x)", ms / passes, *c as f64 / passes))
                            .collect::<Vec<_>>().join(", "))
                    }
                    _ => String::new(),
                }
            }
            + &(if self.ple_calls.get() > 0 {
                format!("; n-gram rows: {:.2} ms a token on the host", 1e3 * self.ple_host.get() / self.ple_calls.get() as f64)
            } else {
                String::new()
            })
            + &(if self.zero_copy { format!("; {} experts read in place over PCIe", self.ram.zc_reads) } else { String::new() })
            + &(if self.tail_skip > 0 { format!("; tail skip (rank >= {}): {} routed experts skipped", self.tail_skip, self.tail_skipped) } else { String::new() })
            + &format!("; host waits per step: router {:.1} ms, copies {:.1} ms, file {:.1} ms",
                       1e3 * self.waits[0] / self.tokens.len().max(1) as f64, 1e3 * self.waits[1] / self.tokens.len().max(1) as f64,
                       1e3 * self.waits[2] / self.tokens.len().max(1) as f64)
            + &{
                use std::sync::atomic::Ordering::Relaxed;
                let n = self.tokens.len().max(1) as f64;
                format!("; kernel launches per step {:.0}, {:.1} ms of host time in them",
                        crate::kernels::LAUNCHES.0.load(Relaxed) as f64 / n, crate::kernels::LAUNCHES.1.load(Relaxed) as f64 / 1e6 / n)
            }
            + &self.prefetch.as_ref().map(|p| format!("; pre-gated prefetch: top {}, {} copied ahead, {} used ({:.1}%)", p.k,
                                                       p.issued, p.used, 100.0 * p.used as f64 / p.issued.max(1) as f64))
                .unwrap_or_default()
            + &self.vpf.as_ref().map(|v| format!("; verify prefetch: top {} (at most {} a layer), {} layers predicted, {} with copies, {} copied ahead, {} used ({:.1}%), {} misses left in the layers with copies",
                                                  v.n, v.max, v.layers, v.copied_layers, v.issued, v.used, 100.0 * v.used as f64 / v.issued.max(1) as f64, v.misses_after))
                .unwrap_or_default()
            + &self.pregate.as_ref().map(|p| {
                let t = p.counts.iter().fold([0u64; 5], |a, k| std::array::from_fn(|i| a[i] + k[i]));
                let pc = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
                format!("; pre-gating probe: top-10 {:.1}%, top-16 {:.1}% of routed experts; {:.1}% of misses in the top 16                          ({} misses)", pc(t[1], t[0]), pc(t[2], t[0]), pc(t[4], t[3]), t[3])
            }).unwrap_or_default()
            + &self.mtp_probe.map(|(n, hit)| format!("; MTP probe: {hit}/{n} drafts right ({:.1}%)",
                                                       100.0 * hit as f64 / n.max(1) as f64)).unwrap_or_default()
            + if self.mtp.is_some() { "; MTP: active (speculative decoding with tuned basalt head)" } else { "" }
            + &{
                let mut kt: Vec<_> = self.mvp.kernel_times().into_iter().chain(self.fw.kernel_times()).chain(self.ex3.iter().flat_map(|p| p.kernel_times())).collect();
                kt.sort_by(|a, b| b.1.total_cmp(&a.1));
                let n = self.tokens.len().max(1) as f64;
                if kt.is_empty() { String::new() } else {
                    let total: f64 = kt.iter().map(|k| k.1).sum();
                    format!("
  GPU kernel time per token {:.2} ms: {}", total / n, kt.iter().take(16)
                        .map(|(k, ms, c)| format!("{k} {:.2} ms ({:.0}x)", ms / n, *c as f64 / n)).collect::<Vec<_>>().join(", "))
                }
            }
            + &self.prof.as_ref().map(|p| {
                let n = self.tokens.len().max(1) as f64;
                let total: f64 = p.phases.iter().map(|x| x.1).sum();
                let parts: Vec<String> = p.phases.iter()
                    .map(|(name, t)| format!("{name} {:.1} ms ({:.0}%)", 1e3 * t / n, 100.0 * t / total.max(1e-9)))
                    .collect();
                format!("\n  profile over {} steps, {:.1} ms/step (synchronized): {}", n, 1e3 * total / n, parts.join(", "))
            }).unwrap_or_default()
    }
}

#[cfg(test)]
mod subchunk_tests {
    use super::*;

    /// Every shape of prompt pass: the sub-chunks tile the pass, each fits the temporaries and lies inside one part of the residual storage, and the first is never a
    /// small-batch one (docs/STATUS.md 111).
    #[test]
    fn a_prompt_pass_never_starts_with_a_small_batch_sub_chunk() {
        for rows in [64usize, 2048, 16384] {
            for m in (rows + 1)..(3 * rows + 40) {
                let (v, first) = prompt_subchunks(m, rows);
                assert_eq!(v.iter().map(|&(_, n)| n).sum::<usize>(), m, "m={m} rows={rows}");
                let pad = (rows - first) % rows;
                let mut at = 0;
                for &(s0, n) in &v {
                    assert_eq!(s0, at);
                    assert!(n >= 1 && n <= rows, "m={m} rows={rows}: sub-chunk of {n}");
                    assert_eq!((s0 + pad) / rows, (s0 + pad + n - 1) / rows, "m={m} rows={rows}: sub-chunk {s0}+{n} spans two parts");
                    at += n;
                }
                assert_eq!(v[0].1, if first == 0 { rows } else { first });
                assert!(first == 0 || first > MAX_VERIFY, "m={m} rows={rows}: first sub-chunk of {first} rows");
            }
        }
        // the shape of the crash: 3 rows over three full sub-chunks (6,147 rows of 2,048)
        let (v, first) = prompt_subchunks(3 * 2048 + 3, 2048);
        assert_eq!(first, 19);
        assert_eq!(v.iter().map(|&(_, n)| n).collect::<Vec<_>>(), vec![19, 2048, 2048, 2032]);
        // an exact multiple and an ordinary remainder are as before
        assert_eq!(prompt_subchunks(2 * 2048, 2048).0, vec![(0, 2048), (2048, 2048)]);
        assert_eq!(prompt_subchunks(2048 + 100, 2048).0, vec![(0, 100), (100, 2048)]);
    }
}

/// A made-up host snapshot (two attention layers, one with an indexer pooled 4 positions a block, one without a KV, a draft layer) of `tokens`, for tests of the
/// conversation cache: a position's rows depend on its index only, as a real KV's depend on the tokens before it, so snapshots of a shorter and a longer start of
/// the same tokens hold the same rows for the shared positions.
#[doc(hidden)]
pub fn test_snapshot<'c>(tokens: Vec<u32>) -> Snapshot<'c> {
    test_snapshot_kv(tokens, 16)
}

/// `test_snapshot` with the first KV layer's V at `vst` bytes a position (its K takes 16).
#[doc(hidden)]
pub fn test_snapshot_kv<'c>(tokens: Vec<u32>, vst: usize) -> Snapshot<'c> {
    let n = tokens.len();
    let rows = |seed: u8, count: usize, stride: usize| -> Saved<'c> {
        Saved::Host((0..count * stride).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed).wrapping_add((i / stride.max(1)) as u8 ^ 0x5a)).collect())
    };
    let ratio = 4;
    let layer = |seed: u8, kst: usize, rst: usize| SnapKv {
        k: rows(seed, n, kst),
        v: rows(seed.wrapping_add(1), n, kst),
        raw: rows(seed.wrapping_add(2), n, rst),
        blocks: rows(seed.wrapping_add(3), n / ratio, rst),
        nblocks: n / ratio,
        ratio,
    };
    Snapshot {
        tokens,
        delta: vec![Some((Saved::Host(vec![n as u8; 40]), Saved::Host(vec![9; 12]))), None],
        ple: Saved::Host(vec![3; 24]),
        kv: vec![None, Some(SnapKv { v: rows(11, n, vst), ..layer(10, 16, 8) }), Some(SnapKv { raw: Saved::Host(vec![]), blocks: Saved::Host(vec![]), nblocks: 0, ratio: 0, ..layer(20, 8, 0) })],
        nblocks: vec![0, n / ratio, 0],
        mtp: Some((Saved::Host(vec![5; 6]), true, Some((rows(40, n, 12), rows(41, n, 12))))),
        peer: None,
    }
}

#[cfg(test)]
mod snapshot_disk_tests {
    use super::*;

    fn snap<'c>(n: usize) -> Snapshot<'c> {
        test_snapshot((0..n as u32).map(|i| i * 7 % 1000).collect())
    }

    fn hosts<'a>(s: &'a Snapshot) -> Vec<&'a [u8]> {
        let h = |x: &'a Saved| match x { Saved::Host(v) => v.as_slice(), _ => panic!() };
        let mut o = vec![];
        for (a, b) in s.delta.iter().flatten() {
            o.push(h(a));
            o.push(h(b));
        }
        o.push(h(&s.ple));
        for k in s.kv.iter().flatten() {
            o.extend([h(&k.k), h(&k.v), h(&k.raw), h(&k.blocks)]);
        }
        if let Some((l, _, Some((k, v)))) = &s.mtp {
            o.extend([h(l), h(k), h(v)]);
        }
        o
    }

    #[test]
    fn a_snapshot_split_into_pieces_and_read_back_is_the_snapshot() {
        let full = snap(203);
        // two pieces cut at a position that is not a multiple of the block size, then a third at a block boundary
        let cuts = [0usize, 70, 160, 203];
        let mut builder = None;
        let (state, _) = full.disk_parts(0).unwrap();
        for w in cuts.windows(2) {
            // the rows of positions w[0]..w[1] come from the snapshot that was current at w[1] (any longer one holds the same rows)
            let at_end = snap(w[1]);
            let (_, rows) = at_end.disk_parts(w[0]).unwrap();
            let b = builder.get_or_insert_with(|| Snapshot::builder_from_disk(&state, full.tokens.clone()).unwrap());
            b.add_rows(w[0], w[1], &rows).unwrap();
        }
        let back = builder.unwrap().finish().unwrap();
        assert_eq!(back.tokens, full.tokens);
        assert_eq!(back.nblocks, full.nblocks);
        assert_eq!(hosts(&back), hosts(&full));
        assert_eq!(back.mtp.as_ref().map(|m| m.1), Some(true));
        assert_eq!(back.kv[1].as_ref().unwrap().nblocks, 203 / 4);
    }

    #[test]
    fn a_snapshot_whose_v_is_smaller_than_its_k_survives_the_disk_format() {
        let make = |n: usize| test_snapshot_kv((0..n as u32).map(|i| i * 7 % 1000).collect(), 10);
        let full = make(203);
        let (state, _) = full.disk_parts(0).unwrap();
        let mut b = Snapshot::builder_from_disk(&state, full.tokens.clone()).unwrap();
        for w in [0usize, 70, 160, 203].windows(2) {
            let (_, rows) = make(w[1]).disk_parts(w[0]).unwrap();
            b.add_rows(w[0], w[1], &rows).unwrap();
        }
        let back = b.finish().unwrap();
        assert_eq!(hosts(&back), hosts(&full));
        let kv = back.kv[1].as_ref().unwrap();
        assert_eq!((kv.k.len(), kv.v.len()), (203 * 16, 203 * 10));
        // equal sizes keep the old state layout: one stride, no extra word
        let (old, _) = snap(203).disk_parts(0).unwrap();
        assert_eq!(state.len(), old.len() + 8);
    }

    #[test]
    fn rows_out_of_order_or_short_are_refused() {
        let full = snap(50);
        let (state, rows) = full.disk_parts(0).unwrap();
        let mut b = Snapshot::builder_from_disk(&state, full.tokens.clone()).unwrap();
        assert!(b.add_rows(10, 50, &rows).is_err(), "must start where the previous range ended");
        assert!(b.add_rows(0, 49, &rows).is_err(), "a range with the wrong number of bytes");
        let b2 = Snapshot::builder_from_disk(&state, full.tokens.clone()).unwrap();
        assert!(b2.finish().is_err(), "no rows added");
        let mut b3 = Snapshot::builder_from_disk(&state, full.tokens.clone()).unwrap();
        b3.add_rows(0, 50, &rows).unwrap();
        assert!(b3.finish().is_ok());
        assert!(Snapshot::builder_from_disk(&state[..state.len() - 5], full.tokens.clone()).is_err(), "a cut state");
    }
}

#[cfg(test)]
mod verify_tree_tests {
    use super::*;

    #[test]
    fn verify_tree_metadata_and_ancestors_match_spec() {
        let lin = VerifyTree::linear(4);
        assert!(lin.is_root_fork());
        assert_eq!(lin.parents[..4], [-1, 0, 1, 2]);
        assert_eq!(lin.depths[..4], [0, 1, 2, 3]);
        assert_eq!(lin.parents_packed(), 0x210f);
        assert_eq!(lin.depths_packed(), 0x3210);
        let (lo, hi) = lin.anc_masks();
        assert_eq!(lo, 0b0000_1111_0000_0111_0000_0011_0000_0001);
        assert_eq!(hi, 0);
        assert_eq!(lin.ancestors_of(3), vec![0, 1, 2, 3]);

        // Root-fork: trunk len=3 (rows 0..=3), branch len=2 (rows 4,5 forking at 0)
        let tf = VerifyTree::root_fork(3, 2);
        assert_eq!(tf.len, 6);
        assert!(tf.is_root_fork());
        assert_eq!(tf.parents[..6], [-1, 0, 1, 2, 0, 4]);
        assert_eq!(tf.depths[..6], [0, 1, 2, 3, 1, 2]);
        assert_eq!(tf.parents_packed(), 0x0040_210f);
        assert_eq!(tf.depths_packed(), 0x0021_3210);
        let (lo, hi) = tf.anc_masks();
        assert_eq!(lo, 0x0f_07_03_01);
        assert_eq!(hi, 0x00_00_31_11);
        assert_eq!(tf.ancestors_of(4), vec![0, 4]);
        assert_eq!(tf.ancestors_of(5), vec![0, 4, 5]);

        let mut bad = tf;
        bad.parents[5] = 0; // two forks off root (not supported single root-fork)
        assert!(!bad.is_root_fork());
    }
}

/// The EXL3 decode kernel to launch for a matrix of `cols` inputs: (entry point, threads, dynamic shared bytes).  The k-sliced kernels
/// (`_s4`: 4 slices of 8 warps = 1024 threads, `_s2` for the short inputs of the expert down projection and the like) rotate the whole input
/// into shared memory first and split the tile rows over the slices; the plain ones (`SHADOWZERO_EXL3_V1=1`, or an input too long for the 48 KiB
/// of static shared memory, or not whole 128-blocks) run one slice a block (STATUS 139).
fn exl3_kernel(base: &str, bits: &str, cols: usize, batch: bool) -> (String, u32, u32) {
    static V1: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let _ = batch;
    if *V1.get_or_init(|| std::env::var("SHADOWZERO_EXL3_V1").is_ok_and(|v| v == "1")) || !cols.is_multiple_of(128) || (base != "matvec_cols_exl3" && cols * 4 > 48 * 1024) {
        return (format!("{base}_{bits}"), 256, 0);
    }
    if base == "matvec_cols_exl3" {
        // m <= 8 inputs: a slice rotates one 128-block of every input at a time, so no shared memory for the whole input
        return (format!("{base}_s4_{bits}"), 1024, 0);
    }
    let ks: u32 = if cols <= 1024 { 2 } else { 4 };
    (format!("{base}_s{ks}_{bits}"), 256 * ks, (cols * 4) as u32)
}

/// EXL3 experts through the grouped plan (`matvec_grouped_exl3_s4_*`, STATUS 140); `SHADOWZERO_EXL3_GROUPED=0` makes a batch take the per-token expert route again.
fn exl3_groups_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_EXL3_GROUPED").is_ok_and(|v| v != "0") || std::env::var("SHADOWZERO_EXL3_GROUPED").is_err())
}

/// The tensor-core EXL3 prompt kernel for dense projections (`SHADOWZERO_EXL3_MMA=0`: the m <= 8 chunked ones; STATUS 140).
/// `SHADOWZERO_EXL3_DEVPLAN=0`: an EXL3 prompt's routing and grouping are done on the host again (a 4.7 ms stall a layer and sub-chunk, STATUS 163).
fn exl3_devplan_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_EXL3_DEVPLAN").map_or(true, |v| v != "0"))
}

fn exl3_mma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_EXL3_MMA").map_or(true, |v| v != "0"))
}

/// Rows of the EXL3 prompt kernels' rotated-input scratch (`GpuSession::exl3_rot`): 2,048 rows of the widest dense input (6,144) is 25 MiB.
const EXL3_ROT_ROWS: usize = 2048;

/// The input rotation of a prompt's dense EXL3 projections done once a matrix in a pre-pass (`SHADOWZERO_EXL3_PRE=0`: inside each tensor-core block; STATUS 143).
fn exl3_pre_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_EXL3_PRE").map_or(true, |v| v != "0"))
}

/// The EXL3 8-token group kernel specialised on the plan's largest group (2, 4 or 8 tokens; `SHADOWZERO_EXL3_GM=0`: always 8; STATUS 144).
fn exl3_gm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_EXL3_GM").map_or(true, |v| v != "0"))
}

/// Split-K for the dense EXL3 projections with few output blocks in the m <= 8 launches (`SHADOWZERO_EXL3_SK=0`: one launch each; STATUS 144).
fn exl3_sk_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_EXL3_SK").map_or(true, |v| v != "0"))
}

/// Zero-allocation host MoE routing / group planning in `moe_batch` (`SHADOWZERO_MOE_HOST_FAST=0`: off).
fn moe_host_fast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_MOE_HOST_FAST").map_or(true, |v| v != "0"))
}

fn exl3_grouped_kernel(chunk_n: usize, gm_mode: u8, rate: &str) -> std::borrow::Cow<'static, str> {
    if chunk_n == 64 {
        return match rate {
            "1" => "mma_grouped_exl3_1".into(), "1h" => "mma_grouped_exl3_1h".into(),
            "2" => "mma_grouped_exl3_2".into(), "2h" => "mma_grouped_exl3_2h".into(),
            "3" => "mma_grouped_exl3_3".into(), "3h" => "mma_grouped_exl3_3h".into(),
            "4" => "mma_grouped_exl3_4".into(), "5" => "mma_grouped_exl3_5".into(),
            "6" => "mma_grouped_exl3_6".into(), "7" => "mma_grouped_exl3_7".into(),
            "8" => "mma_grouped_exl3_8".into(),
            _ => format!("mma_grouped_exl3_{rate}").into(),
        };
    }
    match (gm_mode, rate) {
        (2, "1") => "matvec_grouped_exl3_m2s4_1".into(), (2, "1h") => "matvec_grouped_exl3_m2s4_1h".into(),
        (2, "2") => "matvec_grouped_exl3_m2s4_2".into(), (2, "2h") => "matvec_grouped_exl3_m2s4_2h".into(),
        (2, "3") => "matvec_grouped_exl3_m2s4_3".into(), (2, "3h") => "matvec_grouped_exl3_m2s4_3h".into(),
        (2, "4") => "matvec_grouped_exl3_m2s4_4".into(), (2, "5") => "matvec_grouped_exl3_m2s4_5".into(),
        (2, "6") => "matvec_grouped_exl3_m2s4_6".into(), (2, "7") => "matvec_grouped_exl3_m2s4_7".into(),
        (2, "8") => "matvec_grouped_exl3_m2s4_8".into(),
        (4, "1") => "matvec_grouped_exl3_m4s4_1".into(), (4, "1h") => "matvec_grouped_exl3_m4s4_1h".into(),
        (4, "2") => "matvec_grouped_exl3_m4s4_2".into(), (4, "2h") => "matvec_grouped_exl3_m4s4_2h".into(),
        (4, "3") => "matvec_grouped_exl3_m4s4_3".into(), (4, "3h") => "matvec_grouped_exl3_m4s4_3h".into(),
        (4, "4") => "matvec_grouped_exl3_m4s4_4".into(), (4, "5") => "matvec_grouped_exl3_m4s4_5".into(),
        (4, "6") => "matvec_grouped_exl3_m4s4_6".into(), (4, "7") => "matvec_grouped_exl3_m4s4_7".into(),
        (4, "8") => "matvec_grouped_exl3_m4s4_8".into(),
        (0, "1") => "matvec_grouped_exl3_s4_1".into(), (0, "1h") => "matvec_grouped_exl3_s4_1h".into(),
        (0, "2") => "matvec_grouped_exl3_s4_2".into(), (0, "2h") => "matvec_grouped_exl3_s4_2h".into(),
        (0, "3") => "matvec_grouped_exl3_s4_3".into(), (0, "3h") => "matvec_grouped_exl3_s4_3h".into(),
        (0, "4") => "matvec_grouped_exl3_s4_4".into(), (0, "5") => "matvec_grouped_exl3_s4_5".into(),
        (0, "6") => "matvec_grouped_exl3_s4_6".into(), (0, "7") => "matvec_grouped_exl3_s4_7".into(),
        (0, "8") => "matvec_grouped_exl3_s4_8".into(),
        (2, _) => format!("matvec_grouped_exl3_m2s4_{rate}").into(),
        (4, _) => format!("matvec_grouped_exl3_m4s4_{rate}").into(),
        _ => format!("matvec_grouped_exl3_s4_{rate}").into(),
    }
}

fn ty_lower_static(ty: &shadowzero_model::gguf::GgmlType) -> std::borrow::Cow<'static, str> {
    let s = ty.name();
    match s.as_str() {
        "Q4_K" => "q4_k".into(),
        "Q6_K" => "q6_k".into(),
        "Q8_0" => "q8_0".into(),
        "IQ4_XS" => "iq4_xs".into(),
        "IQ4_NL" => "iq4_nl".into(),
        "IQ3_S" => "iq3_s".into(),
        "IQ3_XXS" => "iq3_xxs".into(),
        "IQ2_S" => "iq2_s".into(),
        "IQ2_XS" => "iq2_xs".into(),
        "IQ2_XXS" => "iq2_xxs".into(),
        "BF16" => "bf16".into(),
        "F16" => "f16".into(),
        "F32" => "f32".into(),
        _ => s.to_lowercase().into(),
    }
}

#[cfg(test)]
mod expert_cache_tests {
    use super::*;

    fn mk_cache(adapt_on: bool) -> ExpertCache<'static> {
        let mut cache = ExpertCache {
            arena: None,
            slot_offset: vec![0, 100, 200],
            layer_range: Vec::from([0..3]),
            evict_range: Vec::from([1..3]), // slot 0 pinned, slots 1..3 evictable
            slot_bytes: 100,
            arena_bytes: 300,
            used_bytes: 300,
            slots: 3,
            map: HashMap::new(),
            owner: vec![Some((0, 0)), Some((0, 1)), Some((0, 2))],
            stamp: vec![10, 5, 8],
            clock: 10,
            hits: 0,
            misses: 0,
            admit_after: 0,
            seen: HashMap::new(),
            scratch_reads: 0,
            adapt_on,
            n_layer: 1,
            n_expert: 5,
            short_ema: vec![0.0; 5],
            long_ema: vec![0.0; 5],
            prompt_ema: vec![0.0; 5],
            steady: 100.0,
            decode_steps: 0,
            decode_tokens_total: 0,
            adapt_every: 8,
            adapt_swaps_cap: 2,
            adapt_swaps: 0,
            hysteresis_skips: 0,
        };
        cache.map.insert((0, 0), 0);
        cache.map.insert((0, 1), 1);
        cache.map.insert((0, 2), 2);
        cache
    }

    #[test]
    fn dual_timescale_ema_and_prompt_isolation() {
        let mut cache = mk_cache(true);
        cache.init_ema(Some(&[10.0, 4.0, 2.0, 0.0, 0.0]));
        assert!((cache.short_ema.iter().sum::<f32>() - 100.0).abs() < 1e-3);
        let long_before = cache.long_ema.clone();

        for _ in 0..100 {
            cache.record_prompt(0, 4);
        }
        assert_eq!(cache.long_ema, long_before, "prefill must never pollute long_ema");
        cache.settle_prefill("");
        assert!(cache.short_ema[4] > 0.0 && cache.short_ema[4] <= 25.001, "prompt gently blended with 25% cap");
        assert!(cache.short_ema.iter().sum::<f32>() <= 100.01);
        assert_eq!(cache.long_ema, long_before);

        cache.record_decode(0, 3);
        let prev_s = cache.short_ema[3];
        let prev_l = cache.long_ema[3];
        cache.decay_tick();
        assert!((cache.short_ema[3] - prev_s * ADAPT_KEEP).abs() < 1e-5);
        assert!((cache.long_ema[3] - prev_l * ADAPT_LONG_KEEP).abs() < 1e-5);
    }

    #[test]
    fn coldest_victim_hysteresis_and_pin_protection() {
        let mut cache = mk_cache(true);
        // slot 0 is pinned with expert 0; slot 1 (exp 1) has high EMA, slot 2 (exp 2) has low EMA despite newer stamp
        cache.short_ema[1] = 20.0;
        cache.short_ema[2] = 4.0;
        cache.short_ema[3] = 5.0; // < 1.5 * 4.0 + 2.0 = 8.0 => rejected by hysteresis when scratch allowed
        assert_eq!(cache.coldest_victim(0), Some(2));
        assert_eq!(cache.victim_for(0, 3, true), None);
        assert_eq!(cache.hysteresis_skips, 1);
        assert!(cache.map.contains_key(&(0, 2)));

        // Force admission when no scratch is left
        assert_eq!(cache.victim_for(0, 3, false), Some(2));
        assert!(!cache.map.contains_key(&(0, 2)));
        assert!(cache.map.contains_key(&(0, 0)), "pinned slot 0 must never be evicted");
    }

    #[test]
    fn plan_adapt_swaps_respects_pinned_ram_and_threshold() {
        let mut cache = mk_cache(true);
        cache.short_ema[1] = 10.0;
        cache.short_ema[2] = 2.0; // threshold = 1.5 * 2 + 2 = 5.0
        cache.short_ema[3] = 12.0; // in RAM & hot
        cache.short_ema[4] = 50.0; // not in RAM
        let swaps = cache.plan_adapt_swaps(0..1, |_l, e| e == 3, 2);
        assert_eq!(swaps, vec![(0, 3, 2)]);

        let off = mk_cache(false);
        assert!(off.plan_adapt_swaps(0..1, |_, _| true, 2).is_empty());
    }
}

#[cfg(test)]
mod schedule_tests {
    use super::*;

    #[test]
    fn schedule_is_the_stage_layers_in_order() {
        let (sched, n_slots, slot_phys) = build_schedule(16, 48, 48);
        assert_eq!(n_slots, 48);
        assert_eq!(slot_phys, (0..48).collect::<Vec<_>>());
        assert_eq!(sched.len(), 32);
        for (i, st) in sched.iter().enumerate() {
            assert_eq!((st.phys, st.slot), (16 + i, 16 + i));
        }
    }
}
