//! The DFlash 2 drafter's weights (`models/dflash2`, a `model.safetensors` of BF16 tensors, ~1.2 GB of VRAM) and
//! buffers.  The drafter is a 5-layer block-diffusion model: it reads features the main model produces (the mean
//! over the hyper-connection streams of layers 5, 15, 25, 35 and 45's outputs), keeps per-layer K/V for every
//! position, and drafts a block of BLOCK - 1 tokens in one pass: the anchor (the token about to be stepped) and
//! BLOCK - 1 mask tokens go through the layers together, the main model's head gives each mask slot 16 candidates, and
//! a low-rank bilinear selector walks the best path through them.  The layer itself runs in `session::dflash_layer`,
//! on the session's kernels.  Follows SGLang's `dflash.py` (DFlash2DraftModel) and `worker.py`.

use crate::driver::{Context, DeviceBuffer, Graph};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const HIDDEN: usize = 2560;
pub const BLOCK: usize = 8;
pub const LAYERS: usize = 5;
pub const TAPS: [usize; LAYERS] = [5, 15, 25, 35, 45];
pub const NFEAT: usize = TAPS.len() * HIDDEN;

/// The drafter's widths: 2560 for the family model's drafter (`models/dflash2`), 2048 for the Qwen4 pack's (`models/qwen4-dflash2`).
/// `load` derives them from the safetensors shapes and validates them against `config.json` beside the weights.
pub struct DflashCfg {
    pub hidden: usize,
    pub nfeat: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub ff: usize,
    pub kv_width: usize,
    pub n_groups: usize,
    pub rope_theta: f32,
    pub taps: [usize; LAYERS],
}

static DF_CFG: std::sync::RwLock<Option<DflashCfg>> = std::sync::RwLock::new(None);

fn df_cfg() -> DflashCfg {
    DF_CFG.read().map(|g| match g.as_ref() {
        Some(c) => DflashCfg { hidden: c.hidden, nfeat: c.nfeat, n_head: c.n_head, n_head_kv: c.n_head_kv, ff: c.ff, kv_width: c.kv_width, n_groups: c.n_groups, rope_theta: c.rope_theta, taps: c.taps },
        None => DflashCfg { hidden: HIDDEN, nfeat: NFEAT, n_head: N_HEAD, n_head_kv: N_HEAD_KV, ff: FF, kv_width: KV_WIDTH, n_groups: N_GROUPS, rope_theta: ROPE_THETA, taps: TAPS },
    }).unwrap_or_else(|p| DflashCfg { hidden: HIDDEN, nfeat: NFEAT, n_head: N_HEAD, n_head_kv: N_HEAD_KV, ff: FF, kv_width: KV_WIDTH, n_groups: N_GROUPS, rope_theta: ROPE_THETA, taps: TAPS })
}

/// Called first by `load` with the widths read from the drafter's files; a second drafter of different widths in one process is refused.
pub fn set_cfg(c: &DflashCfg) -> Result<(), String> {
    let mut g = DF_CFG.write().map_err(|_| "dflash: cfg lock poisoned".to_string())?;
    if let Some(old) = g.as_ref() {
        if old.hidden != c.hidden || old.nfeat != c.nfeat || old.n_head != c.n_head || old.ff != c.ff || old.rope_theta != c.rope_theta || old.taps != c.taps {
            return Err(format!("dflash: a drafter of hidden {} is already loaded, this one is {}", old.hidden, c.hidden));
        }
    }
    *g = Some(DflashCfg { hidden: c.hidden, nfeat: c.nfeat, n_head: c.n_head, n_head_kv: c.n_head_kv, ff: c.ff, kv_width: c.kv_width, n_groups: c.n_groups, rope_theta: c.rope_theta, taps: c.taps });
    Ok(())
}

#[inline]
pub fn df_hidden() -> usize { df_cfg().hidden }
#[inline]
pub fn df_nfeat() -> usize { df_cfg().nfeat }
#[inline]
pub fn df_n_head() -> usize { df_cfg().n_head }
#[inline]
pub fn df_n_head_kv() -> usize { df_cfg().n_head_kv }
#[inline]
pub fn df_ff() -> usize { df_cfg().ff }
#[inline]
pub fn df_kv_width() -> usize { df_cfg().kv_width }
#[inline]
pub fn df_n_groups() -> usize { df_cfg().n_groups }
#[inline]
pub fn df_rope_theta() -> f32 { df_cfg().rope_theta }
/// rows of the drafter's feature and context buffers (a pass longer than WINDOW keeps its last WINDOW only)
#[inline]
pub fn df_rows() -> usize { DF_ROWS }

/// Read a drafter directory's `config.json` into a `DflashCfg` (its hidden size, RoPE base and
/// tap layers). Returns None when there is no config.json there, so the caller can fall back to
/// deriving everything from the safetensors header alone (older drafter dirs had no config.json).
/// The family drafter keeps `rope_theta` inside `rope_parameters`, the Qwen4 drafter at top level:
/// the first occurrence of the key in the file wins, which is the right one in both.
pub fn drafter_cfg(dir: &Path) -> Option<DflashCfg> {
    let raw = std::fs::read(dir.join("config.json")).ok()?;
    let hidden = json_int(&raw, "hidden_size")?;
    let rope_theta = json_int(&raw, "rope_theta").unwrap_or(ROPE_THETA as usize) as f32;
    let taps = json_ints(&raw, "target_layer_ids");
    let n_head = json_int(&raw, "num_attention_heads");
    let n_head_kv = json_int(&raw, "num_key_value_heads");
    let ff = json_int(&raw, "intermediate_size");
    Some(DflashCfg {
        hidden,
        nfeat: taps.as_ref().map_or(NFEAT, |t| t.len() * hidden),
        n_head: n_head.unwrap_or(N_HEAD),
        n_head_kv: n_head_kv.unwrap_or(N_HEAD_KV),
        ff: ff.unwrap_or(FF),
        kv_width: n_head_kv.map_or(KV_WIDTH, |k| k * HEAD_DIM),
        n_groups: json_int(&raw, "conv_group_size").map_or(N_GROUPS, |g| hidden / g),
        rope_theta,
        taps: taps.filter(|t| t.len() == LAYERS).map_or(TAPS, |t| [t[0], t[1], t[2], t[3], t[4]]),
    })
}

/// The `hidden_size` a drafter directory's `config.json` declares (None when there is no config.json there).
/// Lets the session's width guard check a drafter before loading it.
/// A drafter whose `q_proj` is not in the header keeps the family heads-per-hidden ratio.
fn n_head_fallback(hidden: usize) -> usize {
    (N_HEAD * hidden) / HIDDEN
}

pub fn drafter_hidden(dir: &Path) -> Option<usize> {
    drafter_cfg(dir).map(|c| c.hidden)
}

/// The byte after a `"key":` in a JSON file, if that key occurs (first occurrence wins).
fn json_after<'a>(raw: &'a [u8], key: &str) -> Option<&'a [u8]> {
    let pat = format!("\"{key}\"");
    let p = pat.as_bytes();
    if raw.len() < p.len() {
        return None;
    }
    let mut from = 0usize;
    while from + p.len() <= raw.len() {
        let pos = (from..=raw.len() - p.len()).find(|&i| raw[i..i + p.len()] == *p)?;
        let mut j = pos + p.len();
        while j < raw.len() && matches!(raw[j], b' ' | b'\t' | b'\n' | b'\r') {
            j += 1;
        }
        if j < raw.len() && raw[j] == b':' {
            j += 1;
            while j < raw.len() && matches!(raw[j], b' ' | b'\t' | b'\n' | b'\r') {
                j += 1;
            }
            return Some(&raw[j..]);
        }
        from = pos + p.len();
    }
    None
}

fn json_int(raw: &[u8], key: &str) -> Option<usize> {
    let v = json_after(raw, key)?;
    let end = (0..v.len()).find(|&i| !v[i].is_ascii_digit()).unwrap_or(v.len());
    if end == 0 {
        return None;
    }
    std::str::from_utf8(&v[..end]).ok()?.parse().ok()
}

fn json_ints(raw: &[u8], key: &str) -> Option<Vec<usize>> {
    let v = json_after(raw, key)?;
    if v[0] != b'[' {
        return None;
    }
    let end = (0..v.len()).find(|&i| v[i] == b']')?;
    v[1..end]
        .split(|&b| b == b',')
        .map(|t| {
            let t: Vec<u8> = t.iter().cloned().filter(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r')).collect();
            std::str::from_utf8(&t).ok()?.parse().ok()
        })
        .collect()
}

/// Active feature-capture layer indices (`SHADOWZERO_DF_TAPS=l0,l1,l2,l3,l4`, else the drafter's `config.json` `target_layer_ids`, else the family default `[5, 15, 25, 35, 45]`).
pub fn taps() -> [usize; LAYERS] {
    static TAPS_ENV: std::sync::OnceLock<Option<[usize; LAYERS]>> = std::sync::OnceLock::new();
    match TAPS_ENV.get_or_init(|| {
        let raw = std::env::var("SHADOWZERO_DF_TAPS").ok()?;
        let parsed: Vec<usize> = raw.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).collect();
        if parsed.len() == LAYERS {
            Some([parsed[0], parsed[1], parsed[2], parsed[3], parsed[4]])
        } else {
            None
        }
    }) {
        Some(t) => *t,
        None => df_cfg().taps,
    }
}
pub const N_HEAD: usize = 32;
pub const N_HEAD_KV: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const FF: usize = 7680;
pub const KV_WIDTH: usize = N_HEAD_KV * HEAD_DIM;
pub const CONV_GROUP: usize = 16;
pub const N_GROUPS: usize = HIDDEN / CONV_GROUP;
pub const RANK: usize = 256;
pub const TOP_K: usize = 16;
pub const WINDOW: usize = 2048;
/// rows of the drafter's feature and context buffers: a long pass's last WINDOW positions
pub const DF_ROWS: usize = WINDOW;
/// K/V slots kept per layer (a position p lives in slot p % RING): the window and a block.
pub const RING: usize = WINDOW + 2 * BLOCK;
pub const MASK_TOKEN: u32 = 248077;
pub const ROPE_THETA: f32 = 10000.0;
pub const EPS: f32 = 1e-6;

#[derive(Debug, Clone)]
pub struct DfTensor {
    /// byte offset in the weights buffer
    pub offset: usize,
    /// stored as Q8_0 blocks (34 bytes a 32 weights) instead of BF16
    pub q8: bool,
    pub rows: usize,
    pub cols: usize,
}

/// Root-fork branch alternative extracted by `df_walk*` at slot 0 -> slot 1.
#[derive(Debug, Clone, Copy)]
pub struct DraftBranch {
    pub alt0: u32,
    pub p_alt0: f32,
    pub alt1: u32,
    pub p_alt1: f32,
    pub alt1_q: [f32; TOP_K],
}

/// Sampled block proposal + candidate distributions (for lossless speculative rejection sampling).
#[derive(Debug, Clone)]
pub struct SampledDraft {
    pub tokens: Vec<u32>,
    pub max_probs: Vec<f32>,
    pub margins: Vec<f32>,
    pub cands: Vec<[u32; TOP_K]>,
    pub q: Vec<[f32; TOP_K]>,
    pub branch: Option<DraftBranch>,
}

/// Parameters controlling temperature/nucleus/top-k sampling in a single DFlash draft round.
#[derive(Debug, Clone, Copy)]
pub struct DraftSampleOpts {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub gen_pos: usize,
}

/// Pre-resolved device pointer and geometry for a DFlash weight matrix.
#[derive(Debug, Clone, Copy)]
pub struct DfMatPtr {
    pub ptr: u64,
    pub q8: bool,
    pub rows: usize,
    pub cols: usize,
}

/// Pre-resolved attention weight pointers for one drafter layer in `dflash_observe`.
#[derive(Debug, Clone, Copy)]
pub struct DfLayerObserve {
    pub k_proj: DfMatPtr,
    pub v_proj: DfMatPtr,
    pub k_norm: u64,
}

/// Cached device pointers resolved once at load so `dflash_observe` allocates nothing per step.
#[derive(Debug, Clone, Copy)]
pub struct DfObserveCache {
    pub fc: DfMatPtr,
    pub hidden_norm: u64,
    pub layers: [DfLayerObserve; LAYERS],
}

/// Contiguous byte layout inside `DflashBufs::draft_pack`:
/// `[out: 3 * BLOCK + 4] [cand: BLOCK * TOP_K] [walk_q: (BLOCK + 1) * TOP_K]` (in 4-byte words).
pub const PACK_OUT_OFF: usize = 0;
pub const PACK_CAND_OFF: usize = (3 * BLOCK + 4) * 4;
pub const PACK_WALK_Q_OFF: usize = (3 * BLOCK + 4 + BLOCK * TOP_K) * 4;
pub const PACK_TOTAL_BYTES: usize = (3 * BLOCK + 4 + (2 * BLOCK + 1) * TOP_K) * 4;

/// The drafter's activations (BLOCK rows each unless said).
pub struct DflashBufs<'c> {
    /// the main model's features for up to `feat_rows` positions (NFEAT floats each)
    pub feat: DeviceBuffer<'c>,
    pub feat_rows: usize,
    /// fc output / hidden_norm (feat_rows x HIDDEN)
    pub ctxh: DeviceBuffer<'c>,
    /// context K/V projections for up to feat_rows positions
    pub kp: DeviceBuffer<'c>,
    pub vp: DeviceBuffer<'c>,
    /// block activations
    pub emb: DeviceBuffer<'c>,
    pub res: DeviceBuffer<'c>,
    pub xn: DeviceBuffer<'c>,
    pub xc: DeviceBuffer<'c>,
    pub delta_a: DeviceBuffer<'c>,
    pub delta_m: DeviceBuffer<'c>,
    pub q: DeviceBuffer<'c>,
    pub ao: DeviceBuffer<'c>,
    pub y: DeviceBuffer<'c>,
    pub y2: DeviceBuffer<'c>,
    pub g: DeviceBuffer<'c>,
    pub u: DeviceBuffer<'c>,
    /// final hidden (BLOCK x HIDDEN)
    pub hid: DeviceBuffer<'c>,
    pub hp: DeviceBuffer<'c>,
    pub unary: DeviceBuffer<'c>,
    /// Contiguous packed output buffer: `[out | cand | walk_q]` (`PACK_TOTAL_BYTES`) for single-transfer D2H readback.
    pub draft_pack: DeviceBuffer<'c>,
    /// dynamic metadata [n, floor_pos, anchor, sampling...] read by graphed *_p draft kernels
    pub pos: DeviceBuffer<'c>,
}

impl DflashBufs<'_> {
    #[inline]
    pub fn out_ptr(&self) -> u64 {
        self.draft_pack.ptr + PACK_OUT_OFF as u64
    }

    #[inline]
    pub fn cand_ptr(&self) -> u64 {
        self.draft_pack.ptr + PACK_CAND_OFF as u64
    }

    #[inline]
    pub fn walk_q_ptr(&self) -> u64 {
        self.draft_pack.ptr + PACK_WALK_Q_OFF as u64
    }
}

pub struct DflashModel<'c> {
    pub weights: DeviceBuffer<'c>,
    pub tensors: HashMap<String, DfTensor>,
    pub observe: DfObserveCache,
    pub bufs: DflashBufs<'c>,
    /// per layer: K and V rings (RING x KV_WIDTH floats)
    pub kring: Vec<DeviceBuffer<'c>>,
    pub vring: Vec<DeviceBuffer<'c>>,
    /// positions 0 .. valid have K/V from the main model's features
    pub valid: usize,
    /// the lowest position whose ring slot holds its own K/V: positions `lo .. valid` are usable (0 in a conversation read from the
    /// start; after a restore, the part of the old session's ring that the old session had not overwritten, or the restore point
    /// itself when the old session was another conversation: STATUS 98)
    pub lo: usize,
    /// the old behaviour, `SHADOWZERO_DF_KEEP=0`: the session was restored from a snapshot the drafter has no features for: no
    /// drafts until a conversation starts from position 0 again
    pub broken: bool,
    /// the token ids the candidates are picked from (`draft_vocab.bin` beside the weights: the main model's likeliest
    /// ~43% of the vocabulary), on the device; None: the whole vocabulary
    pub draft_ids: Option<(DeviceBuffer<'c>, usize)>,
    /// a chain stops after a draft the selector gives less than this probability
    pub min_p: f32,
    /// `SHADOWZERO_DF_TIME=1`: seconds and rounds per phase of the draft round (synchronizes between phases)
    pub prof: Option<std::collections::BTreeMap<&'static str, (f64, u64)>>,
    /// the mask token's embedding row (set when the session first drafts)
    pub mask_emb: Option<Vec<f32>>,
    /// true after rows 1..BLOCK of `bufs.emb` hold `mask_emb`
    pub mask_uploaded: bool,
    /// captured draft graphs keyed by `(slots, head_logits_ptr, sampled)` (`SHADOWZERO_DF_GRAPH=0` disables)
    pub graphs: HashMap<(usize, u64, bool), Graph<'c>>,
    /// rounds drafted, drafted tokens, tokens the main model agreed with (the speculation loop)
    pub stats: (u64, u64, u64),
}

/// A conversation's part of the drafter (conversation slots, `GpuSession::activate_slot`): the K/V rings and how much of them is usable, and the draft graphs, which
/// captured the rings' addresses.  Everything else of the drafter (the weights, the scratch buffers, the candidate ids) is shared by the conversations.
pub struct DfConv<'c> {
    pub kring: Vec<DeviceBuffer<'c>>,
    pub vring: Vec<DeviceBuffer<'c>>,
    pub valid: usize,
    pub lo: usize,
    pub broken: bool,
    pub graphs: HashMap<(usize, u64, bool), Graph<'c>>,
}

impl<'c> DflashModel<'c> {
    /// A fresh conversation's part (empty rings: nothing drafted yet).
    pub fn new_conv(&self, ctx: &'c Context) -> Result<DfConv<'c>, String> {
        let ring = |_| ctx.alloc(RING * KV_WIDTH * 4).map_err(|x| x.to_string());
        Ok(DfConv {
            kring: (0..LAYERS).map(ring).collect::<Result<Vec<_>, _>>()?,
            vring: (0..LAYERS).map(ring).collect::<Result<Vec<_>, _>>()?,
            valid: 0,
            lo: 0,
            broken: false,
            graphs: HashMap::new(),
        })
    }

    /// Swaps the conversation's part with `c` (handles only, nothing is copied).
    pub fn swap_conv(&mut self, c: &mut DfConv<'c>) {
        std::mem::swap(&mut self.kring, &mut c.kring);
        std::mem::swap(&mut self.vring, &mut c.vring);
        std::mem::swap(&mut self.valid, &mut c.valid);
        std::mem::swap(&mut self.lo, &mut c.lo);
        std::mem::swap(&mut self.broken, &mut c.broken);
        std::mem::swap(&mut self.graphs, &mut c.graphs);
    }
}

/// BF16 weights (little-endian u16, rows of 32-multiples) as GGML Q8_0 blocks: an f16 scale then 32 int8, x = d * q.
fn quantize_q8_0(bf16: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bf16.len() / 64 * 34);
    let mut x = [0f32; 32];
    for blk in bf16.as_chunks::<64>().0 {
        let mut amax = 0f32;
        for (dst, c) in x.iter_mut().zip(blk.as_chunks::<2>().0.iter()) {
            let v = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
            *dst = v;
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&shadowzero_model::half::f32_to_f16(d).to_le_bytes());
        out.extend(x.iter().map(|v| (v * id).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
}

/// A tiny reader for the safetensors header: {"name": {"dtype": "BF16", "shape": [r, c], "data_offsets": [s, e]}, ...}.
struct Json<'a> {
    s: &'a [u8],
    at: usize,
}

impl Json<'_> {
    fn ws(&mut self) {
        while self.at < self.s.len() && self.s[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.s.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("safetensors header: expected {:?} at {}", c as char, self.at))
        }
    }
    fn peek(&mut self) -> u8 {
        self.ws();
        self.s.get(self.at).copied().unwrap_or(0)
    }
    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let start = self.at;
        while self.at < self.s.len() && self.s[self.at] != b'"' {
            self.at += 1;
        }
        let out = String::from_utf8_lossy(&self.s[start..self.at]).to_string();
        self.eat(b'"')?;
        Ok(out)
    }
    fn number(&mut self) -> Result<usize, String> {
        self.ws();
        let start = self.at;
        while self.at < self.s.len() && self.s[self.at].is_ascii_digit() {
            self.at += 1;
        }
        std::str::from_utf8(&self.s[start..self.at]).unwrap().parse().map_err(|_| "safetensors header: bad number".to_string())
    }
    fn numbers(&mut self) -> Result<Vec<usize>, String> {
        self.eat(b'[')?;
        let mut v = vec![];
        while self.peek() != b']' {
            v.push(self.number()?);
            if self.peek() == b',' {
                self.at += 1;
            }
        }
        self.eat(b']')?;
        Ok(v)
    }
    /// Skips a value that is not an object of tensors (the "__metadata__" entry).
    fn skip(&mut self) -> Result<(), String> {
        let mut depth = 0i32;
        loop {
            match self.peek() {
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth -= 1,
                b'"' => {
                    self.string()?;
                    if depth == 0 {
                        return Ok(());
                    }
                    continue;
                }
                0 => return Err("safetensors header: unexpected end".into()),
                _ => {}
            }
            self.at += 1;
            if depth == 0 {
                return Ok(());
            }
        }
    }
}

type DfHeaderEntry = (String, Vec<usize>, (usize, usize));

/// (name, shape, byte range in the data section) for each BF16 tensor of a safetensors file.
fn parse_header(h: &[u8]) -> Result<Vec<DfHeaderEntry>, String> {
    let mut j = Json { s: h, at: 0 };
    let mut out = vec![];
    j.eat(b'{')?;
    while j.peek() != b'}' {
        let name = j.string()?;
        j.eat(b':')?;
        if name == "__metadata__" {
            j.skip()?;
        } else {
            j.eat(b'{')?;
            let (mut shape, mut range, mut dtype) = (vec![], (0, 0), String::new());
            while j.peek() != b'}' {
                let key = j.string()?;
                j.eat(b':')?;
                match key.as_str() {
                    "dtype" => dtype = j.string()?,
                    "shape" => shape = j.numbers()?,
                    "data_offsets" => {
                        let r = j.numbers()?;
                        range = (r[0], r[1]);
                    }
                    _ => j.skip()?,
                }
                if j.peek() == b',' {
                    j.at += 1;
                }
            }
            j.eat(b'}')?;
            if dtype != "BF16" {
                return Err(format!("dflash: tensor {name} is {dtype}, expected BF16"));
            }
            out.push((name, shape, range));
        }
        if j.peek() == b',' {
            j.at += 1;
        }
    }
    Ok(out)
}

impl<'c> DflashModel<'c> {
    /// `q8`: the matrices (not the norms, convolution bases or selector codebooks) as Q8_0, half the VRAM.
    pub fn load(ctx: &'c Context, dir: &Path, cap: usize, q8: bool) -> Result<Self, String> {
        let e = |x: crate::driver::CudaError| x.to_string();
        let path = dir.join("model.safetensors");
        let mut f = std::fs::File::open(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        let mut len = [0u8; 8];
        f.read_exact(&mut len).map_err(|err| err.to_string())?;
        let hlen = u64::from_le_bytes(len) as usize;
        let mut head = vec![0u8; hlen];
        f.read_exact(&mut head).map_err(|err| err.to_string())?;
        let entries = parse_header(&head)?;
        // the drafter's own config.json, when it is there
        let dcfg = drafter_cfg(dir);
        // the widths come from the tensors themselves: hidden = hidden_norm's length, the feature row = fc's columns,
        // heads = q_proj / k_proj rows over the head width, FF = gate_proj's rows, n_groups = kernel_projection's rows over 4
        let shape = |n: &str| -> Option<&Vec<usize>> { entries.iter().find(|(nm, _, _)| nm == n).map(|(_, s, _)| s) };
        let hidden = shape("hidden_norm.weight").and_then(|s| s.first()).copied().unwrap_or(HIDDEN);
        let nfeat = shape("fc.weight").and_then(|s| s.get(1)).copied().unwrap_or(NFEAT);
        let ff = shape("layers.0.mlp.gate_proj.weight").and_then(|s| s.first()).copied().unwrap_or(FF);
        let kv_width = shape("layers.0.self_attn.k_proj.weight").and_then(|s| s.first()).copied().unwrap_or(KV_WIDTH);
        let head_dim = shape("layers.0.self_attn.k_norm.weight").and_then(|s| s.first()).copied().unwrap_or(HEAD_DIM);
        let n_head = shape("layers.0.self_attn.q_proj.weight").and_then(|s| s.first()).copied().map(|r| if head_dim != 0 { r / head_dim } else { 0 }).unwrap_or(n_head_fallback(hidden));
        let n_head_kv = if head_dim != 0 { kv_width / head_dim } else { 0 };
        let n_groups = shape("layers.0.linear_attention.kernel_projection.weight").and_then(|s| s.first()).copied().map(|r| r / 4).unwrap_or(hidden / CONV_GROUP);
        let rope_theta = dcfg.as_ref().map_or(ROPE_THETA, |d| d.rope_theta);
        let taps: [usize; LAYERS] = match dcfg {
            Some(d) if d.taps.len() == LAYERS => [d.taps[0], d.taps[1], d.taps[2], d.taps[3], d.taps[4]],
            _ => TAPS,
        };
        if head_dim != HEAD_DIM {
            return Err(format!("dflash: the drafter's heads are {} wide, this build {} - it cannot be used", head_dim, HEAD_DIM));
        }
        if hidden % CONV_GROUP != 0 || kv_width % HEAD_DIM != 0 || n_head * HEAD_DIM > nfeat {
            return Err(format!("dflash: {} - shapes do not add up: hidden {hidden}, features {nfeat}, K/V {kv_width}", path.display()));
        }
        set_cfg(&DflashCfg { hidden, nfeat, n_head, n_head_kv, ff, kv_width, n_groups, rope_theta, taps })?;
        // the const-match checks against its config.json: a key that is not there simply skips its check
        if let Ok(raw) = std::fs::read(dir.join("config.json")) {
            let bad = |k: &str, want: usize| -> Option<String> {
                let v = json_int(&raw, k)?;
                (v != want).then(|| format!("dflash: its config says {k} {v}, this build {want} - the drafter cannot be used"))
            };
            for r in [bad("block_size", BLOCK), bad("selector_top_k", TOP_K), bad("selector_rank", RANK),
                      bad("sliding_window", WINDOW), bad("conv_group_size", CONV_GROUP), bad("mask_token_id", MASK_TOKEN as usize),
                      bad("num_hidden_layers", LAYERS), bad("head_dim", HEAD_DIM), bad("hidden_size", hidden)] {
                if let Some(m) = r {
                    return Err(m);
                }
            }
            if let (Some(h), Some(kv)) = (json_int(&raw, "num_attention_heads"), json_int(&raw, "num_key_value_heads")) {
                if kv != 0 && h % kv != 0 {
                    return Err(format!("dflash: its config says {h} heads with {kv} of them carrying K/V"));
                }
            }
            if let Some(g) = json_int(&raw, "conv_group_size") {
                if g != 0 && hidden / g != n_groups {
                    return Err(format!("dflash: its config says {} groups, the tensors say {}", hidden / g, n_groups));
                }
            }
        }
        let data0 = 8 + hlen as u64;
        let quantize = |name: &str, shape: &[usize]| q8 && shape.len() == 2 && shape[1].is_multiple_of(32) && name.ends_with(".weight")
            && !name.ends_with("norm.weight");
        let stored = |name: &str, shape: &[usize], bytes: usize| if quantize(name, shape) { bytes / 64 * 34 } else { bytes };
        let total: usize = entries.iter().map(|(n, s, r)| stored(n, s, r.1 - r.0).next_multiple_of(256)).sum();
        let weights = ctx.alloc(total).map_err(e)?;
        let mut tensors = HashMap::new();
        let mut at = 0usize;
        let mut buf = vec![];
        for (name, shape, (s, en)) in entries {
            buf.resize(en - s, 0u8);
            f.seek(SeekFrom::Start(data0 + s as u64)).map_err(|err| err.to_string())?;
            f.read_exact(&mut buf).map_err(|err| err.to_string())?;
            let is_q8 = quantize(&name, &shape);
            if is_q8 {
                buf = quantize_q8_0(&buf);
            }
            // SAFETY: [at, at + buf.len()) is inside the buffer allocated for the sum of the padded tensor sizes.
            let r = unsafe {
                (ctx.api.cuMemcpyHtoD)(weights.ptr + at as u64, buf.as_ptr() as *const std::ffi::c_void, buf.len())
            };
            if r != 0 {
                return Err(format!("dflash: upload of {name} failed ({r})"));
            }
            let (rows, cols) = if shape.len() == 2 { (shape[0], shape[1]) } else { (1, shape.iter().product()) };
            tensors.insert(name, DfTensor { offset: at, rows, cols, q8: is_q8 });
            at += buf.len().next_multiple_of(256);
        }
        for need in ["fc.weight", "hidden_norm.weight", "norm.weight", "candidate_selector.predecessor_codebook"] {
            if !tensors.contains_key(need) {
                return Err(format!("dflash: {} has no tensor {need}", path.display()));
            }
        }
        let a = |n: usize| ctx.alloc(n.max(1) * 4).map_err(e);
        // the drafter looks back WINDOW positions: a pass of more rows than that gives it the last DF_ROWS only (`df_capture`), whatever the pass's size
        let fr = df_rows();
        let (hid, nft, nh, nhk) = (df_hidden(), df_nfeat(), df_n_head(), df_n_head_kv());
        let (ffw, kvw, ngp) = (df_ff(), df_kv_width(), df_n_groups());
        let bufs = DflashBufs {
            feat: a(fr * nft)?,
            feat_rows: fr,
            ctxh: a(fr * hid)?,
            kp: a(fr * kvw)?,
            vp: a(fr * kvw)?,
            emb: a(BLOCK * hid)?,
            res: a(BLOCK * hid)?,
            xn: a(BLOCK * hid)?,
            xc: a(BLOCK * hid)?,
            delta_a: a(BLOCK * 4 * ngp)?,
            delta_m: a(BLOCK * 4 * ngp)?,
            q: a(BLOCK * nh * HEAD_DIM)?,
            ao: a(BLOCK * nh * HEAD_DIM)?,
            y: a(BLOCK * hid)?,
            y2: a(BLOCK * hid)?,
            g: a(BLOCK * ffw)?,
            u: a(BLOCK * ffw)?,
            hid: a(BLOCK * hid)?,
            hp: a(BLOCK * RANK)?,
            unary: a(BLOCK * TOP_K)?,
            draft_pack: ctx.alloc(PACK_TOTAL_BYTES).map_err(e)?,
            pos: a(12)?,
        };
        let _ = cap;
        let draft_ids = match std::fs::read(dir.join("draft_vocab.bin")) {
            Ok(vb) if std::env::var("SHADOWZERO_DF_FULL_HEAD").is_err_and(|_| true) => {
                let ids = &vb[..(vb.len() & !3)];
                let d = ctx.alloc(ids.len()).map_err(e)?;
                d.upload(ids).map_err(e)?;
                Some((d, ids.len() / 4))
            }
            _ => None,
        };
        let ptr_res = |name: &str| -> Result<u64, String> {
            let t = tensors.get(name).ok_or_else(|| format!("dflash: {} has no tensor {name}", path.display()))?;
            Ok(weights.ptr + t.offset as u64)
        };
        let mat = |name: &str| -> Result<DfMatPtr, String> {
            let t = tensors.get(name).ok_or_else(|| format!("dflash: {} has no tensor {name}", path.display()))?;
            Ok(DfMatPtr { ptr: weights.ptr + t.offset as u64, q8: t.q8, rows: t.rows, cols: t.cols })
        };
        let layer_obs = |i: usize| -> Result<DfLayerObserve, String> {
            let p = format!("layers.{i}.self_attn");
            Ok(DfLayerObserve {
                k_proj: mat(&format!("{p}.k_proj.weight"))?,
                v_proj: mat(&format!("{p}.v_proj.weight"))?,
                k_norm: ptr_res(&format!("{p}.k_norm.weight"))?,
            })
        };
        let observe = DfObserveCache {
            fc: mat("fc.weight")?,
            hidden_norm: ptr_res("hidden_norm.weight")?,
            layers: [layer_obs(0)?, layer_obs(1)?, layer_obs(2)?, layer_obs(3)?, layer_obs(4)?],
        };
        let ring = |_| ctx.alloc(RING * df_kv_width() * 4).map_err(e);
        let kring = (0..LAYERS).map(ring).collect::<Result<Vec<_>, _>>()?;
        let vring = (0..LAYERS).map(ring).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { weights, tensors, observe, bufs, kring, vring, valid: 0, lo: 0, broken: false, draft_ids, min_p: 0.0, prof: std::env::var("SHADOWZERO_DF_TIME").is_ok_and(|v| v == "1").then(Default::default), mask_emb: None, mask_uploaded: false, graphs: HashMap::new(), stats: (0, 0, 0) })
    }

    pub fn ptr(&self, name: &str) -> u64 {
        let t = self.tensors.get(name).unwrap_or_else(|| panic!("dflash: no tensor {name}"));
        self.weights.ptr + t.offset as u64
    }

    pub fn dims(&self, name: &str) -> (usize, usize) {
        let t = &self.tensors[name];
        (t.rows, t.cols)
    }
}
