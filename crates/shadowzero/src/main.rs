//! `shadow`: the engine's command line.  Stage 0 has one command.
//!
//!     shadowzero inspect MODEL.gguf [--tensors] [--kv]
//!
//! `inspect` reads only the headers and prints what the plan's stage 0 gate asks for: every tensor accounted for,
//! the bytes by type, by layer kind and by role, and the always-resident share that decides the VRAM budget.

mod power;

use shadowzero_model::gguf::{block_index, Gguf, TensorInfo, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

fn gib(b: u64) -> String {
    format!("{:.3} GiB", b as f64 / GIB)
}

/// The tensor's role inside its block: the name with `blk.N.` and the trailing `.weight`/`.bias` taken off.
fn role(name: &str) -> String {
    let rest = name.strip_prefix("blk.").and_then(|r| r.split_once('.')).map(|(_, r)| r).unwrap_or(name);
    rest.to_string()
}

fn is_routed_expert(name: &str) -> bool {
    name.contains("_exps")
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("kv") && args.len() == 3 {
        return kv(&PathBuf::from(&args[1]), &args[2]);
    }
    if args.first().map(String::as_str) == Some("stats") && args.len() >= 3 {
        return stats(&PathBuf::from(&args[1]), &args[2..]);
    }
    if args.first().map(String::as_str) == Some("dump") && args.len() >= 4 {
        return dump(&PathBuf::from(&args[1]), &args[2], &PathBuf::from(&args[3]), &args[4..]);
    }
    if args.first().map(String::as_str) == Some("compare") && args.len() >= 3 {
        return compare(&PathBuf::from(&args[1]), &PathBuf::from(&args[2]), mode(&args), &args[3..]);
    }
    if args.first().map(String::as_str) == Some("generate") && args.len() >= 3 {
        return generate(&PathBuf::from(&args[1]), &args[2], &args[3..]);
    }
    if args.first().map(String::as_str) == Some("ppl") && args.len() >= 3 {
        return ppl(&PathBuf::from(&args[1]), &args[2], &args[3..]);
    }
    if args.first().map(String::as_str) == Some("serve") && args.len() >= 2 {
        return serve(&PathBuf::from(&args[1]), &args[2..]);
    }
    // `shadowzero gpus [--mib N]`: the cards, their host bandwidth and the hop between them (docs/PLAN_TWO_GPUS_2026-11-11.md)
    if args.first().map(String::as_str) == Some("gpus") {
        return ExitCode::from(shadowzero_cuda::probe::run_cli(&args[1..]) as u8);
    }
    if args.first().map(String::as_str) != Some("inspect") || args.len() < 2 {
        eprintln!("usage: shadowzero inspect MODEL.gguf [--tensors] [--kv]\n       shadowzero kv MODEL.gguf KEY");
        return ExitCode::from(2);
    }
    let path = PathBuf::from(&args[1]);
    let all_tensors = args.iter().any(|a| a == "--tensors");
    let all_kv = args.iter().any(|a| a == "--kv");
    let g = match Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("shadowzero inspect: {e}");
            return ExitCode::FAILURE;
        }
    };
    inspect(&g, all_tensors, all_kv);
    ExitCode::SUCCESS
}

/// `shadowzero dump MODEL NAME OUT [--rows a,b,c | --expert E]`: a tensor (or some rows of it, or one expert's slice of a
/// fused expert tensor) dequantized to little-endian f32 in OUT, with "ROWS COLS" printed.  The row length is the
/// tensor's first ggml dimension, so a `[in, out]` matrix comes out as `out` rows of `in` weights: the layout PyTorch's
/// `nn.Linear.weight` has.  This is how the reference is run on ShadowZero's own (dequantized) weights.
fn dump(path: &std::path::Path, name: &str, out: &std::path::Path, rest: &[String]) -> ExitCode {
    if path.is_dir() {
        return dump_exl3(path, name, out);
    }
    use shadowzero_model::quant::dequantize;
    use std::io::{Read, Seek, SeekFrom, Write};
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("shadowzero dump: {e}");
            return ExitCode::FAILURE;
        }
    };
    let Some(t) = g.tensor(name) else {
        eprintln!("shadowzero dump: no tensor {name}");
        return ExitCode::FAILURE;
    };
    let Some((qk, qb)) = t.ty.block() else {
        eprintln!("shadowzero dump: {name}: unknown type {}", t.ty);
        return ExitCode::FAILURE;
    };
    let cols = t.dims[0];
    let row_bytes = cols / qk * qb;
    // (first byte, byte count) of each chunk to read, in order
    if rest.iter().any(|a| a == "--direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "1");
    } else if rest.iter().any(|a| a == "--no-direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "0");
    }
    let flag = |f: &str| rest.iter().position(|a| a == f).and_then(|i| rest.get(i + 1));
    let expert_idx: Option<usize> = flag("--expert").map(|e| e.parse::<usize>().expect("expert index"));
    let chunks: Vec<(u64, u64)> = if let Some(r) = flag("--rows") {
        r.split(',').map(|x| (x.parse::<u64>().expect("row index") * row_bytes, row_bytes)).collect()
    } else if let Some(e) = expert_idx {
        let per = t.nbytes() / t.dims[2];
        vec![(e as u64 * per, per)]
    } else {
        vec![(0, t.nbytes())]
    };
    let scale: f32 = name.strip_suffix(".weight")
        .and_then(|p| g.tensor(&format!("{p}.scale")))
        .map(|st| {
            let b = g.read_tensor(st).expect("read .scale");
            let idx = expert_idx.unwrap_or(0);
            f32::from_le_bytes(b[idx * 4..(idx + 1) * 4].try_into().unwrap())
        })
        .unwrap_or(1.0);
    let mut f = std::fs::File::open(&g.shards[t.shard].path).expect("open shard");
    let mut o = std::io::BufWriter::new(std::fs::File::create(out).expect("create output"));
    let mut rows = 0u64;
    for (start, len) in chunks {
        let mut buf = vec![0u8; len as usize];
        f.seek(SeekFrom::Start(t.offset + start)).unwrap();
        f.read_exact(&mut buf).unwrap();
        let mut y = vec![0f32; (len / qb * qk) as usize];
        dequantize(t.ty, &buf, &mut y).expect("dequantize");
        for v in &y {
            let sv = *v * scale;
            o.write_all(&sv.to_le_bytes()).unwrap();
        }
        rows += len / row_bytes;
    }
    o.flush().unwrap();
    println!("{rows} {cols}");
    ExitCode::SUCCESS
}

/// Dumps `token_embd.weight` or `output.weight` (EXL3 `lm_head` reconstructed to `[out, in]`) from a SafeTensors / EXL3
/// directory as little-endian `f32` row-major `[rows, cols]`.
fn dump_exl3(dir: &std::path::Path, name: &str, out: &std::path::Path) -> ExitCode {
    use shadowzero_model::{exl3_model::load_linear, safetensors::SafeTensors};
    use std::io::Write;
    let st = match SafeTensors::open_dir(dir) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("shadowzero dump: {}: {}", dir.display(), e.0);
            return ExitCode::FAILURE;
        }
    };
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Err(e) = std::fs::create_dir_all(parent) {
            eprintln!("shadowzero dump: create dir {}: {e}", parent.display());
            return ExitCode::FAILURE;
        }
    }
    let write_f32s = |rows: usize, cols: usize, vals: &[f32]| -> ExitCode {
        let f = match std::fs::File::create(out) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("shadowzero dump: create {}: {e}", out.display());
                return ExitCode::FAILURE;
            }
        };
        let mut o = std::io::BufWriter::new(f);
        for v in vals {
            if let Err(e) = o.write_all(&v.to_le_bytes()) {
                eprintln!("shadowzero dump: write {}: {e}", out.display());
                return ExitCode::FAILURE;
            }
        }
        if let Err(e) = o.flush() {
            eprintln!("shadowzero dump: flush {}: {e}", out.display());
            return ExitCode::FAILURE;
        }
        println!("{rows} {cols}");
        ExitCode::SUCCESS
    };
    match name {
        "token_embd.weight" => {
            let st_name = if st.get("model.language_model.embed_tokens.weight").is_some() {
                "model.language_model.embed_tokens.weight"
            } else {
                "model.embed_tokens.weight"
            };
            let Some(t) = st.get(st_name) else {
                eprintln!("shadowzero dump: no {st_name} in {}", dir.display());
                return ExitCode::FAILURE;
            };
            let (rows, cols) = (t.shape.first().copied().unwrap_or(0), t.shape.get(1).copied().unwrap_or(1));
            match st.read_f32(st_name) {
                Ok(v) => write_f32s(rows, cols, &v),
                Err(e) => {
                    eprintln!("shadowzero dump: {st_name}: {}", e.0);
                    ExitCode::FAILURE
                }
            }
        }
        "output.weight" => {
            if st.get("lm_head.trellis").is_some() {
                let lin = match load_linear(&st, "lm_head") {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("shadowzero dump: lm_head: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let (ni, no) = (lin.in_features, lin.out_features);
                let w = lin.reconstruct();
                let f = match std::fs::File::create(out) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("shadowzero dump: create {}: {e}", out.display());
                        return ExitCode::FAILURE;
                    }
                };
                let mut o = std::io::BufWriter::new(f);
                // `reconstruct()` returns W[in][out]; transpose to [out, in] to match PyTorch Linear & GGUF dumps.
                for r in 0..no {
                    for c in 0..ni {
                        if let Err(e) = o.write_all(&w[c * no + r].to_le_bytes()) {
                            eprintln!("shadowzero dump: write {}: {e}", out.display());
                            return ExitCode::FAILURE;
                        }
                    }
                }
                if let Err(e) = o.flush() {
                    eprintln!("shadowzero dump: flush {}: {e}", out.display());
                    return ExitCode::FAILURE;
                }
                println!("{no} {ni}");
                ExitCode::SUCCESS
            } else if let Some(t) = st.get("lm_head.weight") {
                let (rows, cols) = (t.shape.first().copied().unwrap_or(0), t.shape.get(1).copied().unwrap_or(1));
                match st.read_f32("lm_head.weight") {
                    Ok(v) => write_f32s(rows, cols, &v),
                    Err(e) => {
                        eprintln!("shadowzero dump: lm_head.weight: {}", e.0);
                        ExitCode::FAILURE
                    }
                }
            } else {
                eprintln!("shadowzero dump: no lm_head found in {}", dir.display());
                ExitCode::FAILURE
            }
        }
        _ => {
            let Some(t) = st.get(name) else {
                eprintln!("shadowzero dump: no tensor {name} in {}", dir.display());
                return ExitCode::FAILURE;
            };
            let (rows, cols) = (t.shape.first().copied().unwrap_or(0), t.shape.get(1).copied().unwrap_or(1));
            match st.read_f32(name) {
                Ok(v) => write_f32s(rows, cols, &v),
                Err(e) => {
                    eprintln!("shadowzero dump: {name}: {}", e.0);
                    ExitCode::FAILURE
                }
            }
        }
    }
}

/// Where a forward pass runs: the CPU reference, the CPU with its matrix-vector products on the GPU (`--gpu-matvec`),
/// or the whole forward pass on the GPU (`--gpu`).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Cpu,
    GpuMatvec,
    Gpu,
}

fn mode(args: &[String]) -> Mode {
    if args.iter().any(|a| a == "--gpu-matvec") {
        Mode::GpuMatvec
    } else if args.iter().any(|a| a == "--gpu") {
        Mode::Gpu
    } else {
        Mode::Cpu
    }
}

/// Shannon/perplexity quality metrics computed over teacher-forced target tokens.
#[derive(Debug, Clone, PartialEq)]
struct PplMetrics {
    tokens: usize,
    bytes: usize,
    chars: usize,
    total_nll: f64,
    mean_nll: f64,
    ppl: f64,
    bpb: f64,
    bpc: f64,
    top1_acc: f64,
}

impl PplMetrics {
    fn from_totals(tokens: usize, bytes: usize, chars: usize, total_nll: f64, top1_hits: usize) -> Self {
        let n = tokens.max(1) as f64;
        let mean_nll = total_nll / n;
        let ln2 = std::f64::consts::LN_2;
        Self {
            tokens,
            bytes,
            chars,
            total_nll,
            mean_nll,
            ppl: mean_nll.exp(),
            bpb: total_nll / (ln2 * bytes.max(1) as f64),
            bpc: total_nll / (ln2 * chars.max(1) as f64),
            top1_acc: top1_hits as f64 / n,
        }
    }

    fn to_json(&self) -> String {
        format!(
            "{{\"tokens\":{},\"bytes\":{},\"chars\":{},\"total_nll\":{:.8},\"mean_nll\":{:.8},\"ppl\":{:.6},\"bpb\":{:.8},\"bpc\":{:.8},\"top1_acc\":{:.8}}}",
            self.tokens, self.bytes, self.chars, self.total_nll, self.mean_nll, self.ppl, self.bpb, self.bpc, self.top1_acc
        )
    }

    fn from_json(s: &str) -> Result<Self, String> {
        let inner = s.trim().strip_prefix('{').and_then(|x| x.strip_suffix('}')).ok_or("bad PplMetrics JSON object")?;
        let get_str = |key: &str| -> Result<&str, String> {
            let needle = format!("\"{key}\":");
            let at = inner.find(&needle).ok_or_else(|| format!("missing field {key}"))? + needle.len();
            let rest = inner[at..].trim_start();
            let end = rest.find([',', '}']).unwrap_or(rest.len());
            Ok(rest[..end].trim())
        };
        let u = |k: &str| get_str(k)?.parse::<usize>().map_err(|_| format!("bad integer field {k}"));
        let f = |k: &str| get_str(k)?.parse::<f64>().map_err(|_| format!("bad float field {k}"));
        Ok(Self {
            tokens: u("tokens")?,
            bytes: u("bytes")?,
            chars: u("chars")?,
            total_nll: f("total_nll")?,
            mean_nll: f("mean_nll")?,
            ppl: f("ppl")?,
            bpb: f("bpb")?,
            bpc: f("bpc")?,
            top1_acc: f("top1_acc")?,
        })
    }
}

fn check_bpc_gate(cur: &PplMetrics, reference: &PplMetrics, max_bpc_delta_pct: f64) -> (f64, f64, f64, bool) {
    let bpc_delta_pct = if reference.bpc > 0.0 { 100.0 * (cur.bpc - reference.bpc) / reference.bpc } else { 0.0 };
    let ppl_delta_pct = if reference.ppl > 0.0 { 100.0 * (cur.ppl - reference.ppl) / reference.ppl } else { 0.0 };
    let top1_delta_pp = 100.0 * (cur.top1_acc - reference.top1_acc);
    let pass = bpc_delta_pct.is_finite() && bpc_delta_pct <= max_bpc_delta_pct;
    (bpc_delta_pct, ppl_delta_pct, top1_delta_pp, pass)
}

const KLD_MAGIC: &[u8; 8] = b"SZLOGIT1";

fn log_softmax_into(logits: &[f32], out: &mut Vec<f64>) -> (f64, u32) {
    out.clear();
    out.reserve(logits.len());
    let mut mx = f64::NEG_INFINITY;
    let mut top_i = 0usize;
    let mut top_v = f32::NEG_INFINITY;
    for (i, &x) in logits.iter().enumerate() {
        let xd = x as f64;
        if xd > mx {
            mx = xd;
        }
        if x > top_v {
            top_v = x;
            top_i = i;
        }
    }
    let z: f64 = logits.iter().map(|&v| (v as f64 - mx).exp()).sum();
    let log_z = mx + z.ln();
    for &v in logits {
        out.push(v as f64 - log_z);
    }
    (mx - log_z, top_i as u32)
}

/// One row as an `SZLOGIT1` file holds it: f32 scale, f32 offset, then each token's log-probability in u16 steps, floored at `max - 16`.
fn kld_row(logits: &[f32], lp: &mut Vec<f64>, row: &mut Vec<u8>) {
    let (max_lp, _) = log_softmax_into(logits, lp);
    let offset = (max_lp - 16.0) as f32;
    let scale = ((max_lp - offset as f64) / 65535.0) as f32;
    let inv = if scale > 0.0 { 1.0 / (scale as f64) } else { 0.0 };
    row.clear();
    row.extend_from_slice(&scale.to_le_bytes());
    row.extend_from_slice(&offset.to_le_bytes());
    for &v in lp.iter() {
        let q = ((v.max(offset as f64) - offset as f64) * inv).round().clamp(0.0, 65535.0) as u16;
        row.extend_from_slice(&q.to_le_bytes());
    }
}

/// An `SZLOGIT1` row's stored values and the log of their probabilities' sum (the floor adds mass, so a row is renormalized).
fn kld_unrow(row: &[u8], out: &mut Vec<f64>) -> f64 {
    let scale = f32::from_le_bytes(row[0..4].try_into().unwrap()) as f64;
    let offset = f32::from_le_bytes(row[4..8].try_into().unwrap()) as f64;
    out.clear();
    out.extend(row[8..].as_chunks::<2>().0.iter().map(|c| offset + u16::from_le_bytes(*c) as f64 * scale));
    out.iter().map(|v| v.exp()).sum::<f64>().ln()
}

struct KldWriter {
    w: std::io::BufWriter<std::fs::File>,
    n_vocab: usize,
    lp_buf: Vec<f64>,
    row_bytes: Vec<u8>,
}

impl KldWriter {
    fn create(path: &std::path::Path, score_ids: &[u32], n_vocab: usize) -> Result<Self, String> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
        let n_scored = score_ids.len().saturating_sub(1);
        let mut hdr = Vec::with_capacity(16 + score_ids.len() * 4);
        hdr.extend_from_slice(KLD_MAGIC);
        hdr.extend_from_slice(&(n_scored as u32).to_le_bytes());
        hdr.extend_from_slice(&(n_vocab as u32).to_le_bytes());
        for &id in score_ids {
            hdr.extend_from_slice(&id.to_le_bytes());
        }
        w.write_all(&hdr).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            w,
            n_vocab,
            lp_buf: Vec::with_capacity(n_vocab),
            row_bytes: Vec::with_capacity(8 + n_vocab * 2),
        })
    }

    fn write_row(&mut self, logits: &[f32]) -> Result<(), String> {
        use std::io::Write;
        if logits.len() != self.n_vocab {
            return Err(format!("kld-out vocab mismatch: {} vs {}", logits.len(), self.n_vocab));
        }
        kld_row(logits, &mut self.lp_buf, &mut self.row_bytes);
        self.w.write_all(&self.row_bytes).map_err(|e| e.to_string())
    }

    fn finish(mut self) -> Result<(), String> {
        use std::io::Write;
        self.w.flush().map_err(|e| e.to_string())
    }
}

use std::io::Write as _;

struct KldChecker {
    r: std::io::BufReader<std::fs::File>,
    n_vocab: usize,
    raw_row: Vec<u8>,
    cur_row: Vec<u8>,
    lp_a: Vec<f64>,
    lp_b: Vec<f64>,
    rows: usize,
    sum_kld: f64,
    max_kld: f64,
    top1_agree: usize,
    worst_abs_dlogp: f64,
    nll_base: f64,
    nll_cur: f64,
}

impl KldChecker {
    fn open(path: &std::path::Path, score_ids: &[u32], n_vocab: usize) -> Result<Self, String> {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut r = std::io::BufReader::with_capacity(1 << 20, file);
        let mut hdr = [0u8; 16];
        r.read_exact(&mut hdr).map_err(|e| format!("{}: {e}", path.display()))?;
        if &hdr[..8] != KLD_MAGIC {
            return Err(format!("{}: not an SZLOGIT1 file", path.display()));
        }
        let n_scored = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let f_vocab = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        if n_scored + 1 != score_ids.len() || f_vocab != n_vocab {
            return Err(format!(
                "{}: shape mismatch ({}x{} vs {}x{})",
                path.display(),
                n_scored,
                f_vocab,
                score_ids.len().saturating_sub(1),
                n_vocab
            ));
        }
        let mut id_bytes = vec![0u8; score_ids.len() * 4];
        r.read_exact(&mut id_bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut match_ids = true;
        for (idx, chunk) in id_bytes.as_chunks::<4>().0.iter().enumerate() {
            if u32::from_le_bytes(*chunk) != score_ids[idx] {
                match_ids = false;
                break;
            }
        }
        if !match_ids {
            return Err(format!("{}: reference scored different token IDs", path.display()));
        }
        Ok(Self {
            r,
            n_vocab,
            raw_row: vec![0u8; 8 + n_vocab * 2],
            cur_row: Vec::with_capacity(8 + n_vocab * 2),
            lp_a: Vec::with_capacity(n_vocab),
            lp_b: Vec::with_capacity(n_vocab),
            rows: 0,
            sum_kld: 0.0,
            max_kld: 0.0,
            top1_agree: 0,
            worst_abs_dlogp: 0.0,
            nll_base: 0.0,
            nll_cur: 0.0,
        })
    }

    fn check_row(&mut self, logits: &[f32], target: u32) -> Result<(), String> {
        use std::io::Read;
        if logits.len() != self.n_vocab {
            return Err(format!("kld-check vocab mismatch: {} vs {}", logits.len(), self.n_vocab));
        }
        self.r.read_exact(&mut self.raw_row).map_err(|e| format!("reading reference row: {e}"))?;
        // both sides after the same floor and quantization, as `tools/kld_compare.py` reads two files: an identical run is exactly 0
        let mut cur = std::mem::take(&mut self.cur_row);
        kld_row(logits, &mut self.lp_b, &mut cur);
        let log_z_b = kld_unrow(&cur, &mut self.lp_b);
        self.cur_row = cur;
        let log_z_a = kld_unrow(&self.raw_row, &mut self.lp_a);
        let (mut kld, mut top_a, mut top_b) = (0.0f64, 0usize, 0usize);
        for (v, (&la, &lb)) in self.lp_a.iter().zip(&self.lp_b).enumerate() {
            if la > self.lp_a[top_a] {
                top_a = v;
            }
            if lb > self.lp_b[top_b] {
                top_b = v;
            }
            let pa = (la - log_z_a).exp();
            if pa > 1e-12 {
                kld += pa * ((la - log_z_a) - (lb - log_z_b));
            }
            if self.raw_row[8 + 2 * v] != 0 || self.raw_row[9 + 2 * v] != 0 {
                self.worst_abs_dlogp = self.worst_abs_dlogp.max((la - lb).abs());
            }
        }
        let kld = kld.max(0.0);
        self.sum_kld += kld;
        self.max_kld = self.max_kld.max(kld);
        self.top1_agree += (top_a == top_b) as usize;
        let t = target as usize;
        if t < self.lp_a.len() {
            self.nll_base -= self.lp_a[t] - log_z_a;
            self.nll_cur -= self.lp_b[t] - log_z_b;
        }
        self.rows += 1;
        Ok(())
    }

    fn summary(&self) -> (f64, f64, f64, f64, f64, f64) {
        let n = self.rows.max(1) as f64;
        let mean_kld = self.sum_kld / n;
        let top1_pct = 100.0 * self.top1_agree as f64 / n;
        let ppl_base = (self.nll_base / n).exp();
        let ppl_cur = (self.nll_cur / n).exp();
        (mean_kld, self.max_kld, top1_pct, self.worst_abs_dlogp, ppl_base, ppl_cur)
    }
}

fn score_logits(logits: &[f32], target: u32, total_nll: &mut f64, top1: &mut usize) {
    let mx = logits.iter().copied().fold(f32::MIN, f32::max) as f64;
    let z: f64 = logits.iter().map(|&v| (v as f64 - mx).exp()).sum();
    *total_nll += z.ln() + mx - logits[target as usize] as f64;
    let am = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    *top1 += (am == target) as usize;
}

/// `shadowzero ppl MODEL TEXT|@FILE [tier flags] [--gpus A,B] [--batch B] [--max-tokens N] [--json] [--save-ref PATH] [--check-ref PATH] [--max-bpc-delta-pct X] [--kld-out PATH] [--kld-check PATH] [--max-kld X]`:
/// teacher-forced perplexity + bits/byte + bits/char quality gate across decode (`--batch 1`) or prefill (`--batch B`).
fn ppl(path: &std::path::Path, text: &str, rest: &[String]) -> ExitCode {
    use shadowzero_model::forward::{check_layout, Model};
    use shadowzero_model::tokenizer::Tokenizer;
    if rest.iter().any(|a| a == "--direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "1");
    } else if rest.iter().any(|a| a == "--no-direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "0");
    }
    let text = match text.strip_prefix('@').map(std::fs::read_to_string) {
        Some(Ok(t)) => t,
        Some(Err(e)) => {
            eprintln!("shadowzero ppl: {text}: {e}");
            return ExitCode::FAILURE;
        }
        None => text.to_string(),
    };
    let flag = |f: &str| rest.iter().position(|a| a == f).and_then(|i| rest.get(i + 1));
    let json_out = rest.iter().any(|a| a == "--json");
    let batch_sz: usize = flag("--batch").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let max_toks: usize = flag("--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let save_ref = flag("--save-ref").cloned();
    let check_ref = flag("--check-ref").cloned();
    let kld_out_path = flag("--kld-out").cloned();
    let kld_check_path = flag("--kld-check").cloned();
    let max_bpc_delta_pct: f64 = flag("--max-bpc-delta-pct").and_then(|v| v.parse().ok()).unwrap_or(0.5);
    let max_kld: f64 = flag("--max-kld").and_then(|v| v.parse().ok()).unwrap_or(0.01);

    let model = if path.is_dir() {
        Model::load_exl3(path, false).expect("model")
    } else {
        Model::load(Gguf::open(path).expect("model")).expect("model")
    };
    let tok = Tokenizer::from_gguf(&model.g).expect("tokenizer");
    check_layout(&model.g, &model.cfg).expect("layout");
    let ids = tok.encode(&text, true);
    if ids.len() < 2 {
        eprintln!("shadowzero ppl: corpus tokenized to fewer than 2 tokens");
        return ExitCode::FAILURE;
    }
    let n = (ids.len() - 1).min(max_toks.max(1));
    let score_ids = &ids[..=n];
    let decoded = tok.decode_bytes(&score_ids[1..]);
    let scored_bytes = decoded.len();
    let scored_chars = String::from_utf8_lossy(&decoded).chars().count();

    let (gpu, pair) = gpu_plan(rest);
    let tiers = match shadowzero_cuda::session::Tiers::from_args(rest) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("shadowzero ppl: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cap = gpu_capacity(score_ids.len());
    let ctx = shadowzero_cuda::Context::new(gpu).expect("GPU");
    let peer_ctx = pair.as_ref().map(|p| shadowzero_cuda::Context::new(p.ordinal).expect("peer GPU"));
    let mut s = if let (Some(ref p), Some(ref c1)) = (&pair, &peer_ctx) {
        let nl = model.cfg.n_layer;
        let swap = p.split.is_none_or(|s| s <= nl / 2)
            && ctx.sms > c1.sms
            && ctx.total_mem < c1.total_mem
            && !std::env::var("SHADOWZERO_KEEP_GPU_ORDER").is_ok_and(|v| v == "1");
        let (c_a, c_b) = if swap { (c1, &ctx) } else { (&ctx, c1) };
        let first_resident = c_a.sms < c_b.sms || p.split.is_some_and(|s| s <= nl / 2);
        let kv_fmt = shadowzero_cuda::session::kv_format_enabled(model.cfg.head_dim, tiers.tensor_prompt, tiers.kv_quant);
        let split = p.split.unwrap_or_else(|| {
            if first_resident {
                shadowzero_serve::engine::auto_split_first(&model, c_a.total_mem, cap, kv_fmt, tiers.slots)
            } else {
                shadowzero_serve::engine::auto_split(&model, c_b.total_mem, cap, if tiers.dflash_dir.is_some() { 1.5 } else { 0.0 }, kv_fmt)
            }
        }).clamp(1, nl - 1);
        let mut t0 = tiers.clone();
        t0.layers = Some((0, split));
        t0.mtp_dir = None;
        t0.df_taps = t0.dflash_dir.is_some();
        t0.dflash_dir = None;
        let mut t1 = t0.clone();
        t1.df_taps = false;
        t1.dflash_dir = tiers.dflash_dir.clone();
        t1.layers = Some((split, nl));
        if split <= nl / 2 {
            t0.ram_bytes = 0;
            t0.ram_auto = false;
            t0.vram_cache = p.peer_cache;
        } else {
            t1.ram_bytes = 0;
            t1.ram_auto = false;
            t1.vram_cache = p.peer_cache;
        }
        let mut a = shadowzero_cuda::session::GpuSession::with_tiers(c_a, &model, cap, t0).expect("stage 0 session");
        let b = shadowzero_cuda::session::GpuSession::with_tiers(c_b, &model, cap, t1).expect("stage 1 session");
        a.attach_peer(b).expect("attach peer");
        a
    } else {
        shadowzero_cuda::session::GpuSession::with_tiers(&ctx, &model, cap, tiers).expect("session")
    };

    let mut kld_writer = match kld_out_path.as_ref() {
        Some(p) => match KldWriter::create(std::path::Path::new(p), score_ids, model.cfg.vocab) {
            Ok(w) => Some(w),
            Err(e) => {
                eprintln!("shadowzero ppl: --kld-out: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let mut kld_checker = match kld_check_path.as_ref() {
        Some(p) => match KldChecker::open(std::path::Path::new(p), score_ids, model.cfg.vocab) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("shadowzero ppl: --kld-check: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let (mut nll, mut top1) = (0f64, 0usize);
    let t0 = std::time::Instant::now();
    if batch_sz <= 1 {
        for w in score_ids.windows(2) {
            let l = s.step(w[0]);
            score_logits(&l, w[1], &mut nll, &mut top1);
            if let Some(kw) = kld_writer.as_mut() {
                if let Err(e) = kw.write_row(&l) {
                    eprintln!("shadowzero ppl: --kld-out: {e}");
                    return ExitCode::FAILURE;
                }
            }
            if let Some(kc) = kld_checker.as_mut() {
                if let Err(e) = kc.check_row(&l, w[1]) {
                    eprintln!("shadowzero ppl: --kld-check: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    } else {
        let mut at = 0usize;
        while at < n {
            let end = (at + batch_sz).min(n);
            let outs = s.step_batch(&score_ids[at..end]);
            for (j, l) in outs.iter().enumerate() {
                let target = score_ids[at + j + 1];
                score_logits(l, target, &mut nll, &mut top1);
                if let Some(kw) = kld_writer.as_mut() {
                    if let Err(e) = kw.write_row(l) {
                        eprintln!("shadowzero ppl: --kld-out: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                if let Some(kc) = kld_checker.as_mut() {
                    if let Err(e) = kc.check_row(l, target) {
                        eprintln!("shadowzero ppl: --kld-check: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            at = end;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    if let Some(kw) = kld_writer {
        if let Err(e) = kw.finish() {
            eprintln!("shadowzero ppl: --kld-out: {e}");
            return ExitCode::FAILURE;
        }
    }
    let metrics = PplMetrics::from_totals(n, scored_bytes, scored_chars, nll, top1);

    if let Some(ref sp) = save_ref {
        if let Err(e) = std::fs::write(sp, format!("{}\n", metrics.to_json())) {
            eprintln!("shadowzero ppl: --save-ref {sp}: {e}");
            return ExitCode::FAILURE;
        }
    }

    let mut exit = ExitCode::SUCCESS;
    if let Some(ref cp) = check_ref {
        let raw = match std::fs::read_to_string(cp) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("shadowzero ppl: --check-ref {cp}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let reference = match PplMetrics::from_json(&raw) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("shadowzero ppl: --check-ref {cp}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let (bpc_dp, ppl_dp, top1_pp, pass) = check_bpc_gate(&metrics, &reference, max_bpc_delta_pct);
        eprintln!(
            "gate: bpc {:.5} -> {:.5} ({:+.3}%, max {:+.3}%), ppl {:+.3}%, top1 {:+.2} pp => {}",
            reference.bpc,
            metrics.bpc,
            bpc_dp,
            max_bpc_delta_pct,
            ppl_dp,
            top1_pp,
            if pass { "GATE PASS" } else { "GATE FAIL" }
        );
        if !pass {
            exit = ExitCode::FAILURE;
        }
    }
    if let Some(ref kc) = kld_checker {
        let (mean_kld, row_max_kld, top1_pct, worst_dl, ppl_base, ppl_cur) = kc.summary();
        let ppl_dp = if ppl_base > 0.0 { 100.0 * (ppl_cur - ppl_base) / ppl_base } else { 0.0 };
        let pass = mean_kld.is_finite() && mean_kld <= max_kld;
        eprintln!(
            "kld: mean {:.6} (max {:.6}, limit {:.6}), top1 agree {:.2}%, max |dlogp| {:.4}, ppl {:.4} -> {:.4} ({:+.3}%) => {}",
            mean_kld,
            row_max_kld,
            max_kld,
            top1_pct,
            worst_dl,
            ppl_base,
            ppl_cur,
            ppl_dp,
            if pass { "KLD PASS" } else { "KLD FAIL" }
        );
        if !pass {
            exit = ExitCode::FAILURE;
        }
    }

    if json_out {
        println!("{}", metrics.to_json());
    } else {
        println!(
            "{} tokens ({} bytes, {} chars): perplexity {:.4}, mean NLL {:.5}, bpb {:.5}, bpc {:.5}, argmax = next token {:.2}% ({:.1} s)",
            metrics.tokens,
            metrics.bytes,
            metrics.chars,
            metrics.ppl,
            metrics.mean_nll,
            metrics.bpb,
            metrics.bpc,
            100.0 * metrics.top1_acc,
            secs
        );
    }
    {
        eprintln!("{}", s.report());
    }
    if let Some(p) = flag("--record-routing") {
        let out_path = std::path::Path::new(p);
        let mut all = s.routing_merged();
        if out_path.is_file() {
            match shadowzero_model::placement::RoutingCounts::load(out_path).and_then(|old| all.merge(&old).map(|_| ())) {
                Ok(()) => {}
                Err(e) => {
                    eprintln!("shadowzero ppl: --record-routing: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if let Err(e) = all.save(out_path) {
            eprintln!("shadowzero ppl: --record-routing: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("routing: {} tokens added to {p} ({} in all)", s.routing.tokens, all.tokens);
    }
    exit
}

fn gpu_capacity(n: usize) -> usize {
    (n + 64).max(4096).next_multiple_of(1024)
}

/// The stage 1 gate: the reference fixture's prompt through ShadowZero's forward pass, stream by stream.
fn compare(path: &std::path::Path, fixture: &std::path::Path, mode: Mode, rest: &[String]) -> ExitCode {
    use shadowzero::reference::{compare, compare_stepper, print, Fixture};
    use shadowzero_model::forward::{CpuBackend, Model};
    let fx = match Fixture::load(fixture) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("shadowzero compare: {fixture:?}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("shadowzero compare: {e}");
            return ExitCode::FAILURE;
        }
    };
    let model = Model::load(g).expect("model");
    println!("fixture: {:?} ({} tokens, {} layers)", fx.prompt.chars().take(120).collect::<String>(), fx.ids.len(), fx.layers);
    let t0 = std::time::Instant::now();
    let report = match mode {
        Mode::Cpu => compare(&model, &CpuBackend, &fx),
        Mode::GpuMatvec => {
            let ctx = shadowzero_cuda::Context::new(0).expect("--gpu-matvec");
            let gpu = shadowzero_cuda::backend::GpuBackend::new(&ctx, 8 << 30).expect("gpu backend");
            compare(&model, &gpu, &fx)
        }
        Mode::Gpu => {
            let ctx = shadowzero_cuda::Context::new(0).expect("--gpu");
            // tier flags (--ram-tier-gib, --placement, --cpu-experts ...) put the fixture through those paths too
            let tiers = shadowzero_cuda::session::Tiers::from_args(rest).expect("tier flags");
            let mut s = shadowzero_cuda::session::GpuSession::with_tiers(&ctx, &model, gpu_capacity(fx.ids.len()), tiers)
                .expect("gpu session");
            compare_stepper(&mut s, &fx)
        }
    };
    print(&report);
    println!("({:.1} s)", t0.elapsed().as_secs_f64());
    ExitCode::SUCCESS
}

/// The fastest measured serving mode that keeps replies at Strata's fidelity (docs/STATUS.md: ~39 tok/s by total throughput,
/// exact mode ~20) is what `shadowzero serve` runs unless the flags say otherwise: tail-skip 3, `--verify-rank 2`, the DFlash 2 drafter (Q8_0) with
/// 3 drafts a pass, a 36 GiB RAM expert tier (30 when under 49 GiB of RAM is available now) and the routing profile.  Each is only a default (give the flag to change
/// it; `--dflash off`, `--tail-skip 0`); `--exact` turns all of them off - the exact, unspeculated path, bit for bit
/// the reference.
fn fastest_defaults(rest: &[String]) -> Vec<String> {
    let mut out = rest.to_vec();
    if rest.iter().any(|a| a == "--exact") {
        out.retain(|a| a != "--exact");
        if !out.iter().any(|a| a == "--no-expert-adapt") {
            out.push("--no-expert-adapt".into());
        }
        if !out.iter().any(|a| a == "--kv-quant") {
            out.extend(["--kv-quant".into(), "f32".into()]);
        }
        eprintln!("shadowzero serve: --exact: no speculation, no inexact modes");
        return out;
    }
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let has = |f: &str| rest.iter().any(|a| a == f);
    let found = |rel: &str| {
        let p = std::path::Path::new(rel);
        let mut candidates = vec![p.to_path_buf(), root.join(rel)];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join(rel));
                if let Some(gp) = parent.parent().and_then(|p| p.parent()) {
                    candidates.push(gp.join(rel));
                }
            }
        }
        candidates.into_iter().find(|c| c.exists())
    };
    let mut set: Vec<String> = vec![];
    if !has("--tail-skip") {
        set.extend(["--tail-skip".into(), "3".into()]);
    }
    // `--verify-rank 2`: the verify pass's drafted positions keep their top 2 routed experts and drop the rest that are not in VRAM:
    // +8.6% over AcceptMoE (42.8 against 39.4 tok/s on the varied bench) for replies ~11.5% shorter, fidelity level with Strata's
    // (docs/STATUS.md).  `--accept-moe` (the most faithful inexact verify measured, same speed as plain tail skip) is the opt-out.
    // tensor-core projections for long prompts' dense weights (docs/STATUS.md): inexact (FP16 operands), so not in --exact
    if !has("--tensor-prompt") {
        set.push("--tensor-prompt".into());
    }
    if !has("--accept-moe") && !has("--verify-resident") && !has("--verify-rank") {
        set.extend(["--verify-rank".into(), "2".into()]);
    }
    // NOT `--verify-resident`: it computes a verify pass's extra positions with the resident experts only, and the logits
    // that pick the next token come from those positions - 11 of 14 varied-text answers ended early (EOS), against 3 of 14
    // without it (docs/STATUS.md).  It stays an explicit opt-in.
    // the RAM floor: 3.5 GiB unless the user passed one (docs/STATUS.md, Phase B: approved for the 45 GiB tier, and stricter than the 3 GiB it was before)
    let floor_gib = rest.iter().position(|a| a == "--ram-floor-gib").and_then(|i| rest.get(i + 1)).and_then(|v| v.parse::<f64>().ok()).unwrap_or(3.5);
    if !has("--ram-tier-gib") {
        // sized from the free RAM at the start (docs/STATUS.md, Phases A4 and B): the biggest tier, at most 45 GiB, that leaves the floor plus a margin available at the lowest
        // point of the ladder's runs; 45 GiB measured -23% on a 3k prompt and no loss on a 15k prompt or decode against 36.  The RAM watchdog gives chunks back if the PC runs lower
        use shadowzero_cuda::pinned::{available_ram, tier_for_available, TIER_MAX};
        let g = (1u64 << 30) as f64;
        let avail = available_ram();
        let mut tier = tier_for_available(avail, TIER_MAX, (floor_gib * g) as u64);
        // two cards (`--gpus A,B`): only when `SHADOWZERO_PIN_ALLOC=0` uses `cuMemHostRegister` (which WDDM double-charges across both contexts, STATUS 151/166) is the default tier capped at 12 GiB
        let pair = rest.iter().position(|a| a == "--gpus").and_then(|i| rest.get(i + 1)).is_some_and(|v| v.split(',').filter(|x| !x.trim().is_empty()).count() >= 2);
        if pair && std::env::var("SHADOWZERO_PIN_ALLOC").is_ok_and(|v| v == "0") && tier > (12u64 << 30) {
            eprintln!("shadowzero serve: two cards with SHADOWZERO_PIN_ALLOC=0: the RAM tier is capped at 12 GiB (more registered memory fails with both cards in one process)");
            tier = 12u64 << 30;
        }
        eprintln!("shadowzero serve: {:.1} GiB of RAM available, floor {floor_gib:.1}: RAM tier {:.0} GiB (at most {:.0})", avail as f64 / g, tier as f64 / g, TIER_MAX as f64 / g);
        set.extend(["--ram-tier-gib".into(), (tier >> 30).to_string()]);
    }
    if !has("--ram-floor-gib") {
        set.extend(["--ram-floor-gib".into(), format!("{floor_gib}")]);
    }
    if !has("--placement") {
        // Coding/agent mixD18 profile (5,632 tokens, +2.47% A-B-B-A decode vs varied300), falling back to varied300 / 6prompts.
        if let Some(p) = found("profiles/routing-code-agent.shrc")
            .or_else(|| found("profiles/routing-varied300.shrc"))
            .or_else(|| found("profiles/routing-6prompts.shrc"))
        {
            set.extend(["--placement".into(), p.display().to_string()]);
        }
    }
    if !has("--dflash") && !has("--mtp") {
        let dir = found("models/dflash2");
        if let Some(d) = dir.filter(|d| d.join("model.safetensors").exists()) {
            set.extend(["--dflash".into(), d.display().to_string()]);
        }
    }
    let df = set.iter().any(|a| a == "--dflash") || has("--dflash");
    if !has("--spec") && df {
        set.extend(["--spec".into(), "3".into()]);
    }
    // a draft chain stops after a draft the selector gives under 0.5 (autotune: +2.0% on varied text, +5% on the six prompts)
    if !has("--dflash-min-p") && df {
        set.extend(["--dflash-min-p".into(), "0.5".into()]);
    }
    // Single-slot (`--slots 1`) is the default on dual GPUs so both cards dedicate the ~1.6 GiB second-slot KV/state budget
    // to resident experts (unlocking +888 expert slots on GPU 0 and extra resident layers on GPU 1); pass `--slots 2` explicitly for concurrent API serving.
    if !set.is_empty() {
        eprintln!("shadowzero serve: fastest-mode defaults: {} (--exact for the exact path)", set.join(" "));
    }
    out.extend(set);
    out
}

/// The card (and the second one, if any) `shadowzero serve` runs on, from `--gpus`: one ordinal or none is one card (the first, else 0); two make a pair when the driver
/// has both, otherwise a warning says so and the first card runs alone.
fn gpu_plan(rest: &[String]) -> (i32, Option<shadowzero_serve::engine::PairConfig>) {
    let flag = |f: &str| rest.iter().position(|a| a == f).and_then(|i| rest.get(i + 1));
    let ords: Vec<i32> = flag("--gpus").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let first = ords.first().copied().unwrap_or(0);
    if ords.len() < 2 {
        return (first, None);
    }
    if std::env::var("SHADOWZERO_GPUS").is_ok_and(|v| v == "1") {
        eprintln!("shadowzero serve: SHADOWZERO_GPUS=1: one card (GPU {first})");
        return (first, None);
    }
    let n = shadowzero_cuda::probe::list().map(|g| g.len() as i32).unwrap_or(0);
    if ords.iter().any(|&o| o < 0 || o >= n) {
        eprintln!("shadowzero serve: --gpus {} asks for two cards but the driver sees {n}: running on GPU {first} alone", flag("--gpus").unwrap());
        return (if first >= 0 && first < n { first } else { 0 }, None);
    }
    let gib = |f: &str| flag(f).and_then(|v| v.parse::<f64>().ok()).map(|g| (g * (1u64 << 30) as f64) as usize);
    (first, Some(shadowzero_serve::engine::PairConfig { ordinal: ords[1], split: flag("--split").and_then(|v| v.parse().ok()), peer_cache: gib("--peer-cache-gib") }))
}

/// `shadowzero serve MODEL [--host H] [--port P] [--ctx N] [tier flags]`: the HTTP server (shadowzero-serve) on the GPU
/// session.  Port 8081 by default - 8080 is where the user's other server lives.
fn serve(path: &std::path::Path, rest: &[String]) -> ExitCode {
    // a panic in the engine says where in the log (the desktop app keeps it in shadowzero-console.log)
    if std::env::var_os("RUST_BACKTRACE").is_none() {
        std::env::set_var("RUST_BACKTRACE", "1");
    }
    // `--power-limit "5070=200,5060 Ti=150"` (or SHADOWZERO_POWER_LIMITS): GPU power limits for this run, set before anything loads (power.rs); the flag is not the server's
    let mut rest: Vec<String> = rest.to_vec();
    let mut power_spec = std::env::var("SHADOWZERO_POWER_LIMITS").ok();
    if let Some(i) = rest.iter().position(|a| a == "--power-limit") {
        power_spec = rest.get(i + 1).cloned();
        rest.drain(i..(i + 2).min(rest.len()));
    }
    if let Some(spec) = power_spec.filter(|s| !s.trim().is_empty()) {
        power::apply(&spec);
    }
    let exact_req = rest.iter().any(|a| a == "--exact");
    let explicit_placement = rest.iter().any(|a| a == "--placement");
    let explicit_auto_profile = rest.iter().position(|a| a == "--auto-profile").and_then(|i| rest.get(i + 1)).cloned();
    let auto_profile = if exact_req || rest.iter().any(|a| a == "--no-expert-adapt") || std::env::var("SHADOWZERO_AUTO_PROFILE").is_ok_and(|v| v == "0") {
        None
    } else if let Some(p) = explicit_auto_profile {
        if p == "off" || p == "0" { None } else { Some(std::path::PathBuf::from(p)) }
    } else if explicit_placement {
        None
    } else {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        let clean: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        let profiles_dir = if std::path::Path::new("profiles").is_dir() {
            std::path::PathBuf::from("profiles")
        } else {
            root.join("profiles")
        };
        Some(profiles_dir.join(format!("auto-{clean}.shrp")))
    };
    let mut rest_with_profile = rest.clone();
    if !explicit_placement && !exact_req {
        if let Some(ref ap) = auto_profile {
            if ap.is_file() {
                rest_with_profile.extend(["--placement".into(), ap.display().to_string()]);
            }
        }
    }
    let rest = &fastest_defaults(&rest_with_profile);
    if rest.iter().any(|a| a == "--direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "1");
    } else if rest.iter().any(|a| a == "--no-direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "0");
    }
    // timing-only upper bound for CPU-computed misses (docs/STATUS.md 2026-11-10): n experts a layer are left out of the staged copy; the output is wrong
    if let Some(n) = rest.iter().position(|a| a == "--avalon-oracle").and_then(|i| rest.get(i + 1)) {
        std::env::set_var("SHADOWZERO_AVALON_ORACLE", n);
    }
    if rest.iter().any(|a| a == "--avalon-oracle-sync") {
        std::env::set_var("SHADOWZERO_AVALON_ORACLE_SYNC", "1");
    }
    if rest.iter().any(|a| a == "--no-fused-fast-plan") {
        std::env::set_var("SHADOWZERO_FUSED_FAST_PLAN", "0");
    }
    if rest.iter().any(|a| a == "--no-prompt-opt-r3") {
        std::env::set_var("SHADOWZERO_VMM_POOL", "0");
        std::env::set_var("SHADOWZERO_SUBCHUNK_FAST", "0");
        std::env::set_var("SHADOWZERO_MMQ_REUSE", "0");
        std::env::set_var("SHADOWZERO_RESTORE_OVERLAP", "0");
        std::env::set_var("SHADOWZERO_DIRECT_TAB", "0");
    }
    if rest.iter().any(|a| a == "--no-prompt-opt") {
        std::env::set_var("SHADOWZERO_FUSED_FAST_PLAN", "0");
        std::env::set_var("SHADOWZERO_KEEP_PIPE", "0");
        std::env::set_var("SHADOWZERO_RESTORE_SINGLE", "1");
        std::env::set_var("SHADOWZERO_EMBED_PAR", "0");
        std::env::set_var("SHADOWZERO_FORCE_CONV_SNAP", "1");
        std::env::set_var("SHADOWZERO_VMM_POOL", "0");
        std::env::set_var("SHADOWZERO_SUBCHUNK_FAST", "0");
        std::env::set_var("SHADOWZERO_MMQ_REUSE", "0");
        std::env::set_var("SHADOWZERO_RESTORE_OVERLAP", "0");
        std::env::set_var("SHADOWZERO_DIRECT_TAB", "0");
    }
    let flag = |f: &str| rest.iter().position(|a| a == f).and_then(|i| rest.get(i + 1));
    let host = flag("--host").map(String::as_str).unwrap_or("127.0.0.1");
    let port: u16 = flag("--port").and_then(|v| v.parse().ok()).unwrap_or(8081);
    // 24,576 tokens: the window costs ~57 KB of VRAM a token (taken from the expert cache), 1.3% of decode speed at 32k (51.7 against 52.4 tok/s), and it sets the prompt batch: a 3,001-token prompt
    // reads at 253 tok/s at 24k (1,472 rows a pass) against 165 at 32k (704 rows) and 296 at 20k (STATUS.md 2026-11-02)
    let n_ctx: usize = flag("--ctx").and_then(|v| v.parse().ok()).unwrap_or(24576);
    let addr = match format!("{host}:{port}").parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("shadowzero serve: {host}:{port}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tiers = match shadowzero_cuda::session::Tiers::from_args(rest) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("shadowzero serve: {e}");
            return ExitCode::FAILURE;
        }
    };
    // `--gpus A[,B]`: the CUDA ordinals to use; two of them split the model's layers between two cards (`--split N`: layers on the first, else as many on the second as
    // its VRAM holds with every expert resident; `--peer-cache-gib G`: the second card's expert cache).  Without the flag, or with one card, or when the driver
    // does not see a second card (or `SHADOWZERO_GPUS=1`), the whole model runs on one card exactly as before.
    let (gpu, pair) = gpu_plan(rest);
    let cfg = shadowzero_serve::ServeConfig {
        engine: shadowzero_serve::engine::Config {
            model: path.to_path_buf(), n_ctx: gpu_capacity(n_ctx), gpu, pair, tiers,
            spec: flag("--spec").and_then(|v| v.parse().ok()).unwrap_or(0),
            auto_profile,
        },
        addr,
    };
    match shadowzero_serve::run(cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("shadowzero serve: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Greedy decoding.  `-n N` tokens (default 8); `--chat` wraps the prompt in the chat template (thinking off).
/// `--gpu` runs the whole forward pass on GPU 0; `--gpu-matvec` only its matrix-vector products; neither: the stage 1
/// CPU reference, slow by design.
fn generate(path: &std::path::Path, prompt: &str, rest: &[String]) -> ExitCode {
    let rest_vec = fastest_defaults(rest);
    let rest = &rest_vec;
    if rest.iter().any(|a| a == "--direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "1");
    } else if rest.iter().any(|a| a == "--no-direct-io") {
        std::env::set_var("SHADOWZERO_DIRECT_IO", "0");
    }
    use shadowzero_model::chat::{render_for_arch, Message, Options, Role};
    // "@FILE": the prompt is that file's text (long prompts, without the command line's quoting)
    let from_file = prompt.strip_prefix('@').map(std::fs::read_to_string);
    let prompt = match &from_file {
        Some(Ok(t)) => t.as_str(),
        Some(Err(e)) => {
            eprintln!("shadowzero generate: {prompt}: {e}");
            return ExitCode::FAILURE;
        }
        None => prompt,
    };
    use shadowzero_model::forward::{check_layout, CpuBackend, Model, Session, Stepper};
    use shadowzero_model::tokenizer::Tokenizer;
    use std::io::Write;
    let n_new: usize = rest.iter().position(|a| a == "-n").and_then(|i| rest.get(i + 1)).and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let chat = rest.iter().any(|a| a == "--chat");
    let mode = mode(rest);
    let t0 = std::time::Instant::now();
    // a GGUF file, or an EXL3 checkpoint directory
    let loaded = if path.is_dir() {
        Model::load_exl3(path, false)
    } else {
        match Gguf::open(path) {
            Ok(g) => Model::load(g),
            Err(e) => {
                eprintln!("shadowzero generate: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    let model = match loaded {
        Ok(m) => m,
        Err(e) => {
            eprintln!("shadowzero generate: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tok = Tokenizer::from_gguf(&model.g).expect("tokenizer");
    if let Err(e) = check_layout(&model.g, &model.cfg) {
        eprintln!("shadowzero generate: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("loaded {:.2} GiB of dense weights in {:.1} s", model.dense_bytes() as f64 / GIB, t0.elapsed().as_secs_f64());
    let text = if chat {
        let o = Options { thinking: Some(false), ..Options::default() };
        render_for_arch(&model.cfg.arch, &[Message::new(Role::User, prompt)], &o).expect("template")
    } else {
        prompt.to_string()
    };
    let ids = tok.encode(&text, chat);
    eprintln!("prompt: {} tokens {:?}", ids.len(), &ids[..ids.len().min(16)]);
    let ctx = if mode == Mode::Cpu {
        None
    } else {
        match shadowzero_cuda::Context::new(0) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("shadowzero generate: GPU: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    if let Some(c) = &ctx {
        let (free, _) = c.mem_info().expect("VRAM");
        eprintln!("GPU: {} - {:.2} GiB free", c.name, free as f64 / GIB);
    }
    let backend = match (&ctx, mode) {
        (Some(c), Mode::GpuMatvec) => Some(shadowzero_cuda::backend::GpuBackend::new(c, 8 << 30).expect("gpu backend")),
        _ => None,
    };
    let t_up = std::time::Instant::now();
    let mut s: Box<dyn Stepper + '_> = match (&ctx, &backend) {
        (Some(c), None) => {
            let tiers = match shadowzero_cuda::session::Tiers::from_args(rest) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("shadowzero generate: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let gs = match shadowzero_cuda::session::GpuSession::with_tiers(c, &model, gpu_capacity(ids.len() + n_new), tiers) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("shadowzero generate: --gpu: {e}");
                    return ExitCode::FAILURE;
                }
            };
            eprintln!("GPU session: {:.2} GiB of weights resident in {:.1} s; {}", gs.resident_bytes as f64 / GIB,
                      t_up.elapsed().as_secs_f64(), gs.report());
            Box::new(gs)
        }
        (_, Some(b)) => Box::new(Session::new(&model, b)),
        _ => Box::new(Session::new(&model, &CpuBackend)),
    };
    let t1 = std::time::Instant::now();
    let mut logits = s.prefill(&ids);
    eprintln!("prompt read in {:.1} s ({:.3} s/token)", t1.elapsed().as_secs_f64(),
              t1.elapsed().as_secs_f64() / ids.len() as f64);
    if !s.report().is_empty() {
        eprintln!("after the prompt: {}", s.report());
    }
    print!("{text}");
    let _ = std::io::stdout().flush();
    let mut out = Vec::new();
    let t2 = std::time::Instant::now();
    for _ in 0..n_new {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).unwrap();
        out.push(next);
        print!("{}", String::from_utf8_lossy(&tok.decode_bytes(&[next])));
        let _ = std::io::stdout().flush();
        if tok.is_eog(next) {
            break;
        }
        logits = s.step(next);
    }
    println!();
    eprintln!("generated {} tokens {:?} in {:.1} s ({:.3} s/token)", out.len(), out, t2.elapsed().as_secs_f64(),
              t2.elapsed().as_secs_f64() / out.len().max(1) as f64);
    if !s.report().is_empty() {
        eprintln!("at the end: {}", s.report());
    }
    if let Some(p) = rest.iter().position(|a| a == "--record-routing").and_then(|i| rest.get(i + 1)) {
        let Some(rc) = s.routing() else {
            eprintln!("shadowzero generate: --record-routing needs --gpu");
            return ExitCode::FAILURE;
        };
        let path = std::path::Path::new(p);
        let mut all = rc.clone();
        if path.is_file() {
            match shadowzero_model::placement::RoutingCounts::load(path).and_then(|old| all.merge(&old).map(|_| ())) {
                Ok(()) => {}
                Err(e) => {
                    eprintln!("shadowzero generate: --record-routing: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if let Err(e) = all.save(path) {
            eprintln!("shadowzero generate: --record-routing: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("routing: {} tokens added to {p} ({} in all)", rc.tokens, all.tokens);
    }
    ExitCode::SUCCESS
}

/// One key's whole value, raw: a string as it is, an array one element per line.  For reading the chat template and
/// the vocabulary without a script.
fn kv(path: &std::path::Path, key: &str) -> ExitCode {
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("shadowzero kv: {e}");
            return ExitCode::FAILURE;
        }
    };
    match g.get(key) {
        Some(Value::Str(s)) => print!("{s}"),
        Some(Value::Array(a)) => {
            for v in a {
                match v {
                    Value::Str(s) => println!("{s}"),
                    v => println!("{}", v.brief()),
                }
            }
        }
        Some(v) => println!("{}", v.brief()),
        None => {
            eprintln!("shadowzero kv: no key {key}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

/// min / mean / max and the first values of float tensors (F32, F16, BF16): for questions like "are the norm weights
/// stored zero-centred?" that only the numbers answer.
fn stats(path: &std::path::Path, names: &[String]) -> ExitCode {
    use shadowzero_model::half::{bf16_to_f32, f16_to_f32};
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("shadowzero stats: {e}");
            return ExitCode::FAILURE;
        }
    };
    for name in names {
        let Some(t) = g.tensor(name) else {
            println!("{name}: no such tensor");
            continue;
        };
        if t.nbytes() > 256 << 20 {
            println!("{name}: {} bytes, too big to summarise here", t.nbytes());
            continue;
        }
        let b = match g.read_tensor(t) {
            Ok(b) => b,
            Err(e) => {
                println!("{name}: {e}");
                continue;
            }
        };
        let v: Vec<f32> = match t.ty.name().as_str() {
            "F32" => b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F16" => b.chunks(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            "BF16" => b.chunks(2).map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            ty => {
                println!("{name}: {ty}, not a float type");
                continue;
            }
        };
        let (mn, mx) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        let head: Vec<String> = v.iter().take(6).map(|x| format!("{x:.5}")).collect();
        println!("{name} {} {:?}: min {mn:.5} mean {mean:.5} max {mx:.5}  [{}]", t.ty, t.dims, head.join(", "));
    }
    ExitCode::SUCCESS
}

fn inspect(g: &Gguf, all_tensors: bool, all_kv: bool) {
    println!("== files");
    for s in &g.shards {
        println!("  {}  v{}  {} bytes, data at {}, alignment {}", s.path.display(), s.version, s.file_len, s.data_start,
                 s.alignment);
    }
    let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("?").to_string();

    // Every key, each shortened by `brief` (arrays print their length and first items, long strings their start).
    // `--kv` prints the arrays whole.
    println!("\n== key-values ({} total; arch {arch})", g.kv.len());
    for (k, v) in &g.kv {
        match (all_kv, v.as_array()) {
            (true, Some(a)) => println!("  {k} = {:?}", a.iter().map(Value::brief).collect::<Vec<_>>()),
            _ => println!("  {k} = {}", v.brief()),
        }
    }

    let total = g.tensor_bytes();
    let unknown: Vec<&TensorInfo> = g.tensors.iter().filter(|t| t.nbytes_layout.is_none()).collect();
    let padding: u64 = g.tensors.iter().map(|t| t.nbytes_span - t.nbytes()).sum();
    let file_total: u64 = g.shards.iter().map(|s| s.file_len).sum();
    println!("\n== accounting");
    println!("  tensors: {}", g.tensors.len());
    println!("  tensor bytes: {} ({} bytes)", gib(total), total);
    println!("  files: {} ({} bytes); headers + padding: {} bytes", gib(file_total), file_total,
             file_total - total);
    println!("  alignment padding inside the data sections: {padding} bytes");
    println!("  tensors whose size came from the offsets, not the type: {}", unknown.len());
    for t in unknown.iter().take(10) {
        println!("    {} {:?} {} -> {} bytes", t.name, t.dims, t.ty, t.nbytes_span);
    }

    let mut by_type: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for t in &g.tensors {
        let e = by_type.entry(t.ty.name()).or_default();
        e.0 += 1;
        e.1 += t.nbytes();
    }
    println!("\n== by type");
    for (ty, (n, b)) in &by_type {
        println!("  {ty:<8} {n:>5} tensors  {}", gib(*b));
    }

    // Layers: the K (full attention) layers are the ones that carry attention Q/K/V tensors.  Taken from the file,
    // not from `full_attention_interval`, and the two are checked against each other below.
    let n_layers = g.arch_key("block_count").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut layer_bytes = vec![0u64; n_layers];
    let mut layer_expert = vec![0u64; n_layers];
    let mut is_k = vec![false; n_layers];
    let mut non_layer = Vec::new();
    let mut by_role: BTreeMap<String, (usize, u64, String)> = BTreeMap::new();
    for t in &g.tensors {
        match block_index(&t.name) {
            Some(l) if l < n_layers => {
                layer_bytes[l] += t.nbytes();
                if is_routed_expert(&t.name) {
                    layer_expert[l] += t.nbytes();
                }
                if t.name.contains("attn_q.") || t.name.contains("attn_k.") || t.name.contains("attn_v.") {
                    is_k[l] = true;
                }
                let e = by_role.entry(role(&t.name)).or_insert((0, 0, String::new()));
                e.0 += 1;
                e.1 += t.nbytes();
                if e.2.is_empty() {
                    e.2 = format!("{} {:?}", t.ty, t.dims);
                }
            }
            _ => non_layer.push(t),
        }
    }
    let interval = g.arch_key("full_attention_interval").and_then(Value::as_u64);
    let k_layers: Vec<usize> = (0..n_layers).filter(|&l| is_k[l]).collect();
    println!("\n== layers ({n_layers})");
    println!("  K (attention tensors present): {} {:?}", k_layers.len(), k_layers);
    if let Some(i) = interval {
        let rule: Vec<usize> = (0..n_layers).filter(|&l| (l as u64) % i == i - 1).collect();
        println!("  full_attention_interval {i}: layer % {i} == {} {}", i - 1,
                 if rule == k_layers { "matches the tensors" } else { "DOES NOT match the tensors" });
    }
    let sum = |sel: &dyn Fn(usize) -> bool, v: &[u64]| -> u64 { (0..n_layers).filter(|&l| sel(l)).map(|l| v[l]).sum() };
    let (nj, nk) = (n_layers - k_layers.len(), k_layers.len());
    let (jb, kb) = (sum(&|l| !is_k[l], &layer_bytes), sum(&|l| is_k[l], &layer_bytes));
    let (je, ke) = (sum(&|l| !is_k[l], &layer_expert), sum(&|l| is_k[l], &layer_expert));
    if nj > 0 {
        println!("  J: {nj} layers, {} ({} per layer), routed experts {} ({} per layer)", gib(jb), gib(jb / nj as u64),
                 gib(je), gib(je / nj as u64));
    }
    if nk > 0 {
        println!("  K: {nk} layers, {} ({} per layer), routed experts {} ({} per layer)", gib(kb), gib(kb / nk as u64),
                 gib(ke), gib(ke / nk as u64));
    }

    println!("\n== roles inside a block (count, total, first seen)");
    for (r, (n, b, first)) in &by_role {
        println!("  {r:<36} {n:>3}  {:>12}  {first}", gib(*b));
    }

    let nl_bytes: u64 = non_layer.iter().map(|t| t.nbytes()).sum();
    println!("\n== outside the layers: {} in {} tensors", gib(nl_bytes), non_layer.len());
    for t in &non_layer {
        println!("  {:<36} {:<6} {:?}  {}", t.name, t.ty.name(), t.dims, gib(t.nbytes()));
    }

    let experts: u64 = je + ke;
    let dense_layers: u64 = jb + kb - experts;
    println!("\n== the budget that decides placement");
    println!("  routed experts (tiered: VRAM / pinned RAM / drive): {}", gib(experts));
    println!("  everything else inside the layers (always resident on the GPU): {}", gib(dense_layers));
    println!("  outside the layers (embeddings, head, norms): {}", gib(nl_bytes));
    println!("  total: {}", gib(total));

    if all_tensors {
        println!("\n== tensors");
        for t in &g.tensors {
            println!("  {:<44} {:<7} {:<24} shard {} @ {:>12}  {} bytes", t.name, t.ty.name(), format!("{:?}", t.dims),
                     t.shard, t.offset, t.nbytes());
        }
    }
}

#[cfg(test)]
mod ppl_tests {
    use super::*;

    #[test]
    fn ppl_metrics_and_json_roundtrip() {
        let nll = 2.0 * std::f64::consts::LN_2 * 100.0; // 2 bits/char on 100 chars, 120 bytes, 50 tokens
        let m = PplMetrics::from_totals(50, 120, 100, nll, 35);
        assert!((m.bpc - 2.0).abs() < 1e-9);
        assert!((m.bpb - (200.0 / 120.0)).abs() < 1e-9);
        assert!((m.top1_acc - 0.7).abs() < 1e-9);
        let parsed = PplMetrics::from_json(&m.to_json()).unwrap();
        assert_eq!(parsed.tokens, m.tokens);
        assert_eq!(parsed.bytes, m.bytes);
        assert_eq!(parsed.chars, m.chars);
        assert!((parsed.bpc - m.bpc).abs() < 1e-6);
        assert!((parsed.ppl - m.ppl).abs() < 1e-4);
    }

    #[test]
    fn bpc_gate_pass_and_fail() {
        let base = PplMetrics::from_totals(100, 400, 400, 400.0 * std::f64::consts::LN_2, 70);
        let ok = PplMetrics::from_totals(100, 400, 400, 401.5 * std::f64::consts::LN_2, 70);
        let bad = PplMetrics::from_totals(100, 400, 400, 403.0 * std::f64::consts::LN_2, 68);
        let (d_ok, _, _, pass_ok) = check_bpc_gate(&ok, &base, 0.5);
        let (d_bad, _, _, pass_bad) = check_bpc_gate(&bad, &base, 0.5);
        assert!((d_ok - 0.375).abs() < 1e-6 && pass_ok);
        assert!((d_bad - 0.75).abs() < 1e-6 && !pass_bad);
    }

    #[test]
    fn an_identical_run_with_a_long_tail_below_the_floor_scores_zero() {
        let path = std::env::temp_dir().join(format!("sz_kld_tail_{}.bin", std::process::id()));
        // 3 likely tokens and 50,000 far under the floor, whose floored mass is a few percent of a row
        let mut row = vec![-40.0f32; 50_003];
        row[0] = 6.0;
        row[1] = 4.0;
        row[2] = 1.0;
        let ids = [0u32, 1];
        let mut w = KldWriter::create(&path, &ids, row.len()).unwrap();
        w.write_row(&row).unwrap();
        w.finish().unwrap();
        let mut c = KldChecker::open(&path, &ids, row.len()).unwrap();
        c.check_row(&row, 1).unwrap();
        let (mean, _, top1, worst, base, cur) = c.summary();
        assert_eq!((mean, top1, worst), (0.0, 100.0, 0.0));
        assert!((base - cur).abs() < 1e-12, "{base} vs {cur}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn kld_writer_and_checker_roundtrip_and_analytic_shift() {
        let dir = std::env::temp_dir().join(format!("sz_kld_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("base.bin");
        let score_ids = [10u32, 1, 2];
        let row0 = vec![2.0f32, 1.0, 0.0, -1.0];
        let row1 = vec![0.5f32, 2.5, 1.5, -2.0];
        let mut kw = KldWriter::create(&path, &score_ids, 4).unwrap();
        kw.write_row(&row0).unwrap();
        kw.write_row(&row1).unwrap();
        kw.finish().unwrap();

        // Identical logits: KLD near zero and 100% top1 agreement
        let mut kc = KldChecker::open(&path, &score_ids, 4).unwrap();
        kc.check_row(&row0, score_ids[1]).unwrap();
        kc.check_row(&row1, score_ids[2]).unwrap();
        let (mean_kld, _, top1_pct, _, _, _) = kc.summary();
        assert!(mean_kld < 1e-5, "self KLD too high: {mean_kld}");
        assert!((top1_pct - 100.0).abs() < 1e-6);

        // Shifted logits: verify against analytic KL(P || Q)
        let row0_q = vec![1.0f32, 1.5, 0.2, -0.8];
        let row1_q = vec![0.8f32, 2.0, 1.7, -1.5];
        let mut lp_a = Vec::new();
        let mut lp_b = Vec::new();
        log_softmax_into(&row0, &mut lp_a);
        log_softmax_into(&row0_q, &mut lp_b);
        let k0: f64 = lp_a.iter().zip(&lp_b).map(|(a, b)| a.exp() * (a - b)).sum();
        log_softmax_into(&row1, &mut lp_a);
        log_softmax_into(&row1_q, &mut lp_b);
        let k1: f64 = lp_a.iter().zip(&lp_b).map(|(a, b)| a.exp() * (a - b)).sum();
        let expected_mean = 0.5 * (k0 + k1);

        let mut kc2 = KldChecker::open(&path, &score_ids, 4).unwrap();
        kc2.check_row(&row0_q, score_ids[1]).unwrap();
        kc2.check_row(&row1_q, score_ids[2]).unwrap();
        let (got_mean, _, _, _, _, _) = kc2.summary();
        assert!(
            (got_mean - expected_mean).abs() < 1e-3,
            "analytic KLD mismatch: got {got_mean} vs {expected_mean}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
