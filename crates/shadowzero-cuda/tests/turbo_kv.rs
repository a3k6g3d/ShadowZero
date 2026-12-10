//! GPU unit tests for TurboQuant KV cache (WHT-32 orthogonal rotation, S^31 Lloyd-Max
//! 3/4-bit quantization, norm correction, rotated-domain GQA + TC attention, tree masks, and pre-gate inverse WHT ordering).

use shadowzero_cuda::kernels::{file, Arg, Program};
use shadowzero_cuda::session::{kv_q8_head_bytes, kv_tq3_head_bytes, kv_tq4_head_bytes, KvFormat};
use shadowzero_cuda::{nvrtc, Context};
use shadowzero_model::half::f16_to_f32;

const TQ_C3: [f32; 8] = [
    -0.366548, -0.232756, -0.131989, -0.042944, 0.042944, 0.131989, 0.232756, 0.366548,
];
const TQ_C4: [f32; 16] = [
    -0.454316, -0.351008, -0.277744, -0.217359, -0.163975, -0.114750, -0.067998, -0.022538,
    0.022538, 0.067998, 0.114750, 0.163975, 0.217359, 0.277744, 0.351008, 0.454316,
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

fn gpu_ctx() -> Option<Context> {
    let ctx = match Context::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIPPED, not passed: no CUDA device ({e})");
            return None;
        }
    };
    if let Err(e) = nvrtc::version() {
        eprintln!("SKIPPED, not passed: no NVRTC ({e})");
        return None;
    }
    Some(ctx)
}

fn to_bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn to_bytes_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xd, yd) = (x as f64, y as f64);
        ab += xd * yd;
        aa += xd * xd;
        bb += yd * yd;
    }
    if aa == 0.0 || bb == 0.0 {
        return if aa == bb { 1.0 } else { 0.0 };
    }
    ab / (aa.sqrt() * bb.sqrt())
}

fn unpack_tq_rotated(raw: &[u8], bits: usize, pos0: usize, rows: usize, nkv: usize, hd: usize) -> Vec<f32> {
    let hs = if bits == 4 { kv_tq4_head_bytes(hd) } else { kv_tq3_head_bytes(hd) };
    let db = if bits == 4 { hd >> 1 } else { (hd * 3) >> 3 };
    let rs = nkv * hs;
    let ng = hd >> 5;
    let mut out = vec![0f32; rows * nkv * hd];
    for j in 0..rows {
        for kh in 0..nkv {
            let base = (pos0 + j) * rs + kh * hs;
            for &pad_b in &raw[base + db + ng * 2..base + hs] {
                assert_eq!(pad_b, 0, "TurboQuant padding byte must be zeroed");
            }
            for g in 0..ng {
                let sc_bits = u16::from_le_bytes([raw[base + db + g * 2], raw[base + db + g * 2 + 1]]);
                let sc = f16_to_f32(sc_bits);
                for k in 0..32 {
                    let elem = g * 32 + k;
                    let val = if bits == 4 {
                        let byte = raw[base + (elem >> 1)];
                        let code = if (elem & 1) == 1 { (byte >> 4) & 0xf } else { byte & 0xf };
                        TQ_C4[code as usize]
                    } else {
                        let p = base + (elem >> 3) * 3;
                        let w = (raw[p] as u32) | ((raw[p + 1] as u32) << 8) | ((raw[p + 2] as u32) << 16);
                        let code = (w >> ((elem & 7) * 3)) & 7;
                        TQ_C3[code as usize]
                    };
                    out[(j * nkv + kh) * hd + elem] = val * sc;
                }
            }
        }
    }
    out
}

#[test]
fn tq_header_sizes_and_alignment() {
    assert_eq!(kv_tq4_head_bytes(128), 80);
    assert_eq!(kv_tq4_head_bytes(256), 144);
    assert_eq!(kv_tq3_head_bytes(128), 64);
    assert_eq!(kv_tq3_head_bytes(256), 112);
    assert_eq!(KvFormat::Turbo43.head_bytes(256), (144, 112));
    assert_eq!(KvFormat::Turbo43.row_bytes(2, 256), (288, 224));
    assert_eq!(KvFormat::Q8Turbo4.head_bytes(256), (272, 144));
    assert_eq!(KvFormat::Q8Turbo3.head_bytes(256), (272, 112));
    for fmt in [KvFormat::F32, KvFormat::Q8, KvFormat::Q8Turbo4, KvFormat::Q8Turbo3, KvFormat::Turbo4, KvFormat::Turbo43, KvFormat::Turbo3] {
        let (kr, vr) = fmt.row_bytes(2, 256);
        assert_eq!(kr % 16, 0);
        assert_eq!(vr % 16, 0);
        assert_eq!(KvFormat::parse(fmt.name()), Ok(fmt), "{} does not parse back", fmt.name());
    }
}

#[test]
fn wht128_roundtrip_and_orthogonality() {
    let Some(ctx) = gpu_ctx() else { return };
    let prog = Program::load(&ctx, file("forward.cu").unwrap()).expect("compile forward.cu");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);

    let (rows, cols) = (8usize, 256usize);
    let x: Vec<f32> = (0..rows * cols).map(|_| rng.unit() * 3.0).collect();
    let d_x = ctx.alloc(x.len() * 4).unwrap();
    d_x.upload(&to_bytes_f32(&x)).unwrap();
    let d_rot = ctx.alloc(x.len() * 4).unwrap();
    let d_rec = ctx.alloc(x.len() * 4).unwrap();

    unsafe {
        prog.launch("tq_wht_rows", (rows as u32, 1, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_x.ptr), Arg::Ptr(d_rot.ptr), Arg::U32(cols as u32), Arg::U32(0),
        ]).unwrap();
        prog.launch("tq_wht_rows", (rows as u32, 1, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_rot.ptr), Arg::Ptr(d_rec.ptr), Arg::U32(cols as u32), Arg::U32(1),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();

    let mut rot_b = vec![0u8; x.len() * 4];
    let mut rec_b = vec![0u8; x.len() * 4];
    d_rot.download(&mut rot_b).unwrap();
    d_rec.download(&mut rec_b).unwrap();
    let rot = from_bytes_f32(&rot_b);
    let rec = from_bytes_f32(&rec_b);

    let max_err = x.iter().zip(&rec).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max_err < 1e-5, "WHT-128 roundtrip max error {max_err} >= 1e-5");

    for r in (0..rows).step_by(2) {
        let xa = &x[r * cols..(r + 1) * cols];
        let xb = &x[(r + 1) * cols..(r + 2) * cols];
        let ra = &rot[r * cols..(r + 1) * cols];
        let rb = &rot[(r + 1) * cols..(r + 2) * cols];
        let dot_x: f64 = xa.iter().zip(xb).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
        let dot_r: f64 = ra.iter().zip(rb).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
        assert!((dot_x - dot_r).abs() < 1e-3, "WHT-128 dot mismatch: {dot_x} vs {dot_r}");
    }
}

#[test]
fn kv_quant_tq4_and_tq3_roundtrip_and_padding() {
    let Some(ctx) = gpu_ctx() else { return };
    let prog = Program::load(&ctx, file("forward.cu").unwrap()).expect("compile forward.cu");
    let mut rng = Rng(0xa5a5_5a5a_1234_5678);

    let (rows, nkv, hd, pos0) = (8usize, 2usize, 256usize, 3usize);
    let cap = pos0 + rows + 2;
    let mut src = vec![0f32; rows * nkv * hd];
    // Row 0 = zeros; remaining rows = unit-scale vectors with an outlier spike to exercise WHT spreading.
    for v in &mut src[nkv * hd..] {
        *v = rng.unit() * 1.5;
    }
    src[nkv * hd + 7] = 18.0;
    src[3 * nkv * hd + 133] = -14.0;

    let d_src = ctx.alloc(src.len() * 4).unwrap();
    d_src.upload(&to_bytes_f32(&src)).unwrap();

    for &(bits, kernel, min_cos) in &[
        (4usize, "kv_quant_tq4_rows", 0.99f64),
        (3usize, "kv_quant_tq3_rows", 0.96f64),
    ] {
        let hs = if bits == 4 { kv_tq4_head_bytes(hd) } else { kv_tq3_head_bytes(hd) };
        let rs = nkv * hs;
        let mut d_dst = ctx.alloc(cap * rs).unwrap();
        d_dst.zero().unwrap();
        unsafe {
            prog.launch(kernel, (nkv as u32, rows as u32, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_src.ptr), Arg::Ptr(d_dst.ptr), Arg::U32(pos0 as u32),
                Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(rows as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        let mut raw = vec![0u8; cap * rs];
        d_dst.download(&mut raw).unwrap();
        let rot_deq = unpack_tq_rotated(&raw, bits, pos0, rows, nkv, hd);
        let d_rot = ctx.alloc(rot_deq.len() * 4).unwrap();
        d_rot.upload(&to_bytes_f32(&rot_deq)).unwrap();
        let d_rec = ctx.alloc(rot_deq.len() * 4).unwrap();
        unsafe {
            prog.launch("tq_wht_rows", ((rows * nkv) as u32, 1, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_rot.ptr), Arg::Ptr(d_rec.ptr), Arg::U32(hd as u32), Arg::U32(1),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        let mut rec_b = vec![0u8; rot_deq.len() * 4];
        d_rec.download(&mut rec_b).unwrap();
        let rec = from_bytes_f32(&rec_b);

        // Zero row stays ~0 (centroid quantization has small symmetric floor when norm == 0 -> inv_n = 0, note norm=0 gives x=0 -> mid bin +/-0.011 -> but nr == 0 -> sc == 0 -> product == 0!).
        assert!(rec[..nkv * hd].iter().all(|&v| v.abs() < 1e-6), "{kernel}: zero row not zero");
        // norm correction: every 32-element group comes back with its own L2 norm (the fp16 scale's rounding apart)
        let norm = |v: &[f32]| v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let mut worst = 0f64;
        for (a, b) in src[nkv * hd..].chunks(32).zip(rec[nkv * hd..].chunks(32)) {
            worst = worst.max((norm(b) / norm(a) - 1.0).abs());
        }
        eprintln!("{kernel}: worst group norm error={worst:.6}");
        assert!(worst < 2e-3, "{kernel}: a group's norm is off by {worst}");
        let c = cosine(&src[nkv * hd..], &rec[nkv * hd..]);
        eprintln!("{kernel}: reconstruction cosine={c:.5}");
        assert!(c > min_cos, "{kernel}: cosine {c:.5} <= {min_cos}");
    }
}

#[test]
fn rotated_attention_parity_with_nonzero_gate() {
    let Some(ctx) = gpu_ctx() else { return };
    let prog = Program::load(&ctx, file("forward.cu").unwrap()).expect("compile forward.cu");
    let mut rng = Rng(0x2468_ace0_1357_9bdf);

    // GQA parameters matching typical Qwen3.8 group <= 12 & hd = 256
    let (nh, nkv, hd) = (8usize, 2usize, 256usize);
    let group = nh / nkv; // 4
    let qd = nh * hd;
    let kd = nkv * hd;
    let p0 = 276usize;
    let rows = 4usize;
    let cap = 320usize;
    let eps = 1e-6f32;
    let rd = 64u32;
    let theta = 10_000_000.0f32;

    // 1. Verify head_norm_rope_qgk_rows_tq4 & tq3 against F32 q + WHT + gate bit-exactness
    let qg: Vec<f32> = (0..rows * 2 * qd).map(|_| rng.unit() * 2.0).collect();
    let kk: Vec<f32> = (0..rows * kd).map(|_| rng.unit() * 2.0).collect();
    let wq: Vec<f32> = (0..hd).map(|_| 0.5 + rng.unit().abs()).collect();
    let wk: Vec<f32> = (0..hd).map(|_| 0.5 + rng.unit().abs()).collect();
    let d_qg = ctx.alloc(qg.len() * 4).unwrap(); d_qg.upload(&to_bytes_f32(&qg)).unwrap();
    let d_kk = ctx.alloc(kk.len() * 4).unwrap(); d_kk.upload(&to_bytes_f32(&kk)).unwrap();
    let d_wq = ctx.alloc(wq.len() * 4).unwrap(); d_wq.upload(&to_bytes_f32(&wq)).unwrap();
    let d_wk = ctx.alloc(wk.len() * 4).unwrap(); d_wk.upload(&to_bytes_f32(&wk)).unwrap();

    let d_q_f32 = ctx.alloc(rows * qd * 4).unwrap();
    let d_g_f32 = ctx.alloc(rows * qd * 4).unwrap();
    let mut d_k_f32 = ctx.alloc(cap * kd * 4).unwrap(); d_k_f32.zero().unwrap();
    unsafe {
        prog.launch("head_norm_rope_qgk_rows", ((nh + nkv) as u32, rows as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q_f32.ptr), Arg::Ptr(d_g_f32.ptr), Arg::Ptr(d_wq.ptr),
            Arg::Ptr(d_kk.ptr), Arg::Ptr(d_k_f32.ptr), Arg::Ptr(d_wk.ptr),
            Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32),
            Arg::F32(eps), Arg::U32(p0 as u32), Arg::U32(rd), Arg::F32(theta),
        ]).unwrap();
    }
    let d_q_rot_ref = ctx.alloc(rows * qd * 4).unwrap();
    unsafe {
        prog.launch("tq_wht_rows", ((rows * nh) as u32, 1, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_q_f32.ptr), Arg::Ptr(d_q_rot_ref.ptr), Arg::U32(hd as u32), Arg::U32(0),
        ]).unwrap();
    }
    let d_q_tq4 = ctx.alloc(rows * qd * 4).unwrap();
    let d_g_tq4 = ctx.alloc(rows * qd * 4).unwrap();
    let mut d_k_tq4 = ctx.alloc(cap * nkv * kv_tq4_head_bytes(hd)).unwrap(); d_k_tq4.zero().unwrap();
    unsafe {
        prog.launch("head_norm_rope_qgk_rows_tq4", ((nh + nkv) as u32, rows as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q_tq4.ptr), Arg::Ptr(d_g_tq4.ptr), Arg::Ptr(d_wq.ptr),
            Arg::Ptr(d_kk.ptr), Arg::Ptr(d_k_tq4.ptr), Arg::Ptr(d_wk.ptr),
            Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32),
            Arg::F32(eps), Arg::U32(p0 as u32), Arg::U32(rd), Arg::F32(theta),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    let (mut qr1, mut qr2, mut gr1, mut gr2) = (vec![0u8; rows * qd * 4], vec![0u8; rows * qd * 4], vec![0u8; rows * qd * 4], vec![0u8; rows * qd * 4]);
    d_q_rot_ref.download(&mut qr1).unwrap(); d_q_tq4.download(&mut qr2).unwrap();
    d_g_f32.download(&mut gr1).unwrap(); d_g_tq4.download(&mut gr2).unwrap();
    let q_cos = cosine(&from_bytes_f32(&qr1), &from_bytes_f32(&qr2));
    assert!(q_cos > 0.999999, "head_norm_rope_qgk_rows_tq4 Q rotation mismatch: cos={q_cos}");
    assert_eq!(gr1, gr2, "gate must not be rotated");

    // 2. Full attention parity across ALL 6 kernels per format (tq44, tq43, tq33) with non-uniform gate != 0
    let q: Vec<f32> = (0..rows * qd).map(|_| rng.unit() * 0.8).collect();
    let gate: Vec<f32> = (0..rows * qd).map(|_| rng.unit() * 2.0).collect(); // non-uniform gate spanning [-2, 2]
    let kc: Vec<f32> = (0..cap * kd).map(|_| rng.unit() * 0.9).collect();
    let vc: Vec<f32> = (0..cap * kd).map(|_| rng.unit() * 0.9).collect();

    let d_q = ctx.alloc(q.len() * 4).unwrap(); d_q.upload(&to_bytes_f32(&q)).unwrap();
    let d_q_rot = ctx.alloc(q.len() * 4).unwrap();
    unsafe {
        prog.launch("tq_wht_rows", ((rows * nh) as u32, 1, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_q.ptr), Arg::Ptr(d_q_rot.ptr), Arg::U32(hd as u32), Arg::U32(0),
        ]).unwrap();
    }
    let d_gate = ctx.alloc(gate.len() * 4).unwrap(); d_gate.upload(&to_bytes_f32(&gate)).unwrap();
    let d_kc_f32 = ctx.alloc(kc.len() * 4).unwrap(); d_kc_f32.upload(&to_bytes_f32(&kc)).unwrap();
    let d_vc_f32 = ctx.alloc(vc.len() * 4).unwrap(); d_vc_f32.upload(&to_bytes_f32(&vc)).unwrap();

    let rs4 = nkv * kv_tq4_head_bytes(hd);
    let rs3 = nkv * kv_tq3_head_bytes(hd);
    let mut d_k4 = ctx.alloc(cap * rs4).unwrap(); d_k4.zero().unwrap();
    let mut d_v4 = ctx.alloc(cap * rs4).unwrap(); d_v4.zero().unwrap();
    let mut d_k3 = ctx.alloc(cap * rs3).unwrap(); d_k3.zero().unwrap();
    let mut d_v3 = ctx.alloc(cap * rs3).unwrap(); d_v3.zero().unwrap();
    unsafe {
        prog.launch("kv_quant_tq4_rows", (nkv as u32, cap as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_kc_f32.ptr), Arg::Ptr(d_k4.ptr), Arg::U32(0), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(cap as u32),
        ]).unwrap();
        prog.launch("kv_quant_tq4_rows", (nkv as u32, cap as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_vc_f32.ptr), Arg::Ptr(d_v4.ptr), Arg::U32(0), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(cap as u32),
        ]).unwrap();
        prog.launch("kv_quant_tq3_rows", (nkv as u32, cap as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_kc_f32.ptr), Arg::Ptr(d_k3.ptr), Arg::U32(0), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(cap as u32),
        ]).unwrap();
        prog.launch("kv_quant_tq3_rows", (nkv as u32, cap as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_vc_f32.ptr), Arg::Ptr(d_v3.ptr), Arg::U32(0), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(cap as u32),
        ]).unwrap();
    }

    let mut d_k8 = ctx.alloc(cap * nkv * kv_q8_head_bytes(hd)).unwrap(); d_k8.zero().unwrap();
    unsafe {
        prog.launch("kv_quant_q8_rows", (nkv as u32, cap as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_kc_f32.ptr), Arg::Ptr(d_k8.ptr), Arg::U32(0), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(cap as u32),
        ]).unwrap();
    }

    let d_scr = ctx.alloc(rows * nh * cap * 8).unwrap();
    let d_o_ref = ctx.alloc(rows * qd * 4).unwrap();
    let mut d_o_tq = ctx.alloc(rows * qd * 4).unwrap();

    // Reference dense output
    unsafe {
        prog.launch("attention_heads_rows", (nh as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc_f32.ptr), Arg::Ptr(d_vc_f32.ptr), Arg::U32(p0 as u32),
            Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_ref.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
            Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    let mut buf = vec![0u8; rows * qd * 4];
    d_o_ref.download(&mut buf).unwrap();
    let dense_ref = from_bytes_f32(&buf);

    // Sparse selection setup
    let tstride = 192usize;
    let mut toks = vec![0u32; rows * tstride];
    let mut ntoks = vec![0u32; rows];
    for r in 0..rows {
        let len = 140 + r * 11;
        ntoks[r] = len as u32;
        for i in 0..len {
            toks[r * tstride + i] = ((i * 2 + r) % (p0 + r + 1)) as u32;
        }
    }
    let d_toks = ctx.alloc(toks.len() * 4).unwrap(); d_toks.upload(&to_bytes_u32(&toks)).unwrap();
    let d_ntoks = ctx.alloc(ntoks.len() * 4).unwrap(); d_ntoks.upload(&to_bytes_u32(&ntoks)).unwrap();

    unsafe {
        prog.launch("attention_heads_sel_rows", (nh as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc_f32.ptr), Arg::Ptr(d_vc_f32.ptr), Arg::Ptr(d_toks.ptr),
            Arg::U32(tstride as u32), Arg::Ptr(d_ntoks.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_ref.ptr),
            Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32),
            Arg::U32(group as u32), Arg::U32(nh as u32),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    d_o_ref.download(&mut buf).unwrap();
    let sel_ref = from_bytes_f32(&buf);

    // Tree dense setup (`anc_lo = 0x55`, `anc_hi = 0`: alternating ancestor masks)
    let (anc_lo, anc_hi) = (0b0011_0111_0011_0001u32, 0u32);
    unsafe {
        prog.launch("attention_group_dense_rows_tree_f32", ((nkv * group.div_ceil(4)) as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc_f32.ptr), Arg::Ptr(d_vc_f32.ptr), Arg::U32((p0 + rows) as u32),
            Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_ref.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
            Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(4),
            Arg::U32(p0 as u32), Arg::U32(anc_lo), Arg::U32(anc_hi),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    d_o_ref.download(&mut buf).unwrap();
    let tree_ref = from_bytes_f32(&buf);

    // TurboQuant keys are compared with the rotated query, q8 keys (the q8-turbo formats) with the query as it is
    let mut decode_cos = std::collections::HashMap::new();
    for &(tag, qp, kp, vp, min_cos) in &[
        ("44", d_q_rot.ptr, d_k4.ptr, d_v4.ptr, 0.990f64),
        ("43", d_q_rot.ptr, d_k4.ptr, d_v3.ptr, 0.970f64),
        ("33", d_q_rot.ptr, d_k3.ptr, d_v3.ptr, 0.950f64),
        ("84", d_q.ptr, d_k8.ptr, d_v4.ptr, 0.990f64),
        ("83", d_q.ptr, d_k8.ptr, d_v3.ptr, 0.970f64),
    ] {
        // A. Single-token decode attention_heads_tqXX (row 0)
        d_o_tq.zero().unwrap();
        unsafe {
            prog.launch(&format!("attention_heads_tq{tag}"), (nh as u32, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::Ptr(0), Arg::U32(p0 as u32),
                Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
                Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        let mut b1 = vec![0u8; qd * 4];
        d_o_tq.download(&mut b1).unwrap();
        let dec_cos = cosine(&from_bytes_f32(&b1), &dense_ref[..qd]);
        eprintln!("tq{tag} decode: cos={dec_cos:.5}");
        assert!(dec_cos > min_cos, "attention_heads_tq{tag} cos {dec_cos:.5} <= {min_cos}");
        decode_cos.insert(tag, dec_cos);

        // B. Dense rows + group dense
        d_o_tq.zero().unwrap();
        unsafe {
            prog.launch(&format!("attention_heads_rows_tq{tag}"), (nh as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::U32(p0 as u32),
                Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
                Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        d_o_tq.download(&mut buf).unwrap();
        let out_rows = from_bytes_f32(&buf);
        let c_rows = cosine(&out_rows, &dense_ref);
        assert!(c_rows > min_cos, "attention_heads_rows_tq{tag} cos {c_rows:.5} <= {min_cos}");

        d_o_tq.zero().unwrap();
        unsafe {
            prog.launch(&format!("attention_group_dense_rows_f32_tq{tag}"), ((nkv * group.div_ceil(4)) as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::U32(p0 as u32),
                Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
                Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(4),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        d_o_tq.download(&mut buf).unwrap();
        let out_gdense = from_bytes_f32(&buf);
        let c_gd = cosine(&out_gdense, &dense_ref);
        let c_gd_match = cosine(&out_gdense, &out_rows);
        eprintln!("tq{tag} dense: head_rows={c_rows:.5}, group_dense={c_gd:.5}, match={c_gd_match:.6}");
        assert!(c_gd > min_cos && c_gd_match > 0.99999, "group_dense_tq{tag} failed");

        // C. Sparse sel_rows + group_sel_v3
        d_o_tq.zero().unwrap();
        unsafe {
            prog.launch(&format!("attention_heads_sel_rows_tq{tag}"), (nh as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::Ptr(d_toks.ptr),
                Arg::U32(tstride as u32), Arg::Ptr(d_ntoks.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr),
                Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32),
                Arg::U32(group as u32), Arg::U32(nh as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        d_o_tq.download(&mut buf).unwrap();
        let out_sel = from_bytes_f32(&buf);
        let c_sel = cosine(&out_sel, &sel_ref);
        assert!(c_sel > min_cos, "attention_heads_sel_rows_tq{tag} cos {c_sel:.5} <= {min_cos}");

        d_o_tq.zero().unwrap();
        unsafe {
            prog.launch(&format!("attention_group_sel_rows_v3_tq{tag}"), (nkv as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::Ptr(d_toks.ptr),
                Arg::U32(tstride as u32), Arg::Ptr(d_ntoks.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr),
                Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32),
                Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(group as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        d_o_tq.download(&mut buf).unwrap();
        let out_v3 = from_bytes_f32(&buf);
        let c_v3 = cosine(&out_v3, &sel_ref);
        let c_v3_match = cosine(&out_v3, &out_sel);
        eprintln!("tq{tag} sparse: sel_rows={c_sel:.5}, v3={c_v3:.5}, match={c_v3_match:.6}");
        assert!(c_v3 > min_cos && c_v3_match > 0.99999, "v3_tq{tag} failed");

        // D. Tree dense
        d_o_tq.zero().unwrap();
        unsafe {
            prog.launch(&format!("attention_group_dense_rows_tree_f32_tq{tag}"), ((nkv * group.div_ceil(4)) as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::U32((p0 + rows) as u32),
                Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
                Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(4),
                Arg::U32(p0 as u32), Arg::U32(anc_lo), Arg::U32(anc_hi),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        d_o_tq.download(&mut buf).unwrap();
        let c_tree = cosine(&from_bytes_f32(&buf), &tree_ref);
        eprintln!("tq{tag} tree: cos={c_tree:.5}");
        assert!(c_tree > min_cos, "tree_tq{tag} cos {c_tree:.5} <= {min_cos}");

        // E. Tensor Core Q·K variants for Q8-key formats (tq84 / tq83)
        if tag == "84" || tag == "83" {
            d_o_tq.zero().unwrap();
            unsafe {
                prog.launch(&format!("attention_group_sel_rows_tc_tq{tag}"), (nkv as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::Ptr(d_toks.ptr),
                    Arg::U32(tstride as u32), Arg::Ptr(d_ntoks.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr),
                    Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32),
                    Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(group as u32),
                ]).unwrap();
            }
            ctx.synchronize().unwrap();
            d_o_tq.download(&mut buf).unwrap();
            let tc_v3 = from_bytes_f32(&buf);
            let c_tc_v3 = cosine(&tc_v3, &out_v3);
            assert!(c_tc_v3 > 0.9999, "tc v3_tq{tag} vs f32 v3 cos={c_tc_v3}");

            d_o_tq.zero().unwrap();
            unsafe {
                prog.launch(&format!("attention_group_dense_rows_tc_tq{tag}"), ((nkv * group.div_ceil(8)) as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::U32(p0 as u32),
                    Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
                    Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(8.min(group) as u32),
                ]).unwrap();
            }
            ctx.synchronize().unwrap();
            d_o_tq.download(&mut buf).unwrap();
            let tc_dense = from_bytes_f32(&buf);
            let c_tc_dense = cosine(&tc_dense, &out_gdense);
            assert!(c_tc_dense > 0.9999, "tc dense_tq{tag} vs f32 dense cos={c_tc_dense}");

            d_o_tq.zero().unwrap();
            unsafe {
                prog.launch(&format!("attention_group_dense_rows_tree_tc_tq{tag}"), ((nkv * group.div_ceil(8)) as u32, rows as u32, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(qp), Arg::Ptr(kp), Arg::Ptr(vp), Arg::U32((p0 + rows) as u32),
                    Arg::Ptr(d_gate.ptr), Arg::Ptr(d_o_tq.ptr), Arg::Ptr(d_scr.ptr), Arg::U32(cap as u32),
                    Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(8.min(group) as u32),
                    Arg::U32(p0 as u32), Arg::U32(anc_lo), Arg::U32(anc_hi),
                ]).unwrap();
            }
            ctx.synchronize().unwrap();
            d_o_tq.download(&mut buf).unwrap();
            let tc_tree = from_bytes_f32(&buf);
            let c_tc_tree = cosine(&tc_tree, &tree_ref);
            eprintln!("tq{tag} tc: sel_match={c_tc_v3:.6}, dense_match={c_tc_dense:.6}, tree_cos={c_tc_tree:.5}");
            assert!(c_tc_tree > min_cos, "tc tree_tq{tag} cos {c_tc_tree:.5} <= {min_cos}");
        }
    }
    // better keys with the same values cannot be further off (a rotated query against q8 keys would be)
    for (q8, tq) in [("84", "44"), ("83", "33")] {
        assert!(decode_cos[q8] > decode_cos[tq] - 1e-3, "tq{q8} cos {} is below tq{tq} cos {}", decode_cos[q8], decode_cos[tq]);
    }
}
