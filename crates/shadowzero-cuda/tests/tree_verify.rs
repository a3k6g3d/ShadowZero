//! GPU parity tests for EV-gated DFlash2 branch-tree verification kernels in `kernels/forward.cu`.

use shadowzero_cuda::kernels::{file, Arg, Program};
use shadowzero_cuda::session::VerifyTree;
use shadowzero_cuda::{nvrtc, Context};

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
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

fn gpu_ctx() -> Option<(&'static Context, Program<'static>)> {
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
    let ctx_ref: &'static Context = Box::leak(Box::new(ctx));
    let prog = Program::load(ctx_ref, file("forward.cu").unwrap()).expect("compile forward.cu");
    Some((ctx_ref, prog))
}

fn to_bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn download_f32(buf: &shadowzero_cuda::DeviceBuffer<'_>, n: usize) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    buf.download(&mut b).unwrap();
    from_bytes_f32(&b)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn deltanet_tree_parity_and_state_invariance() {
    let Some((ctx, prog)) = gpu_ctx() else { return };
    let mut rng = Rng(0x1122_3344_5566_7788);
    let tree = VerifyTree::root_fork(3, 2); // [0,1,2,3] trunk, [0,4,5] branch
    let m = tree.len;
    let (kh, vh, d) = (4usize, 12usize, 128usize);
    let (kd, vd) = (kh * d, vh * d);
    let ch = 2 * kd + vd;
    let conv_k = 4usize;

    let qkv_tree = rng.vec(m * ch, 0.25);
    let beta_tree = rng.vec(m * vh, 0.5);
    let alpha_tree = rng.vec(m * vh, 0.5);
    let s0_init = rng.vec(vh * d * d, 0.05);
    let conv0_init = rng.vec((conv_k - 1) * ch, 0.2);
    let conv_w = rng.vec(ch * conv_k, 0.2);
    let ssm_a: Vec<f32> = (0..vh).map(|_| -0.15 - 0.1 * rng.unit().abs()).collect();
    let ssm_dtb = rng.vec(vh, 0.1);

    let alloc_f32 = |v: &[f32]| -> shadowzero_cuda::DeviceBuffer<'_> {
        let b = ctx.alloc(v.len() * 4).unwrap();
        b.upload(&to_bytes_f32(v)).unwrap();
        b
    };
    let slice_rows = |src: &[f32], w: usize, rows: &[usize]| -> Vec<f32> {
        rows.iter().flat_map(|&r| src[r * w..(r + 1) * w].iter().copied()).collect()
    };

    // Run linear helper
    let run_linear = |rows: &[usize]| -> Vec<f32> {
        let ml = rows.len();
        let d_qkv = alloc_f32(&slice_rows(&qkv_tree, ch, rows));
        let d_b = alloc_f32(&slice_rows(&beta_tree, vh, rows));
        let d_a = alloc_f32(&slice_rows(&alpha_tree, vh, rows));
        let d_s = alloc_f32(&s0_init);
        let d_conv = alloc_f32(&conv0_init);
        let d_cw = alloc_f32(&conv_w);
        let d_sa = alloc_f32(&ssm_a);
        let d_dt = alloc_f32(&ssm_dtb);
        let d_x = ctx.alloc(ml * ch * 4).unwrap();
        let d_o = ctx.alloc(ml * vd * 4).unwrap();
        unsafe {
            prog.launch("conv_silu_steps_f", ((ch as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(d_qkv.ptr), Arg::Ptr(d_conv.ptr), Arg::Ptr(d_cw.ptr), Arg::Ptr(d_x.ptr),
                Arg::U32(ch as u32), Arg::U32(conv_k as u32), Arg::U32(ml as u32),
            ]).unwrap();
            prog.launch("l2norm_qk_rows_f", ((2 * kh) as u32, ml as u32, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_x.ptr), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32((d as f32).sqrt()), Arg::U32(ch as u32),
            ]).unwrap();
            prog.launch("delta_steps128_kh2", ((kh * 8) as u32, 1, 1), (64, 1, 1), 0, None, &[
                Arg::Ptr(d_x.ptr), Arg::Ptr(d_x.ptr + (kd * 4) as u64), Arg::Ptr(d_x.ptr + (2 * kd * 4) as u64),
                Arg::U32(ch as u32), Arg::Ptr(d_b.ptr), Arg::Ptr(d_a.ptr), Arg::U32(vh as u32),
                Arg::Ptr(d_sa.ptr), Arg::Ptr(d_dt.ptr), Arg::Ptr(d_s.ptr),
                Arg::Ptr(d_o.ptr), Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(ml as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        download_f32(&d_o, ml * vd)
    };

    let ref_trunk = run_linear(&[0, 1, 2, 3]);
    let ref_branch = run_linear(&[0, 4, 5]);

    // Run tree pass
    let d_qkv = alloc_f32(&qkv_tree);
    let d_b = alloc_f32(&beta_tree);
    let d_a = alloc_f32(&alpha_tree);
    let d_s = alloc_f32(&s0_init);
    let d_conv = alloc_f32(&conv0_init);
    let d_cw = alloc_f32(&conv_w);
    let d_sa = alloc_f32(&ssm_a);
    let d_dt = alloc_f32(&ssm_dtb);
    let d_x = ctx.alloc(m * ch * 4).unwrap();
    let d_o = ctx.alloc(m * vd * 4).unwrap();
    unsafe {
        prog.launch("conv_silu_steps_tree_f", ((ch as u32).div_ceil(256), m as u32, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_qkv.ptr), Arg::Ptr(d_conv.ptr), Arg::Ptr(d_cw.ptr), Arg::Ptr(d_x.ptr),
            Arg::U32(ch as u32), Arg::U32(conv_k as u32), Arg::U32(tree.parents_packed()),
        ]).unwrap();
        prog.launch("l2norm_qk_rows_f", ((2 * kh) as u32, m as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_x.ptr), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32((d as f32).sqrt()), Arg::U32(ch as u32),
        ]).unwrap();
        prog.launch("delta_steps128_tree_kh2", ((kh * 8) as u32, 1, 1), (64, 1, 1), 0, None, &[
            Arg::Ptr(d_x.ptr), Arg::Ptr(d_x.ptr + (kd * 4) as u64), Arg::Ptr(d_x.ptr + (2 * kd * 4) as u64),
            Arg::U32(ch as u32), Arg::Ptr(d_b.ptr), Arg::Ptr(d_a.ptr), Arg::U32(vh as u32),
            Arg::Ptr(d_sa.ptr), Arg::Ptr(d_dt.ptr), Arg::Ptr(d_s.ptr),
            Arg::Ptr(d_o.ptr), Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(m as u32), Arg::U32(tree.parents_packed()),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    let tree_o = download_f32(&d_o, m * vd);
    let conv_after = download_f32(&d_conv, conv0_init.len());
    assert_eq!(conv_after, conv0_init, "conv state must remain untouched by tree conv kernel");

    let diff_trunk = max_abs_diff(&tree_o[0..4 * vd], &ref_trunk);
    let branch_tree_out = slice_rows(&tree_o, vd, &[0, 4, 5]);
    let diff_branch = max_abs_diff(&branch_tree_out, &ref_branch);
    assert!(diff_trunk < 1e-4, "deltanet trunk diff {diff_trunk}");
    assert!(diff_branch < 1e-4, "deltanet branch diff {diff_branch}");
}

#[test]
fn ple_conv_tree_parity() {
    let Some((ctx, prog)) = gpu_ctx() else { return };
    let mut rng = Rng(0x2233_4455_6677_8899);
    let tree = VerifyTree::root_fork(3, 2);
    let m = tree.len;
    let (ch, k, dil) = (128usize, 4usize, 2usize);
    let hist = (k - 1) * dil;

    let gvn_tree = rng.vec(m * ch, 0.5);
    let state_init = rng.vec(hist * ch, 0.3);
    let w = rng.vec(ch * k, 0.2);
    let gv = rng.vec(m * ch, 0.4);
    let r_init = rng.vec(m * ch, 0.3);

    let alloc_f32 = |v: &[f32]| {
        let b = ctx.alloc(v.len() * 4).unwrap();
        b.upload(&to_bytes_f32(v)).unwrap();
        b
    };
    let slice_rows = |src: &[f32], rows: &[usize]| -> Vec<f32> {
        rows.iter().flat_map(|&r| src[r * ch..(r + 1) * ch].iter().copied()).collect()
    };

    let run_linear = |rows: &[usize]| -> Vec<f32> {
        let ml = rows.len();
        let d_gvn = alloc_f32(&slice_rows(&gvn_tree, rows));
        let d_st = alloc_f32(&state_init);
        let d_w = alloc_f32(&w);
        let d_gv = alloc_f32(&slice_rows(&gv, rows));
        let d_r = alloc_f32(&slice_rows(&r_init, rows));
        unsafe {
            prog.launch("ple_conv_rows_f", ((ch as u32).div_ceil(256), ml as u32, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(d_gvn.ptr), Arg::Ptr(d_st.ptr), Arg::Ptr(d_w.ptr), Arg::Ptr(d_gv.ptr), Arg::Ptr(d_r.ptr),
                Arg::U32(ch as u32), Arg::U32(k as u32), Arg::U32(dil as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        download_f32(&d_r, ml * ch)
    };

    let ref_trunk = run_linear(&[0, 1, 2, 3]);
    let ref_branch = run_linear(&[0, 4, 5]);

    let d_gvn = alloc_f32(&gvn_tree);
    let d_st = alloc_f32(&state_init);
    let d_w = alloc_f32(&w);
    let d_gv = alloc_f32(&gv);
    let d_r = alloc_f32(&r_init);
    unsafe {
        prog.launch("ple_conv_rows_tree_f", ((ch as u32).div_ceil(256), m as u32, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_gvn.ptr), Arg::Ptr(d_st.ptr), Arg::Ptr(d_w.ptr), Arg::Ptr(d_gv.ptr), Arg::Ptr(d_r.ptr),
            Arg::U32(ch as u32), Arg::U32(k as u32), Arg::U32(dil as u32), Arg::U32(tree.parents_packed()),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    let tree_r = download_f32(&d_r, m * ch);
    assert_eq!(download_f32(&d_st, state_init.len()), state_init);
    assert!(max_abs_diff(&tree_r[0..4 * ch], &ref_trunk) < 1e-5);
    assert!(max_abs_diff(&slice_rows(&tree_r, &[0, 4, 5]), &ref_branch) < 1e-5);
}

#[test]
fn attention_dense_and_sparse_tree_parity() {
    let Some((ctx, prog)) = gpu_ctx() else { return };
    let mut rng = Rng(0x3344_5566_7788_99aa);
    let tree = VerifyTree::root_fork(3, 2);
    let m = tree.len;
    let (nh, nkv, hd) = (8usize, 2usize, 128usize);
    let group = nh / nkv;
    let (qd, kvd) = (nh * hd, nkv * hd);
    let (rd, th, eps) = (64u32, 10000.0f32, 1e-6f32);
    let cap = 256usize;
    let ratio = 16usize;
    let keep = 4usize;
    let p0 = 160usize; // nb = 10 > keep = 4 (exercises both dense and sparse paths)
    let id = 64usize;
    let idx_heads = 2usize;
    let iqd = idx_heads * id;

    let qg_tree = rng.vec(m * 2 * qd, 0.3);
    let kk_tree = rng.vec(m * kvd, 0.3);
    let v_tree = rng.vec(m * kvd, 0.3);
    let iq_tree = rng.vec(m * iqd, 0.3);
    let k_pref = rng.vec(p0 * kvd, 0.3);
    let v_pref = rng.vec(p0 * kvd, 0.3);
    let raw_pref = rng.vec(p0 * id, 0.3);
    let wq = rng.vec(hd, 0.5).into_iter().map(|x| 1.0 + 0.1 * x).collect::<Vec<_>>();
    let wk = rng.vec(hd, 0.5).into_iter().map(|x| 1.0 + 0.1 * x).collect::<Vec<_>>();
    let w_knorm = vec![1.0f32; id];
    let w_iqnorm = vec![1.0f32; id];

    let alloc_f32 = |v: &[f32]| {
        let b = ctx.alloc(v.len() * 4).unwrap();
        b.upload(&to_bytes_f32(v)).unwrap();
        b
    };
    let slice_rows = |src: &[f32], w: usize, rows: &[usize]| -> Vec<f32> {
        rows.iter().flat_map(|&r| src[r * w..(r + 1) * w].iter().copied()).collect()
    };

    let d_wq = alloc_f32(&wq);
    let d_wk = alloc_f32(&wk);
    let d_wkn = alloc_f32(&w_knorm);
    let d_wiqn = alloc_f32(&w_iqnorm);

    unsafe {
        prog.launch("rope_pow_table", (1, 1, 1), (128, 1, 1), 0, None, &[Arg::F32(th), Arg::U32(rd)]).unwrap();
    }

    // Helper for dense (tree vs linear)
    let eval_dense = |rows_subset: Option<&[usize]>| -> Vec<f32> {
        let rows: Vec<usize> = rows_subset.map_or_else(|| (0..m).collect(), |r| r.to_vec());
        let mr = rows.len();
        let d_qg = alloc_f32(&slice_rows(&qg_tree, 2 * qd, &rows));
        let d_kk = alloc_f32(&slice_rows(&kk_tree, kvd, &rows));
        let mut kc = vec![0.0f32; cap * kvd];
        kc[..p0 * kvd].copy_from_slice(&k_pref);
        let d_kc = alloc_f32(&kc);
        let mut vc = vec![0.0f32; cap * kvd];
        vc[..p0 * kvd].copy_from_slice(&v_pref);
        let vv = slice_rows(&v_tree, kvd, &rows);
        vc[p0 * kvd..(p0 + mr) * kvd].copy_from_slice(&vv);
        let d_vc = alloc_f32(&vc);
        let d_q = ctx.alloc(mr * qd * 4).unwrap();
        let d_gate = ctx.alloc(mr * qd * 4).unwrap();
        let d_ao = ctx.alloc(mr * qd * 4).unwrap();
        let d_att = ctx.alloc(16 * nh * cap * 8).unwrap();
        unsafe {
            if rows_subset.is_none() {
                prog.launch("head_norm_rope_qgk_rows_tree_f", ((nh + nkv) as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_wq.ptr),
                    Arg::Ptr(d_kk.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_wk.ptr),
                    Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                    Arg::U32(rd), Arg::F32(th), Arg::U32(tree.depths_packed()),
                ]).unwrap();
                let (anc_lo, anc_hi) = tree.anc_masks();
                prog.launch("attention_group_dense_rows_tree_f32", (nkv as u32, mr as u32, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_vc.ptr), Arg::U32((p0 + mr) as u32),
                    Arg::Ptr(d_gate.ptr), Arg::Ptr(d_ao.ptr), Arg::Ptr(d_att.ptr),
                    Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32),
                    Arg::U32(nh as u32), Arg::U32(group as u32), Arg::U32(p0 as u32), Arg::U32(anc_lo), Arg::U32(anc_hi),
                ]).unwrap();
            } else {
                prog.launch("head_norm_rope_qgk_rows_f", ((nh + nkv) as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_wq.ptr),
                    Arg::Ptr(d_kk.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_wk.ptr),
                    Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                    Arg::U32(rd), Arg::F32(th),
                ]).unwrap();
                prog.launch("attention_group_dense_rows_f32", (nkv as u32, mr as u32, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_vc.ptr), Arg::U32((p0 + 1) as u32),
                    Arg::Ptr(d_gate.ptr), Arg::Ptr(d_ao.ptr), Arg::Ptr(d_att.ptr),
                    Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32),
                    Arg::U32(nh as u32), Arg::U32(group as u32),
                ]).unwrap();
            }
        }
        ctx.synchronize().unwrap();
        download_f32(&d_ao, mr * qd)
    };

    let dense_tree = eval_dense(None);
    let dense_lin_trunk = eval_dense(Some(&[0, 1, 2, 3]));
    let dense_lin_branch = eval_dense(Some(&[0, 4, 5]));
    assert!(max_abs_diff(&dense_tree[0..4 * qd], &dense_lin_trunk) < 1e-4);
    assert!(max_abs_diff(&slice_rows(&dense_tree, qd, &[0, 4, 5]), &dense_lin_branch) < 1e-4);

    // KV_Q8 + TC dense attention tree parity
    let q8_rs = nkv * (hd + (((hd >> 5) * 2 + 15) & !15));
    let eval_dense_q8_tc = |rows_subset: Option<&[usize]>| -> Vec<f32> {
        let rows: Vec<usize> = rows_subset.map_or_else(|| (0..m).collect(), |r| r.to_vec());
        let mr = rows.len();
        let d_qg = alloc_f32(&slice_rows(&qg_tree, 2 * qd, &rows));
        let d_kk = alloc_f32(&slice_rows(&kk_tree, kvd, &rows));
        let d_vp = alloc_f32(&v_pref);
        let d_vt = alloc_f32(&slice_rows(&v_tree, kvd, &rows));
        let mut d_kc = ctx.alloc(cap * q8_rs).unwrap();
        d_kc.zero().unwrap();
        let mut d_vc = ctx.alloc(cap * q8_rs).unwrap();
        d_vc.zero().unwrap();
        let d_kp = alloc_f32(&k_pref);
        let d_q = ctx.alloc(mr * qd * 4).unwrap();
        let d_gate = ctx.alloc(mr * qd * 4).unwrap();
        let d_ao = ctx.alloc(mr * qd * 4).unwrap();
        let d_att = ctx.alloc(16 * nh * cap * 8).unwrap();
        unsafe {
            prog.launch("kv_quant_q8_rows", (nkv as u32, p0 as u32, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_kp.ptr), Arg::Ptr(d_kc.ptr), Arg::U32(0), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(p0 as u32),
            ]).unwrap();
            prog.launch("kv_quant_q8_rows", (nkv as u32, p0 as u32, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_vp.ptr), Arg::Ptr(d_vc.ptr), Arg::U32(0), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(p0 as u32),
            ]).unwrap();
            prog.launch("kv_quant_q8_rows", (nkv as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_vt.ptr), Arg::Ptr(d_vc.ptr), Arg::U32(p0 as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(mr as u32),
            ]).unwrap();
            if rows_subset.is_none() {
                prog.launch("head_norm_rope_qgk_rows_tree_fq8", ((nh + nkv) as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_wq.ptr),
                    Arg::Ptr(d_kk.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_wk.ptr),
                    Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                    Arg::U32(rd), Arg::F32(th), Arg::U32(tree.depths_packed()),
                ]).unwrap();
                let (anc_lo, anc_hi) = tree.anc_masks();
                prog.launch("attention_group_dense_rows_tree_tc_q8", (nkv as u32, mr as u32, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_vc.ptr), Arg::U32((p0 + mr) as u32),
                    Arg::Ptr(d_gate.ptr), Arg::Ptr(d_ao.ptr), Arg::Ptr(d_att.ptr),
                    Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32),
                    Arg::U32(nh as u32), Arg::U32(group as u32), Arg::U32(p0 as u32), Arg::U32(anc_lo), Arg::U32(anc_hi),
                ]).unwrap();
            } else {
                prog.launch("head_norm_rope_qgk_rows_fq8", ((nh + nkv) as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_wq.ptr),
                    Arg::Ptr(d_kk.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_wk.ptr),
                    Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                    Arg::U32(rd), Arg::F32(th),
                ]).unwrap();
                prog.launch("attention_group_dense_rows_tc_q8", (nkv as u32, mr as u32, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_vc.ptr), Arg::U32((p0 + 1) as u32),
                    Arg::Ptr(d_gate.ptr), Arg::Ptr(d_ao.ptr), Arg::Ptr(d_att.ptr),
                    Arg::U32(cap as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::U32(group as u32),
                    Arg::U32(nh as u32), Arg::U32(group as u32),
                ]).unwrap();
            }
        }
        ctx.synchronize().unwrap();
        download_f32(&d_ao, mr * qd)
    };
    let q8_tree = eval_dense_q8_tc(None);
    let q8_lin_trunk = eval_dense_q8_tc(Some(&[0, 1, 2, 3]));
    let q8_lin_branch = eval_dense_q8_tc(Some(&[0, 4, 5]));
    assert!(max_abs_diff(&q8_tree[0..4 * qd], &q8_lin_trunk) < 1e-4);
    assert!(max_abs_diff(&slice_rows(&q8_tree, qd, &[0, 4, 5]), &q8_lin_branch) < 1e-4);

    // Sparse attention parity
    let sstride = cap / ratio + 1;
    let tstride_lin = keep * ratio + ratio;
    let tstride_tree = tstride_lin + m;
    let nb = p0 / ratio;

    let eval_sparse = |rows_subset: Option<&[usize]>| -> Vec<f32> {
        let rows: Vec<usize> = rows_subset.map_or_else(|| (0..m).collect(), |r| r.to_vec());
        let mr = rows.len();
        let d_qg = alloc_f32(&slice_rows(&qg_tree, 2 * qd, &rows));
        let d_kk = alloc_f32(&slice_rows(&kk_tree, kvd, &rows));
        let d_iq = alloc_f32(&slice_rows(&iq_tree, iqd, &rows));
        let mut kc = vec![0.0f32; cap * kvd];
        kc[..p0 * kvd].copy_from_slice(&k_pref);
        let d_kc = alloc_f32(&kc);
        let mut vc = vec![0.0f32; cap * kvd];
        vc[..p0 * kvd].copy_from_slice(&v_pref);
        let vv = slice_rows(&v_tree, kvd, &rows);
        vc[p0 * kvd..(p0 + mr) * kvd].copy_from_slice(&vv);
        let d_vc = alloc_f32(&vc);
        let mut raw = vec![0.0f32; cap * id];
        raw[..p0 * id].copy_from_slice(&raw_pref);
        let d_raw = alloc_f32(&raw);
        let d_blocks = ctx.alloc((cap / ratio + 1) * id * 4).unwrap();
        let d_q = ctx.alloc(mr * qd * 4).unwrap();
        let d_gate = ctx.alloc(mr * qd * 4).unwrap();
        let d_ao = ctx.alloc(mr * qd * 4).unwrap();
        let d_att = ctx.alloc(16 * nh * cap * 8).unwrap();
        let d_iqn = ctx.alloc(mr * iqd * 4).unwrap();
        let d_scores = ctx.alloc(mr * sstride * 4).unwrap();
        let ts = if rows_subset.is_none() { tstride_tree } else { tstride_lin };
        let d_toks = ctx.alloc((mr * ts + mr) * 4).unwrap();
        let d_lens = d_toks.ptr + (mr * ts * 4) as u64;
        unsafe {
            prog.launch("pool_blocks", (nb as u32, 1, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_raw.ptr), Arg::Ptr(d_blocks.ptr), Arg::Ptr(d_wkn.ptr),
                Arg::U32(0), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th),
            ]).unwrap();
            if rows_subset.is_none() {
                prog.launch("head_norm_rope_qgk_rows_tree_f", ((nh + nkv) as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_wq.ptr),
                    Arg::Ptr(d_kk.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_wk.ptr),
                    Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                    Arg::U32(rd), Arg::F32(th), Arg::U32(tree.depths_packed()),
                ]).unwrap();
                prog.launch("head_norm_rope_rows_tree", (idx_heads as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_iq.ptr), Arg::U32(id as u32), Arg::U32(iqd as u32), Arg::Ptr(d_iqn.ptr), Arg::U32(id as u32),
                    Arg::U32(iqd as u32), Arg::Ptr(d_wiqn.ptr), Arg::U32(id as u32), Arg::F32(eps),
                    Arg::U32(p0 as u32), Arg::U32(rd), Arg::F32(th), Arg::U32(tree.depths_packed()),
                ]).unwrap();
                prog.launch("index_scores_rows_f32v2", ((nb as u32).div_ceil(256), (mr as u32).div_ceil(4), 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_iqn.ptr), Arg::Ptr(d_blocks.ptr), Arg::Ptr(d_scores.ptr), Arg::U32((nb * ratio) as u32),
                    Arg::U32(ratio as u32), Arg::U32(idx_heads as u32), Arg::U32(id as u32), Arg::U32(iqd as u32),
                    Arg::U32(sstride as u32), Arg::U32(mr as u32),
                ]).unwrap();
                let (anc_lo, anc_hi) = tree.anc_masks();
                prog.launch("select_blocks_tree_rows", (mr as u32, 1, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(d_scores.ptr), Arg::Ptr(d_toks.ptr), Arg::Ptr(d_lens), Arg::U32(sstride as u32),
                    Arg::U32(ts as u32), Arg::U32(p0 as u32), Arg::U32(ratio as u32), Arg::U32(keep as u32),
                    Arg::U32(anc_lo), Arg::U32(anc_hi),
                ]).unwrap();
            } else {
                prog.launch("head_norm_rope_qgk_rows_f", ((nh + nkv) as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_qg.ptr), Arg::Ptr(d_q.ptr), Arg::Ptr(d_gate.ptr), Arg::Ptr(d_wq.ptr),
                    Arg::Ptr(d_kk.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_wk.ptr),
                    Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::U32(hd as u32), Arg::F32(eps), Arg::U32(p0 as u32),
                    Arg::U32(rd), Arg::F32(th),
                ]).unwrap();
                prog.launch("head_norm_rope_rows", (idx_heads as u32, mr as u32, 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_iq.ptr), Arg::U32(id as u32), Arg::U32(iqd as u32), Arg::Ptr(d_iqn.ptr), Arg::U32(id as u32),
                    Arg::U32(iqd as u32), Arg::Ptr(d_wiqn.ptr), Arg::U32(id as u32), Arg::F32(eps),
                    Arg::U32(p0 as u32), Arg::U32(rd), Arg::F32(th),
                ]).unwrap();
                prog.launch("index_scores_rows_f32v2", ((nb as u32).div_ceil(256), (mr as u32).div_ceil(4), 1), (128, 1, 1), 0, None, &[
                    Arg::Ptr(d_iqn.ptr), Arg::Ptr(d_blocks.ptr), Arg::Ptr(d_scores.ptr), Arg::U32((p0 + 1) as u32),
                    Arg::U32(ratio as u32), Arg::U32(idx_heads as u32), Arg::U32(id as u32), Arg::U32(iqd as u32),
                    Arg::U32(sstride as u32), Arg::U32(mr as u32),
                ]).unwrap();
                prog.launch("select_blocks_rows", (mr as u32, 1, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(d_scores.ptr), Arg::Ptr(d_toks.ptr), Arg::Ptr(d_lens), Arg::U32(sstride as u32),
                    Arg::U32(ts as u32), Arg::U32((p0 + 1) as u32), Arg::U32(ratio as u32), Arg::U32(keep as u32),
                ]).unwrap();
            }
            prog.launch("attention_group_sel_rows_v3", (nkv as u32, mr as u32, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(d_q.ptr), Arg::Ptr(d_kc.ptr), Arg::Ptr(d_vc.ptr), Arg::Ptr(d_toks.ptr),
                Arg::U32(ts as u32), Arg::Ptr(d_lens), Arg::Ptr(d_gate.ptr),
                Arg::Ptr(d_ao.ptr), Arg::Ptr(d_att.ptr), Arg::U32(ts as u32), Arg::U32(nkv as u32),
                Arg::U32(hd as u32), Arg::U32(group as u32), Arg::U32(nh as u32), Arg::U32(group as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        download_f32(&d_ao, mr * qd)
    };

    let sparse_tree = eval_sparse(None);
    let sparse_lin_trunk = eval_sparse(Some(&[0, 1, 2, 3]));
    let sparse_lin_branch = eval_sparse(Some(&[0, 4, 5]));
    let dt = max_abs_diff(&sparse_tree[0..4 * qd], &sparse_lin_trunk);
    let db = max_abs_diff(&slice_rows(&sparse_tree, qd, &[0, 4, 5]), &sparse_lin_branch);
    assert!(dt < 1e-4, "sparse trunk diff {dt}");
    assert!(db < 1e-4, "sparse branch diff {db}");
}

#[test]
fn compact_rows_u32_compacts_non_contiguous_rows_exact() {
    let Some((ctx, prog)) = gpu_ctx() else { return };
    let words = 513usize;
    let rows = 6usize;
    let src: Vec<u32> = (0..(rows * words) as u32).map(|i| i.wrapping_mul(2654435761) ^ 0x5a5a_1234).collect();
    let d_buf = ctx.alloc(src.len() * 4).unwrap();
    let bytes: Vec<u8> = src.iter().flat_map(|w| w.to_le_bytes()).collect();
    d_buf.upload(&bytes).unwrap();

    let kept = [0usize, 4, 5];
    let src_packed: u32 = kept.iter().enumerate().fold(0u32, |acc, (k, &r)| acc | ((r as u32 & 0xf) << (4 * k)));
    unsafe {
        prog.launch("compact_rows_u32", ((words as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_buf.ptr), Arg::U32(words as u32), Arg::U32(src_packed), Arg::U32(kept.len() as u32),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    let mut out_bytes = vec![0u8; src.len() * 4];
    d_buf.download(&mut out_bytes).unwrap();
    let out: Vec<u32> = out_bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    for (dst_r, &src_r) in kept.iter().enumerate() {
        assert_eq!(&out[dst_r * words..(dst_r + 1) * words], &src[src_r * words..(src_r + 1) * words]);
    }
}

#[test]
fn tree_compact_and_replay_matches_linear_state_end_to_end() {
    let Some((ctx, prog)) = gpu_ctx() else { return };
    let mut rng = Rng(0x4455_6677_8899_aabb);
    let m = 6usize;
    let kept = [0usize, 4, 5];
    let keep = kept.len();
    let (kh, vh, d) = (4usize, 12usize, 128usize);
    let (kd, vd) = (kh * d, vh * d);
    let chd = 2 * kd + vd;
    let conv_k = 4usize;
    let (ple_ch, ple_k, ple_dil) = (128usize, 4usize, 2usize);
    let ple_hist = (ple_k - 1) * ple_dil;
    let (p0, ratio, id) = (158usize, 16usize, 64usize); // 158 + 3 = 161 -> nb = 10 (crosses block 9 boundary!)
    let (rd, th, eps) = (64u32, 10000.0f32, 1e-6f32);

    let qkv_tree = rng.vec(m * chd, 0.25);
    let beta_tree = rng.vec(m * vh, 0.5);
    let alpha_tree = rng.vec(m * vh, 0.5);
    let s_init = rng.vec(vh * d * d, 0.05);
    let conv_init = rng.vec((conv_k - 1) * chd, 0.2);
    let conv_w = rng.vec(chd * conv_k, 0.2);
    let ssm_a: Vec<f32> = (0..vh).map(|_| -0.15 - 0.1 * rng.unit().abs()).collect();
    let ssm_dtb = rng.vec(vh, 0.1);
    let ple_gvn_tree = rng.vec(m * ple_ch, 0.4);
    let ple_init = rng.vec(ple_hist * ple_ch, 0.3);
    let raw_pref = rng.vec(p0 * id, 0.3);
    let raw_tree = rng.vec(m * id, 0.3);
    let w_knorm = vec![1.0f32; id];

    let alloc_f32 = |v: &[f32]| {
        let b = ctx.alloc(v.len() * 4).unwrap();
        b.upload(&to_bytes_f32(v)).unwrap();
        b
    };
    let slice_rows = |src: &[f32], w: usize, rows: &[usize]| -> Vec<f32> {
        rows.iter().flat_map(|&r| src[r * w..(r + 1) * w].iter().copied()).collect()
    };

    // 1. Linear reference on [0, 4, 5] starting from initial state
    let d_qkv_r = alloc_f32(&slice_rows(&qkv_tree, chd, &kept));
    let d_b_r = alloc_f32(&slice_rows(&beta_tree, vh, &kept));
    let d_a_r = alloc_f32(&slice_rows(&alpha_tree, vh, &kept));
    let d_s_r = alloc_f32(&s_init);
    let d_conv_r = alloc_f32(&conv_init);
    let d_cw = alloc_f32(&conv_w);
    let d_sa = alloc_f32(&ssm_a);
    let d_dt = alloc_f32(&ssm_dtb);
    let d_x_r = ctx.alloc(keep * chd * 4).unwrap();
    let d_o_r = ctx.alloc(keep * vd * 4).unwrap();
    let d_ple_gvn_r = alloc_f32(&slice_rows(&ple_gvn_tree, ple_ch, &kept));
    let d_ple_st_r = alloc_f32(&ple_init);
    let mut raw_ref_vec = vec![0.0f32; (p0 + m) * id];
    raw_ref_vec[..p0 * id].copy_from_slice(&raw_pref);
    let rk = slice_rows(&raw_tree, id, &kept);
    raw_ref_vec[p0 * id..(p0 + keep) * id].copy_from_slice(&rk);
    let d_raw_r = alloc_f32(&raw_ref_vec);
    let d_blocks_r = ctx.alloc(12 * id * 4).unwrap();
    let d_wkn = alloc_f32(&w_knorm);

    unsafe {
        prog.launch("conv_silu_steps_f", ((chd as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_qkv_r.ptr), Arg::Ptr(d_conv_r.ptr), Arg::Ptr(d_cw.ptr), Arg::Ptr(d_x_r.ptr),
            Arg::U32(chd as u32), Arg::U32(conv_k as u32), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("l2norm_qk_rows_f", ((2 * kh) as u32, keep as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_x_r.ptr), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32((d as f32).sqrt()), Arg::U32(chd as u32),
        ]).unwrap();
        prog.launch("delta_steps128_kh2", ((kh * 8) as u32, 1, 1), (64, 1, 1), 0, None, &[
            Arg::Ptr(d_x_r.ptr), Arg::Ptr(d_x_r.ptr + (kd * 4) as u64), Arg::Ptr(d_x_r.ptr + (2 * kd * 4) as u64),
            Arg::U32(chd as u32), Arg::Ptr(d_b_r.ptr), Arg::Ptr(d_a_r.ptr), Arg::U32(vh as u32),
            Arg::Ptr(d_sa.ptr), Arg::Ptr(d_dt.ptr), Arg::Ptr(d_s_r.ptr),
            Arg::Ptr(d_o_r.ptr), Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("ple_state_update", ((ple_ch as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_ple_gvn_r.ptr), Arg::Ptr(d_ple_st_r.ptr),
            Arg::U32(ple_ch as u32), Arg::U32(ple_hist as u32), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("pool_blocks", (10, 1, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_raw_r.ptr), Arg::Ptr(d_blocks_r.ptr), Arg::Ptr(d_wkn.ptr),
            Arg::U32(0), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();

    // 2. Tree compaction + fast replay + catch-up block pooling (exact sequence in rollback_replay_tree_inner)
    let d_qkv_t = alloc_f32(&qkv_tree);
    let d_b_t = alloc_f32(&beta_tree);
    let d_a_t = alloc_f32(&alpha_tree);
    let d_s_t = alloc_f32(&s_init);
    let d_conv_t = alloc_f32(&conv_init);
    let d_x_t = ctx.alloc(keep * chd * 4).unwrap();
    let d_ple_gvn_t = alloc_f32(&ple_gvn_tree);
    let d_ple_st_t = alloc_f32(&ple_init);
    let mut raw_tree_vec = vec![0.0f32; (p0 + m) * id];
    raw_tree_vec[..p0 * id].copy_from_slice(&raw_pref);
    raw_tree_vec[p0 * id..(p0 + m) * id].copy_from_slice(&raw_tree);
    let d_raw_t = alloc_f32(&raw_tree_vec);
    let d_blocks_t = ctx.alloc(12 * id * 4).unwrap();

    let src_packed: u32 = kept.iter().enumerate().fold(0u32, |acc, (k, &r)| acc | ((r as u32 & 0xf) << (4 * k)));
    unsafe {
        // Pre-verify pooled blocks up to p0 / ratio = 9
        prog.launch("pool_blocks", (9, 1, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_raw_t.ptr), Arg::Ptr(d_blocks_t.ptr), Arg::Ptr(d_wkn.ptr),
            Arg::U32(0), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th),
        ]).unwrap();
        // Compact non-contiguous rows
        prog.launch("compact_rows_u32", ((chd as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_qkv_t.ptr), Arg::U32(chd as u32), Arg::U32(src_packed), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("compact_rows_u32", ((vh as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_b_t.ptr), Arg::U32(vh as u32), Arg::U32(src_packed), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("compact_rows_u32", ((vh as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_a_t.ptr), Arg::U32(vh as u32), Arg::U32(src_packed), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("compact_rows_u32", ((ple_ch as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_ple_gvn_t.ptr), Arg::U32(ple_ch as u32), Arg::U32(src_packed), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("compact_rows_u32", ((id as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_raw_t.ptr + (p0 * id * 4) as u64), Arg::U32(id as u32), Arg::U32(src_packed), Arg::U32(keep as u32),
        ]).unwrap();
        // Replay compacted states + pool newly completed block 9
        prog.launch("ple_state_update", ((ple_ch as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_ple_gvn_t.ptr), Arg::Ptr(d_ple_st_t.ptr),
            Arg::U32(ple_ch as u32), Arg::U32(ple_hist as u32), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("conv_silu_steps_kv_f", ((chd as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_qkv_t.ptr), Arg::Ptr(d_conv_t.ptr), Arg::Ptr(d_cw.ptr), Arg::Ptr(d_x_t.ptr),
            Arg::U32(chd as u32), Arg::U32(kd as u32), Arg::U32(conv_k as u32), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("l2norm_qk_rows_f", (kh as u32, keep as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_x_t.ptr + (kd * 4) as u64), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32(1.0), Arg::U32(chd as u32),
        ]).unwrap();
        prog.launch("delta_replay128_kh2", ((kh * 8) as u32, 1, 1), (64, 1, 1), 0, None, &[
            Arg::Ptr(d_x_t.ptr + (kd * 4) as u64), Arg::Ptr(d_x_t.ptr + (2 * kd * 4) as u64),
            Arg::U32(chd as u32), Arg::Ptr(d_b_t.ptr), Arg::Ptr(d_a_t.ptr), Arg::U32(vh as u32),
            Arg::Ptr(d_sa.ptr), Arg::Ptr(d_dt.ptr), Arg::Ptr(d_s_t.ptr),
            Arg::U32(kh as u32), Arg::U32(keep as u32),
        ]).unwrap();
        prog.launch("pool_blocks", (1, 1, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_raw_t.ptr), Arg::Ptr(d_blocks_t.ptr), Arg::Ptr(d_wkn.ptr),
            Arg::U32(9), Arg::U32(ratio as u32), Arg::U32(id as u32), Arg::F32(eps), Arg::U32(rd), Arg::F32(th),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();

    assert!(max_abs_diff(&download_f32(&d_s_t, vh * d * d), &download_f32(&d_s_r, vh * d * d)) < 1e-4, "S mismatch");
    assert!(max_abs_diff(&download_f32(&d_conv_t, conv_init.len()), &download_f32(&d_conv_r, conv_init.len())) < 1e-5, "conv mismatch");
    assert!(max_abs_diff(&download_f32(&d_ple_st_t, ple_init.len()), &download_f32(&d_ple_st_r, ple_init.len())) < 1e-5, "ple_state mismatch");
    assert!(max_abs_diff(&download_f32(&d_blocks_t, 10 * id), &download_f32(&d_blocks_r, 10 * id)) < 1e-5, "blocks mismatch");
}
