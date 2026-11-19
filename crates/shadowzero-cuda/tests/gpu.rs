//! The stage 0 GPU gate: `vector_add` compiled by NVRTC from a cold cache, then loaded from the warm one, launched on
//! the device, and checked element by element.  On a machine with no NVIDIA driver or no NVRTC the test says so out
//! loud and passes - that is the skip path, and it is not the same as green.

use shadowzero_cuda::kernels::{file, Arg, Program};
use shadowzero_cuda::{nvrtc, Context};

fn context() -> Option<Context> {
    match Context::new(0) {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIPPED, not passed: no CUDA device ({e})");
            None
        }
    }
}

#[test]
fn vector_add_cold_then_warm() {
    let Some(ctx) = context() else { return };
    let (dll, ver) = match nvrtc::version() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("SKIPPED, not passed: no NVRTC ({e})");
            return;
        }
    };
    eprintln!("device: {} (cc {}.{}, {} SMs, {} MiB); NVRTC {}.{} from {}", ctx.name, ctx.cc.0, ctx.cc.1, ctx.sms,
              ctx.total_mem >> 20, ver.0, ver.1, dll.display());

    let cache = std::env::temp_dir().join(format!("shadow-kernel-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    std::env::set_var("SHADOWZERO_KERNEL_CACHE", &cache);
    let f = file("vector_add.cu").unwrap();

    let cold = Program::load(&ctx, f).expect("cold compile");
    assert!(!cold.compiled.from_cache, "the first compile must not come from a fresh cache");
    eprintln!("cold: {:.1} ms, {} bytes of {}", cold.compiled.compile_ms, cold.compiled.image.len(),
              if cold.compiled.is_ptx { "PTX" } else { "CUBIN" });
    let warm = Program::load(&ctx, f).expect("warm load");
    assert!(warm.compiled.from_cache, "the second load must come from the cache");
    assert_eq!(warm.compiled.key, cold.compiled.key);
    assert_eq!(warm.compiled.image, cold.compiled.image);

    for prog in [&cold, &warm] {
        let n: u32 = 1 << 20;
        let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..n).map(|i| 3.0 - i as f32).collect();
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let da = ctx.alloc(n as usize * 4).unwrap();
        let db = ctx.alloc(n as usize * 4).unwrap();
        let mut dout = ctx.alloc(n as usize * 4).unwrap();
        da.upload(&bytes(&a)).unwrap();
        db.upload(&bytes(&b)).unwrap();
        dout.zero().unwrap();
        let block = 256u32;
        // SAFETY: three buffers of n f32 each on this context, and the kernel bounds-checks i < n.
        unsafe {
            prog.launch("vector_add", (n.div_ceil(block), 1, 1), (block, 1, 1), 0, None,
                        &[Arg::Ptr(da.ptr), Arg::Ptr(db.ptr), Arg::Ptr(dout.ptr), Arg::U32(n)])
                .unwrap();
        }
        ctx.synchronize().unwrap();
        let mut out = vec![0u8; n as usize * 4];
        dout.download(&mut out).unwrap();
        for i in 0..n as usize {
            let got = f32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap());
            assert_eq!(got, a[i] + b[i], "element {i}");
        }
    }
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn a_wrong_argument_list_is_refused_before_the_driver_sees_it() {
    let Some(ctx) = context() else { return };
    if nvrtc::version().is_err() {
        eprintln!("SKIPPED, not passed: no NVRTC");
        return;
    }
    let prog = Program::load(&ctx, file("vector_add.cu").unwrap()).unwrap();
    // SAFETY: the launch is refused before any pointer is used.
    let too_few = unsafe { prog.launch("vector_add", (1, 1, 1), (1, 1, 1), 0, None, &[Arg::U32(1)]) };
    assert!(too_few.unwrap_err().contains("takes 4 arguments"));
    // SAFETY: as above.
    let wrong_type = unsafe {
        prog.launch("vector_add", (1, 1, 1), (1, 1, 1), 0, None, &[Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0), Arg::F32(1.0)])
    };
    assert!(wrong_type.unwrap_err().contains("does not fit"));
}

#[test]
fn a_compile_error_returns_the_log() {
    if Context::new(0).is_err() || nvrtc::version().is_err() {
        eprintln!("SKIPPED, not passed: no CUDA device or no NVRTC");
        return;
    }
    let dir = std::env::temp_dir().join(format!("shadow-kernel-bad-{}", std::process::id()));
    let e = nvrtc::compile("bad.cu", "extern \"C\" __global__ void k() { this is not C++; }", (12, 0), &dir).unwrap_err();
    assert!(e.contains("NVRTC log for bad.cu"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_registered_kernel_file_compiles_and_every_entry_point_resolves() {
    let Some(ctx) = context() else { return };
    if nvrtc::version().is_err() {
        return eprintln!("SKIPPED, not passed: no NVRTC");
    }
    for f in shadowzero_cuda::kernels::FILES {
        let prog = Program::load(&ctx, f).unwrap_or_else(|e| panic!("{}: {e}", f.file));
        for e in f.entries {
            prog.module.function(e.name).unwrap_or_else(|err| panic!("{}: {}: {err}", f.file, e.name));
        }
    }
}

/// New O(1) `route_plan_res_small` matches the reference kernel bit-for-bit across `m = 1..=4` (ties, repeated experts, `ne = 512`),
/// and prints per-launch latency on GPU 1 (`RTX 5060 Ti`, if present) and GPU 0.
#[test]
fn route_plan_res_small_o1_equals_reference() {
    if Context::new(0).is_err() || nvrtc::version().is_err() {
        return eprintln!("SKIPPED, not passed: no CUDA device or no NVRTC");
    }
    let f = file("forward.cu").unwrap();
    let dir_new = std::env::temp_dir().join(format!("shadow-res-o1-{}", std::process::id()));
    let dir_ref = std::env::temp_dir().join(format!("shadow-res-ref-{}", std::process::id()));
    let _ = (std::fs::remove_dir_all(&dir_new), std::fs::remove_dir_all(&dir_ref));
    let mut ref_src = shadowzero_cuda::kernels::PRELUDE.to_string() + "\n#define RES_SMALL_REF 1\n" + f.source;
    let new_src = shadowzero_cuda::kernels::PRELUDE.to_string() + "\n" + f.source;
    let _ = &mut ref_src;
    let (ne, k, max_m) = (512usize, 10usize, 4usize);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut nxt = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    for dev in [0i32, 1i32] {
        let Ok(ctx) = Context::new(dev) else { continue };
        let c_new = shadowzero_cuda::nvrtc::compile("forward.cu", &new_src, ctx.cc, &dir_new).unwrap();
        let c_ref = shadowzero_cuda::nvrtc::compile("forward.cu", &ref_src, ctx.cc, &dir_ref).unwrap();
        let m_new = ctx.load_module(&c_new.image).unwrap();
        let m_ref = ctx.load_module(&c_ref.image).unwrap();
        let fn_new = m_new.function("route_plan_res_small").unwrap();
        let fn_ref = m_ref.function("route_plan_res_small").unwrap();
        let g = max_m * k;
        let rec_bytes = 4 * (1 + 2 * 8);
        let a0 = 0u32;
        let r0 = (3 * g * 8) as u32;
        let w_off = r0 + (3 * g * rec_bytes) as u32;
        let counts_off = w_off + (max_m * k * 4) as u32;
        let base_bytes = counts_off as usize + max_m * 4;
        let deaddr = ctx.alloc(3 * ne * 8).unwrap();
        let ea: Vec<u8> = (0..3 * ne).flat_map(|i| (0x1000_0000u64 + (i as u64) * 4096).to_le_bytes()).collect();
        deaddr.upload(&ea).unwrap();
        let dlog = ctx.alloc(max_m * ne * 4).unwrap();
        let mut db_new = ctx.alloc(base_bytes).unwrap();
        let mut db_ref = ctx.alloc(base_bytes).unwrap();
        for m in 1..=max_m {
            let logits: Vec<f32> = (0..m * ne).map(|i| ((nxt() % 200) as f32) * 0.01f32 + if i % 17 == 0 { 5.0 } else { 0.0 }).collect();
            dlog.upload(&logits.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let (mut out_new, mut out_ref) = (vec![0u8; base_bytes], vec![0u8; base_bytes]);
            db_new.zero().unwrap();
            db_ref.zero().unwrap();
            let gm = m * k;
            let mut vals: [u64; 12] = [dlog.ptr, deaddr.ptr, 0, ne as u64, k as u64, m as u64, gm as u64, (max_m * k) as u64, a0 as u64, r0 as u64, w_off as u64, counts_off as u64];
            vals[2] = db_new.ptr;
            let mut ptrs: Vec<*mut std::ffi::c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut std::ffi::c_void).collect();
            unsafe { fn_new.launch((1, 1, 1), (256, 1, 1), 0, None, &mut ptrs).unwrap() };
            vals[2] = db_ref.ptr;
            let mut ptrs2: Vec<*mut std::ffi::c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut std::ffi::c_void).collect();
            unsafe { fn_ref.launch((1, 1, 1), (256, 1, 1), 0, None, &mut ptrs2).unwrap() };
            ctx.synchronize().unwrap();
            db_new.download(&mut out_new).unwrap();
            db_ref.download(&mut out_ref).unwrap();
            assert_eq!(out_new, out_ref, "dev {dev} m={m}: O(1) route_plan_res_small differs from reference");
        }
        // latency check at m=4
        let gm = max_m * k;
        let mut vals_n: [u64; 12] = [dlog.ptr, deaddr.ptr, db_new.ptr, ne as u64, k as u64, max_m as u64, gm as u64, (max_m * k) as u64, a0 as u64, r0 as u64, w_off as u64, counts_off as u64];
        let mut ptrs_n: Vec<*mut std::ffi::c_void> = vals_n.iter_mut().map(|v| v as *mut u64 as *mut std::ffi::c_void).collect();
        let mut vals_r = vals_n;
        vals_r[2] = db_ref.ptr;
        let mut ptrs_r: Vec<*mut std::ffi::c_void> = vals_r.iter_mut().map(|v| v as *mut u64 as *mut std::ffi::c_void).collect();
        for _ in 0..10 {
            unsafe { fn_ref.launch((1, 1, 1), (256, 1, 1), 0, None, &mut ptrs_r).unwrap() };
            unsafe { fn_new.launch((1, 1, 1), (256, 1, 1), 0, None, &mut ptrs_n).unwrap() };
        }
        ctx.synchronize().unwrap();
        let (e0, e1) = (ctx.event().unwrap(), ctx.event().unwrap());
        e0.record(None).unwrap();
        for _ in 0..200 { unsafe { fn_ref.launch((1, 1, 1), (256, 1, 1), 0, None, &mut ptrs_r).unwrap() }; }
        e1.record(None).unwrap(); e1.synchronize().unwrap();
        let ref_us = e1.since(&e0).unwrap() as f64 * 1e3 / 200.0;
        e0.record(None).unwrap();
        for _ in 0..200 { unsafe { fn_new.launch((1, 1, 1), (256, 1, 1), 0, None, &mut ptrs_n).unwrap() }; }
        e1.record(None).unwrap(); e1.synchronize().unwrap();
        let new_us = e1.since(&e0).unwrap() as f64 * 1e3 / 200.0;
        eprintln!("route_plan_res_small dev {dev} ({}): ref {ref_us:.1} us -> o1 {new_us:.1} us", ctx.name);
    }
    let _ = (std::fs::remove_dir_all(&dir_new), std::fs::remove_dir_all(&dir_ref));
}

#[test]
fn hop_p2p_mapped_bf16_roundtrip_and_speedup() {
    let Ok(ctx0) = Context::new(0) else { return eprintln!("SKIPPED: no GPU 0") };
    let Ok(ctx1) = Context::new(1) else { return eprintln!("SKIPPED: single GPU machine") };
    let f = file("forward.cu").unwrap();
    let prog1 = Program::load(&ctx1, f).expect("compile forward.cu on GPU 1");
    let prog0 = Program::load(&ctx0, f).expect("compile forward.cu on GPU 0");

    let ch = 10_240usize; // 4 streams * 2560
    let feat_w = 2_560usize;
    let feat_stride = 12_800usize; // 5 taps * 2560
    let max_m = 2048usize;
    let max_feat_m = 8usize;

    let pin_bytes = max_m * ch * 4 + max_feat_m * feat_w * 4;
    let pin0 = shadowzero_cuda::driver::PinnedHost::new(&ctx0, pin_bytes).expect("PinnedHost 0");
    let pin1 = shadowzero_cuda::driver::PinnedHost::new(&ctx0, pin_bytes).expect("PinnedHost 1");
    let map_src = pin0.dev_ptr_at(&ctx1, 0).expect("cuMemHostGetDevicePointer on GPU 1");
    let map_dst = pin0.dev_ptr_at(&ctx0, 0).expect("cuMemHostGetDevicePointer on GPU 0");
    eprintln!("Mapped pinned host buffer ({:.1} MiB): GPU 1 ({}) dev_ptr=0x{map_src:x}, GPU 0 ({}) dev_ptr=0x{map_dst:x}",
              pin_bytes as f64 / (1024.0 * 1024.0), ctx1.name, ctx0.name);

    let r_src = ctx1.alloc(max_m * ch * 4).unwrap();
    let f_src = ctx1.alloc(max_feat_m * feat_w * 4).unwrap();
    let mut r_dst = ctx0.alloc(max_m * ch * 4).unwrap();
    let mut f_dst = ctx0.alloc(max_feat_m * feat_stride * 4).unwrap();

    // Upload known pattern to GPU 1
    let m_test = 8usize;
    let r_host: Vec<f32> = (0..m_test * ch).map(|i| ((i % 1021) as f32 - 500.0) * 0.125).collect();
    let f_host: Vec<f32> = (0..m_test * feat_w).map(|i| ((i % 509) as f32 - 250.0) * 0.25).collect();
    let to_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    ctx1.alloc(1).unwrap();
    ctx1.bind().unwrap();
    unsafe {
        (ctx1.api.cuMemcpyHtoD)(r_src.ptr, to_bytes(&r_host).as_ptr() as *const _, m_test * ch * 4);
        (ctx1.api.cuMemcpyHtoD)(f_src.ptr, to_bytes(&f_host).as_ptr() as *const _, m_test * feat_w * 4);
    }
    r_dst.zero().unwrap();
    f_dst.zero().unwrap();

    let ev1 = ctx1.event().unwrap();
    let r_elems = (m_test * ch) as u32;
    let f_elems = (m_test * feat_w) as u32;
    let blocks = (r_elems + f_elems).div_ceil(256 * 8);

    unsafe {
        prog1.launch("hop_pack_bf16", (blocks, 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(r_src.ptr), Arg::U32(r_elems), Arg::Ptr(f_src.ptr), Arg::U32(f_elems), Arg::Ptr(map_src),
        ]).unwrap();
    }
    ev1.record(None).unwrap();
    unsafe { (ctx1.api.cuStreamQuery)(std::ptr::null_mut()); }

    ctx0.bind().unwrap();
    unsafe {
        assert_eq!((ctx0.api.cuStreamWaitEvent)(std::ptr::null_mut(), ev1.raw(), 0), 0);
        prog0.launch("hop_unpack_bf16", (blocks, 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(map_dst), Arg::Ptr(r_dst.ptr), Arg::U32(r_elems),
            Arg::Ptr(f_dst.ptr), Arg::U32(f_elems), Arg::U32(feat_w as u32), Arg::U32(feat_stride as u32),
        ]).unwrap();
    }
    ctx0.synchronize().unwrap();

    let mut r_out_b = vec![0u8; m_test * ch * 4];
    let mut f_out_b = vec![0u8; m_test * feat_stride * 4];
    r_dst.download(&mut r_out_b).unwrap();
    f_dst.download(&mut f_out_b).unwrap();
    for i in 0..(m_test * ch) {
        let got = f32::from_le_bytes(r_out_b[4 * i..4 * i + 4].try_into().unwrap());
        let exp_bf16 = f32::from_bits((r_host[i].to_bits().wrapping_add(0x7fff + ((r_host[i].to_bits() >> 16) & 1))) & 0xffff_0000);
        assert_eq!(got, exp_bf16, "r_out mismatch at {i}");
    }
    for row in 0..m_test {
        for col in 0..feat_w {
            let i = row * feat_stride + col;
            let got = f32::from_le_bytes(f_out_b[4 * i..4 * i + 4].try_into().unwrap());
            let src_v = f_host[row * feat_w + col];
            let exp_bf16 = f32::from_bits((src_v.to_bits().wrapping_add(0x7fff + ((src_v.to_bits() >> 16) & 1))) & 0xffff_0000);
            assert_eq!(got, exp_bf16, "f_out mismatch at ({row}, {col})");
        }
    }

    // Benchmark across m = 1, 4, 8, 64, 512, 2048
    let down_s = ctx1.stream().unwrap();
    let down_ev0 = ctx1.event().unwrap();
    let down_ev1 = ctx1.event().unwrap();
    let up_ev0 = ctx0.event().unwrap();
    let up_ev1 = ctx0.event().unwrap();
    let slot_stride_bytes = 256 * 1024; // 256 KiB per ring slot for m <= 8

    for &m in &[1usize, 4, 8, 64, 512, 2048] {
        let fm = m.min(max_feat_m);
        let re = (m * ch) as u32;
        let fe = (fm * feat_w) as u32;
        let blks = (re + fe).div_ceil(256 * 8);
        let iters = if m <= 64 { 64 } else { 16 };

        // 1. Legacy 2-part FP32 DMA hop
        let mut leg_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            ctx0.synchronize().unwrap();
            ctx1.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            ctx1.bind().unwrap();
            ev1.record(None).unwrap();
            up_ev0.synchronize().unwrap();
            ctx1.bind().unwrap();
            unsafe {
                (ctx1.api.cuStreamWaitEvent)(down_s.raw(), ev1.raw(), 0);
                (ctx1.api.cuMemcpyDtoHAsync)(pin0.p, r_src.ptr, m * ch * 4, down_s.raw());
                (ctx1.api.cuEventRecord)(down_ev0.raw(), down_s.raw());
            }
            ctx0.bind().unwrap();
            unsafe {
                (ctx0.api.cuStreamWaitEvent)(std::ptr::null_mut(), down_ev0.raw(), 0);
                (ctx0.api.cuMemcpyHtoDAsync)(r_dst.ptr, pin0.p, m * ch * 4, std::ptr::null_mut());
                (ctx0.api.cuEventRecord)(up_ev0.raw(), std::ptr::null_mut());
            }
            up_ev1.synchronize().unwrap();
            ctx1.bind().unwrap();
            unsafe {
                (ctx1.api.cuMemcpyDtoHAsync)(pin1.p, f_src.ptr, fm * feat_w * 4, down_s.raw());
                (ctx1.api.cuEventRecord)(down_ev1.raw(), down_s.raw());
            }
            ctx0.bind().unwrap();
            unsafe {
                (ctx0.api.cuStreamWaitEvent)(std::ptr::null_mut(), down_ev1.raw(), 0);
                let c2d = shadowzero_cuda::driver::CuMemcpy2d {
                    src_x_in_bytes: 0, src_y: 0, src_memory_type: shadowzero_cuda::driver::CU_MEMORYTYPE_HOST,
                    src_host: pin1.p, src_device: 0, src_array: std::ptr::null_mut(), src_pitch: feat_w * 4,
                    dst_x_in_bytes: 0, dst_y: 0, dst_memory_type: shadowzero_cuda::driver::CU_MEMORYTYPE_DEVICE,
                    dst_host: std::ptr::null_mut(), dst_device: f_dst.ptr, dst_array: std::ptr::null_mut(),
                    dst_pitch: feat_stride * 4, width_in_bytes: feat_w * 4, height: fm,
                };
                (ctx0.api.cuMemcpy2DAsync)(&c2d, std::ptr::null_mut());
                (ctx0.api.cuEventRecord)(up_ev1.raw(), std::ptr::null_mut());
            }
            ctx1.bind().unwrap();
            unsafe { (ctx1.api.cuStreamWaitEvent)(std::ptr::null_mut(), down_ev1.raw(), 0); }
            ctx0.synchronize().unwrap();
            leg_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        leg_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // 2. Mapped-Pinned Zero-Copy BF16 Software P2P hop
        let mut p2p_us = Vec::with_capacity(iters);
        for it in 0..iters {
            ctx0.synchronize().unwrap();
            ctx1.synchronize().unwrap();
            let off = if m <= 8 { (it & 3) * slot_stride_bytes } else { 0 };
            let s_ptr = map_src + off as u64;
            let d_ptr = map_dst + off as u64;
            let t0 = std::time::Instant::now();
            ctx1.bind().unwrap();
            unsafe {
                prog1.launch("hop_pack_bf16", (blks, 1, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(r_src.ptr), Arg::U32(re), Arg::Ptr(f_src.ptr), Arg::U32(fe), Arg::Ptr(s_ptr),
                ]).unwrap();
                ev1.record(None).unwrap();
                (ctx1.api.cuStreamQuery)(std::ptr::null_mut());
            }
            ctx0.bind().unwrap();
            unsafe {
                (ctx0.api.cuStreamWaitEvent)(std::ptr::null_mut(), ev1.raw(), 0);
                prog0.launch("hop_unpack_bf16", (blks, 1, 1), (256, 1, 1), 0, None, &[
                    Arg::Ptr(d_ptr), Arg::Ptr(r_dst.ptr), Arg::U32(re),
                    Arg::Ptr(f_dst.ptr), Arg::U32(fe), Arg::U32(feat_w as u32), Arg::U32(feat_stride as u32),
                ]).unwrap();
            }
            ctx0.synchronize().unwrap();
            p2p_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        p2p_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_leg = leg_us[iters / 2];
        let med_p2p = p2p_us[iters / 2];
        eprintln!("hop m={m:4}: legacy FP32 2-DMA = {med_leg:8.1} us  ->  mapped BF16 P2P = {med_p2p:8.1} us  ({:.2}x faster, saved {:.1} us)",
                  med_leg / med_p2p, med_leg - med_p2p);
    }
}

/// `SHADOWZERO_HOP_RING=1`: the FP32 hop ring is exact.  Random bit patterns (NaNs, infinities, subnormals and -0 included) go card 1 -> mapped pinned memory -> card 0 through
/// `hop_pack_f32` / `hop_unpack_f32`, for the sizes a token, a verify pass and a small batch take, and every bit of the residual rows and of the (strided) feature rows
/// arrives, and the columns between the feature rows are not touched.
#[test]
fn hop_ring_f32_roundtrip_is_bit_exact() {
    let Ok(ctx0) = Context::new(0) else { return eprintln!("SKIPPED: no GPU 0") };
    let Ok(ctx1) = Context::new(1) else { return eprintln!("SKIPPED: single GPU machine") };
    let f = file("forward.cu").unwrap();
    let prog1 = Program::load(&ctx1, f).expect("compile forward.cu on GPU 1");
    let prog0 = Program::load(&ctx0, f).expect("compile forward.cu on GPU 0");

    let (ch, feat_w, feat_stride, max_m) = (10_240usize, 2_560usize, 12_800usize, 32usize);
    let pin = shadowzero_cuda::driver::PinnedHost::new(&ctx0, 4 * ((max_m * (ch + feat_w) * 4).next_multiple_of(4096))).expect("PinnedHost");
    let map_src = pin.dev_ptr_at(&ctx1, 0).expect("cuMemHostGetDevicePointer on GPU 1");
    let map_dst = pin.dev_ptr_at(&ctx0, 0).expect("cuMemHostGetDevicePointer on GPU 0");
    let r_src = ctx1.alloc(max_m * ch * 4).unwrap();
    let f_src = ctx1.alloc(max_m * feat_w * 4).unwrap();
    let mut r_dst = ctx0.alloc(max_m * ch * 4).unwrap();
    let mut f_dst = ctx0.alloc(max_m * feat_stride * 4).unwrap();
    let ev1 = ctx1.event().unwrap();

    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for &(m, fm) in &[(1usize, 1usize), (2, 2), (4, 3), (8, 8), (9, 0), (32, 32)] {
        let r_bits: Vec<u32> = (0..m * ch).map(|_| next()).collect();
        let f_bits: Vec<u32> = (0..fm * feat_w).map(|_| next()).collect();
        let to_bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (rb, fb) = (to_bytes(&r_bits), to_bytes(&f_bits));
        ctx1.bind().unwrap();
        unsafe {
            assert_eq!((ctx1.api.cuMemcpyHtoD)(r_src.ptr, rb.as_ptr() as *const _, rb.len()), 0);
            if !fb.is_empty() {
                assert_eq!((ctx1.api.cuMemcpyHtoD)(f_src.ptr, fb.as_ptr() as *const _, fb.len()), 0);
            }
        }
        ctx0.bind().unwrap();
        r_dst.zero().unwrap();
        f_dst.zero().unwrap();
        let (re, fe) = ((m * ch) as u32, (fm * feat_w) as u32);
        let blocks = (re + fe).div_ceil(256 * 4);
        ctx1.bind().unwrap();
        unsafe {
            prog1.launch("hop_pack_f32", (blocks, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(r_src.ptr), Arg::U32(re), Arg::Ptr(f_src.ptr), Arg::U32(fe), Arg::Ptr(map_src),
            ]).unwrap();
        }
        ev1.record(None).unwrap();
        unsafe { (ctx1.api.cuStreamQuery)(std::ptr::null_mut()) };
        ctx0.bind().unwrap();
        unsafe {
            assert_eq!((ctx0.api.cuStreamWaitEvent)(std::ptr::null_mut(), ev1.raw(), 0), 0);
            prog0.launch("hop_unpack_f32", (blocks, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(map_dst), Arg::Ptr(r_dst.ptr), Arg::U32(re),
                Arg::Ptr(f_dst.ptr), Arg::U32(fe), Arg::U32(feat_w as u32), Arg::U32(feat_stride as u32),
            ]).unwrap();
        }
        ctx0.synchronize().unwrap();
        let mut r_out = vec![0u8; m * ch * 4];
        let mut f_out = vec![0u8; max_m * feat_stride * 4];
        r_dst.download(&mut r_out).unwrap();
        f_dst.download(&mut f_out).unwrap();
        let word = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        for i in 0..m * ch {
            assert_eq!(word(&r_out, i), r_bits[i], "m={m}: residual word {i}");
        }
        for row in 0..max_m {
            for col in 0..feat_stride {
                let want = if row < fm && col < feat_w { f_bits[row * feat_w + col] } else { 0 };
                assert_eq!(word(&f_out, row * feat_stride + col), want, "m={m}, fm={fm}: feature ({row}, {col})");
            }
        }
        eprintln!("hop ring f32: m={m} rows, {fm} feature rows: bit-exact");
    }
}
