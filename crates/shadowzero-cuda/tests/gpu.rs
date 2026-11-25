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

/// Fast-mode FP32 router kernels (`route_topk_rows_f32`, `route_plan_res_small_f32`) match the exact FP64 kernels'
/// top-k expert selection and group tables (`max weight diff < 1e-5`) and report latency speedup, plus DFlash norm
/// / attention sanity against scalar reference.
#[test]
fn route_f32_and_dflash_parity_and_speedup() {
    let Ok(ctx) = Context::new(0) else { return eprintln!("SKIPPED: no CUDA device") };
    if nvrtc::version().is_err() {
        return eprintln!("SKIPPED: no NVRTC");
    }
    let f = file("forward.cu").unwrap();
    let prog = Program::load(&ctx, f).expect("compile forward.cu");
    let (ne, k) = (512usize, 10usize);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut nxt = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // 1. route_topk_rows vs route_topk_rows_f32 across decode, verify, and prefill sizes (m = 1..2048)
    let max_m = 2048usize;
    let dlog = ctx.alloc(max_m * ne * 4).unwrap();
    let mut tidx_64 = ctx.alloc(max_m * k * 4).unwrap();
    let mut tidx_32 = ctx.alloc(max_m * k * 4).unwrap();
    let mut w_64 = ctx.alloc(max_m * k * 4).unwrap();
    let mut w_32 = ctx.alloc(max_m * k * 4).unwrap();
    let mut cnt_64 = ctx.alloc(ne * 4).unwrap();
    let mut cnt_32 = ctx.alloc(ne * 4).unwrap();
    for &m in &[1usize, 4, 8, 64, 512, 2048] {
        let logits: Vec<f32> = (0..m * ne)
            .map(|i| {
                let r = ((nxt() % 1000) as f32) * 0.01f32;
                if i % 53 == 0 { r + 6.0 } else if i % 97 == 1 { -1.0e30 } else { r }
            })
            .collect();
        dlog.upload(&logits.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        for b in [&mut cnt_64, &mut cnt_32, &mut tidx_64, &mut tidx_32, &mut w_64, &mut w_32] {
            b.zero().unwrap();
        }
        let grid = (m.div_ceil(8) as u32, 1, 1);
        unsafe {
            prog.launch("route_topk_rows", grid, (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(tidx_64.ptr), Arg::Ptr(w_64.ptr), Arg::Ptr(cnt_64.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32),
            ]).unwrap();
            prog.launch("route_topk_rows_f32", grid, (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(tidx_32.ptr), Arg::Ptr(w_32.ptr), Arg::Ptr(cnt_32.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        let to_u32 = |buf: &shadowzero_cuda::driver::DeviceBuffer<'_>, n: usize| {
            let mut b = vec![0u8; n * 4];
            buf.download(&mut b).unwrap();
            b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<u32>>()
        };
        let to_f32 = |buf: &shadowzero_cuda::driver::DeviceBuffer<'_>, n: usize| {
            let mut b = vec![0u8; n * 4];
            buf.download(&mut b).unwrap();
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>()
        };
        assert_eq!(to_u32(&tidx_32, m * k), to_u32(&tidx_64, m * k), "m={m}: tidx mismatch");
        assert_eq!(to_u32(&cnt_32, ne), to_u32(&cnt_64, ne), "m={m}: cnt mismatch");
        let w64 = to_f32(&w_64, m * k);
        let w32 = to_f32(&w_32, m * k);
        let max_w_diff = w64.iter().zip(&w32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_w_diff < 1e-5, "m={m}: weight max diff {max_w_diff} >= 1e-5");
    }

    // Time route_topk_rows vs route_topk_rows_f32 at prefill chunk m = 2048
    let (e0, e1) = (ctx.event().unwrap(), ctx.event().unwrap());
    let g2048 = (2048u32.div_ceil(8), 1, 1);
    for _ in 0..10 {
        unsafe {
            prog.launch("route_topk_rows", g2048, (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(tidx_64.ptr), Arg::Ptr(w_64.ptr), Arg::Ptr(cnt_64.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(2048),
            ]).unwrap();
            prog.launch("route_topk_rows_f32", g2048, (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(tidx_32.ptr), Arg::Ptr(w_32.ptr), Arg::Ptr(cnt_32.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(2048),
            ]).unwrap();
        }
    }
    ctx.synchronize().unwrap();
    e0.record(None).unwrap();
    for _ in 0..100 {
        unsafe {
            prog.launch("route_topk_rows", g2048, (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(tidx_64.ptr), Arg::Ptr(w_64.ptr), Arg::Ptr(cnt_64.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(2048),
            ]).unwrap();
        }
    }
    e1.record(None).unwrap();
    e1.synchronize().unwrap();
    let t_f64_us = e1.since(&e0).unwrap() as f64 * 1e3 / 100.0;
    e0.record(None).unwrap();
    for _ in 0..100 {
        unsafe {
            prog.launch("route_topk_rows_f32", g2048, (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(tidx_32.ptr), Arg::Ptr(w_32.ptr), Arg::Ptr(cnt_32.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(2048),
            ]).unwrap();
        }
    }
    e1.record(None).unwrap();
    e1.synchronize().unwrap();
    let t_f32_us = e1.since(&e0).unwrap() as f64 * 1e3 / 100.0;
    eprintln!("route_topk_rows m=2048 ({}): fp64 {t_f64_us:.1} us -> f32 {t_f32_us:.1} us ({:.2}x)", ctx.name, t_f64_us / t_f32_us.max(0.01));

    // 2. route_plan_res_small vs route_plan_res_small_f32 across m = 1..=8
    let max_res_m = 8usize;
    let deaddr = ctx.alloc(3 * ne * 8).unwrap();
    let ea: Vec<u8> = (0..3 * ne).flat_map(|i| (0x1000_0000u64 + (i as u64) * 4096).to_le_bytes()).collect();
    deaddr.upload(&ea).unwrap();
    let max_g = max_res_m * k;
    let rec_bytes = 4 * (1 + 2 * 8);
    let r0_max = (3 * max_g * 8) as u32;
    let w_off_max = r0_max + (3 * max_g * rec_bytes) as u32;
    let base_bytes = w_off_max as usize + max_res_m * (k + 1) * 4;
    let mut db_64 = ctx.alloc(base_bytes).unwrap();
    let mut db_32 = ctx.alloc(base_bytes).unwrap();
    for m in 1..=max_res_m {
        let gm = m * k;
        let a0 = 0u32;
        let r0 = (3 * gm * 8) as u32;
        let w_off = r0 + (3 * gm * rec_bytes) as u32;
        let counts_off = w_off + (m * k * 4) as u32;
        let cur_bytes = counts_off as usize + m * 4;
        db_64.zero().unwrap();
        db_32.zero().unwrap();
        unsafe {
            prog.launch("route_plan_res_small", (1, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(deaddr.ptr), Arg::Ptr(db_64.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32(gm as u32),
                Arg::U32((max_res_m * k) as u32), Arg::U32(a0), Arg::U32(r0), Arg::U32(w_off), Arg::U32(counts_off),
            ]).unwrap();
            prog.launch("route_plan_res_small_f32", (1, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(deaddr.ptr), Arg::Ptr(db_32.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32(gm as u32),
                Arg::U32((max_res_m * k) as u32), Arg::U32(a0), Arg::U32(r0), Arg::U32(w_off), Arg::U32(counts_off),
            ]).unwrap();
        }
        ctx.synchronize().unwrap();
        let (mut b64, mut b32) = (vec![0u8; cur_bytes], vec![0u8; cur_bytes]);
        db_64.download(&mut b64).unwrap();
        db_32.download(&mut b32).unwrap();
        assert_eq!(b32[..w_off as usize], b64[..w_off as usize], "res_small m={m}: addr/rec mismatch");
        assert_eq!(b32[counts_off as usize..cur_bytes], b64[counts_off as usize..cur_bytes], "res_small m={m}: counts mismatch");
        for i in 0..m * k {
            let off = w_off as usize + i * 4;
            let f64v = f32::from_le_bytes(b64[off..off + 4].try_into().unwrap());
            let f32v = f32::from_le_bytes(b32[off..off + 4].try_into().unwrap());
            assert!((f64v - f32v).abs() < 1e-5, "res_small m={m} i={i}: {f64v} vs {f32v}");
        }
    }

    // Time route_plan_res_small vs route_plan_res_small_f32 at m = 4
    let m = 4usize;
    let gm = m * k;
    let (a0, r0) = (0u32, (3 * gm * 8) as u32);
    let w_off = r0 + (3 * gm * rec_bytes) as u32;
    let counts_off = w_off + (m * k * 4) as u32;
    e0.record(None).unwrap();
    for _ in 0..200 {
        unsafe {
            prog.launch("route_plan_res_small", (1, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(deaddr.ptr), Arg::Ptr(db_64.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32(gm as u32),
                Arg::U32((max_res_m * k) as u32), Arg::U32(a0), Arg::U32(r0), Arg::U32(w_off), Arg::U32(counts_off),
            ]).unwrap();
        }
    }
    e1.record(None).unwrap();
    e1.synchronize().unwrap();
    let rs_f64_us = e1.since(&e0).unwrap() as f64 * 1e3 / 200.0;
    e0.record(None).unwrap();
    for _ in 0..200 {
        unsafe {
            prog.launch("route_plan_res_small_f32", (1, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(dlog.ptr), Arg::Ptr(deaddr.ptr), Arg::Ptr(db_32.ptr),
                Arg::U32(ne as u32), Arg::U32(k as u32), Arg::U32(m as u32), Arg::U32(gm as u32),
                Arg::U32((max_res_m * k) as u32), Arg::U32(a0), Arg::U32(r0), Arg::U32(w_off), Arg::U32(counts_off),
            ]).unwrap();
        }
    }
    e1.record(None).unwrap();
    e1.synchronize().unwrap();
    let rs_f32_us = e1.since(&e0).unwrap() as f64 * 1e3 / 200.0;
    eprintln!("route_plan_res_small m=4 ({}): fp64 {rs_f64_us:.1} us -> f32 {rs_f32_us:.1} us ({:.2}x)", ctx.name, rs_f64_us / rs_f32_us.max(0.01));

    // 3. DFlash rmsnorm / add_rmsnorm / df_attention scalar parity check
    let (h, eps, rows, win, ring) = (2560usize, 1e-6f32, 4usize, 16usize, 64usize);
    let x_vec: Vec<f32> = (0..rows * h).map(|i| ((i % 73) as f32 - 36.0) * 0.05).collect();
    let d_vec: Vec<f32> = (0..rows * h).map(|i| ((i % 41) as f32 - 20.0) * 0.03).collect();
    let w_bf16: Vec<u16> = (0..h).map(|i| 0x3f80u16.wrapping_add(((i % 7) as u16) << 4)).collect();
    let dx = ctx.alloc(rows * h * 4).unwrap();
    let dr = ctx.alloc(rows * h * 4).unwrap();
    let dd = ctx.alloc(rows * h * 4).unwrap();
    let dw = ctx.alloc(h * 2).unwrap();
    let dy = ctx.alloc(rows * h * 4).unwrap();
    dx.upload(&x_vec.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    dr.upload(&x_vec.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    dd.upload(&d_vec.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    dw.upload(&w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    unsafe {
        prog.launch("df_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(dx.ptr), Arg::Ptr(dw.ptr), Arg::Ptr(dy.ptr), Arg::U32(h as u32), Arg::F32(eps),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    let mut yb = vec![0u8; rows * h * 4];
    dy.download(&mut yb).unwrap();
    let y_out: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for r in 0..rows {
        let xr = &x_vec[r * h..(r + 1) * h];
        let ss: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let sc = 1.0 / (ss / h as f64 + eps as f64).sqrt();
        for c in 0..h {
            let wf = f32::from_bits((w_bf16[c] as u32) << 16);
            let want = (xr[c] as f64 * sc) as f32 * wf;
            let diff = (y_out[r * h + c] - want).abs();
            assert!(diff < 1e-4, "df_rmsnorm r={r} c={c}: diff {diff}");
        }
    }
    unsafe {
        prog.launch("df_add_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(dr.ptr), Arg::Ptr(dd.ptr), Arg::Ptr(dw.ptr), Arg::Ptr(dy.ptr), Arg::U32(h as u32), Arg::F32(eps),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    dy.download(&mut yb).unwrap();
    let y_add: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for r in 0..rows {
        let mut ss = 0.0f64;
        for c in 0..h {
            let v = (x_vec[r * h + c] + d_vec[r * h + c]) as f64;
            ss += v * v;
        }
        let sc = 1.0 / (ss / h as f64 + eps as f64).sqrt();
        for c in 0..h {
            let wf = f32::from_bits((w_bf16[c] as u32) << 16);
            let want = ((x_vec[r * h + c] + d_vec[r * h + c]) as f64 * sc) as f32 * wf;
            let diff = (y_add[r * h + c] - want).abs();
            assert!(diff < 1e-4, "df_add_rmsnorm r={r} c={c}: diff {diff}");
        }
    }

    // df_attention scalar parity
    let (n_ctx, qd, kvd, hd, heads, kvh_count) = (12usize, 4096usize, 1024usize, 128usize, 32usize, 8usize);
    let q_vec: Vec<f32> = (0..rows * qd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let k_ring: Vec<f32> = (0..ring * kvd).map(|i| ((i % 31) as f32 - 15.0) * 0.04).collect();
    let v_ring: Vec<f32> = (0..ring * kvd).map(|i| ((i % 37) as f32 - 18.0) * 0.03).collect();
    let dq = ctx.alloc(rows * qd * 4).unwrap();
    let dkc = ctx.alloc(ring * kvd * 4).unwrap();
    let dvc = ctx.alloc(ring * kvd * 4).unwrap();
    let mut dao = ctx.alloc(rows * qd * 4).unwrap();
    dq.upload(&q_vec.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    dkc.upload(&k_ring.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    dvc.upload(&v_ring.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    dao.zero().unwrap();
    let scale = (hd as f32).powf(-0.5);
    unsafe {
        prog.launch("df_attention", (heads as u32, rows as u32, 1), (128, 1, 1), ((win + rows) * 4) as u32, None, &[
            Arg::Ptr(dq.ptr), Arg::Ptr(dkc.ptr), Arg::Ptr(dvc.ptr), Arg::Ptr(dao.ptr),
            Arg::U32(n_ctx as u32), Arg::U32(rows as u32), Arg::U32(win as u32), Arg::U32(ring as u32), Arg::F32(scale), Arg::U32(0),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();
    let mut aob = vec![0u8; rows * qd * 4];
    dao.download(&mut aob).unwrap();
    let ao: Vec<f32> = aob.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for t in 0..rows {
        let qpos = n_ctx + t;
        let lo = (qpos + 1).saturating_sub(win);
        let len = (n_ctx + rows - 1) - lo + 1;
        for h_i in 0..heads {
            let kvh = h_i / (heads / kvh_count);
            let mut sc = vec![0.0f64; len];
            for j in 0..len {
                let mut dot = 0.0f64;
                for d_i in 0..hd {
                    dot += q_vec[t * qd + h_i * hd + d_i] as f64 * k_ring[((lo + j) % ring) * kvd + kvh * hd + d_i] as f64;
                }
                sc[j] = dot * scale as f64;
            }
            let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = sc.iter().map(|&v| (v - mx).exp()).collect();
            let sm: f64 = ex.iter().sum();
            for d_i in 0..hd {
                let mut acc = 0.0f64;
                for j in 0..len {
                    acc += ex[j] * v_ring[((lo + j) % ring) * kvd + kvh * hd + d_i] as f64;
                }
                let want = (acc / sm) as f32;
                let diff = (ao[t * qd + h_i * hd + d_i] - want).abs();
                assert!(diff < 1e-4, "df_attention t={t} h={h_i} d={d_i}: diff {diff}");
            }
        }
    }
}

#[test]
fn delta_replay_fast_matches_delta_batch_and_speeds_up() {
    let Some(ctx) = context() else { return };
    let prog = Program::load(&ctx, file("forward.cu").unwrap()).expect("forward.cu");

    let (kh, vh, d, conv_k, m) = (16usize, 48usize, 128usize, 4usize, 3usize);
    let (kd, vd) = (kh * d, vh * d);
    let chd = 2 * kd + vd; // 10_240
    let eps = 1e-6f32;
    let q_div = (d as f32).sqrt();
    let to_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let to_f32 = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();

    let conv0: Vec<f32> = (0..(conv_k - 1) * chd).map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03).collect();
    let s0: Vec<f32> = (0..vh * d * d).map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) * 0.015).collect();
    let qkv: Vec<f32> = (0..m * chd).map(|i| (((i * 13 + 5) % 47) as f32 - 23.0) * 0.04).collect();
    let w_conv: Vec<f32> = (0..chd * conv_k).map(|i| (((i * 19 + 11) % 37) as f32 - 18.0) * 0.025).collect();
    let beta: Vec<f32> = (0..m * vh).map(|i| (((i * 7 + 2) % 23) as f32 - 11.0) * 0.1).collect();
    let alpha: Vec<f32> = (0..m * vh).map(|i| (((i * 11 + 1) % 29) as f32 - 14.0) * 0.08).collect();
    let ssm_a: Vec<f32> = (0..vh).map(|i| -0.2 - (i as f32 / vh as f32) * 1.3).collect();
    let dt_bias: Vec<f32> = (0..vh).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let w_norm: Vec<f32> = (0..d).map(|i| 0.8 + ((i % 17) as f32) * 0.03).collect();
    let z: Vec<f32> = (0..m * vd).map(|i| (((i * 23 + 9) % 43) as f32 - 21.0) * 0.04).collect();

    let d_qkv = ctx.alloc(m * chd * 4).unwrap();
    let d_w_conv = ctx.alloc(chd * conv_k * 4).unwrap();
    let d_beta = ctx.alloc(m * vh * 4).unwrap();
    let d_alpha = ctx.alloc(m * vh * 4).unwrap();
    let d_ssm_a = ctx.alloc(vh * 4).unwrap();
    let d_dt_bias = ctx.alloc(vh * 4).unwrap();
    let d_w_norm = ctx.alloc(d * 4).unwrap();
    let d_z = ctx.alloc(m * vd * 4).unwrap();
    d_qkv.upload(&to_bytes(&qkv)).unwrap();
    d_w_conv.upload(&to_bytes(&w_conv)).unwrap();
    d_beta.upload(&to_bytes(&beta)).unwrap();
    d_alpha.upload(&to_bytes(&alpha)).unwrap();
    d_ssm_a.upload(&to_bytes(&ssm_a)).unwrap();
    d_dt_bias.upload(&to_bytes(&dt_bias)).unwrap();
    d_w_norm.upload(&to_bytes(&w_norm)).unwrap();
    d_z.upload(&to_bytes(&z)).unwrap();

    // Path A: Reference FP64 token-by-token delta_mid loop
    let d_conv_ref = ctx.alloc((conv_k - 1) * chd * 4).unwrap();
    let d_s_ref = ctx.alloc(vh * d * d * 4).unwrap();
    let d_x_ref = ctx.alloc(chd * 4).unwrap();
    let d_o_ref = ctx.alloc(m * vd * 4).unwrap();
    d_conv_ref.upload(&to_bytes(&conv0)).unwrap();
    d_s_ref.upload(&to_bytes(&s0)).unwrap();
    for j in 0..m {
        let qkv_j = d_qkv.ptr + (j * chd * 4) as u64;
        let b_j = d_beta.ptr + (j * vh * 4) as u64;
        let a_j = d_alpha.ptr + (j * vh * 4) as u64;
        let z_j = d_z.ptr + (j * vd * 4) as u64;
        let o_j = d_o_ref.ptr + (j * vd * 4) as u64;
        unsafe {
            prog.launch("conv_silu_step", (chd.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, None, &[
                Arg::Ptr(qkv_j), Arg::Ptr(d_conv_ref.ptr), Arg::Ptr(d_w_conv.ptr), Arg::Ptr(d_x_ref.ptr),
                Arg::U32(chd as u32), Arg::U32(conv_k as u32),
            ]).unwrap();
            prog.launch("l2norm_qk_heads", ((2 * kh) as u32, 1, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(d_x_ref.ptr), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32(q_div),
            ]).unwrap();
            prog.launch("delta_step", (vh as u32, 1, 1), (d as u32, 1, 1), 0, None, &[
                Arg::Ptr(d_x_ref.ptr), Arg::Ptr(d_x_ref.ptr + (kd * 4) as u64), Arg::Ptr(d_x_ref.ptr + (2 * kd * 4) as u64),
                Arg::Ptr(b_j), Arg::Ptr(a_j), Arg::Ptr(d_ssm_a.ptr), Arg::Ptr(d_dt_bias.ptr),
                Arg::Ptr(d_s_ref.ptr), Arg::Ptr(o_j), Arg::U32(kh as u32), Arg::U32(d as u32),
            ]).unwrap();
            prog.launch("gated_rmsnorm_heads", (vh as u32, 1, 1), (128, 1, 1), 0, None, &[
                Arg::Ptr(o_j), Arg::Ptr(d_w_norm.ptr), Arg::Ptr(z_j), Arg::U32(d as u32), Arg::F32(eps),
            ]).unwrap();
        }
    }

    // Path B: delta_batch fast path
    let d_conv_bat = ctx.alloc((conv_k - 1) * chd * 4).unwrap();
    let d_s_bat = ctx.alloc(vh * d * d * 4).unwrap();
    let d_x_bat = ctx.alloc(m * chd * 4).unwrap();
    let d_o_bat = ctx.alloc(m * vd * 4).unwrap();
    d_conv_bat.upload(&to_bytes(&conv0)).unwrap();
    d_s_bat.upload(&to_bytes(&s0)).unwrap();
    unsafe {
        prog.launch("conv_silu_steps_f", (chd.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_qkv.ptr), Arg::Ptr(d_conv_bat.ptr), Arg::Ptr(d_w_conv.ptr), Arg::Ptr(d_x_bat.ptr),
            Arg::U32(chd as u32), Arg::U32(conv_k as u32), Arg::U32(m as u32),
        ]).unwrap();
        prog.launch("l2norm_qk_rows_f", ((2 * kh) as u32, m as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_x_bat.ptr), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32(q_div), Arg::U32(chd as u32),
        ]).unwrap();
        prog.launch("delta_steps128_kh2", ((kh * 8) as u32, 1, 1), (64, 1, 1), 0, None, &[
            Arg::Ptr(d_x_bat.ptr), Arg::Ptr(d_x_bat.ptr + (kd * 4) as u64), Arg::Ptr(d_x_bat.ptr + (2 * kd * 4) as u64),
            Arg::U32(chd as u32), Arg::Ptr(d_beta.ptr), Arg::Ptr(d_alpha.ptr), Arg::U32(vh as u32),
            Arg::Ptr(d_ssm_a.ptr), Arg::Ptr(d_dt_bias.ptr), Arg::Ptr(d_s_bat.ptr), Arg::Ptr(d_o_bat.ptr),
            Arg::U32(vd as u32), Arg::U32(kh as u32), Arg::U32(m as u32),
        ]).unwrap();
        prog.launch("gated_rmsnorm_rows_wf", (vh.div_ceil(4) as u32, m as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_o_bat.ptr), Arg::Ptr(d_w_norm.ptr), Arg::Ptr(d_z.ptr),
            Arg::U32(d as u32), Arg::F32(eps), Arg::U32(vd as u32), Arg::U32(vh as u32),
        ]).unwrap();
    }

    // Path C: State-only fast replay (Q channels skipped cleanly)
    let d_conv_rep = ctx.alloc((conv_k - 1) * chd * 4).unwrap();
    let d_s_rep = ctx.alloc(vh * d * d * 4).unwrap();
    let d_x_rep = ctx.alloc(m * chd * 4).unwrap();
    d_conv_rep.upload(&to_bytes(&conv0)).unwrap();
    d_s_rep.upload(&to_bytes(&s0)).unwrap();
    d_x_rep.upload(&to_bytes(&vec![-999.0f32; m * chd])).unwrap();
    unsafe {
        prog.launch("conv_silu_steps_kv_f", (chd.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, None, &[
            Arg::Ptr(d_qkv.ptr), Arg::Ptr(d_conv_rep.ptr), Arg::Ptr(d_w_conv.ptr), Arg::Ptr(d_x_rep.ptr),
            Arg::U32(chd as u32), Arg::U32(kd as u32), Arg::U32(conv_k as u32), Arg::U32(m as u32),
        ]).unwrap();
        prog.launch("l2norm_qk_rows_f", (kh as u32, m as u32, 1), (128, 1, 1), 0, None, &[
            Arg::Ptr(d_x_rep.ptr + (kd * 4) as u64), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32(1.0), Arg::U32(chd as u32),
        ]).unwrap();
        prog.launch("delta_replay128_kh2", ((kh * 8) as u32, 1, 1), (64, 1, 1), 0, None, &[
            Arg::Ptr(d_x_rep.ptr + (kd * 4) as u64), Arg::Ptr(d_x_rep.ptr + (2 * kd * 4) as u64),
            Arg::U32(chd as u32), Arg::Ptr(d_beta.ptr), Arg::Ptr(d_alpha.ptr), Arg::U32(vh as u32),
            Arg::Ptr(d_ssm_a.ptr), Arg::Ptr(d_dt_bias.ptr), Arg::Ptr(d_s_rep.ptr),
            Arg::U32(kh as u32), Arg::U32(m as u32),
        ]).unwrap();
    }
    ctx.synchronize().unwrap();

    let mut conv_ref_b = vec![0u8; (conv_k - 1) * chd * 4];
    let mut conv_bat_b = vec![0u8; (conv_k - 1) * chd * 4];
    let mut conv_rep_b = vec![0u8; (conv_k - 1) * chd * 4];
    let mut s_ref_b = vec![0u8; vh * d * d * 4];
    let mut s_bat_b = vec![0u8; vh * d * d * 4];
    let mut s_rep_b = vec![0u8; vh * d * d * 4];
    let mut o_ref_b = vec![0u8; m * vd * 4];
    let mut o_bat_b = vec![0u8; m * vd * 4];
    let mut x_rep_b = vec![0u8; m * chd * 4];
    d_conv_ref.download(&mut conv_ref_b).unwrap();
    d_conv_bat.download(&mut conv_bat_b).unwrap();
    d_conv_rep.download(&mut conv_rep_b).unwrap();
    d_s_ref.download(&mut s_ref_b).unwrap();
    d_s_bat.download(&mut s_bat_b).unwrap();
    d_s_rep.download(&mut s_rep_b).unwrap();
    d_o_ref.download(&mut o_ref_b).unwrap();
    d_o_bat.download(&mut o_bat_b).unwrap();
    d_x_rep.download(&mut x_rep_b).unwrap();

    let (conv_ref, conv_bat, conv_rep) = (to_f32(&conv_ref_b), to_f32(&conv_bat_b), to_f32(&conv_rep_b));
    let (s_ref, s_bat, s_rep) = (to_f32(&s_ref_b), to_f32(&s_bat_b), to_f32(&s_rep_b));
    let (o_ref, o_bat) = (to_f32(&o_ref_b), to_f32(&o_bat_b));
    let x_rep = to_f32(&x_rep_b);

    for t in 0..m {
        for i in 0..kd {
            assert_eq!(x_rep[t * chd + i], -999.0f32, "Q channel t={t} i={i} was modified");
        }
    }
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let diff_conv_bat = max_abs(&conv_rep, &conv_bat);
    let diff_conv_ref = max_abs(&conv_rep, &conv_ref);
    let diff_s_bat = max_abs(&s_rep, &s_bat);
    let diff_s_ref = max_abs(&s_rep, &s_ref);
    let diff_o_ref = max_abs(&o_bat, &o_ref);
    assert_eq!(diff_conv_bat, 0.0, "conv_rep vs conv_bat max diff {diff_conv_bat}");
    assert_eq!(diff_conv_ref, 0.0, "conv_rep vs conv_ref max diff {diff_conv_ref}");
    assert_eq!(diff_s_bat, 0.0, "s_rep vs s_bat max diff {diff_s_bat}");
    assert!(diff_s_ref < 1e-4, "s_rep vs fp64 ref max diff {diff_s_ref}");
    assert!(diff_o_ref < 1e-4, "o_bat vs fp64 ref max diff {diff_o_ref}");

    // 24-layer replay benchmark (m = 3): old eager 288 launches vs batched 72-launch CUDA graph
    let layers = 24usize;
    let convs: Vec<_> = (0..layers).map(|_| {
        let buf = ctx.alloc((conv_k - 1) * chd * 4).unwrap();
        buf.upload(&to_bytes(&conv0)).unwrap();
        buf
    }).collect();
    let states: Vec<_> = (0..layers).map(|_| {
        let buf = ctx.alloc(vh * d * d * 4).unwrap();
        buf.upload(&to_bytes(&s0)).unwrap();
        buf
    }).collect();

    let run_eager_24 = || {
        for l in 0..layers {
            for j in 0..m {
                let qkv_j = d_qkv.ptr + (j * chd * 4) as u64;
                let b_j = d_beta.ptr + (j * vh * 4) as u64;
                let a_j = d_alpha.ptr + (j * vh * 4) as u64;
                let z_j = d_z.ptr + (j * vd * 4) as u64;
                let o_j = d_o_ref.ptr;
                unsafe {
                    prog.launch("conv_silu_step", (chd.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, None, &[
                        Arg::Ptr(qkv_j), Arg::Ptr(convs[l].ptr), Arg::Ptr(d_w_conv.ptr), Arg::Ptr(d_x_ref.ptr),
                        Arg::U32(chd as u32), Arg::U32(conv_k as u32),
                    ]).unwrap();
                    prog.launch("l2norm_qk_heads", ((2 * kh) as u32, 1, 1), (128, 1, 1), 0, None, &[
                        Arg::Ptr(d_x_ref.ptr), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32(q_div),
                    ]).unwrap();
                    prog.launch("delta_step", (vh as u32, 1, 1), (d as u32, 1, 1), 0, None, &[
                        Arg::Ptr(d_x_ref.ptr), Arg::Ptr(d_x_ref.ptr + (kd * 4) as u64), Arg::Ptr(d_x_ref.ptr + (2 * kd * 4) as u64),
                        Arg::Ptr(b_j), Arg::Ptr(a_j), Arg::Ptr(d_ssm_a.ptr), Arg::Ptr(d_dt_bias.ptr),
                        Arg::Ptr(states[l].ptr), Arg::Ptr(o_j), Arg::U32(kh as u32), Arg::U32(d as u32),
                    ]).unwrap();
                    prog.launch("gated_rmsnorm_heads", (vh as u32, 1, 1), (128, 1, 1), 0, None, &[
                        Arg::Ptr(o_j), Arg::Ptr(d_w_norm.ptr), Arg::Ptr(z_j), Arg::U32(d as u32), Arg::F32(eps),
                    ]).unwrap();
                }
            }
        }
    };

    let gstream = ctx.blocking_stream().unwrap();
    gstream.begin_capture().unwrap();
    for l in 0..layers {
        unsafe {
            prog.launch("conv_silu_steps_kv_f", (chd.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, Some(&gstream), &[
                Arg::Ptr(d_qkv.ptr), Arg::Ptr(convs[l].ptr), Arg::Ptr(d_w_conv.ptr), Arg::Ptr(d_x_rep.ptr),
                Arg::U32(chd as u32), Arg::U32(kd as u32), Arg::U32(conv_k as u32), Arg::U32(m as u32),
            ]).unwrap();
            prog.launch("l2norm_qk_rows_f", (kh as u32, m as u32, 1), (128, 1, 1), 0, Some(&gstream), &[
                Arg::Ptr(d_x_rep.ptr + (kd * 4) as u64), Arg::U32(kh as u32), Arg::U32(d as u32), Arg::F32(1.0), Arg::U32(chd as u32),
            ]).unwrap();
            prog.launch("delta_replay128_kh2", ((kh * 8) as u32, 1, 1), (64, 1, 1), 0, Some(&gstream), &[
                Arg::Ptr(d_x_rep.ptr + (kd * 4) as u64), Arg::Ptr(d_x_rep.ptr + (2 * kd * 4) as u64),
                Arg::U32(chd as u32), Arg::Ptr(d_beta.ptr), Arg::Ptr(d_alpha.ptr), Arg::U32(vh as u32),
                Arg::Ptr(d_ssm_a.ptr), Arg::Ptr(d_dt_bias.ptr), Arg::Ptr(states[l].ptr),
                Arg::U32(kh as u32), Arg::U32(m as u32),
            ]).unwrap();
        }
    }
    let replay_graph = gstream.end_capture().unwrap();

    for _ in 0..5 {
        run_eager_24();
    }
    ctx.synchronize().unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..50 {
        run_eager_24();
    }
    ctx.synchronize().unwrap();
    let eager_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

    for _ in 0..5 {
        replay_graph.launch(&gstream).unwrap();
    }
    ctx.synchronize().unwrap();
    let t1 = std::time::Instant::now();
    for _ in 0..50 {
        replay_graph.launch(&gstream).unwrap();
    }
    ctx.synchronize().unwrap();
    let fast_us = t1.elapsed().as_secs_f64() * 1e6 / 50.0;
    let speedup = eager_us / fast_us;
    eprintln!(
        "delta_replay_fast_matches_delta_batch_and_speeds_up (24L, m={m}): diff_s_bat={diff_s_bat:.1e} diff_s_ref={diff_s_ref:.2e} diff_o_ref={diff_o_ref:.2e} | eager_288={eager_us:.1} us vs graphed_fast_72={fast_us:.1} us ({speedup:.2}x)"
    );
    assert!(fast_us < eager_us, "expected fast graphed replay ({fast_us:.1} us) < eager ({eager_us:.1} us)");
}
