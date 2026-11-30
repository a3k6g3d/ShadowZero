//! Windows GPU VRAM & host RAM per-process inspector and safe app closer (inspired by `enwove/flyx`).

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct GpuDeviceSummary {
    pub index: u32,
    pub name: String,
    pub mem_total: u64,
    pub mem_used: u64,
    pub mem_free: u64,
}

#[derive(Debug, Clone)]
pub struct AppEntry {
    pub id: String,
    pub name: String,
    pub process_name: String,
    pub vram_bytes: u64,
    pub local_bytes: u64,
    pub ram_bytes: u64,
    pub bytes: u64,
    pub processes: usize,
    pub pids: Vec<u32>,
    pub closable: bool,
    pub reason: &'static str,
}

#[derive(Debug, Clone)]
pub struct AppSnapshot {
    pub supported: bool,
    pub kind: &'static str,
    pub gpus: Vec<GpuDeviceSummary>,
    pub mem_total: u64,
    pub mem_used: u64,
    pub mem_free: u64,
    pub own_bytes: u64,
    pub system_bytes: u64,
    pub others_bytes: u64,
    pub apps: Vec<AppEntry>,
}

/// Parses a PID from a Windows PDH GPU Process Memory instance string (`pid_12345_luid_0x...`).
pub fn parse_pdh_gpu_instance_pid(instance: &str) -> Option<u32> {
    let rest = instance.strip_prefix("pid_")?;
    let digits = rest.split('_').next()?;
    digits.parse::<u32>().ok().filter(|&p| p > 0)
}

/// True for OS compositor, kernel/driver helpers, and shell processes that must never be closed automatically.
pub fn is_system_gpu_process(proc_name: &str, exe_path: &str) -> bool {
    let base = proc_name.trim().to_ascii_lowercase();
    let base = base.strip_suffix(".exe").unwrap_or(&base);
    if matches!(
        base,
        "system"
            | "registry"
            | "smss"
            | "csrss"
            | "wininit"
            | "services"
            | "lsass"
            | "lsaiso"
            | "svchost"
            | "fontdrvhost"
            | "winlogon"
            | "dwm"
            | "sihost"
            | "taskhostw"
            | "explorer"
            | "shellexperiencehost"
            | "startmenuexperiencehost"
            | "searchhost"
            | "searchindexer"
            | "textinputhost"
            | "ctfmon"
            | "audiodg"
            | "runtimebroker"
            | "dllhost"
            | "conhost"
            | "wudfhost"
            | "spoolsv"
            | "nvcontainer"
            | "nvdisplay.container"
            | "nvidia web helper"
            | "applicationframehost"
            | "lockapp"
            | "securityhealthservice"
            | "msmpeng"
            | "memory compression"
    ) {
        return true;
    }
    let lower_path = exe_path.to_ascii_lowercase();
    lower_path.contains("\\windows\\system32\\") && !base.contains("cmd") && !base.contains("powershell")
}

fn friendly_name(proc_name: &str) -> String {
    let base = proc_name.strip_suffix(".exe").or_else(|| proc_name.strip_suffix(".EXE")).unwrap_or(proc_name);
    if base.is_empty() {
        "Unknown".into()
    } else {
        base.to_string()
    }
}

#[derive(Debug, Clone)]
pub struct RawProcInfo {
    pub pid: u32,
    pub proc_name: String,
    pub exe_path: String,
    pub vram_bytes: u64,
    pub local_bytes: u64,
    pub ram_bytes: u64,
}

pub fn group_and_classify_apps(
    procs: &[RawProcInfo],
    self_pid: u32,
    ancestors: &HashSet<u32>,
    kind: &'static str,
) -> (Vec<AppEntry>, u64, u64) {
    #[derive(Default)]
    struct Acc {
        proc_name: String,
        exe_path: String,
        vram_bytes: u64,
        local_bytes: u64,
        ram_bytes: u64,
        pids: Vec<u32>,
        has_self: bool,
        has_ancestor: bool,
        has_system: bool,
    }

    let mut groups: HashMap<String, Acc> = HashMap::new();
    let mut own_bytes = 0u64;
    let mut system_bytes = 0u64;

    for p in procs {
        let primary = if kind == "ram" {
            p.ram_bytes
        } else {
            p.vram_bytes.max(p.local_bytes)
        };
        if primary == 0 && p.pid != self_pid {
            continue;
        }
        let is_self = p.pid == self_pid;
        let is_ancestor = !is_self && ancestors.contains(&p.pid);
        let is_sys = is_system_gpu_process(&p.proc_name, &p.exe_path);
        if is_self {
            own_bytes = own_bytes.saturating_add(primary);
        } else if is_sys {
            system_bytes = system_bytes.saturating_add(primary);
        }

        let key = p
            .proc_name
            .trim()
            .to_ascii_lowercase()
            .trim_end_matches(".exe")
            .to_string();
        let key = if key.is_empty() {
            format!("pid-{}", p.pid)
        } else {
            key
        };
        let entry = groups.entry(key).or_default();
        if entry.proc_name.is_empty() {
            entry.proc_name = p.proc_name.clone();
        }
        if entry.exe_path.is_empty() && !p.exe_path.is_empty() {
            entry.exe_path = p.exe_path.clone();
        }
        entry.vram_bytes = entry.vram_bytes.saturating_add(p.vram_bytes);
        entry.local_bytes = entry.local_bytes.saturating_add(p.local_bytes);
        entry.ram_bytes = entry.ram_bytes.saturating_add(p.ram_bytes);
        entry.pids.push(p.pid);
        entry.has_self |= is_self;
        entry.has_ancestor |= is_ancestor;
        entry.has_system |= is_sys;
    }

    let mut apps: Vec<AppEntry> = groups
        .into_iter()
        .map(|(id, a)| {
            let bytes = if kind == "ram" {
                a.ram_bytes
            } else {
                a.vram_bytes.max(a.local_bytes)
            };
            let (closable, reason) = if a.has_self {
                (false, "self")
            } else if a.has_ancestor {
                (false, "ancestor")
            } else if a.has_system {
                (false, "system")
            } else {
                (true, "")
            };
            let name = friendly_name(&a.proc_name);
            AppEntry {
                id,
                name,
                process_name: a.proc_name,
                vram_bytes: a.vram_bytes,
                local_bytes: a.local_bytes,
                ram_bytes: a.ram_bytes,
                bytes,
                processes: a.pids.len(),
                pids: a.pids,
                closable,
                reason,
            }
        })
        .collect();

    apps.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
    (apps, own_bytes, system_bytes)
}

pub fn snapshot_json(snap: &AppSnapshot) -> Value {
    let gpus: Vec<Value> = snap
        .gpus
        .iter()
        .map(|g| {
            json!({
                "index": g.index,
                "name": g.name,
                "mem_total": g.mem_total,
                "mem_used": g.mem_used,
                "mem_free": g.mem_free,
            })
        })
        .collect();
    let apps: Vec<Value> = snap
        .apps
        .iter()
        .map(|a| {
            json!({
                "id": a.id,
                "name": a.name,
                "process_name": a.process_name,
                "bytes": a.bytes,
                "vram_bytes": a.vram_bytes,
                "local_bytes": a.local_bytes,
                "ram_bytes": a.ram_bytes,
                "processes": a.processes,
                "closable": a.closable,
                "reason": a.reason,
            })
        })
        .collect();
    json!({
        "supported": snap.supported,
        "kind": snap.kind,
        "gpus": gpus,
        "mem_total": snap.mem_total,
        "mem_used": snap.mem_used,
        "mem_free": snap.mem_free,
        "own_bytes": snap.own_bytes,
        "system_bytes": snap.system_bytes,
        "others_bytes": snap.others_bytes,
        "apps": apps,
    })
}

#[cfg(windows)]
mod win_impl {
    use super::*;
    use shadowzero_cuda::dylib::Dylib;
    use std::ffi::c_void;
    use std::path::Path;

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_TERMINATE: u32 = 0x0001;
    const WM_CLOSE: u32 = 0x0010;
    const GW_OWNER: u32 = 4;
    const PDH_FMT_LARGE: u32 = 0x0000_0400;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    pub struct MemoryStatusEx {
        pub length: u32,
        pub load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page_file: u64,
        pub avail_page_file: u64,
        pub total_virtual: u64,
        pub avail_virtual: u64,
        pub avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlProcessInfo {
        pid: u32,
        used_gpu_memory: u64,
        gpu_instance_id: u32,
        compute_instance_id: u32,
    }

    #[repr(C)]
    struct PdhFmtCountervalue {
        c_status: u32,
        _pad: u32,
        large_value: i64,
    }

    #[repr(C)]
    struct PdhFmtCountervalueItemW {
        sz_name: *const u16,
        fmt_value: PdhFmtCountervalue,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcessId() -> u32;
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> isize;
        fn Process32FirstW(snapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> isize;
        fn CloseHandle(h: isize) -> i32;
        fn QueryFullProcessImageNameW(
            h_process: isize,
            flags: u32,
            exe_name: *mut u16,
            size: *mut u32,
        ) -> i32;
        fn K32GetProcessMemoryInfo(
            process: isize,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
        fn TerminateProcess(process: isize, exit_code: u32) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumWindows(lp_enum_func: unsafe extern "system" fn(isize, isize) -> i32, lparam: isize) -> i32;
        fn GetWindowThreadProcessId(hwnd: isize, lpdw_process_id: *mut u32) -> u32;
        fn IsWindowVisible(hwnd: isize) -> i32;
        fn GetWindow(hwnd: isize, u_cmd: u32) -> isize;
        fn PostMessageW(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> i32;
    }

    fn utf16_z_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    unsafe fn utf16_ptr_to_string(p: *const u16) -> String {
        if p.is_null() {
            return String::new();
        }
        let mut n = 0usize;
        while n < 4096 && *p.add(n) != 0 {
            n += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(p, n))
    }

    fn enumerate_pids() -> (HashMap<u32, (u32, String)>, HashSet<u32>, u32) {
        let self_pid = unsafe { GetCurrentProcessId() };
        let mut map = HashMap::new();
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snap != -1 && snap != 0 {
            let mut pe: ProcessEntry32W = unsafe { std::mem::zeroed() };
            pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            if unsafe { Process32FirstW(snap, &mut pe) } != 0 {
                loop {
                    map.insert(
                        pe.th32_process_id,
                        (pe.th32_parent_process_id, utf16_z_to_string(&pe.sz_exe_file)),
                    );
                    if unsafe { Process32NextW(snap, &mut pe) } == 0 {
                        break;
                    }
                }
            }
            unsafe { CloseHandle(snap) };
        }
        let mut ancestors = HashSet::new();
        let mut cur = self_pid;
        for _ in 0..64 {
            let Some(&(ppid, _)) = map.get(&cur) else {
                break;
            };
            if ppid == 0 || ppid == cur || !ancestors.insert(ppid) {
                break;
            }
            cur = ppid;
        }
        (map, ancestors, self_pid)
    }

    fn query_proc_path_and_ram(pid: u32) -> (String, u64) {
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h == 0 {
            return (String::new(), 0);
        }
        let mut path_buf = [0u16; 512];
        let mut sz = path_buf.len() as u32;
        let path = if unsafe { QueryFullProcessImageNameW(h, 0, path_buf.as_mut_ptr(), &mut sz) } != 0 {
            String::from_utf16_lossy(&path_buf[..sz as usize])
        } else {
            String::new()
        };
        let mut pmc: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let ram = if unsafe { K32GetProcessMemoryInfo(h, &mut pmc, pmc.cb) } != 0 {
            pmc.working_set_size as u64
        } else {
            0
        };
        unsafe { CloseHandle(h) };
        (path, ram)
    }

    fn query_pdh_gpu_vram() -> HashMap<u32, (u64, u64)> {
        let mut map: HashMap<u32, (u64, u64)> = HashMap::new();
        let Ok(pdh) = Dylib::open(Path::new("pdh.dll")) else {
            return map;
        };
        let open_q: Option<unsafe extern "system" fn(*const u16, usize, *mut isize) -> i32> =
            pdh.sym("PdhOpenQueryW").map(|p| unsafe { std::mem::transmute(p) });
        let add_c: Option<unsafe extern "system" fn(isize, *const u16, usize, *mut isize) -> i32> =
            pdh.sym("PdhAddEnglishCounterW").map(|p| unsafe { std::mem::transmute(p) });
        let collect: Option<unsafe extern "system" fn(isize) -> i32> =
            pdh.sym("PdhCollectQueryData").map(|p| unsafe { std::mem::transmute(p) });
        let get_arr: Option<
            unsafe extern "system" fn(isize, u32, *mut u32, *mut u32, *mut u8) -> i32,
        > = pdh
            .sym("PdhGetFormattedCounterArrayW")
            .map(|p| unsafe { std::mem::transmute(p) });
        let close_q: Option<unsafe extern "system" fn(isize) -> i32> =
            pdh.sym("PdhCloseQuery").map(|p| unsafe { std::mem::transmute(p) });

        let (Some(open_q), Some(add_c), Some(collect), Some(get_arr), Some(close_q)) =
            (open_q, add_c, collect, get_arr, close_q)
        else {
            return map;
        };

        let mut query = 0isize;
        if unsafe { open_q(std::ptr::null(), 0, &mut query) } != 0 {
            return map;
        }
        let ded_path: Vec<u16> = "\\GPU Process Memory(*)\\Dedicated Usage\0".encode_utf16().collect();
        let loc_path: Vec<u16> = "\\GPU Process Memory(*)\\Local Usage\0".encode_utf16().collect();
        let mut c_ded = 0isize;
        let mut c_loc = 0isize;
        let ok_ded = unsafe { add_c(query, ded_path.as_ptr(), 0, &mut c_ded) } == 0;
        let ok_loc = unsafe { add_c(query, loc_path.as_ptr(), 0, &mut c_loc) } == 0;
        if (ok_ded || ok_loc) && unsafe { collect(query) } == 0 {
            let mut sample_counter = |counter: isize, is_ded: bool| {
                let mut buf_size = 0u32;
                let mut item_count = 0u32;
                let _ = unsafe {
                    get_arr(counter, PDH_FMT_LARGE, &mut buf_size, &mut item_count, std::ptr::null_mut())
                };
                if buf_size == 0 {
                    return;
                }
                let mut buf = vec![0u8; buf_size as usize];
                if unsafe {
                    get_arr(counter, PDH_FMT_LARGE, &mut buf_size, &mut item_count, buf.as_mut_ptr())
                } != 0
                {
                    return;
                }
                let items = unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr() as *const PdhFmtCountervalueItemW,
                        item_count as usize,
                    )
                };
                for item in items {
                    if item.fmt_value.c_status > 1 || item.fmt_value.large_value < 0 {
                        continue;
                    }
                    let inst = unsafe { utf16_ptr_to_string(item.sz_name) };
                    if let Some(pid) = parse_pdh_gpu_instance_pid(&inst) {
                        let e = map.entry(pid).or_default();
                        let val = item.fmt_value.large_value as u64;
                        if is_ded {
                            e.0 = e.0.saturating_add(val);
                        } else {
                            e.1 = e.1.saturating_add(val);
                        }
                    }
                }
            };
            if ok_ded {
                sample_counter(c_ded, true);
            }
            if ok_loc {
                sample_counter(c_loc, false);
            }
        }
        unsafe { close_q(query) };
        map
    }

    fn query_nvml_gpus_and_procs() -> (Vec<GpuDeviceSummary>, HashMap<u32, u64>) {
        let mut gpus = Vec::new();
        let mut nvml_procs: HashMap<u32, u64> = HashMap::new();
        let Ok(lib) = Dylib::open(Path::new("nvml.dll")) else {
            return (gpus, nvml_procs);
        };
        let init: Option<unsafe extern "C" fn() -> i32> = lib
            .sym("nvmlInit_v2")
            .or_else(|| lib.sym("nvmlInit"))
            .map(|p| unsafe { std::mem::transmute(p) });
        let get_count: Option<unsafe extern "C" fn(*mut u32) -> i32> = lib
            .sym("nvmlDeviceGetCount_v2")
            .or_else(|| lib.sym("nvmlDeviceGetCount"))
            .map(|p| unsafe { std::mem::transmute(p) });
        let get_handle: Option<unsafe extern "C" fn(u32, *mut *mut c_void) -> i32> = lib
            .sym("nvmlDeviceGetHandleByIndex_v2")
            .or_else(|| lib.sym("nvmlDeviceGetHandleByIndex"))
            .map(|p| unsafe { std::mem::transmute(p) });
        let get_name: Option<unsafe extern "C" fn(*mut c_void, *mut i8, u32) -> i32> =
            lib.sym("nvmlDeviceGetName").map(|p| unsafe { std::mem::transmute(p) });
        let get_memory: Option<unsafe extern "C" fn(*mut c_void, *mut [u64; 3]) -> i32> = lib
            .sym("nvmlDeviceGetMemoryInfo")
            .map(|p| unsafe { std::mem::transmute(p) });
        type ProcFn = unsafe extern "C" fn(*mut c_void, *mut u32, *mut NvmlProcessInfo) -> i32;
        let get_comp: Option<ProcFn> = lib
            .sym("nvmlDeviceGetComputeRunningProcesses_v3")
            .or_else(|| lib.sym("nvmlDeviceGetComputeRunningProcesses_v2"))
            .map(|p| unsafe { std::mem::transmute(p) });
        let get_gfx: Option<ProcFn> = lib
            .sym("nvmlDeviceGetGraphicsRunningProcesses_v3")
            .or_else(|| lib.sym("nvmlDeviceGetGraphicsRunningProcesses_v2"))
            .map(|p| unsafe { std::mem::transmute(p) });

        let (Some(init), Some(get_handle)) = (init, get_handle) else {
            return (gpus, nvml_procs);
        };
        if unsafe { init() } != 0 {
            return (gpus, nvml_procs);
        }
        let mut count = 1u32;
        if let Some(gc) = get_count {
            if unsafe { gc(&mut count) } != 0 {
                count = 1;
            }
        }
        for idx in 0..count.min(8) {
            let mut dev = std::ptr::null_mut();
            if unsafe { get_handle(idx, &mut dev) } != 0 || dev.is_null() {
                continue;
            }
            let mut name_buf = [0i8; 96];
            let name = if let Some(gn) = get_name {
                if unsafe { gn(dev, name_buf.as_mut_ptr(), 96) } == 0 {
                    unsafe { std::ffi::CStr::from_ptr(name_buf.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    format!("GPU {idx}")
                }
            } else {
                format!("GPU {idx}")
            };
            let mut mem = [0u64; 3];
            if let Some(gm) = get_memory {
                let _ = unsafe { gm(dev, &mut mem) };
            }
            gpus.push(GpuDeviceSummary {
                index: idx,
                name,
                mem_total: mem[0],
                mem_free: mem[1],
                mem_used: mem[2],
            });
            for pf in [get_comp, get_gfx].into_iter().flatten() {
                let mut n = 0u32;
                let rc = unsafe { pf(dev, &mut n, std::ptr::null_mut()) };
                if (rc == 7 || rc == 0) && n > 0 {
                    let mut infos = vec![NvmlProcessInfo::default(); n as usize];
                    if unsafe { pf(dev, &mut n, infos.as_mut_ptr()) } == 0 {
                        for info in infos.into_iter().take(n as usize) {
                            let used = if info.used_gpu_memory == u64::MAX {
                                0
                            } else {
                                info.used_gpu_memory
                            };
                            let e = nvml_procs.entry(info.pid).or_insert(0);
                            *e = (*e).max(used);
                        }
                    }
                }
            }
        }
        (gpus, nvml_procs)
    }

    pub fn list_apps(kind: &'static str) -> AppSnapshot {
        let (proc_map, ancestors, self_pid) = enumerate_pids();
        let (gpus, nvml_procs) = query_nvml_gpus_and_procs();
        let pdh_vram = query_pdh_gpu_vram();

        let (mem_total, mem_used, mem_free) = if kind == "ram" {
            let mut ms: MemoryStatusEx = unsafe { std::mem::zeroed() };
            ms.length = std::mem::size_of::<MemoryStatusEx>() as u32;
            if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 {
                (
                    ms.total_phys,
                    ms.total_phys.saturating_sub(ms.avail_phys),
                    ms.avail_phys,
                )
            } else {
                (0, 0, 0)
            }
        } else {
            let tot = gpus.iter().map(|g| g.mem_total).sum();
            let used = gpus.iter().map(|g| g.mem_used).sum();
            let free = gpus.iter().map(|g| g.mem_free).sum();
            (tot, used, free)
        };

        let target_pids: HashSet<u32> = if kind == "ram" {
            proc_map.keys().copied().collect()
        } else {
            pdh_vram
                .keys()
                .copied()
                .chain(nvml_procs.keys().copied())
                .chain(std::iter::once(self_pid))
                .collect()
        };

        let mut raw = Vec::with_capacity(target_pids.len());
        for pid in target_pids {
            let fallback_name = proc_map
                .get(&pid)
                .map(|(_, n)| n.clone())
                .unwrap_or_else(|| format!("pid-{pid}"));
            let (exe_path, ram_bytes) = query_proc_path_and_ram(pid);
            let proc_name = std::path::Path::new(&exe_path)
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or(fallback_name);
            let (pdh_ded, pdh_loc) = pdh_vram.get(&pid).copied().unwrap_or((0, 0));
            let nv_used = nvml_procs.get(&pid).copied().unwrap_or(0);
            let vram_bytes = pdh_ded.max(nv_used);
            raw.push(RawProcInfo {
                pid,
                proc_name,
                exe_path,
                vram_bytes,
                local_bytes: pdh_loc,
                ram_bytes,
            });
        }

        let (apps, own_bytes, system_bytes) =
            group_and_classify_apps(&raw, self_pid, &ancestors, kind);
        let others_bytes = mem_used.saturating_sub(own_bytes);

        AppSnapshot {
            supported: true,
            kind,
            gpus,
            mem_total,
            mem_used,
            mem_free,
            own_bytes,
            system_bytes,
            others_bytes,
            apps,
        }
    }

    struct EnumState {
        pids: HashSet<u32>,
        signaled: usize,
    }

    unsafe extern "system" fn enum_close_cb(hwnd: isize, lparam: isize) -> i32 {
        let st = &mut *(lparam as *mut EnumState);
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        if GetWindow(hwnd, GW_OWNER) != 0 {
            return 1;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, &mut pid);
        if st.pids.contains(&pid) && PostMessageW(hwnd, WM_CLOSE, 0, 0) != 0 {
            st.signaled += 1;
        }
        1
    }

    pub fn close_app(id: &str, force: bool, kind: &'static str) -> Value {
        let snap0 = list_apps(kind);
        let Some(entry) = snap0.apps.iter().find(|a| a.id == id).cloned() else {
            return json!({
                "status": "not_found",
                "app_name": id,
                "windows_signaled": 0,
                "snapshot": snapshot_json(&snap0),
            });
        };
        if !entry.closable {
            return json!({
                "status": "forbidden",
                "reason": entry.reason,
                "app_name": entry.name,
                "windows_signaled": 0,
                "snapshot": snapshot_json(&snap0),
            });
        }

        let mut windows_signaled = 0usize;
        if force {
            let mut terminated = 0usize;
            for pid in &entry.pids {
                let h = unsafe { OpenProcess(PROCESS_TERMINATE, 0, *pid) };
                if h != 0 {
                    if unsafe { TerminateProcess(h, 1) } != 0 {
                        terminated += 1;
                    }
                    unsafe { CloseHandle(h) };
                }
            }
            if terminated == 0 {
                return json!({
                    "status": "access_denied",
                    "app_name": entry.name,
                    "windows_signaled": 0,
                    "snapshot": snapshot_json(&snap0),
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        } else {
            let mut st = EnumState {
                pids: entry.pids.iter().copied().collect(),
                signaled: 0,
            };
            unsafe { EnumWindows(enum_close_cb, &mut st as *mut EnumState as isize) };
            windows_signaled = st.signaled;
            if windows_signaled == 0 {
                return json!({
                    "status": "no_window",
                    "app_name": entry.name,
                    "windows_signaled": 0,
                    "snapshot": snapshot_json(&snap0),
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
        }

        let snap1 = list_apps(kind);
        let still = snap1.apps.iter().any(|a| a.id == id);
        json!({
            "status": if still { "still_running" } else { "closed" },
            "app_name": entry.name,
            "windows_signaled": windows_signaled,
            "snapshot": snapshot_json(&snap1),
        })
    }
}

#[cfg(not(windows))]
mod win_impl {
    use super::*;

    pub fn list_apps(kind: &'static str) -> AppSnapshot {
        AppSnapshot {
            supported: false,
            kind,
            gpus: Vec::new(),
            mem_total: 0,
            mem_used: 0,
            mem_free: 0,
            own_bytes: 0,
            system_bytes: 0,
            others_bytes: 0,
            apps: Vec::new(),
        }
    }

    pub fn close_app(id: &str, _force: bool, kind: &'static str) -> Value {
        json!({
            "status": "unsupported",
            "app_name": id,
            "windows_signaled": 0,
            "snapshot": snapshot_json(&list_apps(kind)),
        })
    }
}

pub fn list_apps_json(kind_param: &str) -> Value {
    let kind = if kind_param.eq_ignore_ascii_case("ram") {
        "ram"
    } else {
        "vram"
    };
    snapshot_json(&win_impl::list_apps(kind))
}

pub fn close_app_json(id: &str, force: bool, kind_param: &str) -> Value {
    let kind = if kind_param.eq_ignore_ascii_case("ram") {
        "ram"
    } else {
        "vram"
    };
    win_impl::close_app(id, force, kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pdh_instance_pid() {
        assert_eq!(parse_pdh_gpu_instance_pid("pid_1234_luid_0x0000_0x12_phys_0"), Some(1234));
        assert_eq!(parse_pdh_gpu_instance_pid("pid_0_luid_0x0"), None);
        assert_eq!(parse_pdh_gpu_instance_pid("_Total"), None);
    }

    #[test]
    fn protects_self_ancestors_and_system_processes_and_sorts_descending() {
        let procs = vec![
            RawProcInfo {
                pid: 10,
                proc_name: "dwm.exe".into(),
                exe_path: r"C:\Windows\System32\dwm.exe".into(),
                vram_bytes: 400_000_000,
                local_bytes: 400_000_000,
                ram_bytes: 100_000_000,
            },
            RawProcInfo {
                pid: 20,
                proc_name: "chrome.exe".into(),
                exe_path: r"C:\Program Files\Google\Chrome\Application\chrome.exe".into(),
                vram_bytes: 300_000_000,
                local_bytes: 300_000_000,
                ram_bytes: 500_000_000,
            },
            RawProcInfo {
                pid: 21,
                proc_name: "chrome.exe".into(),
                exe_path: r"C:\Program Files\Google\Chrome\Application\chrome.exe".into(),
                vram_bytes: 250_000_000,
                local_bytes: 250_000_000,
                ram_bytes: 400_000_000,
            },
            RawProcInfo {
                pid: 30,
                proc_name: "powershell.exe".into(),
                exe_path: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe".into(),
                vram_bytes: 50_000_000,
                local_bytes: 50_000_000,
                ram_bytes: 80_000_000,
            },
            RawProcInfo {
                pid: 40,
                proc_name: "shadowzero.exe".into(),
                exe_path: r"J:\ShadowZero\target\release\shadowzero.exe".into(),
                vram_bytes: 1_000_000_000,
                local_bytes: 1_000_000_000,
                ram_bytes: 2_000_000_000,
            },
        ];
        let mut ancestors = HashSet::new();
        ancestors.insert(30);
        let (apps, own, sys) = group_and_classify_apps(&procs, 40, &ancestors, "vram");
        assert_eq!(own, 1_000_000_000);
        assert_eq!(sys, 400_000_000);
        assert_eq!(apps[0].id, "shadowzero");
        assert!(!apps[0].closable && apps[0].reason == "self");
        assert_eq!(apps[1].id, "chrome");
        assert_eq!(apps[1].bytes, 550_000_000);
        assert_eq!(apps[1].processes, 2);
        assert!(apps[1].closable);
        assert_eq!(apps[2].id, "dwm");
        assert!(!apps[2].closable && apps[2].reason == "system");
        assert_eq!(apps[3].id, "powershell");
        assert!(!apps[3].closable && apps[3].reason == "ancestor");
    }

    #[cfg(windows)]
    #[test]
    fn list_gpu_apps_reads_live_system_safely() {
        let vram = list_apps_json("vram");
        assert_eq!(vram["supported"], true);
        let apps = vram["apps"].as_array().expect("apps array");
        assert!(!apps.is_empty(), "expected at least current process in vram list");
        assert!(
            apps.iter().any(|a| a["reason"] == "self" && a["closable"] == false),
            "current process must appear with reason=self and closable=false: {apps:?}"
        );

        let ram = list_apps_json("ram");
        assert_eq!(ram["supported"], true);
        assert!(ram["mem_total"].as_u64().unwrap_or(0) > 0);
        assert!(!ram["apps"].as_array().unwrap().is_empty());
    }
}
