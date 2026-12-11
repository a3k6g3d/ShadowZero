//! One ShadowZero engine per GPU (STATUS 335).  Each engine sizes its expert cache to fill the card, and the driver lets a second
//! engine on the same card load anyway: Windows then moves the overflow of both into system RAM.  On 2026-12-10 that took the PC to
//! 0.01 GiB of available RAM for six minutes and the live server wrote nothing but garbage until it was stopped.  So an engine claims
//! each GPU it loads onto - a named mutex per card, by its UUID, held while the engine holds the card's memory and released when it
//! parks or exits (Windows closes the handle of a process that dies) - and a second engine is refused with the holder's name.
//! `SHADOWZERO_GPU_CLAIM=0` turns the check off.

use std::path::PathBuf;

/// A held claim on one GPU: dropping it releases the card for another engine.
pub struct GpuClaim {
    #[cfg(windows)]
    handle: *mut core::ffi::c_void,
    owner_file: Option<PathBuf>,
}

#[cfg(windows)]
mod win {
    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateMutexW(attrs: *mut core::ffi::c_void, initial_owner: i32, name: *const u16) -> *mut core::ffi::c_void;
        pub fn GetLastError() -> u32;
        pub fn CloseHandle(h: *mut core::ffi::c_void) -> i32;
    }
    pub const ERROR_ALREADY_EXISTS: u32 = 183;
}

/// The card's UUID as 32 hex digits ("" when the driver cannot say).
fn uuid_hex(ordinal: i32) -> String {
    let Ok(api) = crate::driver::api() else { return String::new() };
    let mut dev = 0;
    // SAFETY: out-pointers; an unknown ordinal leaves the call failing and the UUID empty.
    if unsafe { (api.cuDeviceGet)(&mut dev, ordinal) } != 0 {
        return String::new();
    }
    let mut u = [0u8; 16];
    // SAFETY: the 16-byte UUID.
    if unsafe { (api.cuDeviceGetUuid)(u.as_mut_ptr(), dev) } != 0 {
        return String::new();
    }
    u.iter().map(|b| format!("{b:02x}")).collect()
}

fn owner_path(key: &str) -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")?;
    Some(PathBuf::from(base).join("ShadowZero").join(format!("gpu-{key}.owner")))
}

/// What the holder wrote about itself: its process id and command line.
fn holder(key: &str) -> String {
    owner_path(key)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "a process that left no note".into())
}

/// Claims GPU `ordinal` (`what` names it in the message), or says which engine holds it.
pub fn claim(ordinal: i32, what: &str) -> Result<GpuClaim, String> {
    if std::env::var("SHADOWZERO_GPU_CLAIM").is_ok_and(|v| v == "0") {
        return Ok(GpuClaim { #[cfg(windows)] handle: std::ptr::null_mut(), owner_file: None });
    }
    let id = uuid_hex(ordinal);
    let key = if id.is_empty() { format!("ordinal{ordinal}") } else { id };
    #[cfg(windows)]
    {
        let name: Vec<u16> = format!("Local\\ShadowZeroGPU-{key}").encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: a NUL-terminated name; no security attributes; not owned (the handle's existence is the claim, so any thread may drop it).
        let h = unsafe { win::CreateMutexW(std::ptr::null_mut(), 0, name.as_ptr()) };
        // SAFETY: read right after the call it describes.
        let err = unsafe { win::GetLastError() };
        if h.is_null() {
            return Err(format!("could not claim GPU {ordinal} ({what}): CreateMutexW failed ({err})"));
        }
        if err == win::ERROR_ALREADY_EXISTS {
            // SAFETY: our own handle to the existing mutex; the holder keeps its own.
            unsafe { win::CloseHandle(h) };
            return Err(format!(
                "GPU {ordinal} ({what}) is already in use by another ShadowZero engine ({}). Two engines on one card overfill its memory, \
                 Windows moves the overflow into RAM, and the running engine can write garbage (STATUS 335). Park the other engine \
                 (POST /v1/engine/park on its port) or stop it first; SHADOWZERO_GPU_CLAIM=0 skips this check.",
                holder(&key)
            ));
        }
        let owner_file = owner_path(&key);
        if let Some(p) = &owner_file {
            let args: Vec<String> = std::env::args().collect();
            let _ = std::fs::write(p, format!("pid {}: {}", std::process::id(), args.join(" ")));
        }
        Ok(GpuClaim { handle: h, owner_file })
    }
    #[cfg(not(windows))]
    {
        let _ = (key, what);
        Ok(GpuClaim { owner_file: None })
    }
}

impl Drop for GpuClaim {
    fn drop(&mut self) {
        if let Some(p) = &self.owner_file {
            // only our own note: another engine may have claimed the card since (it rewrote the file)
            if std::fs::read_to_string(p).is_ok_and(|s| s.starts_with(&format!("pid {}:", std::process::id()))) {
                let _ = std::fs::remove_file(p);
            }
        }
        #[cfg(windows)]
        if !self.handle.is_null() {
            // SAFETY: the handle `claim` opened; closed once.
            unsafe { win::CloseHandle(self.handle) };
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn a_second_claim_on_the_same_card_is_refused_until_the_first_is_dropped() {
        // a card number no machine has, so the test needs no GPU and never touches a real engine's claim
        let a = claim(9_999, "test card").expect("first claim");
        let err = claim(9_999, "test card").err().expect("second claim refused");
        assert!(err.contains("already in use") && err.contains(&format!("pid {}", std::process::id())), "{err}");
        drop(a);
        let c = claim(9_999, "test card").expect("claimed again after the first was dropped");
        drop(c);
    }
}
