//! CUDA detection by loaded modules.
//!
//! A process running CUDA work has the CUDA driver/runtime DLLs mapped
//! (nvcuda.dll, cudart, cublas, ...). Engine statistics cannot reveal this
//! on WDDM — CUDA kernels run on the 3D node — so the module list is the
//! real signal. A snapshot needs the caller's integrity to reach the
//! target; elevated processes deny it and return None, leaving the VRAM
//! heuristic in charge.

#[cfg(windows)]
pub(crate) fn loads_cuda(pid: u32) -> Option<bool> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};
    use windows::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE,
        TH32CS_SNAPMODULE32,
    };

    /// DLL-name fragments only CUDA stacks ship.
    const CUDA_DLL_HINTS: &[&str] = &[
        "nvcuda",
        "cudart",
        "cublas",
        "cudnn",
        "cufft",
        "cusparse",
        "cusolver",
        "nvrtc",
        "torch_cuda",
    ];

    /// A module snapshot costs ~5-30ms per process and the poller probes
    /// every VRAM-holding process every poll — uncached that burned a full
    /// core. CUDA loads within seconds of process start, so a short TTL
    /// still catches the flip from video to compute.
    const CACHE_TTL: Duration = Duration::from_secs(5);
    static CACHE: OnceLock<Mutex<HashMap<u32, (Instant, bool)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(cache) = cache.lock()
        && let Some((at, hit)) = cache.get(&pid)
        && at.elapsed() < CACHE_TTL
    {
        return Some(*hit);
    }

    let snapshot =
        unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid) };
    let snapshot = match snapshot {
        Ok(h) if h != INVALID_HANDLE_VALUE => h,
        _ => return None,
    };

    let mut found = false;
    unsafe {
        let mut entry = MODULEENTRY32W {
            dwSize: std::mem::size_of::<MODULEENTRY32W>() as u32,
            ..Default::default()
        };
        if Module32FirstW(snapshot, &mut entry).is_ok() {
            loop {
                let name = String::from_utf16_lossy(
                    &entry.szModule[..entry.szModule.iter().position(|&c| c == 0).unwrap_or(0)],
                )
                .to_lowercase();
                if CUDA_DLL_HINTS.iter().any(|hint| name.contains(hint)) {
                    found = true;
                    break;
                }
                if Module32NextW(snapshot, &mut entry).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snapshot);
    }
    if let Ok(mut cache) = cache.lock() {
        cache.insert(pid, (Instant::now(), found));
    }
    Some(found)
}

#[cfg(not(windows))]
pub(crate) fn loads_cuda(_pid: u32) -> Option<bool> {
    None
}

#[cfg(all(test, windows))]
mod tests {
    use super::loads_cuda;

    /// Pins the module-snapshot path end-to-end on the live process: this
    /// binary loads no CUDA DLLs, so the answer must be a definite false —
    /// not None, which is reserved for unreadable (elevated) targets.
    #[test]
    fn test_loads_cuda_reads_own_modules() {
        assert_eq!(loads_cuda(std::process::id()), Some(false));
    }
}
