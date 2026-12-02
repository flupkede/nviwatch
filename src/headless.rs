//! Headless status feed: the collector loop without a window, publishing a
//! status file once per tick for external widgets. Rainmeter skins read it
//! via Lua FileRead or WebParser; the atomic temp-plus-rename write means a
//! reader never sees a half-written snapshot.

use std::path::{Path, PathBuf};
use std::sync::mpsc::channel;
use std::time::Duration;

use nvml::Nvml;

use crate::Result;
use crate::error::NviError;
use crate::gui::{GpuSnapshot, now_ms, poll_loop};

/// Publish format. Kv is the widget shape: flat `key=value` lines with the
/// unit in the key, per-GPU totals only. Json carries the full snapshot
/// including per-process rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StatusFormat {
    Kv,
    Json,
}

/// Resident tray-mode feed cadence: the widget file updates at most this
/// often, even though the GUI collects faster.
pub(crate) const FEED_INTERVAL_MS: u64 = 5000;

impl StatusFormat {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "kv" => Some(Self::Kv),
            "json" => Some(Self::Json),
            _ => None,
        }
    }
}

/// Default publish target under the per-user app-data dir, so a skin can
/// hardcode the path.
/// Per-user app-data base dir from explicit env values — pure so the
/// empty-means-unset rule (XDG spec) is testable without env mutation.
fn status_base(
    windows: bool,
    localappdata: Option<&str>,
    xdg: Option<&str>,
    home: Option<&str>,
) -> Option<PathBuf> {
    fn nonempty(v: Option<&str>) -> Option<&str> {
        v.filter(|v| !v.is_empty())
    }
    if windows {
        nonempty(localappdata).map(PathBuf::from)
    } else {
        nonempty(xdg)
            .map(PathBuf::from)
            .or_else(|| nonempty(home).map(|h| PathBuf::from(h).join(".local/share")))
    }
}

/// Default publish target under the per-user app-data dir, so a skin can
/// hardcode the path.
pub(crate) fn default_status_file() -> Result<PathBuf> {
    const FILE: &str = "nviwatch/gpu-status.txt";
    let read = |name: &str| std::env::var(name).ok();
    let base = status_base(
        cfg!(windows),
        read("LOCALAPPDATA").as_deref(),
        read("XDG_DATA_HOME").as_deref(),
        read("HOME").as_deref(),
    );
    let var = if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "XDG_DATA_HOME/HOME"
    };
    base.map(|b| b.join(FILE))
        .ok_or_else(|| NviError::Process(format!("status file base dir not set ({var})")))
}

/// Spawn the collector and publish one file per snapshot until the collector
/// dies or — one-shot mode — the first snapshot has landed.
pub(crate) fn run(
    nvml: Nvml,
    watch_ms: u64,
    once: bool,
    format: StatusFormat,
    path: &Path,
) -> Result<()> {
    let (tx, rx) = channel();
    std::thread::spawn(move || poll_loop(nvml, watch_ms, tx));
    let mut failures = 0u32;
    // poll_loop samples before its first sleep, so one-shot answers fast;
    // recv error means the collector died and the feed ends.
    while let Ok(snapshots) = rx.recv() {
        match publish(&snapshots, format, path) {
            Ok(()) => failures = 0,
            // A reader colliding with the rename skips a tick; a broken
            // target must not spin forever unseen, so three consecutive
            // failures end the feed on the exit path.
            Err(e) if once || failures >= 2 => return Err(e),
            Err(_) => failures += 1,
        }
        if once {
            break;
        }
    }
    Ok(())
}

/// Write the file atomically: a reader colliding with the rename gets one
/// retry, a persistent failure is an error — the target is never torn.
pub(crate) fn publish(snapshots: &[GpuSnapshot], format: StatusFormat, path: &Path) -> Result<()> {
    let body = match format {
        StatusFormat::Kv => to_kv(snapshots),
        StatusFormat::Json => serde_json::to_string_pretty(snapshots)
            .map_err(|e| NviError::Process(format!("status json: {e}")))?,
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, body)?;
    if std::fs::rename(&tmp, path).is_err() {
        // The widget may hold the file open mid-read; one retry rides that
        // out, a second failure is real (bad target) and must surface.
        std::thread::sleep(Duration::from_millis(50));
        std::fs::rename(&tmp, path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
    }
    Ok(())
}

/// Flat per-GPU totals, one `key=value` line each — parseable line by line
/// with no JSON parser on the widget side.
fn to_kv(snapshots: &[GpuSnapshot]) -> String {
    let mut out = format!("updated={}\n", now_ms());
    out.push_str(&format!("gpus={}\n", snapshots.len()));
    for gpu in snapshots {
        let g = format!("gpu{}", gpu.index);
        let mut line = |key: &str, value: String| out.push_str(&format!("{g}_{key}={value}\n"));
        line("name", gpu.name.clone());
        line("util_pct", gpu.utilization.to_string());
        line("temp_c", gpu.temperature.to_string());
        line("mem_used_mib", (gpu.memory_used / MIB).to_string());
        line("mem_total_mib", (gpu.memory_total / MIB).to_string());
        line("power_w", gpu.power_usage.to_string());
        line("power_limit_w", gpu.power_limit.to_string());
        line("clock_mhz", gpu.clock_freq.to_string());
        line("compute_mib", (gpu.compute_bytes / MIB).to_string());
        line("graphics_mib", (gpu.graphics_bytes / MIB).to_string());
        line("procs", gpu.processes.len().to_string());
    }
    out
}

const MIB: u64 = 1_048_576;

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(index: usize) -> GpuSnapshot {
        GpuSnapshot {
            index,
            name: "NVIDIA GeForce RTX 4090".into(),
            temperature: 61,
            utilization: 42,
            memory_used: 9 * MIB,
            memory_total: 24 * MIB,
            power_usage: 120,
            power_limit: 350,
            clock_freq: 2100,
            processes: Vec::new(),
            compute_bytes: 4 * MIB,
            graphics_bytes: 2 * MIB,
        }
    }

    #[test]
    fn test_kv_lines_per_gpu_with_units() {
        let kv = to_kv(&[snap(0)]);
        assert!(kv.starts_with("updated="));
        assert!(kv.contains("gpus=1\n"));
        assert!(kv.contains("gpu0_name=NVIDIA GeForce RTX 4090\n"));
        assert!(kv.contains("gpu0_util_pct=42\n"));
        assert!(kv.contains("gpu0_temp_c=61\n"));
        assert!(kv.contains("gpu0_mem_used_mib=9\n"));
        assert!(kv.contains("gpu0_mem_total_mib=24\n"));
        assert!(kv.contains("gpu0_power_w=120\n"));
        assert!(kv.contains("gpu0_power_limit_w=350\n"));
        assert!(kv.contains("gpu0_clock_mhz=2100\n"));
        assert!(kv.contains("gpu0_compute_mib=4\n"));
        assert!(kv.contains("gpu0_graphics_mib=2\n"));
        assert!(kv.contains("gpu0_procs=0\n"));
    }

    #[test]
    fn test_kv_two_gpus_indexed() {
        let kv = to_kv(&[snap(0), snap(1)]);
        assert!(kv.contains("gpus=2\n"));
        assert!(kv.contains("gpu1_util_pct=42\n"));
    }

    #[test]
    fn test_json_snapshot_fields() {
        let json = serde_json::to_string_pretty(&[snap(0)]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v[0]["name"], "NVIDIA GeForce RTX 4090");
        assert_eq!(v[0]["utilization"], 42);
        assert_eq!(v[0]["memory_used"], 9 * 1_048_576u64);
        assert_eq!(v[0]["compute_bytes"], 4 * 1_048_576u64);
        assert_eq!(v[0]["processes"], serde_json::json!([]));
    }

    #[test]
    fn test_publish_atomic_replace_leaves_no_temp() {
        let dir = std::env::temp_dir().join(format!("nviwatch-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("status.txt");
        publish(&[snap(0)], StatusFormat::Kv, &path).unwrap();
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("gpu0_util_pct=42\n")
        );
        publish(&[snap(1)], StatusFormat::Kv, &path).unwrap();
        let second = std::fs::read_to_string(&path).unwrap();
        assert!(second.contains("gpu1_util_pct=42\n"));
        assert!(!second.contains("gpu0_"));
        // No temp leftover, whatever the temp naming scheme is.
        let leftover: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(leftover, vec!["status.txt".to_string()]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_status_base_empty_env_is_unset() {
        // Empty means unset (XDG spec): no silent CWD fallback.
        assert_eq!(status_base(true, Some(""), None, None), None);
        assert_eq!(status_base(false, None, Some(""), Some("")), None);
    }

    #[test]
    fn test_status_base_resolution() {
        assert_eq!(
            status_base(true, Some("C:/Users/x/AppData/Local"), None, None),
            Some(PathBuf::from("C:/Users/x/AppData/Local"))
        );
        // The non-Windows branch ignores the Windows var entirely.
        assert_eq!(
            status_base(false, Some("C:/ignored"), Some("/xdg"), Some("/home/x")),
            Some(PathBuf::from("/xdg"))
        );
        assert_eq!(
            status_base(false, None, None, Some("/home/x")),
            Some(PathBuf::from("/home/x/.local/share"))
        );
    }
}
