//! Headless status feed: the collector loop without a window, publishing a
//! status file once per tick for external widgets. Rainmeter skins read it
//! via Lua FileRead or WebParser; the atomic temp-plus-rename write means a
//! reader never sees a half-written snapshot.

use std::path::{Path, PathBuf};
use std::sync::mpsc::channel;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nvml::Nvml;

use crate::Result;
use crate::error::NviError;
use crate::gui::{GpuSnapshot, poll_loop};

/// Publish format. Kv is the widget shape: flat `key=value` lines with the
/// unit in the key, per-GPU totals only. Json carries the full snapshot
/// including per-process rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StatusFormat {
    Kv,
    Json,
}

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
pub(crate) fn default_status_file() -> Result<PathBuf> {
    const FILE: &str = "nviwatch/gpu-status.txt";
    let base = if cfg!(windows) {
        std::env::var("LOCALAPPDATA").map(PathBuf::from)
    } else {
        std::env::var("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".local/share")))
    };
    let var = if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "XDG_DATA_HOME/HOME"
    };
    base.map(|b| b.join(FILE))
        .map_err(|_| NviError::Process(format!("status file base dir not set ({var})")))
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
    // poll_loop samples before its first sleep, so one-shot answers fast;
    // recv error means the collector died and the feed ends.
    while let Ok(snapshots) = rx.recv() {
        publish(&snapshots, format, path)?;
        if once {
            break;
        }
    }
    Ok(())
}

/// Write the file atomically: a reader colliding with the rename gets one
/// retry, a persistent failure is an error — the target is never torn.
fn publish(snapshots: &[GpuSnapshot], format: StatusFormat, path: &Path) -> Result<()> {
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

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
