//! Snapshot data types and pure classification logic for the gpui app.
//!
//! Everything hardware-free lives here so the NVML per-field degrade
//! invariant and the compute/graphics split are testable without a GPU.

use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum ProcKind {
    /// CUDA/compute — ollama and other LLM runtimes.
    Compute,
    /// Graphics — video playback, games, browsers.
    Graphics,
}

/// One GPU process row after classification; name resolved per platform.
#[derive(Clone, Debug)]
pub(crate) struct GpuProc {
    pub pid: u32,
    pub used_gpu_memory: u64,
    pub kind: ProcKind,
    pub name: String,
    /// NVML SM (3D/compute) utilization for this pid, when reported.
    pub sm_util: Option<u32>,
}

/// Process-name fragments that indicate an LLM runtime. Separators are
/// stripped from the name before matching, so "LM Studio" hits `lmstudio`.
/// Generic launchers do not count: a plain python process is video unless
/// it names a model runtime (whisper, comfyui, ...).
const LLM_NAME_HINTS: &[&str] = &[
    "ollama", "llama", "vllm", "lmstudio", "kobold", "exllama", "gpt4all", "tabby", "comfyui",
    "sglang", "msty", "whisper",
];

/// Name-based classification with a command-line fallback. NVML's
/// compute/graphics lists cannot decide this on WDDM — both contain every
/// pid — so the display name decides, and when a generic interpreter
/// (`pythonw.exe`) launches a model runtime, the command line does.
pub(crate) fn classify(name: &str, cmd: &str) -> ProcKind {
    let normalize = |s: &str| -> String {
        s.to_lowercase()
            .chars()
            .filter(|c| !matches!(c, ' ' | '-' | '_' | '.'))
            .collect()
    };
    if LLM_NAME_HINTS
        .iter()
        .any(|hint| normalize(name).contains(hint))
    {
        return ProcKind::Compute;
    }
    if LLM_NAME_HINTS
        .iter()
        .any(|hint| normalize(cmd).contains(hint))
    {
        return ProcKind::Compute;
    }
    ProcKind::Graphics
}

/// Column the process list is sorted by (clickable headers).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SortKey {
    Pid,
    Memory,
    Kind,
    Name,
    Util,
}

/// One history point for the memory graph (stage 3 renders it).
// Fields are written by push_samples now and read by the stage-3 graph.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemSample {
    pub mem_total: u64,
    pub compute: u64,
    pub graphics: u64,
    /// VRAM the per-process lists do not account for (driver, desktop).
    pub other: u64,
    pub util: u32,
    pub power: u32,
    /// Wall-clock capture time (ms since the epoch) — the poll cadence
    /// varies with enumeration cost, so the time axis uses real stamps.
    pub at: u64,
}

/// ~15 min of samples at the default 300ms poll — long enough for the
/// 5-minute ticks of the time axis to mean something.
pub(crate) const HISTORY_CAP: usize = 3000;

/// Oldest history kept, in ms — the graph and its time axis span at most
/// this window; anything older is dropped on the next poll.
pub(crate) const MAX_SPAN_MS: u64 = 900_000;

/// Wall-clock now in ms since the epoch.
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Append one sample per GPU index, dropping the oldest beyond
/// `HISTORY_CAP` samples or past `MAX_SPAN_MS` of history — whichever
/// binds first. The time cap keeps the axis scale fixed at ~15 minutes;
/// a slow poll cadence would otherwise stretch the window for hours.
pub(crate) fn push_samples(
    history: &mut Vec<VecDeque<MemSample>>,
    snapshots: &[super::GpuSnapshot],
) {
    for gpu in snapshots {
        let other = gpu
            .memory_used
            .saturating_sub(gpu.compute_bytes + gpu.graphics_bytes);
        let sample = MemSample {
            mem_total: gpu.memory_total,
            compute: gpu.compute_bytes,
            graphics: gpu.graphics_bytes,
            other,
            util: gpu.utilization,
            power: gpu.power_usage,
            at: now_ms(),
        };
        if history.len() <= gpu.index {
            history.resize(gpu.index + 1, VecDeque::new());
        }
        let ring = &mut history[gpu.index];
        ring.push_back(sample);
        let cutoff = sample.at.saturating_sub(MAX_SPAN_MS);
        while ring.front().is_some_and(|old| old.at < cutoff) {
            ring.pop_front();
        }
        while ring.len() > HISTORY_CAP {
            ring.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_by_name_llm_hints() {
        assert_eq!(classify("ollama", ""), ProcKind::Compute);
        assert_eq!(classify("Ollama.exe", ""), ProcKind::Compute);
        assert_eq!(classify("llama-server", ""), ProcKind::Compute);
        assert_eq!(classify("LM Studio.exe", ""), ProcKind::Compute);
        assert_eq!(classify("vllm serve", ""), ProcKind::Compute);
        // Model runtimes count even under a generic launcher; a plain
        // python process does not.
        assert_eq!(classify("whisper-writer.exe", ""), ProcKind::Compute);
        assert_eq!(classify("pythonw.exe", ""), ProcKind::Graphics);
        // A generic interpreter is compute only when its command line names
        // a model runtime — whisper-writer's venv path does.
        assert_eq!(
            classify(
                "pythonw.exe",
                r"C:\tools\whisper-writer\.venv\Scripts\pythonw.exe -m whisper_writer"
            ),
            ProcKind::Compute
        );
        assert_eq!(
            classify("pythonw.exe", r"C:\tools\myscript.py"),
            ProcKind::Graphics
        );
    }

    #[test]
    fn test_classify_by_name_defaults_graphics() {
        assert_eq!(classify("chrome.exe", ""), ProcKind::Graphics);
        assert_eq!(classify("explorer.EXE", ""), ProcKind::Graphics);
        assert_eq!(classify("", ""), ProcKind::Graphics);
        // Substring must not fire inside unrelated words.
        assert_eq!(classify("collimator", ""), ProcKind::Graphics);
    }

    #[test]
    fn test_push_samples_grows_and_caps() {
        use crate::gui::GpuSnapshot;
        let mut history: Vec<VecDeque<MemSample>> = Vec::new();
        let snap = GpuSnapshot {
            index: 0,
            name: "G".into(),
            temperature: 0,
            utilization: 10,
            memory_used: 900,
            memory_total: 1000,
            power_usage: 5,
            power_limit: 10,
            clock_freq: 0,
            processes: Vec::new(),
            compute_bytes: 300,
            graphics_bytes: 400,
        };
        for _ in 0..(HISTORY_CAP + 5) {
            push_samples(&mut history, std::slice::from_ref(&snap));
        }
        assert_eq!(history[0].len(), HISTORY_CAP);
        let last = history[0].back().unwrap();
        assert_eq!(last.compute, 300);
        assert_eq!(last.graphics, 400);
        assert_eq!(last.other, 200); // 900 - 300 - 400
        assert_eq!(last.mem_total, 1000);
    }

    #[test]
    fn test_push_samples_drops_older_than_max_span() {
        use crate::gui::GpuSnapshot;
        let mut history: Vec<VecDeque<MemSample>> = Vec::new();
        let snap = GpuSnapshot {
            index: 0,
            name: "G".into(),
            temperature: 0,
            utilization: 0,
            memory_used: 0,
            memory_total: 0,
            power_usage: 0,
            power_limit: 0,
            clock_freq: 0,
            processes: Vec::new(),
            compute_bytes: 0,
            graphics_bytes: 0,
        };
        // Samples stamped 20 minutes apart: each poll must discard the one
        // that fell past the 15-minute window, so the ring stays small.
        for k in 0..5u64 {
            push_samples(&mut history, std::slice::from_ref(&snap));
            let ring = &mut history[0];
            ring.back_mut().unwrap().at = k * 1_200_000;
        }
        assert!(history[0].len() <= 2);
        assert_eq!(history[0].back().unwrap().at, 4_800_000);
    }
}
