# nviwatch

gpui GUI for monitoring NVIDIA GPU processes on Windows (WDDM).

## Headless status feed

- `nviwatch --headless` runs the collector without a window and rewrites
  `%LOCALAPPDATA%\nviwatch\gpu-status.txt` every tick (default 5 s; the GUI
  keeps 1 s; `--watch` overrides both). `--once` writes one file and exits.
- kv format is the widget contract: flat `key=value` lines, per-GPU totals
  with the unit in the key (`gpu0_util_pct`, `gpu0_mem_used_mib`, ...).
  `--status-format json` carries the full snapshot incl. per-process rows.
- The write is atomic (temp+rename), so a Rainmeter skin can read the file
  via Lua FileRead or WebParser at any moment and never see a torn file.

## Tray mode

- Every GUI run is resident: the tray icon is always present — it toggles
  the window (left click) or opens Open/Quit (right click), closing hides
  to the tray, and Quit removes the icon (bounded, so a hung Explorer
  cannot hang the quit). The status feed runs in every GUI mode with the
  same kv/json contract as `--headless`.
- `nviwatch --tray` starts with the window hidden — straight into the tray
  instead of a full window. `--headless` stays GUI-less and mutually
  exclusive with `--tray`.
- For autostart put a shortcut to `nviwatch --tray` in `shell:startup`; the
  feed options (`--status-format`, `--status-file`) work in every mode.

## GPU memory accounting (hybrid graphics)

- NVML per-process memory reads "NA" on WDDM. Per-process VRAM comes from
  D3DKMT (`PROCESS_SEGMENT_GROUP`, LOCAL group, needs a full
  `PROCESS_QUERY_INFORMATION` handle) and, for processes that deny every
  handle — elevated services like ollama's llama-server refuse even
  `PROCESS_QUERY_LIMITED_INFORMATION` — from the PDH counters
  `GPU Process Memory(pid_*) Dedicated Usage`, matched against the NVIDIA
  adapter LUIDs from DXGI. PDH needs no process handle.
- The Intel iGPU has no dedicated VRAM: its Dedicated counter reads 0 and
  all allocations sit in Shared = system RAM (dwm holds several GiB there,
  growing with display count).
- dwm mirrors composition surfaces onto the NVIDIA adapter, so its
  per-process Dedicated figure over-reports and the per-process sum can
  exceed the adapter total. The graphics band is therefore clamped to
  `memory_used − compute`; the compute (LLM) band stays exact — CUDA
  allocations are real.
- LLM vs video classification is name-based (`classify_by_name`): NVML's
  compute/graphics lists are useless on WDDM, both contain every pid.
- The ollama CLI legitimately shows 0 VRAM; the model lives in the
  llama-server child process, which NVML lists separately.
