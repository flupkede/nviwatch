//! Rendering for the gpui GPU monitor window.

use gpui::{
    App, Canvas, Context, Div, Font, FontFeatures, FontStyle, FontWeight, Hsla, PathBuilder,
    Pixels, Render, Rgba, SharedString, Stateful, TextRun, Window, canvas, div, point, prelude::*,
    px, rgb,
};

use super::graph::{
    area_geometry, grid_label, grid_labels, grid_ticks, stacked_geometry, time_axis_labels,
    time_ruler,
};

use super::GpuMonitor;
use super::data::{MemSample, ProcKind, SortKey};
use super::format_memory;

const BG: u32 = 0x0e1116;
const CARD: u32 = 0x161b22;
const BORDER: u32 = 0x2a2f3a;
const TEXT: u32 = 0xd8dee9;
const DIM: u32 = 0x8b93a1;
/// Compute/LLM segment and tag color.
const LLM: u32 = 0xff9f43;
/// Graphics/video segment and tag color.
const VIDEO: u32 = 0x4fc3f7;
const SELECT_BG: u32 = 0x2d3b4e;
/// Unaccounted VRAM (driver, desktop) in the memory graph.
const OTHER: u32 = 0x3a4150;
const UTIL: u32 = 0xc792ea;
const POWER: u32 = 0xe5c07b;
/// Footer kill feedback: success / failure.
const OK: u32 = 0x98c379;
const ERR: u32 = 0xe06c75;

fn kind_label(kind: ProcKind) -> &'static str {
    match kind {
        ProcKind::Compute => "LLM",
        ProcKind::Graphics => "VIDEO",
    }
}

fn kind_color(kind: ProcKind) -> Rgba {
    match kind {
        ProcKind::Compute => rgb(LLM),
        ProcKind::Graphics => rgb(VIDEO),
    }
}

impl Render for GpuMonitor {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut root = div()
            .key_context("GpuMonitor")
            .on_action(cx.listener(|view, _: &super::Quit, _, cx| {
                // The q-key quit must also remove the tray icon.
                if let Some(slot) = &view.tray_hwnd {
                    super::tray_shutdown(slot);
                }
                cx.quit()
            }))
            .on_action(cx.listener(GpuMonitor::select_up))
            .on_action(cx.listener(GpuMonitor::select_down))
            .on_action(cx.listener(GpuMonitor::kill_selected))
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .font_family("Segoe UI")
            .p_4()
            .gap_2();

        if self.snapshots.is_empty() {
            root = root.child(
                div()
                    .flex()
                    .flex_1()
                    .items_center()
                    .justify_center()
                    .text_color(rgb(DIM))
                    .child("Waiting for GPU data…"),
            );
            return root;
        }

        for gpu in &self.snapshots {
            let samples: Vec<MemSample> = self
                .history
                .get(gpu.index)
                .map(|ring| ring.iter().copied().collect())
                .unwrap_or_default();
            root = root.child(render_gpu_card(gpu, &samples));
        }

        let rows = self.process_rows();
        root = root.child(render_process_list(
            cx,
            &self.list_scroll,
            &rows,
            self.selected_row_index(),
            self.sort_key,
            self.sort_asc,
        ));

        let mut footer = div().flex().justify_between().text_color(rgb(DIM));
        match &self.last_message {
            Some((message, ok)) => {
                footer = footer
                    .child(
                        div()
                            .text_color(rgb(if *ok { OK } else { ERR }))
                            .child(message.clone()),
                    )
                    .child(format!("{} processes", rows.len()));
            }
            None => {
                footer = footer
                    .child(div())
                    .child(format!("{} processes", rows.len()));
            }
        }
        root = root.child(footer);
        root
    }
}

fn render_gpu_card(gpu: &super::GpuSnapshot, samples: &[MemSample]) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .bg(rgb(CARD))
        .border_1()
        .border_color(rgb(BORDER))
        .rounded_md()
        .p_3()
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_baseline()
                .gap_3()
                .child(
                    div()
                        .text_lg()
                        .text_color(rgb(TEXT))
                        .child(format!("GPU {} — {}", gpu.index, gpu.name)),
                )
                .child(div().text_color(rgb(DIM)).child(format!(
                    "{}°C   {}%   {}/{}W   {}MHz",
                    gpu.temperature,
                    gpu.utilization,
                    gpu.power_usage,
                    gpu.power_limit,
                    gpu.clock_freq,
                )))
                .child(div().flex_1())
                .child(div().text_color(rgb(TEXT)).child(format!(
                    "{}/{}",
                    format_memory(gpu.memory_used),
                    format_memory(gpu.memory_total)
                ))),
        )
        .child(render_memory_graph(samples))
        .child(render_small_graphs(gpu, samples))
}

/// Stacked VRAM graph: video (bottom), LLM, other — with 500MiB gridlines,
/// GiB axis labels and a legend. The used/total figure lives in the card
/// header, not here.
fn render_memory_graph(samples: &[MemSample]) -> impl IntoElement {
    let samples = samples.to_vec();
    // The ruler's stamps must be read before the stacked canvas moves the
    // samples into its paint closure.
    let first_at = samples.first().map(|s| s.at).unwrap_or(0);
    let last_at = samples.last().map(|s| s.at).unwrap_or(0);
    // Same y-scale rule as graph.rs stacked_geometry — keep the two in sync
    // or the axis label stops matching the drawn polygons.
    let y_max_label = samples
        .iter()
        .map(|s| s.mem_total.max(s.compute + s.graphics + s.other))
        .max()
        .unwrap_or(0);
    // Axis labels in a column to the RIGHT of the bar: the y_max figure
    // carries the unit at the very top, 0 sits at the bottom, bare numbers
    // pin to their gridlines in between.
    let mut tick_labels: Vec<_> = if y_max_label > 0 {
        grid_labels(y_max_label)
            .into_iter()
            .filter(|&v| v != y_max_label)
            .chain(std::iter::once(0))
            .map(|v| {
                let y = 150.0 - (v as f32 / y_max_label as f32) * 150.0;
                axis_label((y - 7.0).max(0.0), grid_label(v))
            })
            .collect()
    } else {
        Vec::new()
    };
    tick_labels.push(axis_label(0.0, format_memory(y_max_label)));
    div()
        .flex()
        .flex_col()
        .gap_0p5()
        .child(
            div()
                .flex()
                .gap_1()
                .child(
                    div().h(px(150.)).flex_1().relative().child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                paint_stacked(bounds, &samples, window);
                            },
                        )
                        .size_full(),
                    ),
                )
                .child(
                    div()
                        .h(px(150.))
                        .w(px(48.))
                        .relative()
                        .children(tick_labels),
                ),
        )
        .child(
            div()
                .flex()
                .gap_1()
                .child(time_axis_span(first_at, last_at).flex_1())
                .child(div().w(px(48.))),
        )
        .child(
            div()
                .flex()
                .gap_3()
                .text_xs()
                .text_color(rgb(DIM))
                .child(legend_swatch(rgb(VIDEO), "video / processen"))
                .child(legend_swatch(rgb(LLM), "LLM (ollama)"))
                .child(legend_swatch(rgb(OTHER), "other")),
        )
}

fn legend_swatch(color: Rgba, label: &'static str) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_1()
        .child(div().size_2().rounded_sm().bg(color))
        .child(label)
}

fn axis_label(top: f32, text: impl IntoElement) -> Div {
    div()
        .absolute()
        .top(px(top))
        .text_xs()
        .text_color(rgb(DIM))
        .child(text)
}

fn paint_stacked(bounds: gpui::Bounds<gpui::Pixels>, samples: &[MemSample], window: &mut Window) {
    let width = f32::from(bounds.size.width);
    let height = f32::from(bounds.size.height);
    let Some(geo) = stacked_geometry(samples, width, height) else {
        return;
    };
    let origin = bounds.origin;
    let to_point = |(x, y): (f32, f32)| point(origin.x + px(x), origin.y + px(y));
    let mut paint_layer = |vertices: &[(f32, f32)], color: Rgba| {
        let points: Vec<_> = vertices.iter().copied().map(to_point).collect();
        let mut builder = PathBuilder::fill();
        builder.add_polygon(&points, true);
        if let Ok(path) = builder.build() {
            window.paint_path(path, color);
        }
    };
    paint_layer(&geo.graphics, rgb(VIDEO));
    paint_layer(&geo.compute, rgb(LLM));
    paint_layer(&geo.other, rgb(OTHER));
    // Horizontal gridlines every 500 MiB, 1px, over the bands.
    for v in grid_ticks(geo.y_max) {
        let y = height - (v as f32 / geo.y_max as f32) * height;
        paint_layer(
            &[(0.0, y), (width, y), (width, y + 1.0), (0.0, y + 1.0)],
            rgb(BORDER),
        );
    }
}

/// Utilization and power side by side under the memory graph, both plotted
/// as a percentage of a stable ceiling — utilization of 100%, power of the
/// enforced power limit — so the axis never jumps as usage swings.
fn render_small_graphs(gpu: &super::GpuSnapshot, samples: &[MemSample]) -> impl IntoElement {
    let util: Vec<f32> = samples.iter().map(|s| s.util as f32).collect();
    let power_max = if gpu.power_limit > 0 {
        gpu.power_limit as f32
    } else {
        // No limit reported: fall back to the window peak, still shown as %.
        samples
            .iter()
            .map(|s| s.power as f32)
            .fold(0.0_f32, f32::max)
            .max(1.0)
    };
    let power_pct: Vec<f32> = samples
        .iter()
        .map(|s| s.power as f32 / power_max * 100.0)
        .collect();
    let power_label = if gpu.power_limit > 0 {
        format!("{}/{}W", gpu.power_usage, gpu.power_limit)
    } else {
        format!("{}W", gpu.power_usage)
    };
    div()
        .flex()
        .gap_2()
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .gap_0p5()
                .child(
                    div()
                        .text_color(rgb(TEXT))
                        .child(format!("{}%", gpu.utilization)),
                )
                .child(
                    div().h(px(88.)).w_full().child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                paint_area(bounds, &util, 100.0, rgb(UTIL), window);
                            },
                        )
                        .size_full(),
                    ),
                )
                .child(time_axis(samples))
                .child(div().text_xs().text_color(rgb(DIM)).child("utilization %")),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .gap_0p5()
                .child(div().text_color(rgb(TEXT)).child(power_label))
                .child(
                    div().h(px(88.)).w_full().child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                paint_area(bounds, &power_pct, 100.0, rgb(POWER), window);
                            },
                        )
                        .size_full(),
                    ),
                )
                .child(time_axis(samples))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(DIM))
                        .child(if gpu.power_limit > 0 {
                            format!("power % of {}W", gpu.power_limit)
                        } else {
                            "power % of peak".to_string()
                        }),
                ),
        )
}

/// Relative-time axis under a graph: tick labels ("−5m" …) spread across
/// Relative-time axis under a graph: tick labels ("−5m" …) spread across
/// the width with "now" at the right edge. A flex row with justify_between
/// — absolute positioning proved invisible in gpui. Empty (just "now")
/// while the history is under a minute.
/// Relative-time axis under a graph: each tick is a small vertical stroke
/// over its label ("-5m"), spread across the width with "now" at the right
/// Time ruler under a graph: a canvas strip painting minor strokes (10s),
/// medium (30s) and major (1min) ticks plus 10-minute labels and "now".
/// Painted rather than laid out — the fractions must line up with the graph
/// above, and absolute element positioning proved unreliable in gpui.
fn time_axis(samples: &[MemSample]) -> Canvas<()> {
    time_axis_span(
        samples.first().map(|s| s.at).unwrap_or(0),
        samples.last().map(|s| s.at).unwrap_or(0),
    )
}

fn time_axis_span(first_at: u64, last_at: u64) -> Canvas<()> {
    canvas(
        |_, _, _| {},
        move |bounds, _, window, cx| paint_time_axis(bounds, first_at, last_at, window, cx),
    )
    .h(px(24.))
    .w_full()
}

fn paint_time_axis(
    bounds: gpui::Bounds<gpui::Pixels>,
    first_at: u64,
    last_at: u64,
    window: &mut Window,
    cx: &mut App,
) {
    let width = f32::from(bounds.size.width);
    // A zero-width bounds (first paint after unhide) would make the tick
    // clamp below panic: clamp(0.0, -1.0).
    if width < 1.0 {
        return;
    }
    let origin = bounds.origin;
    let span = last_at.saturating_sub(first_at);
    let dim = Hsla::from(rgb(DIM));
    let font = Font {
        family: "Segoe UI".into(),
        features: FontFeatures::default(),
        fallbacks: None,
        weight: FontWeight::default(),
        style: FontStyle::default(),
    };
    let paint_stroke = |window: &mut Window, x: f32, h: f32| {
        let points = [
            point(origin.x + px(x), origin.y),
            point(origin.x + px(x), origin.y + px(h)),
            point(origin.x + px(x + 1.0), origin.y + px(h)),
            point(origin.x + px(x + 1.0), origin.y),
        ];
        let mut builder = PathBuilder::fill();
        builder.add_polygon(&points, true);
        if let Ok(path) = builder.build() {
            window.paint_path(path, dim);
        }
    };
    for (frac, kind) in time_ruler(span) {
        paint_stroke(
            window,
            (frac * width).clamp(0.0, width - 1.0),
            kind.stroke_px(),
        );
    }
    let paint_label = |window: &mut Window, cx: &mut App, text: &str, anchor: Option<f32>| {
        let shaped = window.text_system().shape_line(
            SharedString::from(text.to_string()),
            px(11.),
            &[TextRun {
                len: text.len(),
                font: font.clone(),
                color: dim,
                background_color: None,
                underline: None,
                strikethrough: None,
            }],
            None,
        );
        let text_width = f32::from(shaped.width);
        // Some: centered on the tick's fraction; None: flush right.
        let x = match anchor {
            Some(frac) => frac * width - text_width / 2.0,
            None => width - text_width,
        };
        let _ = shaped.paint(
            point(
                origin.x + px(x.clamp(0.0, (width - text_width).max(0.0))),
                origin.y + px(12.),
            ),
            px(14.),
            window,
            cx,
        );
    };
    // Minute labels, centered under their major stroke.
    for (frac, label) in time_axis_labels(span) {
        paint_label(window, cx, &label, Some(frac));
    }
    // "now" hugs the right edge, under the newest sample.
    paint_label(window, cx, "now", None);
}

fn paint_area(
    bounds: gpui::Bounds<gpui::Pixels>,
    values: &[f32],
    v_max: f32,
    color: Rgba,
    window: &mut Window,
) {
    let width = f32::from(bounds.size.width);
    let height = f32::from(bounds.size.height);
    let Some(vertices) = area_geometry(values, v_max, width, height) else {
        return;
    };
    let origin = bounds.origin;
    let points: Vec<_> = vertices
        .iter()
        .copied()
        .map(|(x, y)| point(origin.x + px(x), origin.y + px(y)))
        .collect();
    let mut builder = PathBuilder::fill();
    builder.add_polygon(&points, true);
    if let Ok(path) = builder.build() {
        window.paint_path(path, color);
    }
}

fn render_process_list(
    cx: &mut Context<GpuMonitor>,
    scroll: &gpui::ScrollHandle,
    rows: &[(usize, &super::GpuProc)],
    selected: Option<usize>,
    sort_key: SortKey,
    sort_asc: bool,
) -> impl IntoElement {
    let outer = div().flex().flex_col().flex_1().min_h_0().relative();
    let mut list = div()
        .id("process-list")
        .flex()
        .flex_col()
        .size_full()
        .bg(rgb(CARD))
        .border_1()
        .border_color(rgb(BORDER))
        .rounded_md()
        .p_2()
        .overflow_y_scroll()
        .track_scroll(scroll);

    if rows.is_empty() {
        list = list
            .items_center()
            .justify_center()
            .text_color(rgb(DIM))
            .child("No GPU processes");
        return outer.child(list);
    }

    list = list.child(
        div()
            .flex()
            .gap_3()
            .text_color(rgb(DIM))
            .border_b_1()
            .border_color(rgb(BORDER))
            .pb_1()
            .child(sort_header(
                cx,
                "hdr-pid",
                "PID",
                SortKey::Pid,
                sort_key,
                sort_asc,
                Some(px(70.)),
            ))
            .child(sort_header(
                cx,
                "hdr-mem",
                "GPU-Mem",
                SortKey::Memory,
                sort_key,
                sort_asc,
                Some(px(80.)),
            ))
            .child(sort_header(
                cx,
                "hdr-kind",
                "Type",
                SortKey::Kind,
                sort_key,
                sort_asc,
                Some(px(64.)),
            ))
            .child(sort_header(
                cx,
                "hdr-name",
                "Name",
                SortKey::Name,
                sort_key,
                sort_asc,
                Some(px(180.)),
            ))
            .child(sort_header(
                cx,
                "hdr-util",
                "GPU%",
                SortKey::Util,
                sort_key,
                sort_asc,
                Some(px(56.)),
            )),
    );

    for (index, (gpu_index, process)) in rows.iter().enumerate() {
        let mem = if process.used_gpu_memory == 0 {
            "—".to_string()
        } else {
            format_memory(process.used_gpu_memory)
        };
        let util = match process.sm_util {
            Some(u) => format!("{u}%"),
            None => "—".to_string(),
        };
        // Selection is keyed by (gpu, pid), not row: the row a process
        // occupies can change between polls.
        let (row_gpu, row_pid) = (*gpu_index, process.pid);
        let row = div()
            .id(SharedString::from(format!("proc-row-{index}")))
            .on_click(cx.listener(move |view, _, _, cx| {
                view.selected = Some((row_gpu, row_pid));
                cx.notify();
            }))
            .cursor_pointer()
            .flex()
            .gap_3()
            .py_0p5()
            .when(selected == Some(index), |el| el.bg(rgb(SELECT_BG)))
            .child(div().w(px(70.)).child(process.pid.to_string()))
            .child(div().w(px(80.)).child(mem))
            .child(
                div()
                    .w(px(64.))
                    .text_color(kind_color(process.kind))
                    .child(kind_label(process.kind)),
            )
            .child(
                div()
                    .w(px(180.))
                    .text_ellipsis()
                    .child(process.name.clone()),
            )
            .child(div().w(px(56.)).child(util));
        list = list.child(row);
    }
    outer.child(list).child(scrollbar_thumb(scroll))
}

/// Right-edge thumb overlay for the process list — decorative (the wheel and
/// the keyboard do the scrolling), but it makes the scroll extent visible.
fn scrollbar_thumb(scroll: &gpui::ScrollHandle) -> impl IntoElement {
    let scroll = scroll.clone();
    canvas(
        move |_, _, _| {},
        move |bounds, _, window, _| {
            let viewport = f32::from(bounds.size.height);
            let max = f32::from(scroll.max_offset().height);
            // Below the thumb minimum the clamp would invert (min > max)
            // and panic — the same zero-bounds crash class as the time axis.
            if viewport < 24.0 || max <= 1.0 {
                return;
            }
            let content = viewport + max;
            let thumb_len = (viewport * viewport / content).clamp(24.0, viewport);
            let y = f32::from(scroll.offset().y) / max * (viewport - thumb_len);
            let thumb = gpui::Bounds {
                origin: point(
                    bounds.origin.x + px(f32::from(bounds.size.width) - 6.0),
                    bounds.origin.y + px(y),
                ),
                size: gpui::size(px(4.0), px(thumb_len)),
            };
            window.paint_quad(gpui::fill(thumb, rgb(DIM)));
        },
    )
    .absolute()
    .top_0()
    .bottom_0()
    .right_0()
    .w(px(8.))
}

/// Clickable column header; the active column shows its sort direction.
fn sort_header(
    cx: &mut Context<GpuMonitor>,
    id: &'static str,
    label: &'static str,
    key: SortKey,
    active: SortKey,
    asc: bool,
    width: Option<Pixels>,
) -> Stateful<Div> {
    let arrow = if active == key {
        if asc { " ▲" } else { " ▼" }
    } else {
        ""
    };
    let mut cell = div()
        .id(id)
        .on_click(cx.listener(move |view, _, _, _| view.toggle_sort(key)))
        .cursor_pointer();
    if let Some(w) = width {
        cell = cell.w(w);
    }
    cell.child(format!("{label}{arrow}"))
}
