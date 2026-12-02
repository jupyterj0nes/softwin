//! A window drawn without a GPU, for egui applications.
//!
//! winit for the window, egui-winit for the input and the viewport commands, a
//! CPU rasteriser ([`soft`]) for the pixels, softbuffer to hand them to the
//! system (GDI on Windows, which a remote desktop carries well).
//!
//! Over RDP or on a machine without a GPU driver, Windows draws OpenGL and
//! Direct3D in software (the generic OpenGL 1.1 driver, WARP); a frame of a
//! busy egui window costs 150 ms or more there. This rasteriser is made for
//! egui's meshes, keeps what it rasterised and only redraws the tiles that
//! change: measured over RDP on a 2-vCPU server, about 22 ms a frame at
//! 1460 x 900.
//!
//! One window, no child viewports. Frames are drawn on demand, as egui asks,
//! and at most [`MAX_FPS`] a second when a frame is cheap, [`MIN_FPS`] when it
//! is not: a CPU drawing frames is a CPU not doing anything else.
//!
//! ```no_run
//! struct App;
//! impl softwin::SoftApp for App {
//!     fn frame(&mut self, ui: &mut egui::Ui) {
//!         ui.label("drawn by the CPU");
//!     }
//! }
//! let ctx = egui::Context::default();
//! let window = egui::ViewportBuilder::default().with_title("Hello").with_inner_size([640.0, 400.0]);
//! softwin::run(window, ctx, App).unwrap();
//! ```
//!
//! The same `frame` can be called from `eframe::App::ui`, so one application
//! runs on a GPU where there is one and on this window where there is not;
//! [`should_draw_on_cpu`] says which the machine calls for.
//!
//! For measuring: `SOFTWIN_BENCH=scroll|hover|leap[:frames[:wait_ms]]` makes
//! the window drive itself and print its frame times, `SOFTWIN_VIEW_DEBUG`
//! prints where a frame's time goes, `SOFTWIN_VERIFY` draws every frame a
//! second time whole and reports any pixel that differs.

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop)]

#[allow(clippy::all, clippy::non_minimal_cfg)]
pub mod soft;
mod machine;

pub use machine::{basic_display_only, display_adapters, remote_session, should_draw_on_cpu};
pub use soft::simd_name;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{ViewportId, ViewportInfo};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowId};

use crate::soft::{BufferMutRef, ColorFieldOrder, EguiSoftwareRender};

/// Frames a second at most.
/// The most frames a second, when a frame is cheap: the gap between two frames is twice
/// what the last ones took (the window never takes more than half a core), between a
/// sixtieth and a thirtieth of a second. It was thirty whatever the machine: a wheel or a
/// key waited up to 33 ms for its frame on a machine that draws one in 8.
pub const MAX_FPS: u32 = 60;
/// The fewest frames a second the window settles for when a frame is costly.
pub const MIN_FPS: u32 = 30;

/// What the window shows: one call per frame, as `eframe::App::ui`.
pub trait SoftApp {
    /// One frame of the window.
    fn frame(&mut self, ui: &mut egui::Ui);
    /// The window is closing.
    fn on_exit(&mut self) {}
    /// A benchmark (`SOFTWIN_BENCH`) is about to run: an application that
    /// times the pieces of its frame starts doing so.
    fn bench_started(&mut self) {}
    /// The warm-up of the benchmark is over: what was timed so far is forgotten.
    fn bench_reset(&mut self) {}
    /// The benchmark ended after `frames` frames: lines the application adds
    /// to the report (where its own time went).
    fn bench_report(&mut self, _frames: usize) -> Vec<String> {
        Vec::new()
    }
}

enum UserEvent {
    /// egui wants a frame at this time (a repaint asked from another thread too)
    RepaintAt(Instant),
}

struct Gfx {
    window: Arc<Window>,
    state: egui_winit::State,
    surface: softbuffer::Surface<Arc<Window>, Arc<Window>>,
    // kept alive with the surface
    _context: softbuffer::Context<Arc<Window>>,
}

struct Runner<A: SoftApp> {
    ctx: egui::Context,
    builder: egui::ViewportBuilder,
    app: A,
    gfx: Option<Gfx>,
    info: ViewportInfo,
    render: EguiSoftwareRender,
    /// the frame in BGRA, drawn over the background each time
    pixels: Vec<[u8; 4]>,
    background: [u8; 4],
    next_repaint: Option<Instant>,
    last_paint: Instant,
    min_gap: Duration,
    /// What the last frames took, in seconds (smoothed).
    frame_cost: f64,
    error: Option<String>,
    /// `SOFTWIN_VIEW_DEBUG`: where a frame's time goes (ui,
    /// tessellate, raster, present), summed and written to the log every two seconds
    timing: Option<([f64; 4], u32, Instant)>,
    /// `SOFTWIN_BENCH`: the window drives itself and measures its frames
    bench: Option<Bench>,
    /// The next frame is written whole: the first one, and after the system asked for the
    /// window to be drawn again.
    whole: bool,
    /// The redraw on its way is the one this loop asked for (any other comes from the
    /// system: the window was uncovered, and what it shows has to be handed over again).
    asked: bool,
    /// `SOFTWIN_VERIFY`: every frame is also drawn whole by a second rasteriser and
    /// compared with the one kept from frame to frame; a difference is a warning in the log.
    verify: Option<(EguiSoftwareRender, Vec<[u8; 4]>, u64, u64)>,
}

/// A measured run, for a remote desktop's numbers without a remote desktop and without a
/// hand on the mouse: `SOFTWIN_BENCH=scroll|hover|leap[:frames[:wait_ms]]`. After
/// `wait_ms` (12 s: the case loads; 0 to measure while it loads) the window feeds itself
/// one input a frame: the wheel over the middle of the view (`scroll`), the pointer
/// travelling across it (`hover`), or the wheel thrown far up and down the table, a
/// different place of the timeline every frame (`leap`: what dragging the scroll bar
/// asks, rows that were never on screen and, on disk, never in memory). It does so for
/// `frames` frames (300), writes where the time of a frame went to the log (AC-less,
/// `[bench]`: the mean, then how the frames spread and what the slowest one was) and
/// closes.
struct Bench {
    scroll: bool,
    leap: bool,
    /// What every frame took, and the stages of the slowest.
    all: Vec<f32>,
    slowest: [f64; 4],
    frames: u32,
    done: u32,
    start: Instant,
    sum: [f64; 4],
    max: [f64; 4],
    worst: f64,
    over_33: u32,
}

impl Bench {
    fn from_env() -> Option<Bench> {
        let v = std::env::var("SOFTWIN_BENCH").ok()?;
        let mut it = v.split(':');
        let (scroll, leap) = match it.next()?.trim() {
            "scroll" => (true, false),
            "leap" => (true, true),
            "hover" => (false, false),
            _ => return None,
        };
        let frames = it.next().and_then(|n| n.trim().parse().ok()).unwrap_or(300u32).max(1);
        let wait = it.next().and_then(|n| n.trim().parse().ok()).unwrap_or(12_000u64);
        Some(Bench { scroll, leap, all: Vec::with_capacity(frames as usize), slowest: [0.0; 4], frames, done: 0, start: Instant::now() + Duration::from_millis(wait), sum: [0.0; 4], max: [0.0; 4], worst: 0.0, over_33: 0 })
    }

    fn running(&self) -> bool {
        Instant::now() >= self.start && self.done < self.frames
    }
}

/// Run `app` in a window built from `builder` until it is closed.
/// The thread that draws goes before the ones that work. Drawn by the CPU, a frame is this
/// thread's work, and it shares the processors with the threads that read a CSV, join a
/// timeline or run a filter: on a small machine (a remote desktop server with two virtual
/// processors) they took its turn, and a table scrolled at a quarter of its speed while a
/// timeline loaded. It works for a few milliseconds a frame and then waits, so the others
/// lose little.
fn draw_before_work() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
        // SAFETY: the pseudo-handle of this thread, and a priority of the documented set.
        let ok = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        if ok == 0 {
            log::debug!("software window: the priority of the drawing thread could not be raised");
        }
    }
}

/// Opens the window described by `builder` on the egui context `ctx` and runs `app` in
/// it until it is closed. The context is the one the application set its style on.
pub fn run<A: SoftApp + 'static>(builder: egui::ViewportBuilder, ctx: egui::Context, app: A) -> Result<(), String> {
    draw_before_work();
    let event_loop = EventLoop::<UserEvent>::with_user_event().build().map_err(|e| format!("window system: {}", e))?;
    let proxy: EventLoopProxy<UserEvent> = event_loop.create_proxy();
    ctx.set_request_repaint_callback(move |info| {
        let _ = proxy.send_event(UserEvent::RepaintAt(Instant::now() + info.delay));
    });
    let fill = ctx.global_style().visuals.panel_fill;
    let mut runner = Runner {
        ctx,
        builder,
        app,
        gfx: None,
        info: ViewportInfo::default(),
        render: EguiSoftwareRender::new(ColorFieldOrder::Bgra),
        pixels: Vec::new(),
        background: [fill.b(), fill.g(), fill.r(), 255],
        next_repaint: Some(Instant::now()),
        last_paint: Instant::now() - Duration::from_secs(1),
        min_gap: Duration::from_secs_f64(1.0 / MIN_FPS as f64),
        frame_cost: 0.0,
        error: None,
        timing: std::env::var_os("SOFTWIN_VIEW_DEBUG").map(|_| ([0.0; 4], 0, Instant::now())),
        bench: Bench::from_env(),
        whole: true,
        asked: false,
        verify: std::env::var_os("SOFTWIN_VERIFY").map(|_| (EguiSoftwareRender::new(ColorFieldOrder::Bgra), Vec::new(), 0, 0)),
    };
    if runner.bench.is_some() {
        runner.app.bench_started();
    }
    event_loop.run_app(&mut runner).map_err(|e| format!("window system: {}", e))?;
    match runner.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

impl<A: SoftApp> Runner<A> {
    fn create(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let window = Arc::new(egui_winit::create_window(&self.ctx, event_loop, &self.builder).map_err(|e| format!("cannot open the window: {}", e))?);
        let state = egui_winit::State::new(self.ctx.clone(), ViewportId::ROOT, event_loop, Some(window.scale_factor() as f32), window.theme(), None);
        let context = softbuffer::Context::new(window.clone()).map_err(|e| format!("software surface: {}", e))?;
        let surface = softbuffer::Surface::new(&context, window.clone()).map_err(|e| format!("software surface: {}", e))?;
        egui_winit::update_viewport_info(&mut self.info, &self.ctx, &window, true);
        self.gfx = Some(Gfx { window, state, surface, _context: context });
        self.next_repaint = Some(Instant::now());
        Ok(())
    }

    fn paint(&mut self, event_loop: &ActiveEventLoop) {
        let Some(gfx) = self.gfx.as_mut() else { return };
        // the frame cap counts from the start of a frame, not its end
        let started = Instant::now();
        let window = gfx.window.clone();
        egui_winit::update_viewport_info(&mut self.info, &self.ctx, &window, false);
        let mut raw = gfx.state.take_egui_input(&window);
        raw.viewports.insert(ViewportId::ROOT, self.info.clone());
        // a measured run feeds itself: the wheel over the view, or the pointer across it
        let benching = self.bench.as_ref().is_some_and(|b| b.running());
        if benching && self.bench.as_ref().is_some_and(|b| b.done == 0) {
            // what the frames before the measured ones cost is not counted
            self.app.bench_reset();
        }
        if let Some(b) = self.bench.as_ref().filter(|_| benching) {
            let area = self.ctx.content_rect();
            let k = b.done as f32 / b.frames as f32;
            if b.scroll {
                raw.events.push(egui::Event::PointerMoved(egui::pos2(area.left() + area.width() * 0.68, area.top() + area.height() * 0.62)));
                let (unit, dy) = if b.leap {
                    // far down, then less far up, by tens of millions of pixels: a place
                    // of the table that has nothing to do with the last, every frame
                    let far = 9.0e6 + (b.done % 7) as f32 * 1.3e6;
                    (egui::MouseWheelUnit::Point, if b.done % 3 == 2 { far * 1.7 } else { -far })
                } else {
                    (egui::MouseWheelUnit::Line, -2.0)
                };
                raw.events.push(egui::Event::MouseWheel { unit, delta: egui::vec2(0.0, dy), phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Wheel, modifiers: egui::Modifiers::NONE });
            } else {
                let a = k * std::f32::consts::TAU * 3.0;
                raw.events.push(egui::Event::PointerMoved(egui::pos2(area.left() + area.width() * (0.55 + 0.35 * a.cos()), area.top() + area.height() * (0.5 + 0.35 * a.sin()))));
            }
        }
        self.info.events.clear();
        let t_ui = Instant::now();
        let app = &mut self.app;
        let mut out = self.ctx.run_ui(raw, |ui| app.frame(ui));
        // The texture changes of the frame, cleared when the frame is over: egui checks
        // (in a build with debug assertions) that none is dropped unseen, and the
        // rasteriser reads them without taking them.
        struct Seen(egui::TexturesDelta);
        impl Drop for Seen {
            fn drop(&mut self) {
                self.0.clear();
            }
        }
        let textures = Seen(std::mem::take(&mut out.textures_delta));
        let ui_ms = t_ui.elapsed().as_secs_f64() * 1000.0;
        gfx.state.handle_platform_output(&window, out.platform_output);

        let mut actions = Vec::new();
        let mut delay = Duration::MAX;
        let mut viewport_output = out.viewport_output;
        if let Some(vo) = viewport_output.remove(&ViewportId::ROOT) {
            delay = vo.repaint_delay;
            egui_winit::process_viewport_commands(&self.ctx, &mut self.info, vo.commands, &window, &mut actions);
        }
        if self.info.events.iter().any(|e| matches!(e, egui::ViewportEvent::Close)) {
            self.app.on_exit();
            event_loop.exit();
            return;
        }

        // the pixels
        let size = window.inner_size();
        if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
            let (wu, hu) = (w.get() as usize, h.get() as usize);
            let t_tess = Instant::now();
            let prims = self.ctx.tessellate(out.shapes, out.pixels_per_point);
            let tess_ms = t_tess.elapsed().as_secs_f64() * 1000.0;
            let t_raster = Instant::now();
            // The frame is kept from one to the next: only the tiles whose picture changed
            // are written again, and only their rows go to the screen. A frame equal to the
            // one before costs the interface and nothing else.
            let resized = self.pixels.len() != wu * hu;
            if resized {
                self.pixels = vec![self.background; wu * hu];
            }
            let whole = resized || std::mem::take(&mut self.whole);
            let changed = {
                let mut target = BufferMutRef::new(&mut self.pixels, wu, hu);
                self.render.render_changed(&mut target, self.background, &prims, &textures.0, out.pixels_per_point, whole)
            };
            if let Some((check, scratch, frames, bad)) = self.verify.as_mut() {
                scratch.clear();
                scratch.resize(wu * hu, self.background);
                {
                    let mut target = BufferMutRef::new(scratch, wu, hu);
                    // the reference keeps nothing: every primitive drawn again, where it is
                    check.forget();
                    check.render(&mut target, &prims, &textures.0, out.pixels_per_point);
                }
                let differ = scratch.iter().zip(self.pixels.iter()).filter(|(a, b)| a != b).count();
                *frames += 1;
                if differ > 0 {
                    *bad += 1;
                    log::warn!("software window: frame {frames} differs from the whole drawing in {differ} pixel(s) ({bad} frame(s) so far)");
                } else if *frames % 300 == 0 {
                    log::info!("software window: {frames} frames checked against the whole drawing, {bad} different");
                }
            }
            let raster_ms = t_raster.elapsed().as_secs_f64() * 1000.0;
            let t_present = Instant::now();
            match gfx.surface.resize(w, h).and_then(|_| gfx.surface.buffer_mut()) {
                Ok(mut buf) => {
                    // the system's buffer still holds what was presented last (age 1): only the
                    // rows that changed are copied into it; any other age, the whole frame
                    let kept = buf.age() == 1 && !whole;
                    let rows = match (kept, changed) {
                        (true, Some(r)) => Some(r),
                        (true, None) => None,
                        (false, _) => Some((0, hu)),
                    };
                    if let Some((y0, y1)) = rows {
                        for (dst, p) in buf[y0 * wu..y1 * wu].iter_mut().zip(self.pixels[y0 * wu..y1 * wu].iter()) {
                            // BGRA bytes are 0xAARRGGBB read as a little-endian word: one load and
                            // a mask, which the compiler turns into a copy of whole vectors
                            *dst = u32::from_le_bytes(*p) & 0x00ff_ffff;
                        }
                    }
                    let shown = match rows.and_then(|(y0, y1)| NonZeroU32::new((y1 - y0) as u32).map(|n| (y0, n))) {
                        // a frame equal to the last, asked for by the system or by a timer:
                        // nothing to hand over
                        None => Ok(()),
                        Some((y0, n)) if kept => buf.present_with_damage(&[softbuffer::Rect { x: 0, y: y0 as u32, width: w, height: n }]),
                        Some(_) => buf.present(),
                    };
                    if let Err(e) = shown {
                        log::warn!("software window: {}", e);
                    }
                }
                Err(e) => log::warn!("software window: {}", e),
            }
            let present_ms = t_present.elapsed().as_secs_f64() * 1000.0;
            if let Some(b) = self.bench.as_mut().filter(|_| benching) {
                let stages = [ui_ms, tess_ms, raster_ms, present_ms];
                for i in 0..4 {
                    b.sum[i] += stages[i];
                    b.max[i] = b.max[i].max(stages[i]);
                }
                let total: f64 = stages.iter().sum();
                if total > b.worst {
                    b.slowest = stages;
                }
                b.all.push(total as f32);
                b.worst = b.worst.max(total);
                b.over_33 += u32::from(total > 33.4);
                b.done += 1;
                if b.done == b.frames {
                    let k = b.frames as f64;
                    let mean: f64 = b.sum.iter().sum::<f64>() / k;
                    let line = format!(
                        "[bench] {} · {} frames at {}x{} px · {:.1} ms a frame ({:.0} a second if uncapped), worst {:.1} ms, {} over 33 ms · ui {:.1} (max {:.1}) · tessellate {:.1} (max {:.1}) · raster {:.1} (max {:.1}) · present {:.1} (max {:.1})",
                        if b.leap {
                            "leap"
                        } else if b.scroll {
                            "scroll"
                        } else {
                            "hover"
                        },
                        b.frames,
                        wu,
                        hu,
                        mean,
                        1000.0 / mean.max(0.001),
                        b.worst,
                        b.over_33,
                        b.sum[0] / k,
                        b.max[0],
                        b.sum[1] / k,
                        b.max[1],
                        b.sum[2] / k,
                        b.max[2],
                        b.sum[3] / k,
                        b.max[3]
                    );
                    log::info!("{line}");
                    eprintln!("{line}");
                    // how the frames spread: a mean hides the frame that stalls
                    let mut sorted = b.all.clone();
                    sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
                    let at = |q: f64| sorted[((sorted.len() as f64 * q) as usize).min(sorted.len() - 1)];
                    let over = |ms: f32| sorted.iter().filter(|&&t| t > ms).count();
                    let spread = format!(
                        "[bench] spread: half the frames under {:.1} ms, 95 % under {:.1}, 99 % under {:.1} · over 16.7 ms: {}, over 33: {}, over 100: {} · the slowest: ui {:.1}, tessellate {:.1}, raster {:.1}, present {:.1}",
                        at(0.50),
                        at(0.95),
                        at(0.99),
                        over(16.7),
                        over(33.4),
                        over(100.0),
                        b.slowest[0],
                        b.slowest[1],
                        b.slowest[2],
                        b.slowest[3]
                    );
                    log::info!("{spread}");
                    eprintln!("{spread}");
                    let frames = b.frames;
                    for line in self.app.bench_report(frames as usize) {
                        log::info!("{line}");
                        eprintln!("{line}");
                    }
                }
            }
            if let Some((sum, n, since)) = self.timing.as_mut() {
                for (s, v) in sum.iter_mut().zip([ui_ms, tess_ms, raster_ms, present_ms]) {
                    *s += v;
                }
                *n += 1;
                if since.elapsed().as_secs_f32() >= 2.0 {
                    let k = *n as f64;
                    log::info!("[soft] {} frame(s): ui {:.1} ms · tessellate {:.1} · raster {:.1} · present {:.1} · {}x{} px", n, sum[0] / k, sum[1] / k, sum[2] / k, sum[3] / k, wu, hu);
                    eprintln!("[soft] {} frame(s): ui {:.1} ms · tessellate {:.1} · raster {:.1} · present {:.1} · {}x{} px", n, sum[0] / k, sum[1] / k, sum[2] / k, sum[3] / k, wu, hu);
                    *sum = [0.0; 4];
                    *n = 0;
                    *since = Instant::now();
                }
            }
            // what was asked of the frame: screenshots get these pixels
            let mut shot: Option<Arc<egui::ColorImage>> = None;
            for action in actions {
                match action {
                    egui_winit::ActionRequested::Screenshot(callback) => {
                        let image = shot
                            .get_or_insert_with(|| {
                                let rgba: Vec<u8> = self.pixels.iter().flat_map(|p| [p[2], p[1], p[0], 255]).collect();
                                Arc::new(egui::ColorImage::from_rgba_unmultiplied([wu, hu], &rgba))
                            })
                            .clone();
                        callback.complete(image);
                    }
                    egui_winit::ActionRequested::Cut => gfx.state.egui_input_mut().events.push(egui::Event::Cut),
                    egui_winit::ActionRequested::Copy => gfx.state.egui_input_mut().events.push(egui::Event::Copy),
                    egui_winit::ActionRequested::Paste => {
                        if let Some(text) = gfx.state.clipboard_text() {
                            let text = text.replace("\r\n", "\n");
                            if !text.is_empty() {
                                gfx.state.egui_input_mut().events.push(egui::Event::Paste(text));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        self.last_paint = started;
        // what a frame takes, smoothed, sets the gap to the next
        let took = started.elapsed().as_secs_f64();
        self.frame_cost = if self.frame_cost == 0.0 { took } else { self.frame_cost * 0.8 + took * 0.2 };
        self.min_gap = Duration::from_secs_f64((self.frame_cost * 2.0).clamp(1.0 / MAX_FPS as f64, 1.0 / MIN_FPS as f64));
        if delay < Duration::from_secs(3600) {
            self.want_repaint(self.last_paint + delay);
        }
        // a measured run: the next frame at once while it lasts, the window closed after it
        if let Some(b) = self.bench.as_ref() {
            if b.done >= b.frames {
                self.app.on_exit();
                event_loop.exit();
            } else {
                let at = if b.running() { Instant::now() } else { b.start };
                self.want_repaint(at);
            }
        }
    }

    fn want_repaint(&mut self, at: Instant) {
        self.next_repaint = Some(match self.next_repaint {
            Some(t) if t < at => t,
            _ => at,
        });
    }
}

impl<A: SoftApp> ApplicationHandler<UserEvent> for Runner<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_none() {
            if let Err(e) = self.create(event_loop) {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::RepaintAt(at) => self.want_repaint(at),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gfx) = self.gfx.as_mut() else { return };
        match &event {
            WindowEvent::CloseRequested => {
                self.app.on_exit();
                event_loop.exit();
                return;
            }
            WindowEvent::RedrawRequested => {
                if !std::mem::take(&mut self.asked) {
                    self.whole = true;
                }
                self.paint(event_loop);
                return;
            }
            // uncovered, restored or moved: what the system holds of the window may be gone
            WindowEvent::Occluded(false) | WindowEvent::Focused(true) | WindowEvent::Moved(_) => {
                self.whole = true;
            }
            _ => {}
        }
        let window = gfx.window.clone();
        let response = gfx.state.on_window_event(&window, &event);
        if response.repaint || matches!(event, WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. }) {
            self.want_repaint(Instant::now());
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(gfx) = self.gfx.as_ref() else { return };
        match self.next_repaint {
            Some(at) => {
                // never sooner than the frame cap allows
                let at = at.max(self.last_paint + self.min_gap);
                if at <= Instant::now() {
                    self.next_repaint = None;
                    self.asked = true;
                    gfx.window.request_redraw();
                    event_loop.set_control_flow(ControlFlow::Wait);
                } else {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(at));
                }
            }
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }
}
