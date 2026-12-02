# softwin

[![crates.io](https://img.shields.io/crates/v/softwin.svg)](https://crates.io/crates/softwin) [![docs.rs](https://img.shields.io/docsrs/softwin)](https://docs.rs/softwin)

A window drawn without a GPU, for [egui](https://github.com/emilk/egui) applications.

Over a remote desktop, or on a server or a VM with no GPU driver, Windows draws OpenGL and Direct3D with the CPU pretending to be a GPU. An egui window that is smooth on a laptop then takes 150 ms or more a frame. softwin draws the same window with the CPU outright: winit for the window, a rasteriser made for egui's meshes that keeps what it drew and redraws only the tiles that changed, and softbuffer to hand the pixels to the system. Measured over RDP on a 2-vCPU server: about 22 ms a frame at 1460 x 900.

## Use

```toml
[dependencies]
softwin = "0.1"
egui = "0.37"
```

```rust
struct App;

impl softwin::SoftApp for App {
    fn frame(&mut self, ui: &mut egui::Ui) {
        ui.label("drawn by the CPU");
    }
}

fn main() -> Result<(), String> {
    let ctx = egui::Context::default();
    let window = egui::ViewportBuilder::default().with_title("Hello").with_inner_size([640.0, 400.0]);
    softwin::run(window, ctx, App)
}
```

`frame` is the same call as `eframe::App::ui`, so one application runs on a GPU where there is one and on this window where there is not:

```rust
let (on_cpu, why) = softwin::should_draw_on_cpu();   // a remote desktop session, or no GPU driver
if on_cpu {
    softwin::run(window, ctx, app)?;
} else {
    // eframe::run_native(...), and softwin::run if OpenGL cannot open the window
}
```

## What it does and does not

- One window, no child viewports.
- Input, clipboard, drag and drop, viewport commands and screenshots as egui-winit gives them.
- Frames are drawn when egui asks, at most 60 a second when a frame is cheap and 30 when it is not: a CPU drawing frames is a CPU not doing anything else.
- No paint callbacks (there is no GPU to run them).
- SSE4.1, AVX2 and NEON paths, chosen when the window opens (`softwin::simd_name()` says which).

## Measuring

| Variable | What it does |
|---|---|
| `SOFTWIN_BENCH=scroll\|hover\|leap[:frames[:wait_ms]]` | The window drives itself and prints its frame times. |
| `SOFTWIN_VIEW_DEBUG` | Prints where a frame's time goes. |
| `SOFTWIN_VERIFY` | Every frame is also drawn whole by a second rasteriser; any pixel that differs is reported. |
| `SOFTWIN_NOSHIFT` | Turns off the reuse of pixels when the content scrolls (to compare). |

## Credits and license

The rasteriser in `src/soft/` is [egui_software_backend](https://github.com/DGriffin91/egui_software_backend) 0.0.3 by DGriffin91 (MIT OR Apache-2.0, its license is in `src/soft/LICENSE-MIT`), ported to egui 0.37 and changed as the head of `src/soft/mod.rs` says. The window around it, and the changes, are AGPL-3.0-only. See [LICENSE](LICENSE) and [LICENSE-MIT](LICENSE-MIT).
