//! The CPU rasteriser of egui_software_backend 0.0.3 by DGriffin91
//! (https://github.com/DGriffin91/egui_software_backend, MIT OR Apache-2.0, see
//! LICENSE-MIT in this folder), ported to egui 0.37 for a window drawn without a GPU
//! (remote desktop, servers, VMs). Changes from the original: a module of a std crate
//! instead of a no_std crate; the winit runner, the statistics, the test helpers and
//! the log option left out (their `cfg(feature = ...)` blocks are inert here); the
//! rayon paths kept off: they gained a millisecond a frame, and a frame handed to
//! rayon's pool waits behind whatever fills it, which is when the window must still
//! answer; the standard HashMap instead of egui's ahash; texture deltas read as egui
//! 0.37 hands them (several per texture); the `constify` specialisation of the
//! rectangle rasteriser written out by hand.
#![allow(unexpected_cfgs, dead_code, clippy::all, missing_docs)]

use std::collections::{HashMap, HashSet};

use crate::dispatch_simd_impl;
use core::ops::Range;

use std::{borrow::Cow, vec, vec::Vec};

use egui::{Color32, Mesh, Pos2, Vec2, vec2};

#[cfg(feature = "raster_stats")]
use crate::soft::stats::RasterStats;
use crate::soft::{
    color::{AvailableImpl, SelectedImpl, swizzle_rgba_bgra},
    egui_texture::EguiTexture,
    hash::Hash32,
    render::{draw_egui_mesh, egui_orient2df},
};

pub(crate) mod color;
pub(crate) mod egui_texture;
pub(crate) mod hash;
pub(crate) mod math;
pub(crate) mod raster;
pub(crate) mod render;
#[cfg(feature = "raster_stats")]
pub mod stats;
#[cfg(feature = "test_render")]
pub mod test_render;

#[cfg(feature = "winit")]
mod winit;

#[cfg(feature = "winit")]
pub use winit::{
    App, SoftwareBackend, SoftwareBackendAppConfiguration, run_app_with_software_backend,
};

#[inline(always)]
#[allow(dead_code)]
pub(crate) fn sse41() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("sse4.1");
    #[cfg(any(not(target_arch = "x86_64"), not(all())))]
    return false;
}

#[inline(always)]
#[allow(dead_code)]
pub(crate) fn neon() -> bool {
    #[cfg(target_arch = "aarch64")]
    // This should always be true on aarch64
    return std::arch::is_aarch64_feature_detected!("neon");
    #[cfg(any(not(target_arch = "aarch64"), not(all())))]
    return false;
}

const TILE_SIZE: usize = 64;

/// The instruction set the rasteriser runs with on this CPU (AVX2, SSE4.1, NEON or generic).
pub fn simd_name() -> String {
    format!("{}", color::AvailableImpl::default())
}

/// Used to define the color swizzle order. Some backends require Rgba and others require Bgra. The renderer swizzles
/// textures as they are loaded so they can later be rasterized directly onto the frame buffer.
#[derive(Copy, Clone, Default)]
pub enum ColorFieldOrder {
    #[default]
    Rgba,
    Bgra,
}

/// Software render backend for egui.
pub struct EguiSoftwareRender {
    textures: HashMap<egui::TextureId, EguiTexture>,
    cached_primitives: HashMap<u32, CachedPrimitive>,
    tiles_dim: [usize; 2],
    dirty_tiles: Vec<u8>,
    /// `SOFTWIN_VIEW_DEBUG`: what a frame costs here, in the log every 100 frames
    /// (frames, primitives drawn, copied, moved, kept, microseconds in each half, tiles,
    /// frames where a block was moved).
    tally_on: bool,
    tally: [u64; 10],
    split: [u64; 3],
    /// The block of the picture that moves as it is this frame (see `plan_shift`).
    shift: Option<Shift>,
    /// `SOFTWIN_NOSHIFT` turns it off (to compare).
    shift_enabled: bool,
    /// The key of the primitive kept last (keys are handed out in turn).
    next_key: u32,
    /// Tiles a kept primitive left this frame when it moved.
    moved_tiles: Vec<[u16; 2]>,
    /// The next frame draws everything again, keeping nothing (the reference of a check).
    forget: bool,
    target_size: Vec2,
    prims_updated_this_frame: usize,
    output_field_order: ColorFieldOrder,
    canvas: Canvas,
    redraw_everything_this_frame: bool,
    convert_tris_to_rects: bool,
    allow_raster_opt: bool,
    cacheing_enabled: bool,
    simd_impl: AvailableImpl,
    #[cfg(feature = "raster_stats")]
    pub stats: RasterStats,
}

impl EguiSoftwareRender {
    /// # Arguments
    /// * `output_field_order` - egui textures and vertex colors will be swizzled before rendering to match the desired
    ///   output buffer order.
    pub fn new(output_field_order: ColorFieldOrder) -> Self {
        EguiSoftwareRender {
            textures: Default::default(),
            cached_primitives: Default::default(),
            tiles_dim: Default::default(),
            dirty_tiles: Default::default(),
            tally_on: std::env::var_os("SOFTWIN_VIEW_DEBUG").is_some(),
            tally: [0; 10],
            split: [0; 3],
            next_key: 0,
            shift: None,
            shift_enabled: std::env::var_os("SOFTWIN_NOSHIFT").is_none(),
            moved_tiles: Vec::new(),
            forget: false,
            target_size: Default::default(),
            prims_updated_this_frame: Default::default(),
            output_field_order,
            canvas: Default::default(),
            redraw_everything_this_frame: Default::default(),
            convert_tris_to_rects: true,
            allow_raster_opt: true,
            cacheing_enabled: true,
            simd_impl: Default::default(),
            #[cfg(feature = "raster_stats")]
            stats: Default::default(),
        }
    }

    /// If true: attempts to optimize by converting suitable triangle pairs into rectangles for faster rendering.
    ///   Things *should* look the same with this set to `true` while rendering faster.
    pub fn with_convert_tris_to_rects(mut self, set: bool) -> Self {
        self.convert_tris_to_rects = set;
        self
    }

    /// If false: Rasterize everything with triangles, always calculate vertex colors, uvs, use bilinear
    ///   everywhere, etc... Things *should* look the same with this set to `true` while rendering faster.
    pub fn with_allow_raster_opt(mut self, set: bool) -> Self {
        self.allow_raster_opt = set;
        self
    }

    /// If true: rasterized ClippedPrimitives are cached and rendered to an intermediate tiled canvas. That canvas is
    /// then rendered over the frame buffer. If false ClippedPrimitives are rendered directly to the frame buffer.
    /// Rendering without caching is much slower and primarily intended for testing.
    pub fn with_caching(mut self, set: bool) -> Self {
        self.cacheing_enabled = set;
        self
    }

    /// Renders the given paint jobs to buffer_ref. Alternatively, when using caching
    /// EguiSoftwareRender::render_to_canvas() and subsequently EguiSoftwareRender::blit_canvas_to_buffer() can be run
    /// separately so that the primary rendering in render_to_canvas() can happen without a lock on the frame buffer.
    ///
    ///
    /// # Arguments
    /// * `paint_jobs` - List of `egui::ClippedPrimitive` from egui to be rendered.
    /// * `textures_delta` - The change in egui textures since last frame
    /// * `pixels_per_point` - The number of physical pixels for each logical point.
    pub fn render(
        &mut self,
        buffer_ref: &mut BufferMutRef,
        paint_jobs: &[egui::ClippedPrimitive],
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        if self.cacheing_enabled {
            self.render_to_canvas(
                buffer_ref.width,
                buffer_ref.height,
                paint_jobs,
                textures_delta,
                pixels_per_point,
            );
            self.blit_canvas_to_buffer(buffer_ref);
        } else {
            self.render_direct(buffer_ref, paint_jobs, textures_delta, pixels_per_point);
        }
    }

    /// Renders the given paint jobs to an intermediate canvas.
    ///
    /// # Arguments
    /// * `width` - The width of the output in pixels. Must match final output buffer dimensions.
    /// * `height` - The height of the output in pixels. Must match final output buffer dimensions.
    /// * `paint_jobs` - List of `egui::ClippedPrimitive` from egui to be rendered.
    /// * `textures_delta` - The change in egui textures since last frame
    /// * `pixels_per_point` - The number of physical pixels for each logical point.
    pub fn render_to_canvas(
        &mut self,
        width: usize,
        height: usize,
        paint_jobs: &[egui::ClippedPrimitive],
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        // TODO: need to deal with user textures. Either make the fields of EguiUserTextures pub or need to come up with a replacement.

        #[cfg(feature = "raster_stats")]
        self.stats.clear();

        assert!(width > 0);
        assert!(height > 0);
        assert!(pixels_per_point > 0.0);

        let forget = std::mem::take(&mut self.forget);
        self.redraw_everything_this_frame = self.canvas.resize(width, height) || forget;

        if self.redraw_everything_this_frame {
            self.canvas.clear();
            self.cached_primitives.clear();
        }

        for (_hash, prim) in self.cached_primitives.iter_mut() {
            prim.seen_this_frame = false;
            prim.quiet = false;
        }

        self.target_size = vec2(width as f32, height as f32);
        self.tiles_dim = [width.div_ceil(TILE_SIZE), height.div_ceil(TILE_SIZE)];

        self.set_textures(textures_delta);

        let t_prims = std::time::Instant::now();
        self.render_prims_to_cache(paint_jobs, pixels_per_point);
        let t_prims = t_prims.elapsed();

        self.update_dirty_tiles();
        if let Some(shift) = &self.shift {
            Self::shift_rows(&mut self.canvas.data, self.canvas.width, shift);
            self.tally[8] += 1;
        }
        self.clear_unused_cached_prims();

        let mut reinit_canvas = self.redraw_everything_this_frame;

        if self.shift.is_some() || self.prims_updated_this_frame > 0 || self.dirty_tiles.iter().any(|m| m & Self::DIRTY_TILE_MASK != 0) {
            // a primitive drawn again, or one that went away: the canvas of its tiles
            reinit_canvas = true;
        }

        let t_canvas = std::time::Instant::now();
        if reinit_canvas {
            self.update_canvas_from_cached();
        }
        if self.tally_on && t_prims.as_millis() >= 40 {
            log::debug!(
                "a long frame: {} ms on primitives ({} drawn or copied of {}), everything again: {}, {} texture(s) changed ({} whole)",
                t_prims.as_millis(),
                self.prims_updated_this_frame,
                paint_jobs.len(),
                self.redraw_everything_this_frame,
                textures_delta.set.len(),
                textures_delta.set.iter().flat_map(|(_, ds)| ds.iter()).filter(|d| d.pos.is_none()).count()
            );
        }
        if self.tally_on {
            let t = &mut self.tally;
            t[0] += 1;
            t[5] += t_prims.as_micros() as u64;
            t[6] += t_canvas.elapsed().as_micros() as u64;
            t[7] += self.dirty_tiles.iter().filter(|m| **m & Self::DIRTY_TILE_MASK != 0).count() as u64;
            if t[0] == 100 {
                let f = |v: u64| v as f64 / 100.0;
                log::debug!(
                    "rasteriser, a frame over 100: {:.0} primitives drawn, {:.0} copied, {:.0} moved, {:.0} kept in place · primitives {:.2} ms · canvas {:.2} ms · {:.0} of {} tiles put together · a block moved in {} frames, {:.0} px of it put together",
                    f(t[1]), f(t[2]), f(t[3]), f(t[4]), f(t[5]) / 1000.0, f(t[6]) / 1000.0, f(t[7]), self.dirty_tiles.len(), t[8], f(t[9])
                );
                *t = [0; 10];
            }
        }

        self.free_textures(textures_delta);
    }

    /// The next frame keeps nothing of the ones before: every primitive is drawn again and
    /// the whole canvas put together. What a check compares a kept frame with.
    pub fn forget(&mut self) {
        self.forget = true;
    }

    /// As [`Self::render`], onto a buffer that still holds the frame before: only the tiles
    /// whose picture changed are written, each cleared to `background` and the canvas laid
    /// over it. With `all`, or when the size changed, every tile is. Returns the rows
    /// `[first, last)` that were written, `None` when the frame is the one before.
    ///
    /// A frame where one row of a table lights up writes a strip of tiles, not the window.
    pub fn render_changed(
        &mut self,
        buffer: &mut BufferMutRef,
        background: [u8; 4],
        paint_jobs: &[egui::ClippedPrimitive],
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
        all: bool,
    ) -> Option<(usize, usize)> {
        self.render_to_canvas(buffer.width, buffer.height, paint_jobs, textures_delta, pixels_per_point);
        let all = all || self.redraw_everything_this_frame;
        let (width, height) = (self.canvas.width, self.canvas.height);
        let tiles_x = self.tiles_dim[0];
        let (mut first, mut last) = (usize::MAX, 0usize);
        if let Some(shift) = self.shift.as_ref().filter(|_| !all && buffer.data.len() == width * height) {
            // the frame is the canvas over one colour: its block moves as the canvas's did
            Self::shift_rows(buffer.data, width, shift);
            first = shift.r[1];
            last = shift.r[3];
            for &[ax, ay, bx, by] in &shift.again {
                let (bx, by) = (bx.min(width), by.min(height));
                for y in ay..by {
                    buffer.get_mut_span(ax, bx, y).fill(background);
                }
                dispatch_simd_impl!(self.simd_impl, |simd_impl| self.blit_tile(simd_impl, buffer, ax, ay, bx, by, 0));
            }
        }
        for tile_idx in 0..self.dirty_tiles.len() {
            let mask = self.dirty_tiles[tile_idx];
            if !all && mask & Self::DIRTY_TILE_MASK == 0 {
                continue;
            }
            let (tile_x, tile_y) = (tile_idx % tiles_x, tile_idx / tiles_x);
            let (x_start, y_start) = (tile_x * TILE_SIZE, tile_y * TILE_SIZE);
            let (x_end, y_end) = ((x_start + TILE_SIZE).min(width), (y_start + TILE_SIZE).min(height));
            for y in y_start..y_end {
                buffer.get_mut_span(x_start, x_end, y).fill(background);
            }
            if mask & Self::OCCUPIED_TILE_MASK != 0 {
                dispatch_simd_impl!(self.simd_impl, |simd_impl| self.blit_tile(simd_impl, buffer, x_start, y_start, x_end, y_end, 0));
            }
            first = first.min(y_start);
            last = last.max(y_end);
        }
        (last > first).then_some((first, last))
    }

    /// Draw canvas alpha over given buffer.
    /// Only run after EguiSoftwareRender::render_to_canvas(), or use EguiSoftwareRender::render() to run both.
    /// Only writes tile regions that contain pixels that are not fully transparent.
    pub fn blit_canvas_to_buffer(&mut self, buffer: &mut BufferMutRef) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        // Simple tile-less version
        // buffer.data.iter_mut().zip(self.canvas.iter()).for_each(|(pixel, src)| {
        //     *pixel = egui_blend_u8(*src, *pixel);
        // });

        if self.canvas.data.is_empty() {
            #[cfg(feature = "log")]
            log::error!(
                "Canvas not initialized, call EguiSoftwareRender::blit_canvas_to_buffer() only after EguiSoftwareRender::render_to_canvas()"
            );
            return;
        }

        let width = self.canvas.width;
        let height = self.canvas.height;
        assert_eq!(self.canvas.data.len(), width * height);
        assert_eq!(buffer.data.len(), width * height);

        let tiles_x = self.tiles_dim[0];

        #[cfg(any())] // rayon path, off: see the note at the top of the module
        {
            use rayon::{
                iter::{IndexedParallelIterator, ParallelIterator},
                slice::ParallelSliceMut,
            };
            // blit rows of tiles in parallel

            let width = buffer.width;
            let px_per_row_of_tiles = width * TILE_SIZE;

            buffer
                .data
                .par_chunks_mut(px_per_row_of_tiles)
                .enumerate()
                .for_each(|(tile_row, tile_height_row)| {
                    let height = tile_height_row.len() / width; // Might be less than TILE_SIZE
                    let buffer_tile_row = &mut BufferMutRef::new(tile_height_row, width, height);

                    for (tile_idx, &mask) in self.dirty_tiles.iter().enumerate() {
                        if mask & Self::OCCUPIED_TILE_MASK == 0 {
                            continue;
                        }

                        let tile_y = tile_idx / tiles_x;
                        if tile_y != tile_row {
                            continue;
                        }

                        let tile_x = tile_idx % tiles_x;

                        let x_start = tile_x * TILE_SIZE;
                        let y_start = 0;
                        let x_end = (x_start + TILE_SIZE).min(width);
                        let y_end = TILE_SIZE.min(height);

                        let canvas_row_offset = tile_row * TILE_SIZE;

                        dispatch_simd_impl!(self.simd_impl, |simd_impl| self.blit_tile(
                            simd_impl,
                            buffer_tile_row,
                            x_start,
                            y_start,
                            x_end,
                            y_end,
                            canvas_row_offset,
                        ));
                    }
                });
        }
        #[cfg(all())] // one thread: the window never waits for the pool the loads and filters fill
        {
            for (tile_idx, &mask) in self.dirty_tiles.iter().enumerate() {
                if mask & Self::OCCUPIED_TILE_MASK == 0 {
                    continue;
                }

                let tile_x = tile_idx % tiles_x;
                let tile_y = tile_idx / tiles_x;

                let x_start = tile_x * TILE_SIZE;
                let y_start = tile_y * TILE_SIZE;
                let x_end = (x_start + TILE_SIZE).min(width);
                let y_end = (y_start + TILE_SIZE).min(height);

                dispatch_simd_impl!(self.simd_impl, |simd_impl| self
                    .blit_tile(simd_impl, buffer, x_start, y_start, x_end, y_end, 0));
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.blit_canvas_to_buffer = start.elapsed().as_secs_f32();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_tile(
        &self,
        simd_impl: impl SelectedImpl,
        buffer: &mut BufferMutRef,
        x_start: usize,
        y_start: usize,
        x_end: usize,
        y_end: usize,
        canvas_row_offset: usize,
    ) {
        for y in y_start..y_end {
            let src_row = self.canvas.get_span(x_start, x_end, y + canvas_row_offset);
            let dst_row = &mut buffer.get_mut_span(x_start, x_end, y);
            simd_impl.egui_blend_u8_slice(src_row, dst_row);
        }
    }

    /// Render directly into buffer without cache. This is much slower and mainly intended for testing.
    fn render_direct(
        &mut self,
        direct_draw_buffer: &mut BufferMutRef,
        paint_jobs: &[egui::ClippedPrimitive],
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        #[cfg(feature = "raster_stats")]
        self.stats.clear();

        self.set_textures(textures_delta);

        self.target_size = vec2(
            direct_draw_buffer.width as f32,
            direct_draw_buffer.height as f32,
        );

        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        for egui::ClippedPrimitive {
            clip_rect,
            primitive,
        } in paint_jobs.iter()
        {
            let input_mesh = match primitive {
                egui::epaint::Primitive::Mesh(input_mesh) => input_mesh,
                egui::epaint::Primitive::Callback(_) => {
                    #[cfg(feature = "log")]
                    log::error!("egui::epaint::Primitive::Callback(PaintCallback) not supported");
                    continue;
                }
            };

            if input_mesh.vertices.is_empty() || input_mesh.indices.is_empty() {
                continue;
            }

            let clip_rect = egui::Rect {
                min: clip_rect.min * pixels_per_point,
                max: clip_rect.max * pixels_per_point,
            };

            let mut mesh_min = egui::Vec2::splat(f32::MAX);
            let mut mesh_max = egui::Vec2::splat(-f32::MAX);

            let px_mesh =
                self.prepare_px_mesh(pixels_per_point, input_mesh, &mut mesh_min, &mut mesh_max);

            let mesh_size = mesh_max - mesh_min;
            if mesh_size.x > 8192.0 || mesh_size.y > 8192.0 {
                // TODO it occasionally tries to make giant buffers in the first couple frames initially for some reason.
                continue;
            }

            let render_in_low_precision = mesh_size.x > 4096.0 || mesh_size.y > 4096.0;
            if render_in_low_precision {
                draw_egui_mesh::<2>(
                    self.simd_impl,
                    &self.textures,
                    direct_draw_buffer,
                    &clip_rect,
                    &px_mesh,
                    Vec2::ZERO,
                    self.allow_raster_opt,
                    self.convert_tris_to_rects,
                    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                    &mut self.stats,
                );
            } else {
                draw_egui_mesh::<8>(
                    self.simd_impl,
                    &self.textures,
                    direct_draw_buffer,
                    &clip_rect,
                    &px_mesh,
                    Vec2::ZERO,
                    self.allow_raster_opt,
                    self.convert_tris_to_rects,
                    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                    &mut self.stats,
                );
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.render_direct = start.elapsed().as_secs_f32();
        }
        self.free_textures(textures_delta);
    }

    fn prepare_px_mesh(
        &self,
        pixels_per_point: f32,
        mesh: &egui::Mesh,
        mesh_min: &mut Vec2,
        mesh_max: &mut Vec2,
    ) -> Mesh {
        let mut px_mesh = mesh.clone();

        for v in px_mesh.vertices.iter_mut() {
            v.pos *= pixels_per_point;

            match self.output_field_order {
                ColorFieldOrder::Rgba => (), // egui uses rgba
                ColorFieldOrder::Bgra => {
                    let d = swizzle_rgba_bgra(v.color.to_array());
                    v.color = Color32::from_rgba_premultiplied(d[0], d[1], d[2], d[3]);
                }
            }

            *mesh_min = mesh_min.min(v.pos.to_vec2());
            *mesh_max = mesh_max.max(v.pos.to_vec2());
        }

        // Make all the tris face forward (ccw) to simplify rasterization.
        // TODO perf: could store the area so it's not recomputed later.
        for i in (0..px_mesh.indices.len()).step_by(3) {
            let i0 = px_mesh.indices[i] as usize;
            let i1 = px_mesh.indices[i + 1] as usize;
            let i2 = px_mesh.indices[i + 2] as usize;
            let v0 = px_mesh.vertices[i0];
            let v1 = px_mesh.vertices[i1];
            let v2 = px_mesh.vertices[i2];
            let area = egui_orient2df(&v0.pos, &v1.pos, &v2.pos);
            if area < 0.0 {
                px_mesh.indices.swap(i + 1, i + 2);
            }
        }
        px_mesh
    }

    fn render_prims_to_cache(
        &mut self,
        paint_jobs: &[egui::ClippedPrimitive],
        pixels_per_point: f32,
    ) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        // A primitive is kept by what it is, apart from where it is: the same row of a table
        // one line further up is the picture already drawn, moved. Scrolling was drawing
        // every glyph of every row again; it now draws the row that comes into view.
        //
        // That holds when moving it changes nothing but the place: every position a multiple
        // of an eighth of a pixel (text is set on whole pixels), so that taking the whole
        // pixels of the mesh's corner away is exact arithmetic. Any other primitive is kept
        // by where it is, as before.
        struct Piece<'a> {
            // as egui gave it: made into pixels only when it has to be drawn
            mesh: &'a Mesh,
            clip: egui::Rect,
            min: Vec2,
            max: Vec2,
            content: u32,
            z: usize,
        }
        let t_all = std::time::Instant::now();
        // A position can be told apart from where the mesh is while it is small enough for
        // the whole pixels of the mesh's corner to be taken away exactly: two floats of
        // the same size, the result no larger, so the subtraction loses nothing. The same
        // picture one row further is then the same numbers, whatever the fraction of a
        // pixel it sits on (a table next to a panel dragged to any width); a position
        // whose fraction came out otherwise after a move gives another hash, and the
        // primitive is drawn again. (This asked for eighths of a pixel, which a table on
        // a fraction of a pixel never is: every stripe of it was put together again.)
        let eighth = |v: f32| v.abs() < 16384.0;
        let mut pieces: Vec<Piece> = Vec::with_capacity(paint_jobs.len());
        for (prim_idx, egui::ClippedPrimitive { clip_rect, primitive }) in paint_jobs.iter().enumerate() {
            let input_mesh = match primitive {
                egui::epaint::Primitive::Mesh(input_mesh) => input_mesh,
                egui::epaint::Primitive::Callback(_) => continue,
            };
            if input_mesh.vertices.is_empty() || input_mesh.indices.is_empty() {
                continue;
            }
            let clip_rect = egui::Rect { min: clip_rect.min * pixels_per_point, max: clip_rect.max * pixels_per_point };
            // Where the mesh is, in pixels, and whether it can be kept apart from where:
            // read off the mesh as egui gave it. A copy of it in pixels was made here for
            // every primitive of every frame; it is made for the few that are drawn.
            let mut mesh_min = egui::Vec2::splat(f32::MAX);
            let mut mesh_max = egui::Vec2::splat(-f32::MAX);
            let mut on_eighths = true;
            for v in &input_mesh.vertices {
                let px = (v.pos * pixels_per_point).to_vec2();
                mesh_min = mesh_min.min(px);
                mesh_max = mesh_max.max(px);
                on_eighths &= eighth(px.x) && eighth(px.y);
            }
            let cropped_min = mesh_min.max(clip_rect.min.to_vec2());
            let cropped_max = mesh_max.min(clip_rect.max.to_vec2());
            let clip_rect = egui::Rect { min: Pos2::ZERO, max: (cropped_max - cropped_min).to_pos2() + egui::Vec2::splat(0.5) };
            let movable = eighth(cropped_min.x) && eighth(cropped_min.y) && eighth(cropped_max.x) && eighth(cropped_max.y) && on_eighths;
            let origin = if movable { vec2(mesh_min.x.floor(), mesh_min.y.floor()) } else { Vec2::ZERO };
            let content = {
                let mut hasher = Hash32::new_fnv();
                hasher.hash_wrap(movable as u32);
                hasher.hash_wrap(clip_rect.min.x.to_bits());
                hasher.hash_wrap(clip_rect.min.y.to_bits());
                hasher.hash_wrap(clip_rect.max.x.to_bits());
                hasher.hash_wrap(clip_rect.max.y.to_bits());
                // where the mesh is cut, from its own corner
                hasher.hash_wrap((cropped_min.x - origin.x).to_bits());
                hasher.hash_wrap((cropped_min.y - origin.y).to_bits());
                hasher.hash_wrap(match input_mesh.texture_id {
                    egui::TextureId::Managed(id) => id as u32,
                    egui::TextureId::User(id) => id as u32 + 9358476,
                });
                for v in &input_mesh.vertices {
                    let px = v.pos * pixels_per_point;
                    // It's much faster to not wrap for every field. General ordering should be sufficiently preserved.
                    hasher.hash((px.x - origin.x).to_bits());
                    hasher.hash((px.y - origin.y).to_bits());
                    hasher.hash(v.uv.x.to_bits());
                    hasher.hash(v.uv.y.to_bits());
                    hasher.hash(u32::from_le_bytes(v.color.to_array()));
                    hasher.fnv_wrap();
                }
                for tri in input_mesh.indices.chunks(3) {
                    for i in tri {
                        hasher.hash(*i);
                    }
                    hasher.fnv_wrap();
                }
                hasher.hash_wrap(input_mesh.indices.len() as u32);
                hasher.finalize()
            };
            pieces.push(Piece { mesh: input_mesh, clip: clip_rect, min: cropped_min, max: cropped_max, content, z: prim_idx });
        }

        // The same picture can be on the frame several times (the same word in the same
        // column of several rows). A piece takes a kept picture of its content: the one
        // that moved as most of the frame did (a table that scrolls: a cell goes on being
        // the picture that moves with its row, though the same word is now where it
        // was), else the one that is where the piece is, else any.
        let t_split = std::time::Instant::now();
        let (tiles_x, tiles_y) = (self.tiles_dim[0], self.tiles_dim[1]);
        let mut free: HashMap<u32, Vec<u32>> = HashMap::new();
        for (key, kept) in &self.cached_primitives {
            free.entry(kept.content).or_default().push(*key);
        }
        // how most of the frame moved: the pictures there is one of, before and now
        let mut times: HashMap<u32, u32> = HashMap::new();
        for piece in &pieces {
            *times.entry(piece.content).or_insert(0) += 1;
        }
        let mut votes: HashMap<(isize, isize), usize> = HashMap::new();
        for piece in &pieces {
            if times[&piece.content] != 1 {
                continue;
            }
            if let Some([key]) = free.get(&piece.content).map(|keys| keys.as_slice()) {
                let kept = &self.cached_primitives[key];
                let d = (piece.min.x as usize as isize - kept.min_x as isize, piece.min.y as usize as isize - kept.min_y as isize);
                if d != (0, 0) {
                    *votes.entry(d).or_insert(0) += 1;
                }
            }
        }
        let drift = votes.iter().max_by_key(|(_, n)| **n).filter(|(_, n)| **n >= 8).map(|(d, _)| *d);
        // a picture of each content on the frame, to copy when one more is needed
        let mut shown: HashMap<u32, u32> = HashMap::new();
        self.moved_tiles.clear();
        let mut moves: Vec<Moved> = Vec::new();
        for piece in pieces {
            let (min_x, min_y) = (piece.min.x as usize, piece.min.y as usize);
            let taken = free.get_mut(&piece.content).and_then(|keys| {
                let at = |x: isize, y: isize| {
                    keys.iter().position(|k| {
                        let kept = &self.cached_primitives[k];
                        (kept.min_x as isize, kept.min_y as isize) == (x, y)
                    })
                };
                let (x, y) = (min_x as isize, min_y as isize);
                let i = drift.and_then(|(dx, dy)| at(x - dx, y - dy)).or_else(|| at(x, y)).or(if keys.is_empty() { None } else { Some(0) })?;
                Some(keys.swap_remove(i))
            });
            if let Some(key) = taken {
                shown.entry(piece.content).or_insert(key);
                let Some(cached) = self.cached_primitives.get_mut(&key) else { continue };
                cached.seen_this_frame = true;
                cached.z_order = piece.z;
                if cached.min_x != min_x || cached.min_y != min_y {
                    // the picture is the same, the place is not: the tiles it leaves and
                    // the ones it comes to are put together again, nothing is drawn
                    // (unless the whole block it is part of moves: see `plan_shift`)
                    moves.push(Moved { key, old_x: cached.min_x, old_y: cached.min_y, old_tiles: std::mem::take(&mut cached.occupied_tiles) });
                    cached.min_x = min_x;
                    cached.min_y = min_y;
                    cached.update_occupied_tiles(tiles_x, tiles_y);
                    cached.rendered_this_frame = true;
                    self.tally[3] += 1;
                } else {
                    cached.rendered_this_frame = false;
                    self.tally[4] += 1;
                }
                continue;
            }
            let width = (piece.max.x.ceil() as usize).saturating_sub(min_x);
            let height = (piece.max.y.ceil() as usize).saturating_sub(min_y);
            if width > 8192 || height > 8192 || width == 0 || height == 0 {
                // TODO it occasionally tries to make giant buffers in the first couple frames initially for some reason.
                continue;
            }
            let mut prim = CachedPrimitive::new(min_x, min_y, width, height, piece.z);
            prim.content = piece.content;
            // the same picture is on the frame already: a copy of its pixels
            let copied = match shown.get(&piece.content).and_then(|k| self.cached_primitives.get(k)) {
                Some(first) if first.width == width && first.height == height => {
                    prim.buffer.copy_from_slice(&first.buffer);
                    true
                }
                _ => false,
            };
            if !copied {
                let px_mesh = self.prepare_px_mesh(pixels_per_point, piece.mesh, &mut egui::Vec2::splat(f32::MAX), &mut egui::Vec2::splat(-f32::MAX));
                let render_in_low_precision = width > 4096 || height > 4096;
                let mut buffer_ref = BufferMutRef { data: &mut prim.buffer, width, height, width_extent: width - 1, height_extent: height - 1 };
                let offset = -vec2(piece.min.x.floor(), piece.min.y.floor());
                if render_in_low_precision {
                    // Seems to not be an issue in direct draw? Seems like a bug.
                    draw_egui_mesh::<2>(
                        self.simd_impl,
                        &self.textures,
                        &mut buffer_ref,
                        &piece.clip,
                        &px_mesh,
                        offset,
                        self.allow_raster_opt,
                        self.convert_tris_to_rects,
                        #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                        &mut self.stats,
                    );
                } else {
                    draw_egui_mesh::<8>(
                        self.simd_impl,
                        &self.textures,
                        &mut buffer_ref,
                        &piece.clip,
                        &px_mesh,
                        offset,
                        self.allow_raster_opt,
                        self.convert_tris_to_rects,
                        #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                        &mut self.stats,
                    );
                }
            }
            self.tally[if copied { 2 } else { 1 }] += 1;
            prim.update_occupied_tiles(tiles_x, tiles_y);
            self.prims_updated_this_frame += 1;
            let key = loop {
                self.next_key = self.next_key.wrapping_add(1);
                if !self.cached_primitives.contains_key(&self.next_key) {
                    break self.next_key;
                }
            };
            shown.entry(piece.content).or_insert(key);
            self.cached_primitives.insert(key, prim);
        }
        let t_plan = std::time::Instant::now();
        self.plan_shift(moves);
        if self.tally_on {
            let us = |d: std::time::Duration| d.as_micros() as u64;
            self.split[0] += us(t_split - t_all);
            self.split[1] += us(t_plan - t_split);
            self.split[2] += us(t_plan.elapsed());
            if self.tally[0] == 99 {
                log::debug!("primitives, a frame over 100: meshes and hashes {:.2} ms · matching and drawing {:.2} ms · plan {:.2} ms", self.split[0] as f64 / 1e5, self.split[1] as f64 / 1e5, self.split[2] as f64 / 1e5);
                self.split = [0; 3];
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.render_prims_to_cache = start.elapsed().as_secs_f32();
        }
    }

    /// Decides what the primitives that moved this frame cost.
    ///
    /// A table that scrolls is a few hundred primitives that all move by the same number of
    /// rows of pixels. Putting their tiles together again, the ones they left and the ones
    /// they came to, was most of a scrolling frame. When most of what moved moved alike, up
    /// or down by whole pixels, the block of the picture they are in is moved instead, as
    /// it is, in the canvas and in the frame: one copy of its rows. That is the right
    /// picture wherever everything under and over them either moved with them or is the
    /// same on every row of the block (the panel behind a table); wherever something else
    /// is (a row lit under the pointer, the handle of the scroll bar, the rows that come in
    /// or go out), the tiles are put together as before, and so are the rows at the end of
    /// the block that nothing was moved into. `SOFTWIN_VERIFY` checks every frame
    /// against one drawn from nothing.
    fn plan_shift(&mut self, moves: Vec<Moved>) {
        self.shift = None;
        let plan = self.shift_plan(&moves);
        let together: HashSet<u32> = match &plan {
            Some((_, keys)) => keys.clone(),
            None => HashSet::new(),
        };
        for m in moves {
            if together.contains(&m.key) {
                // moved with the block: nothing of it is put together again
                if let Some(p) = self.cached_primitives.get_mut(&m.key) {
                    p.rendered_this_frame = false;
                }
            } else if !self.cached_primitives.get(&m.key).is_some_and(|p| p.quiet) {
                self.moved_tiles.extend(m.old_tiles);
            }
        }
        self.shift = plan.map(|(shift, _)| shift);
    }

    fn shift_plan(&mut self, moves: &[Moved]) -> Option<(Shift, HashSet<u32>)> {
        if !self.shift_enabled || self.redraw_everything_this_frame || moves.len() < 8 {
            return None;
        }
        // how most of them moved
        let mut by: HashMap<(isize, isize), usize> = HashMap::new();
        for m in moves {
            let p = self.cached_primitives.get(&m.key)?;
            *by.entry((p.min_x as isize - m.old_x as isize, p.min_y as isize - m.old_y as isize)).or_insert(0) += 1;
        }
        let (&(dx, dy), &n) = by.iter().max_by_key(|(_, n)| **n)?;
        if dx != 0 || dy == 0 || n < 8 {
            if self.tally_on && self.tally[0] % 25 == 0 {
                log::debug!("no block moved: most moved by ({dx}, {dy}), {n} of {}", moves.len());
            }
            return None;
        }
        // the block: everything that moved so, where it was and where it is
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        let mut keys: HashSet<u32> = HashSet::with_capacity(n);
        let mut old_of: HashMap<u32, (usize, usize)> = HashMap::with_capacity(moves.len());
        for m in moves {
            old_of.insert(m.key, (m.old_x, m.old_y));
            let p = self.cached_primitives.get(&m.key)?;
            if (p.min_x as isize - m.old_x as isize, p.min_y as isize - m.old_y as isize) != (dx, dy) {
                continue;
            }
            keys.insert(m.key);
            x0 = x0.min(p.min_x);
            x1 = x1.max(p.min_x + p.width);
            y0 = y0.min(p.min_y.min(m.old_y));
            y1 = y1.max(p.min_y.max(m.old_y) + p.height);
        }
        let (x1, y1) = (x1.min(self.canvas.width), y1.min(self.canvas.height));
        if x0 >= x1 || y0 >= y1 || dy.unsigned_abs() >= y1 - y0 {
            return None;
        }
        let r = [x0, y0, x1, y1];
        // What is put together all the same: rectangles, cut to the block; one inside
        // another already there is not added.
        let mut again: Vec<[usize; 4]> = Vec::new();
        let mut put = |x: isize, y: isize, w: usize, h: usize| {
            let (ax, ay) = (x.max(x0 as isize), y.max(y0 as isize));
            let (bx, by) = ((x + w as isize).min(x1 as isize), (y + h as isize).min(y1 as isize));
            if bx > ax && by > ay {
                let n = [ax as usize, ay as usize, bx as usize, by as usize];
                if !again.iter().any(|o| o[0] <= n[0] && o[1] <= n[1] && o[2] >= n[2] && o[3] >= n[3]) {
                    again.push(n);
                }
            }
        };
        let inside = |x: usize, y: usize, w: usize, h: usize| x >= x0 && y >= y0 && x + w <= x1 && y + h <= y1;
        // the rows nothing is moved into
        if dy > 0 {
            put(x0 as isize, y0 as isize, x1 - x0, dy as usize);
        } else {
            put(x0 as isize, y1 as isize + dy, x1 - x0, dy.unsigned_abs());
        }
        // What stayed, covers the whole block, is the same on every row of it and lets
        // nothing through (the ground of a table): whatever is under it is not seen in the
        // block, and has no say.
        let mut ground: Option<usize> = None;
        for (key, p) in self.cached_primitives.iter_mut() {
            if keys.contains(key) || !p.seen_this_frame || p.rendered_this_frame || old_of.contains_key(key) {
                continue;
            }
            if p.min_x <= x0 && p.min_x + p.width >= x1 && p.min_y <= y0 && p.min_y + p.height >= y1 && p.same_on_every_row(r) && p.row_lets_nothing_through(x0, y0, x1) {
                ground = Some(ground.map_or(p.z_order, |z| z.max(p.z_order)));
            }
        }
        // Primitives whole inside the block whose tiles need not be put together: the
        // rectangles say exactly what is.
        let mut quiet: Vec<u32> = Vec::new();
        for (key, p) in self.cached_primitives.iter_mut() {
            if keys.contains(key) || (p.seen_this_frame && ground.is_some_and(|z| p.z_order < z)) {
                continue;
            }
            let (px, py) = (p.min_x as isize, p.min_y as isize);
            if !p.seen_this_frame {
                // Gone. Where it was now holds what was moved there, which is right; its
                // own picture was moved further, and that is not.
                put(px, py + dy, p.width, p.height);
                if inside(p.min_x, p.min_y, p.width, p.height) {
                    quiet.push(*key);
                }
            } else if let Some(&(ox, oy)) = old_of.get(key) {
                // Moved otherwise: it is put where it is now, and its old picture, moved
                // with the block, is taken away.
                put(ox as isize, oy as isize + dy, p.width, p.height);
                put(px, py, p.width, p.height);
                if inside(p.min_x, p.min_y, p.width, p.height) && inside(ox, oy, p.width, p.height) {
                    quiet.push(*key);
                }
            } else if p.rendered_this_frame {
                // drawn this frame: it was in no picture
                put(px, py, p.width, p.height);
                if inside(p.min_x, p.min_y, p.width, p.height) {
                    quiet.push(*key);
                }
            } else if !p.same_on_every_row(r) {
                // it stayed, and is not the same on every row of the block: where it is
                // was moved over, and its picture was moved further
                put(px, py, p.width, p.height);
                put(px, py + dy, p.width, p.height);
            }
        }
        // moving the block is worth it when a good part of it is not put together anyway
        let area: usize = again.iter().map(|o| (o[2] - o[0]) * (o[3] - o[1])).sum();
        if self.tally_on && self.tally[0] % 25 == 0 {
            log::debug!("block {r:?} by {dy}: {area} of {} px put together all the same, in {} rectangles, ground {ground:?}", (x1 - x0) * (y1 - y0), again.len());
        }
        if area * 4 > (x1 - x0) * (y1 - y0) * 3 {
            return None;
        }
        for key in quiet {
            if let Some(p) = self.cached_primitives.get_mut(&key) {
                p.quiet = true;
            }
        }
        self.tally[9] += area as u64;
        Some((Shift { r, dy, again }, keys))
    }

    /// Moves the rows of the block of a [`Shift`] in a picture as large as the canvas.
    fn shift_rows(data: &mut [[u8; 4]], width: usize, shift: &Shift) {
        let [x0, y0, x1, y1] = shift.r;
        let n = x1 - x0;
        let mut row = |to: usize, from: usize| data.copy_within(from * width + x0..from * width + x0 + n, to * width + x0);
        if shift.dy > 0 {
            let d = shift.dy as usize;
            for y in (y0 + d..y1).rev() {
                row(y, y - d);
            }
        } else {
            let d = shift.dy.unsigned_abs();
            for y in y0..y1 - d {
                row(y, y + d);
            }
        }
    }

    fn update_canvas_from_cached(&mut self) {
        let simd_impl = self.simd_impl;
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        let mut sorted_prim_cache = self.cached_primitives.values().collect::<Vec<_>>();
        sorted_prim_cache.sort_unstable_by_key(|prim| prim.z_order);

        #[allow(unused_mut)]
        let mut canvas =
            BufferMutRef::new(&mut self.canvas.data, self.canvas.width, self.canvas.height);

        #[cfg(any())] // rayon path, off: see the note at the top of the module
        {
            use rayon::{
                iter::{IndexedParallelIterator, ParallelIterator},
                slice::ParallelSliceMut,
            };
            // composite rows of tiles in parallel

            let full_height = self.canvas.height;

            let width = canvas.width;
            let px_per_row_of_tiles = width * TILE_SIZE;

            canvas
                .data
                .par_chunks_mut(px_per_row_of_tiles)
                .enumerate()
                .for_each(|(tile_row, tile_height_row)| {
                    let height = tile_height_row.len() / width; // Might be less than TILE_SIZE
                    let canvas_tile_row = &mut BufferMutRef::new(tile_height_row, width, height);

                    let dirty_tile_row_start = tile_row * self.tiles_dim[0];
                    let dirty_tile_row_end = dirty_tile_row_start + self.tiles_dim[0];

                    self.dirty_tiles
                        .iter()
                        .enumerate()
                        .skip(dirty_tile_row_start)
                        .take(dirty_tile_row_end)
                        .filter(|(_, mask)| **mask & Self::DIRTY_TILE_MASK != 0)
                        .map(|(idx, _)| idx)
                        .for_each(|tile_idx| {
                            let tile_y = tile_idx / self.tiles_dim[0];

                            if tile_y != tile_row {
                                return;
                            }
                            let canvas_row_offset = tile_row * TILE_SIZE;

                            let tile_x = tile_idx % self.tiles_dim[0];

                            update_canvas_tile(
                                simd_impl,
                                &sorted_prim_cache,
                                canvas_tile_row,
                                tile_x,
                                tile_y,
                                full_height,
                                canvas_row_offset,
                            );
                        });
                });
        }

        #[cfg(all())] // one thread: the window never waits for the pool the loads and filters fill
        {
            for tile_idx in self
                .dirty_tiles
                .iter()
                .enumerate()
                .filter(|(_, mask)| **mask & Self::DIRTY_TILE_MASK != 0)
                .map(|(idx, _)| idx)
            {
                let tile_x = tile_idx % self.tiles_dim[0];
                let tile_y = tile_idx / self.tiles_dim[0];
                let full_height = canvas.height;
                update_canvas_tile(
                    simd_impl,
                    &sorted_prim_cache,
                    &mut canvas,
                    tile_x,
                    tile_y,
                    full_height,
                    0,
                );
            }
            // the rectangles of a block that moved, exactly
            if let Some(shift) = &self.shift {
                for rect in &shift.again {
                    update_canvas_rect(simd_impl, &sorted_prim_cache, &mut canvas, *rect);
                }
            }
        }
        #[cfg(feature = "raster_stats")]
        {
            self.stats.update_canvas_from_cached = start.elapsed().as_secs_f32();
        }
    }

    fn clear_unused_cached_prims(&mut self) {
        self.cached_primitives
            .retain(|_hash, prim| prim.seen_this_frame);
    }

    const DIRTY_TILE_MASK: u8 = 0b00000001;
    const OCCUPIED_TILE_MASK: u8 = 0b000000010;
    fn update_dirty_tiles(&mut self) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();
        self.dirty_tiles
            .resize(self.tiles_dim[0] * self.tiles_dim[1], 0);
        self.dirty_tiles.fill(0);
        for prim in self.cached_primitives.values() {
            for tile in &prim.occupied_tiles {
                let mask =
                    &mut self.dirty_tiles[tile[0] as usize + tile[1] as usize * self.tiles_dim[0]];
                if (!prim.seen_this_frame || prim.rendered_this_frame) && !prim.quiet {
                    *mask |= Self::DIRTY_TILE_MASK;
                }
                *mask |= Self::OCCUPIED_TILE_MASK;
            }
        }
        // what a moved primitive left behind is put together again too
        for tile in &self.moved_tiles {
            if let Some(mask) = self.dirty_tiles.get_mut(tile[0] as usize + tile[1] as usize * self.tiles_dim[0]) {
                *mask |= Self::DIRTY_TILE_MASK;
            }
        }
        #[cfg(feature = "raster_stats")]
        {
            self.stats.update_dirty_tiles = start.elapsed().as_secs_f32();
        }
    }

    fn set_textures(&mut self, textures_delta: &egui::TexturesDelta) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();
        for (id, delta) in textures_delta.set.iter().flat_map(|(id, ds)| ds.iter().map(move |d| (id, d))) {
            if delta.options.magnification != delta.options.minification {
                // Would need helper lanes to impl?
                #[cfg(feature = "log")]
                log::warn!(
                    "TextureOptions magnification and minification not matching is unsupported."
                );
            }
            let pixels = match &delta.image {
                egui::ImageData::Color(image) => {
                    assert_eq!(image.width() * image.height(), image.pixels.len());
                    Cow::Borrowed(&image.pixels)
                }
            };
            let size = delta.image.size();
            if let Some(pos) = delta.pos {
                if let Some(texture) = self.textures.get_mut(id) {
                    for y in 0..size[1] {
                        for x in 0..size[0] {
                            let src_pos = x + y * size[0];
                            let dest_pos = (x + pos[0]) + (y + pos[1]) * texture.width;
                            texture.data[dest_pos] = match self.output_field_order {
                                ColorFieldOrder::Rgba => pixels[src_pos].to_array(),
                                ColorFieldOrder::Bgra => {
                                    swizzle_rgba_bgra(pixels[src_pos].to_array())
                                }
                            };
                        }
                    }
                }
            } else {
                let new_texture =
                    EguiTexture::new(self.output_field_order, delta.options, size, &pixels);

                self.textures.insert(*id, new_texture);
            }
        }
        #[cfg(feature = "raster_stats")]
        {
            self.stats.set_textures = start.elapsed().as_secs_f32();
        }
    }

    fn free_textures(&mut self, textures_delta: &egui::TexturesDelta) {
        for free in &textures_delta.free {
            self.textures.remove(free);
        }
    }
}

/// Puts a rectangle `[x0, y0, x1, y1)` of the canvas together from the kept primitives.
fn update_canvas_rect(simd_impl: AvailableImpl, sorted_prim_cache: &[&CachedPrimitive], canvas: &mut BufferMutRef, rect: [usize; 4]) {
    let (x0, y0) = (rect[0].min(canvas.width), rect[1].min(canvas.height));
    let (x1, y1) = (rect[2].min(canvas.width), rect[3].min(canvas.height));
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for y in y0..y1 {
        canvas.data[y * canvas.width + x0..y * canvas.width + x1].fill([0; 4]);
    }
    for prim in sorted_prim_cache {
        let (ax, ay) = (prim.min_x.max(x0), prim.min_y.max(y0));
        let (bx, by) = ((prim.min_x + prim.width).min(x1), (prim.min_y + prim.height).min(y1));
        if ax >= bx || ay >= by {
            continue;
        }
        let prim_buf = prim.get_buffer_ref();
        dispatch_simd_impl!(simd_impl, |simd_impl| {
            for y in ay..by {
                let at = (y - prim.min_y) * prim_buf.width;
                let src_row = &prim_buf.data[at + (ax - prim.min_x)..at + (bx - prim.min_x)];
                let dst_row = &mut canvas.data[y * canvas.width + ax..y * canvas.width + bx];
                simd_impl.egui_blend_u8_slice(src_row, dst_row);
            }
        });
    }
}

fn update_canvas_tile(
    simd_impl: AvailableImpl,
    sorted_prim_cache: &[&CachedPrimitive],
    canvas: &mut BufferMutRef,
    tile_x: usize,
    tile_y: usize,
    full_height: usize,
    canvas_row_offset: usize,
) {
    let tile_x_start = tile_x * TILE_SIZE;
    let tile_y_start = tile_y * TILE_SIZE;
    let tile_x_end = (tile_x_start + TILE_SIZE).min(canvas.width);
    let tile_y_end = (tile_y_start + TILE_SIZE).min(full_height);

    // clear tile
    for y in (tile_y_start - canvas_row_offset)..(tile_y_end - canvas_row_offset) {
        let row_start = y * canvas.width;
        let start = row_start + tile_x_start;
        let end = row_start + tile_x_end;
        canvas.data[start..end].fill([0; 4]);
    }

    let tile_n = [tile_x as u16, tile_y as u16];
    // redraw cached prims on tile
    for prim in sorted_prim_cache {
        if !prim.occupied_tiles.contains(&tile_n) {
            continue;
        }

        let mut min_x = prim.min_x;
        let mut min_y = prim.min_y;
        let mut max_x = min_x + prim.width;
        let mut max_y = min_y + prim.height;

        min_x = min_x.max(tile_x_start).min(canvas.width);
        min_y = min_y
            .max(tile_y_start)
            .min(canvas.height + canvas_row_offset);
        max_x = max_x.min(tile_x_end).min(canvas.width);
        max_y = max_y.min(tile_y_end).min(canvas.height + canvas_row_offset);

        let prim_buf = prim.get_buffer_ref();

        if max_x <= min_x || max_y <= min_y {
            continue;
        }
        let prim_x_min = (min_x - prim.min_x).min(prim_buf.width);
        let prim_x_max = (max_x - prim.min_x).min(prim_buf.width);

        let get_ranges = |y: usize| -> (Range<usize>, Range<usize>) {
            let canvas_row_start = (y - canvas_row_offset).min(canvas.height) * canvas.width;
            let canvas_start = canvas_row_start + min_x;
            let canvas_end = canvas_row_start + max_x;

            let prim_y = (y - prim.min_y).min(prim_buf.height);
            let prim_row_start = prim_y * prim_buf.width;
            let prim_start = prim_row_start + prim_x_min;
            let prim_end = prim_row_start + prim_x_max;

            (canvas_start..canvas_end, prim_start..prim_end)
        };

        dispatch_simd_impl!(simd_impl, |simd_impl| {
            for y in min_y..max_y {
                let (canvas_slice, prim_slice) = get_ranges(y);
                let src_row = &prim_buf.data[prim_slice];
                let dst_row = &mut canvas.data[canvas_slice];
                simd_impl.egui_blend_u8_slice(src_row, dst_row);
            }
        });
    }
}

#[derive(Default)]
struct Canvas {
    data: Vec<[u8; 4]>,
    width: usize,
    height: usize,
    width_extent: usize,
    height_extent: usize,
}

impl Canvas {
    fn clear(&mut self) {
        self.data.iter_mut().for_each(|p| *p = [0; 4]);
    }

    /// returns true if wasn't already the given size
    fn resize(&mut self, width: usize, height: usize) -> bool {
        if width != self.width || height != self.height {
            self.data.resize(width * height, [0; 4]);
            self.width = width;
            self.height = height;
            self.width_extent = width - 1;
            self.height_extent = height - 1;
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn get_range(&self, start: usize, end: usize, y: usize) -> Range<usize> {
        let row_start = y * self.width;
        let start = row_start + start;
        let end = row_start + end;
        start..end
    }

    #[inline(always)]
    pub fn get_span(&self, start: usize, end: usize, y: usize) -> &[[u8; 4]] {
        let range = self.get_range(start, end, y);
        &self.data[range]
    }
}

/// A region of cached rendered image data that corresponds to a ClippedPrimitive.
pub struct CachedPrimitive {
    buffer: Vec<[u8; 4]>,
    min_x: usize,
    min_y: usize,
    width: usize,
    height: usize,
    z_order: usize,
    seen_this_frame: bool,
    rendered_this_frame: bool,
    occupied_tiles: Vec<[u16; 2]>,
    /// This frame its tiles are not put together on its account: it is inside a block that
    /// moved, and the block's rectangles say what is put together (see `plan_shift`).
    quiet: bool,
    /// What it is a picture of (the hash of its mesh from its own corner).
    content: u32,
    /// Whether its rows inside a block are all the same, for the block last asked.
    same_rows: Option<([usize; 4], usize, usize, bool)>,
}

/// A kept primitive that is somewhere else this frame: where it was.
struct Moved {
    key: u32,
    old_x: usize,
    old_y: usize,
    old_tiles: Vec<[u16; 2]>,
}

/// A block of the picture moved as it is: its rectangle `[x0, y0, x1, y1)`, by how many
/// rows of pixels (down when positive), and the rectangles inside it that are put together
/// from the primitives all the same.
struct Shift {
    r: [usize; 4],
    dy: isize,
    again: Vec<[usize; 4]>,
}

impl CachedPrimitive {
    /// Whether moving the rows of the block `r` up or down leaves this primitive's picture
    /// as it is: it is outside the block, or it covers the block from top to bottom and its
    /// rows inside it are all the same (a plain panel, a vertical line). Kept for the last
    /// block asked: it is the same frame after frame while a table scrolls.
    fn same_on_every_row(&mut self, r: [usize; 4]) -> bool {
        let [x0, y0, x1, y1] = r;
        let (ax, bx) = (self.min_x.max(x0), (self.min_x + self.width).min(x1));
        let (ay, by) = (self.min_y.max(y0), (self.min_y + self.height).min(y1));
        if ax >= bx || ay >= by {
            return true;
        }
        if self.min_y > y0 || self.min_y + self.height < y1 {
            return false;
        }
        // Kept from one block to the next: the block of a table that scrolls is a row of
        // pixels taller or shorter from frame to frame. Rows found the same stay so for a
        // block inside them; rows found not the same, for a block around them.
        let place = [self.min_x, self.min_y, ax, bx];
        if let Some((at, from, to, same)) = self.same_rows {
            if at == place && ((same && from <= ay && by <= to) || (!same && ay <= from && to <= by)) {
                return same;
            }
        }
        let row = |y: usize| &self.buffer[(y - self.min_y) * self.width + (ax - self.min_x)..(y - self.min_y) * self.width + (bx - self.min_x)];
        let same_from_to = |from: usize, to: usize| {
            let first = row(from);
            (from + 1..to).all(|y| row(y) == first)
        };
        // a little more than asked, when that is the same too
        let (wide_from, wide_to) = (ay.saturating_sub(16).max(self.min_y), (by + 16).min(self.min_y + self.height));
        let (from, to, same) = if same_from_to(wide_from, wide_to) {
            (wide_from, wide_to, true)
        } else {
            (ay, by, same_from_to(ay, by))
        };
        self.same_rows = Some((place, from, to, same));
        same
    }

    /// Whether the row `y` of the picture lets nothing through from `x0` to `x1`.
    fn row_lets_nothing_through(&self, x0: usize, y: usize, x1: usize) -> bool {
        if y < self.min_y || y >= self.min_y + self.height || x0 < self.min_x || x1 > self.min_x + self.width {
            return false;
        }
        let at = (y - self.min_y) * self.width;
        self.buffer[at + (x0 - self.min_x)..at + (x1 - self.min_x)].iter().all(|px| px[3] == 255)
    }

    fn get_buffer_ref(&self) -> BufferRef<'_> {
        BufferRef {
            data: &self.buffer,
            width: self.width,
            height: self.height,
            width_extent: self.width - 1,
            height_extent: self.height - 1,
        }
    }

    fn new(min_x: usize, min_y: usize, width: usize, height: usize, z_order: usize) -> Self {
        CachedPrimitive {
            buffer: vec![[0; 4]; width * height],
            min_x,
            min_y,
            width,
            height,
            z_order,
            seen_this_frame: true,
            rendered_this_frame: true,
            occupied_tiles: Vec::with_capacity(64),
            quiet: false,
            content: 0,
            same_rows: None,
        }
    }

    fn update_occupied_tiles(&mut self, tiles_wide: usize, tiles_tall: usize) {
        // list which tiles contain a pixel with that isn't fully transparent (also containing not color info)
        self.occupied_tiles.clear();
        let max_x = self.min_x + self.width;
        let max_y = self.min_y + self.height;
        let first_tile_x = (self.min_x / TILE_SIZE).min(tiles_wide);
        let first_tile_y = (self.min_y / TILE_SIZE).min(tiles_tall);
        let last_tile_x = max_x.div_ceil(TILE_SIZE).min(tiles_wide);
        let last_tile_y = max_y.div_ceil(TILE_SIZE).min(tiles_tall);

        for tile_y in first_tile_y..last_tile_y {
            let mut px_start_y = (tile_y * TILE_SIZE).max(self.min_y);
            let mut px_end_y = (px_start_y + TILE_SIZE).min(max_y);
            px_start_y -= self.min_y;
            px_end_y -= self.min_y;
            for tile_x in first_tile_x..last_tile_x {
                let mut px_start_x = (tile_x * TILE_SIZE).max(self.min_x);
                let mut px_end_x = (px_start_x + TILE_SIZE).min(max_x);
                px_start_x -= self.min_x;
                px_end_x -= self.min_x;

                'px_outer: for y in px_start_y..px_end_y {
                    for x in px_start_x..px_end_x {
                        // Purposefully panicing when out of bounds. If it's out of bounds then the math is wrong and
                        // the tile is not being calculated correctly.
                        if u32::from_le_bytes(self.buffer[x + y * self.width]) > 0 {
                            self.occupied_tiles.push([tile_x as u16, tile_y as u16]);
                            break 'px_outer;
                        }
                    }
                }
            }
        }
    }
}

/// A mutable reference to a slice of image buffer data and corresponding image extents.
#[derive(Debug)]
pub struct BufferMutRef<'a> {
    pub data: &'a mut [[u8; 4]],
    pub width: usize,
    pub height: usize,
    pub width_extent: usize,
    pub height_extent: usize,
}

impl<'a> BufferMutRef<'a> {
    pub fn new(data: &'a mut [[u8; 4]], width: usize, height: usize) -> Self {
        assert!(width > 0);
        assert!(height > 0);
        BufferMutRef {
            data,
            width,
            height,
            width_extent: width - 1,
            height_extent: height - 1,
        }
    }

    #[inline(always)]
    pub fn get_range(&self, start: usize, end: usize, y: usize) -> Range<usize> {
        let row_start = y * self.width;
        let start = row_start + start;
        let end = row_start + end;
        start..end
    }

    #[inline(always)]
    pub fn get_mut_span(&mut self, start: usize, end: usize, y: usize) -> &mut [[u8; 4]] {
        let range = self.get_range(start, end, y);
        &mut self.data[range]
    }

    #[inline(always)]
    pub fn get_mut_clamped(&mut self, x: usize, y: usize) -> &mut [u8; 4] {
        let x = x.min(self.width_extent);
        let y = y.min(self.height_extent);
        &mut self.data[x + y * self.width]
    }

    #[inline(always)]
    pub fn get_mut(&mut self, x: usize, y: usize) -> &mut [u8; 4] {
        &mut self.data[x + y * self.width]
    }
}

/// A reference to a slice of image buffer data and corresponding image extents.
#[derive(Debug)]
pub struct BufferRef<'a> {
    pub data: &'a [[u8; 4]],
    pub width: usize,
    pub height: usize,
    pub width_extent: usize,
    pub height_extent: usize,
}

impl<'a> BufferRef<'a> {
    #[inline(always)]
    pub fn get_ref_clamped(&self, x: usize, y: usize) -> &[u8; 4] {
        let x = x.min(self.width_extent);
        let y = y.min(self.height_extent);
        &self.data[x + y * self.width]
    }

    #[inline(always)]
    pub fn get_ref(&self, x: usize, y: usize) -> &[u8; 4] {
        &self.data[x + y * self.width]
    }
}
