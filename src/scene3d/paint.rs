//! Paint targets (ops PAINT_TARGET .. PAINT_CLEAR): textures that keep
//! every splat until the game clears them (Splat Squad's town atlases).
//!
//! Stamps (a brush quad: centre, size, angle, colour) are rasterised here
//! into a CPU copy of the texture, beside a channel map for coverage, and
//! only the changed rectangle goes to the GPU (one `write_texture` per
//! target per frame). So a stamp costs its own area once and nothing
//! afterwards, nothing depends on a render target surviving between
//! frames (the proposal's risk with never-cleared cameras), it works the
//! same on GLES, and coverage needs no GPU read-back.

use std::collections::HashMap;
use std::sync::Mutex;

use bevy::prelude::*;
use bevy::render::render_asset::{RenderAssetUsages, RenderAssets};
use bevy::render::render_resource::{
    Extent3d, ImageCopyTexture, ImageDataLayout, Origin3d, TextureAspect, TextureDimension,
    TextureFormat,
};
use bevy::render::renderer::RenderQueue;
use bevy::render::texture::GpuImage;
use bevy::render::{Render, RenderApp, RenderSet};
use dadtainment_sdk::protocol::{PaintCoverage, Reader, op};

use super::World3d;

const MAX_SIZE: u32 = 4096;
/// Coverage reports a second.
const REPORT_HZ: f32 = 4.0;

pub struct PaintTarget {
    pub size: UVec2,
    clear: [u8; 4],
    pub rgba: Vec<u8>,
    pub chan: Vec<u8>,
    handle: Handle<Image>,
    /// Changed texels since the last upload: x0, y0, x1, y1 (exclusive).
    dirty: Option<(u32, u32, u32, u32)>,
    regions: Vec<(u32, [f32; 4])>,
}

pub struct Brush {
    size: UVec2,
    mask: Vec<u8>,
}

#[derive(Default)]
pub struct Paint {
    pub targets: HashMap<u32, PaintTarget>,
    brushes: HashMap<u32, Brush>,
    since_report: f32,
    pub reports: Vec<PaintCoverage>,
}

struct Upload {
    image: AssetId<Image>,
    origin: UVec2,
    size: UVec2,
    bytes: Vec<u8>,
    tries: u32,
}

/// Rectangles waiting for the render world (it applies them once the
/// texture exists on the GPU).
static UPLOADS: Mutex<Vec<Upload>> = Mutex::new(Vec::new());

pub struct PaintPlugin;

impl Plugin for PaintPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            flush.in_set(super::Scene3dSystems).after(super::sync_scene),
        );
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render.add_systems(Render, upload.in_set(RenderSet::PrepareResources));
        }
    }
}

fn srgb8(c: [f32; 4]) -> [u8; 4] {
    let enc = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        let s = if x <= 0.003_130_8 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5) as u8
    };
    [
        enc(c[0]),
        enc(c[1]),
        enc(c[2]),
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

fn hash(a: u32, b: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A brush's coverage at local (x, y) in -1..1 (y down the texture).
fn mask(brush: u32, seed: u32, x: f32, y: f32, brushes: &HashMap<u32, Brush>) -> f32 {
    let r = (x * x + y * y).sqrt();
    match brush {
        op::BRUSH_DISC => smooth(1.0, 0.82, r),
        op::BRUSH_SPLAT => {
            // A lobed blob (5-8 lobes, seeded) and a ring of droplets.
            let lobes = 5.0 + (hash(seed, 1) * 4.0).floor();
            let phase = hash(seed, 2) * std::f32::consts::TAU;
            let th = y.atan2(x);
            let edge = 0.62
                + 0.11 * (th * lobes + phase).sin()
                + 0.06 * (th * (lobes * 2.0 + 1.0) + phase * 1.7).sin();
            let mut a = smooth(edge + 0.03, edge - 0.03, r);
            for k in 0..7u32 {
                let ang = hash(seed, 10 + k) * std::f32::consts::TAU;
                let dist = 0.72 + hash(seed, 20 + k) * 0.2;
                let rad = 0.04 + hash(seed, 30 + k) * 0.06;
                let d = ((x - ang.cos() * dist).powi(2) + (y - ang.sin() * dist).powi(2)).sqrt();
                a = a.max(smooth(rad, rad * 0.6, d));
            }
            a
        }
        op::BRUSH_DRIP => {
            // A run from the top (y = -1) down to a seeded length, with a
            // rounded bead at its end.
            let len = 0.3 + hash(seed, 3) * 0.6;
            let end = -1.0 + 2.0 * len;
            let t = ((y + 1.0) / (2.0 * len)).clamp(0.0, 1.0);
            let half = 0.35 * (1.0 - 0.5 * t);
            let run = if y <= end {
                smooth(half, half * 0.7, x.abs())
            } else {
                0.0
            };
            let bead = smooth(0.42, 0.3, ((x * x) + (y - end).powi(2)).sqrt());
            run.max(bead) * smooth(-1.0, -0.9, y)
        }
        id => brushes.get(&id).map_or(0.0, |b| {
            let u = ((x + 1.0) * 0.5 * b.size.x as f32 - 0.5).clamp(0.0, b.size.x as f32 - 1.0);
            let v = ((y + 1.0) * 0.5 * b.size.y as f32 - 0.5).clamp(0.0, b.size.y as f32 - 1.0);
            let (x0, y0) = (u as u32, v as u32);
            let (x1, y1) = ((x0 + 1).min(b.size.x - 1), (y0 + 1).min(b.size.y - 1));
            let (fx, fy) = (u.fract(), v.fract());
            let at = |xx: u32, yy: u32| b.mask[(yy * b.size.x + xx) as usize] as f32 / 255.0;
            let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
            let bot = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
            if x.abs() > 1.0 || y.abs() > 1.0 {
                0.0
            } else {
                top + (bot - top) * fy
            }
        }),
    }
}

pub struct Stamp {
    pub uv: Vec2,
    pub size: Vec2,
    pub angle: f32,
    pub color: [f32; 4],
    pub brush: u32,
    pub seed: u32,
    pub channel: u8,
}

impl PaintTarget {
    fn mark(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
        self.dirty = Some(match self.dirty {
            Some((a, b, c, d)) => (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
            None => (x0, y0, x1, y1),
        });
    }

    fn fill(&mut self, c: [u8; 4]) {
        self.clear = c;
        for px in self.rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&c);
        }
        self.chan.fill(op::CHANNEL_NONE);
        self.mark(0, 0, self.size.x, self.size.y);
    }

    /// Draws one stamp (alpha blended in sRGB bytes).
    pub fn stamp(&mut self, s: &Stamp, brushes: &HashMap<u32, Brush>) {
        let (w, h) = (self.size.x as f32, self.size.y as f32);
        let c = Vec2::new(s.uv.x * w, s.uv.y * h);
        let half = Vec2::new(s.size.x * w, s.size.y * h).abs() * 0.5;
        if !(c.is_finite() && half.is_finite())
            || half.min_element() < 0.25
            || half.max_element() > w.max(h)
        {
            return;
        }
        let (sin, cos) = s.angle.sin_cos();
        let ext = Vec2::new(
            half.x * cos.abs() + half.y * sin.abs(),
            half.x * sin.abs() + half.y * cos.abs(),
        );
        let x0 = (c.x - ext.x).floor().max(0.0) as u32;
        let y0 = (c.y - ext.y).floor().max(0.0) as u32;
        let x1 = ((c.x + ext.x).ceil().max(0.0) as u32).min(self.size.x);
        let y1 = ((c.y + ext.y).ceil().max(0.0) as u32).min(self.size.y);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let col = srgb8(s.color);
        let opacity = s.color[3].clamp(0.0, 1.0);
        let erase = s.channel == op::CHANNEL_ERASE;
        let target = if erase { self.clear } else { col };
        for y in y0..y1 {
            for x in x0..x1 {
                let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - c;
                // Into the stamp's frame (rotate back), -1..1.
                let lx = (d.x * cos + d.y * sin) / half.x;
                let ly = (-d.x * sin + d.y * cos) / half.y;
                if lx.abs() > 1.0 || ly.abs() > 1.0 {
                    continue;
                }
                let a = mask(s.brush, s.seed, lx, ly, brushes) * if erase { 1.0 } else { opacity };
                if a <= 0.004 {
                    continue;
                }
                let i = (y * self.size.x + x) as usize;
                let px = &mut self.rgba[i * 4..i * 4 + 4];
                for k in 0..4 {
                    px[k] = (px[k] as f32 + (target[k] as f32 - px[k] as f32) * a + 0.5) as u8;
                }
                if a > 0.5 {
                    self.chan[i] = if erase { op::CHANNEL_NONE } else { s.channel };
                }
            }
        }
        self.mark(x0, y0, x1, y1);
    }

    /// Coverage of a region per channel (sampled on a grid of at most
    /// ~256 x 256 texels).
    pub fn coverage(&self, rect: [f32; 4]) -> [f32; 8] {
        let (w, h) = (self.size.x as f32, self.size.y as f32);
        let x0 = (rect[0].min(rect[2]).clamp(0.0, 1.0) * w) as u32;
        let x1 = (rect[0].max(rect[2]).clamp(0.0, 1.0) * w) as u32;
        let y0 = (rect[1].min(rect[3]).clamp(0.0, 1.0) * h) as u32;
        let y1 = (rect[1].max(rect[3]).clamp(0.0, 1.0) * h) as u32;
        let mut counts = [0u32; 8];
        let mut total = 0u32;
        let sx = ((x1 - x0) / 256).max(1);
        let sy = ((y1 - y0) / 256).max(1);
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let c = self.chan[(y * self.size.x + x) as usize];
                if (c as usize) < 8 {
                    counts[c as usize] += 1;
                }
                total += 1;
                x += sx;
            }
            y += sy;
        }
        counts.map(|n| {
            if total == 0 {
                0.0
            } else {
                n as f32 / total as f32
            }
        })
    }
}

pub fn apply_op(
    code: u8,
    r: &mut Reader,
    w: &mut World3d,
    images: &mut Assets<Image>,
    files: &HashMap<String, Vec<u8>>,
) {
    match code {
        op::PAINT_TARGET => {
            let (id, tw, th) = (
                r.u32(),
                r.u32().clamp(1, MAX_SIZE),
                r.u32().clamp(1, MAX_SIZE),
            );
            let clear = srgb8([r.f32(), r.f32(), r.f32(), r.f32()]);
            let handle = w.texture(images, id).unwrap_or_default();
            let n = (tw * th) as usize;
            let mut rgba = vec![0u8; n * 4];
            for px in rgba.chunks_exact_mut(4) {
                px.copy_from_slice(&clear);
            }
            let mut img = Image::new(
                Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                rgba.clone(),
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::RENDER_WORLD,
            );
            img.sampler = super::sampler(0);
            images.insert(&handle, img);
            w.retouch = 4;
            w.paint.targets.insert(
                id,
                PaintTarget {
                    size: UVec2::new(tw, th),
                    clear,
                    rgba,
                    chan: vec![op::CHANNEL_NONE; n],
                    handle,
                    dirty: None,
                    regions: Vec::new(),
                },
            );
        }
        op::PAINT_STAMPS => {
            let (target, count) = (r.u32(), (r.u32() as usize).min(65_536));
            let stamps: Vec<Stamp> = (0..count)
                .map(|_| Stamp {
                    uv: Vec2::new(r.f32(), r.f32()),
                    size: Vec2::new(r.f32(), r.f32()),
                    angle: r.f32(),
                    color: [r.f32(), r.f32(), r.f32(), r.f32()],
                    brush: r.u32(),
                    seed: r.u32(),
                    channel: r.u8(),
                })
                .collect();
            let paint = &mut w.paint;
            if let Some(t) = paint.targets.get_mut(&target) {
                for s in &stamps {
                    t.stamp(s, &paint.brushes);
                }
            }
        }
        op::PAINT_BRUSH => {
            let (id, name) = (r.u32(), r.str());
            let decoded = files.get(name).and_then(|bytes| {
                Image::from_buffer(
                    bytes,
                    bevy::image::ImageType::Extension("png"),
                    bevy::image::CompressedImageFormats::NONE,
                    false,
                    Default::default(),
                    RenderAssetUsages::MAIN_WORLD,
                )
                .ok()
            });
            match decoded.and_then(|img| img.try_into_dynamic().ok()) {
                Some(dynamic) => {
                    let rgba = dynamic.to_rgba8();
                    let opaque = rgba.pixels().all(|p| p.0[3] == 255);
                    let mask = rgba
                        .pixels()
                        .map(|p| {
                            if opaque {
                                ((p.0[0] as u32 + p.0[1] as u32 + p.0[2] as u32) / 3) as u8
                            } else {
                                p.0[3]
                            }
                        })
                        .collect();
                    w.paint.brushes.insert(
                        id,
                        Brush {
                            size: UVec2::new(rgba.width(), rgba.height()),
                            mask,
                        },
                    );
                }
                None => warn!("paint brush {id}: can't read {name}"),
            }
        }
        op::PAINT_REGION => {
            let (target, region, rect) = (r.u32(), r.u32(), [r.f32(), r.f32(), r.f32(), r.f32()]);
            if let Some(t) = w.paint.targets.get_mut(&target) {
                t.regions.retain(|x| x.0 != region);
                t.regions.push((region, rect));
            }
        }
        op::PAINT_CLEAR => {
            let (target, c) = (r.u32(), [r.f32(), r.f32(), r.f32(), r.f32()]);
            if let Some(t) = w.paint.targets.get_mut(&target) {
                t.fill(srgb8(c));
            }
        }
        _ => {}
    }
}

/// Sends the changed rectangles to the GPU; reports coverage 4x a second.
fn flush(time: Res<Time>, mut w: ResMut<World3d>) {
    let paint = &mut w.paint;
    let mut out = Vec::new();
    for t in paint.targets.values_mut() {
        let Some((x0, y0, x1, y1)) = t.dirty.take() else {
            continue;
        };
        let (rw, rh) = (x1 - x0, y1 - y0);
        let mut bytes = Vec::with_capacity((rw * rh * 4) as usize);
        for y in y0..y1 {
            let a = ((y * t.size.x + x0) * 4) as usize;
            bytes.extend_from_slice(&t.rgba[a..a + (rw * 4) as usize]);
        }
        out.push(Upload {
            image: t.handle.id(),
            origin: UVec2::new(x0, y0),
            size: UVec2::new(rw, rh),
            bytes,
            tries: 0,
        });
    }
    if !out.is_empty() {
        if let Ok(mut q) = UPLOADS.lock() {
            q.extend(out);
        }
    }
    paint.since_report += time.delta_secs();
    if paint.since_report >= 1.0 / REPORT_HZ {
        paint.since_report = 0.0;
        paint.reports.clear();
        for (&id, t) in &paint.targets {
            for &(region, rect) in &t.regions {
                paint.reports.push(PaintCoverage {
                    target: id,
                    region,
                    channels: t.coverage(rect),
                });
            }
        }
    }
}

fn upload(images: Res<RenderAssets<GpuImage>>, queue: Res<RenderQueue>) {
    let Ok(mut q) = UPLOADS.lock() else {
        return;
    };
    if q.is_empty() {
        return;
    }
    q.retain_mut(|u| {
        let Some(gpu) = images.get(u.image) else {
            // Not on the GPU yet (made this frame): next frame; a texture
            // that never comes (the game left) is dropped.
            u.tries += 1;
            return u.tries < 300;
        };
        if u.origin.x + u.size.x > gpu.size.x || u.origin.y + u.size.y > gpu.size.y {
            return false;
        }
        queue.write_texture(
            ImageCopyTexture {
                texture: &gpu.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: u.origin.x,
                    y: u.origin.y,
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            &u.bytes,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(u.size.x * 4),
                rows_per_image: Some(u.size.y),
            },
            Extent3d {
                width: u.size.x,
                height: u.size.y,
                depth_or_array_layers: 1,
            },
        );
        false
    });
}

/// Clears any uploads left from a game that ended.
pub fn reset() {
    if let Ok(mut q) = UPLOADS.lock() {
        q.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(w: u32, h: u32) -> PaintTarget {
        let n = (w * h) as usize;
        PaintTarget {
            size: UVec2::new(w, h),
            clear: [255; 4],
            rgba: vec![255; n * 4],
            chan: vec![op::CHANNEL_NONE; n],
            handle: Handle::default(),
            dirty: None,
            regions: Vec::new(),
        }
    }

    #[test]
    fn stamps_persist_count_and_erase() {
        let mut t = target(128, 128);
        let brushes = HashMap::new();
        let s = Stamp {
            uv: Vec2::splat(0.5),
            size: Vec2::splat(0.5),
            angle: 0.3,
            color: [1.0, 0.0, 0.0, 1.0],
            brush: op::BRUSH_SPLAT,
            seed: 7,
            channel: 2,
        };
        t.stamp(&s, &brushes);
        let cov = t.coverage([0.0, 0.0, 1.0, 1.0]);
        assert!(cov[2] > 0.05 && cov[2] < 0.25, "{cov:?}");
        assert_eq!(cov[0], 0.0);
        let centre = ((64 * 128 + 64) * 4) as usize;
        assert_eq!(&t.rgba[centre..centre + 3], &[255, 0, 0]);
        assert!(t.dirty.is_some());
        t.stamp(
            &Stamp {
                channel: op::CHANNEL_ERASE,
                brush: op::BRUSH_DISC,
                size: Vec2::splat(1.0),
                ..s
            },
            &brushes,
        );
        assert_eq!(t.coverage([0.0, 0.0, 1.0, 1.0])[2], 0.0);
        assert_eq!(&t.rgba[centre..centre + 4], &[255, 255, 255, 255]);
    }

    #[test]
    fn drips_run_down_and_bad_stamps_are_ignored() {
        let mut t = target(64, 64);
        let brushes = HashMap::new();
        t.stamp(
            &Stamp {
                uv: Vec2::new(0.5, 0.5),
                size: Vec2::new(0.1, 0.6),
                angle: 0.0,
                color: [0.0, 0.0, 1.0, 1.0],
                brush: op::BRUSH_DRIP,
                seed: 1,
                channel: 0,
            },
            &brushes,
        );
        let top = t.coverage([0.4, 0.2, 0.6, 0.4])[0];
        let below = t.coverage([0.4, 0.85, 0.6, 1.0])[0];
        assert!(top > 0.0 && below == 0.0, "{top} {below}");
        t.dirty = None;
        t.stamp(
            &Stamp {
                uv: Vec2::new(f32::NAN, 0.5),
                size: Vec2::splat(0.1),
                angle: 0.0,
                color: [1.0; 4],
                brush: 0,
                seed: 0,
                channel: 1,
            },
            &brushes,
        );
        t.stamp(
            &Stamp {
                uv: Vec2::new(5.0, 5.0),
                size: Vec2::splat(0.1),
                angle: 0.0,
                color: [1.0; 4],
                brush: 0,
                seed: 0,
                channel: 1,
            },
            &brushes,
        );
        assert!(t.dirty.is_none());
    }
}
