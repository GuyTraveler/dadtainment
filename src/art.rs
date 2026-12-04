//! Vector art built from meshes with per-vertex colours.
//!
//! Every object (the popper, a bucket, the stage) is drawn as one or a few
//! triangle meshes with baked gradients, highlights and outlines, all using
//! one shared white `ColorMaterial`: no textures to load, crisp on a TV at
//! any resolution, and cheap to draw (few draw calls, no shaders beyond
//! Bevy's 2D one, no post-processing).
//!
//! Shapes are appended in painter's order: later shapes cover earlier ones
//! (the shared material alpha-blends, so a mesh's triangles draw in order).

use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::sprite::AlphaMode2d;

/// Segments for a full circle; arcs use a share of it.
const CIRCLE_SEGMENTS: usize = 40;

#[derive(Default)]
pub struct Shape {
    pos: Vec<[f32; 3]>,
    col: Vec<[f32; 4]>,
    idx: Vec<u32>,
}

fn rgba(c: Color) -> [f32; 4] {
    c.to_linear().to_f32_array()
}

/// Mixes two colours (in linear space, like the GPU would).
pub fn mix(a: Color, b: Color, t: f32) -> Color {
    Color::LinearRgba(a.to_linear().mix(&b.to_linear(), t.clamp(0.0, 1.0)))
}

/// Scales a colour's brightness (linear RGB), keeping alpha.
pub fn shade(c: Color, k: f32) -> Color {
    let l = c.to_linear();
    Color::LinearRgba(LinearRgba::new(l.red * k, l.green * k, l.blue * k, l.alpha))
}

impl Shape {
    pub fn new() -> Self {
        Self::default()
    }

    fn vertex(&mut self, p: Vec2, c: Color) -> u32 {
        self.pos.push([p.x, p.y, 0.0]);
        self.col.push(rgba(c));
        (self.pos.len() - 1) as u32
    }

    /// A polygon that is star-shaped around its centroid (any convex shape,
    /// and the mildly concave ones used here), filled with a colour
    /// computed per vertex.
    pub fn poly_with(&mut self, pts: &[Vec2], color: impl Fn(Vec2) -> Color) {
        if pts.len() < 3 {
            return;
        }
        let centre = pts.iter().copied().sum::<Vec2>() / pts.len() as f32;
        let c = self.vertex(centre, color(centre));
        let first = self.pos.len() as u32;
        for &p in pts {
            self.vertex(p, color(p));
        }
        let n = pts.len() as u32;
        for i in 0..n {
            self.idx.extend([c, first + i, first + (i + 1) % n]);
        }
    }

    pub fn poly(&mut self, pts: &[Vec2], color: Color) {
        self.poly_with(pts, |_| color);
    }

    /// Any simple polygon (concave ones too, e.g. the logo's hair around
    /// the forehead), filled by ear clipping.
    pub fn poly_any(&mut self, pts: &[Vec2], color: Color) {
        let n = pts.len();
        if n < 3 {
            return;
        }
        let first = self.pos.len() as u32;
        for &p in pts {
            self.vertex(p, color);
        }
        let ccw = (0..n)
            .map(|i| pts[i].perp_dot(pts[(i + 1) % n]))
            .sum::<f32>()
            > 0.0;
        let inside = |p: Vec2, a: Vec2, b: Vec2, c: Vec2| {
            let (d1, d2, d3) = (
                (b - a).perp_dot(p - a),
                (c - b).perp_dot(p - b),
                (a - c).perp_dot(p - c),
            );
            !((d1 < 0.0 || d2 < 0.0 || d3 < 0.0) && (d1 > 0.0 || d2 > 0.0 || d3 > 0.0))
        };
        let mut left: Vec<usize> = (0..n).collect();
        while left.len() > 3 {
            let m = left.len();
            let ear = (0..m).find(|&i| {
                let (a, b, c) = (left[(i + m - 1) % m], left[i], left[(i + 1) % m]);
                let cross = (pts[b] - pts[a]).perp_dot(pts[c] - pts[b]);
                if cross.abs() < 1e-6 {
                    return true; // collinear: drop the vertex
                }
                (cross > 0.0) == ccw
                    && !left.iter().any(|&k| {
                        k != a && k != b && k != c && inside(pts[k], pts[a], pts[b], pts[c])
                    })
            });
            let Some(i) = ear else { break };
            let (a, b, c) = (left[(i + m - 1) % m], left[i], left[(i + 1) % m]);
            if (pts[b] - pts[a]).perp_dot(pts[c] - pts[b]).abs() >= 1e-6 {
                self.idx
                    .extend([first + a as u32, first + b as u32, first + c as u32]);
            }
            left.remove(i);
        }
        if left.len() == 3 {
            self.idx.extend(left.iter().map(|&k| first + k as u32));
        }
    }

    /// Vertical gradient: `top` at y = `y_top`, `bottom` at y = `y_bottom`.
    pub fn poly_vgrad(&mut self, pts: &[Vec2], top: Color, bottom: Color) {
        let (lo, hi) = pts.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
            (lo.min(p.y), hi.max(p.y))
        });
        self.poly_with(pts, |p| mix(bottom, top, (p.y - lo) / (hi - lo).max(1e-3)));
    }

    /// The polygon pushed out by `width` along its vertex normals: an
    /// outline when drawn (darker) before the polygon itself.
    pub fn outline(&mut self, pts: &[Vec2], width: f32, color: Color) {
        let grown = grow(pts, width);
        self.poly(&grown, color);
    }

    /// Four corners, each with its own colour.
    pub fn quad(&mut self, corners: [Vec2; 4], colors: [Color; 4]) {
        let first = self.pos.len() as u32;
        for (p, c) in corners.into_iter().zip(colors) {
            self.vertex(p, c);
        }
        self.idx
            .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
    }

    pub fn ellipse_with(&mut self, centre: Vec2, radii: Vec2, color: impl Fn(Vec2) -> Color) {
        self.poly_with(&ellipse_points(centre, radii, CIRCLE_SEGMENTS), color);
    }

    pub fn ellipse(&mut self, centre: Vec2, radii: Vec2, color: Color) {
        self.ellipse_with(centre, radii, |_| color);
    }

    pub fn circle(&mut self, centre: Vec2, r: f32, color: Color) {
        self.ellipse(centre, Vec2::splat(r), color);
    }

    /// A circle lit from the upper left: `light` towards the highlight,
    /// `dark` on the far side.
    pub fn ball(&mut self, centre: Vec2, r: f32, light: Color, dark: Color) {
        let light_at = centre + Vec2::new(-0.35, 0.45) * r;
        self.ellipse_with(centre, Vec2::splat(r), |p| {
            mix(
                light,
                dark,
                (p.distance(light_at) / (1.6 * r)).clamp(0.0, 1.0),
            )
        });
    }

    /// Radial gradient from `inner` at the centre to `outer` at the edge.
    pub fn glow(&mut self, centre: Vec2, radii: Vec2, inner: Color, outer: Color) {
        let first = self.vertex(centre, inner);
        let pts = ellipse_points(centre, radii, CIRCLE_SEGMENTS);
        let start = self.pos.len() as u32;
        for p in &pts {
            self.vertex(*p, outer);
        }
        let n = pts.len() as u32;
        for i in 0..n {
            self.idx.extend([first, start + i, start + (i + 1) % n]);
        }
    }

    /// A thick line with square ends.
    pub fn line(&mut self, a: Vec2, b: Vec2, width: f32, color: Color) {
        let n = (b - a).normalize_or_zero().perp() * width * 0.5;
        self.quad([a + n, b + n, b - n, a - n], [color; 4]);
    }

    /// A thick line with round ends.
    pub fn capsule(&mut self, a: Vec2, b: Vec2, width: f32, color: Color) {
        self.line(a, b, width, color);
        self.circle(a, width * 0.5, color);
        self.circle(b, width * 0.5, color);
    }

    pub fn rounded_rect_points(centre: Vec2, size: Vec2, radius: f32) -> Vec<Vec2> {
        let r = radius.min(size.x * 0.5).min(size.y * 0.5);
        let h = size * 0.5 - Vec2::splat(r);
        let mut pts = Vec::with_capacity(4 * 9);
        for (k, corner) in [
            Vec2::new(h.x, h.y),
            Vec2::new(-h.x, h.y),
            Vec2::new(-h.x, -h.y),
            Vec2::new(h.x, -h.y),
        ]
        .into_iter()
        .enumerate()
        {
            for s in 0..=8 {
                let a = (k as f32 + s as f32 / 8.0) * std::f32::consts::FRAC_PI_2;
                pts.push(centre + corner + Vec2::from_angle(a) * r);
            }
        }
        pts
    }

    pub fn rounded_rect(
        &mut self,
        centre: Vec2,
        size: Vec2,
        radius: f32,
        top: Color,
        bottom: Color,
    ) {
        self.poly_vgrad(
            &Self::rounded_rect_points(centre, size, radius),
            top,
            bottom,
        );
    }

    /// Appends another shape (already in this shape's coordinates).
    pub fn extend(&mut self, other: Shape) {
        let base = self.pos.len() as u32;
        self.pos.extend(other.pos);
        self.col.extend(other.col);
        self.idx.extend(other.idx.into_iter().map(|i| i + base));
    }

    /// Moves, rotates and scales everything appended so far.
    pub fn transform(&mut self, offset: Vec2, angle: f32, scale: Vec2) {
        let rot = Vec2::from_angle(angle);
        for p in &mut self.pos {
            let v = rot.rotate(Vec2::new(p[0], p[1]) * scale) + offset;
            p[0] = v.x;
            p[1] = v.y;
        }
    }

    /// The mesh (uploaded once; the CPU copy is dropped). Art never changes
    /// a mesh after creating it: Bevy 0.15 leaks GPU memory when a mesh is
    /// modified every frame, so moving parts use transforms instead.
    pub fn mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.col)
        .with_inserted_indices(Indices::U32(self.idx))
    }
}

/// A five-pointed star.
pub fn star(s: &mut Shape, centre: Vec2, r: f32, color: Color) {
    let pts: Vec<Vec2> = (0..10)
        .map(|i| {
            let a = std::f32::consts::FRAC_PI_2 + i as f32 * std::f32::consts::PI / 5.0;
            centre + Vec2::from_angle(a) * if i % 2 == 0 { r } else { r * 0.45 }
        })
        .collect();
    s.poly(&pts, color);
}

pub fn ellipse_points(centre: Vec2, radii: Vec2, segments: usize) -> Vec<Vec2> {
    (0..segments)
        .map(|i| {
            centre + Vec2::from_angle(i as f32 / segments as f32 * std::f32::consts::TAU) * radii
        })
        .collect()
}

/// Pushes a polygon's vertices out along their (averaged) normals.
pub fn grow(pts: &[Vec2], width: f32) -> Vec<Vec2> {
    let n = pts.len();
    let centre = pts.iter().copied().sum::<Vec2>() / n as f32;
    (0..n)
        .map(|i| {
            let prev = pts[(i + n - 1) % n];
            let next = pts[(i + 1) % n];
            let p = pts[i];
            // Outward normals of the two edges, averaged; flipped if they
            // point inwards (polygon wound either way).
            let mut normal = ((p - prev).perp() + (next - p).perp()).normalize_or_zero();
            if normal.dot(p - centre) < 0.0 {
                normal = -normal;
            }
            p + normal * width
        })
        .collect()
}

/// The material for art with see-through parts (glows, the popper's clear
/// hood, HUD panels): white, so vertex colours show as they are, and
/// alpha-blended.
#[derive(Resource)]
pub struct ArtMaterial(pub Handle<ColorMaterial>);

/// The material for fully opaque art (the stage, players, buckets,
/// popcorn): drawn with depth testing, so the GPU skips pixels hidden
/// behind nearer opaque art instead of blending every layer. Shapes within
/// one mesh still paint in order (equal depth passes the 2D depth test).
#[derive(Resource)]
pub struct OpaqueArt(pub Handle<ColorMaterial>);

pub struct ArtPlugin;

impl Plugin for ArtPlugin {
    fn build(&self, app: &mut App) {
        let mut materials = app.world_mut().resource_mut::<Assets<ColorMaterial>>();
        let blend = materials.add(ColorMaterial {
            color: Color::WHITE,
            alpha_mode: AlphaMode2d::Blend,
            texture: None,
        });
        let opaque = materials.add(ColorMaterial {
            color: Color::WHITE,
            alpha_mode: AlphaMode2d::Opaque,
            texture: None,
        });
        app.insert_resource(ArtMaterial(blend))
            .insert_resource(OpaqueArt(opaque));
    }
}
