//! Vector art built from meshes with per-vertex colours, shared by the
//! DadTainment core and game modules (which build their meshes with it
//! and hand the vertices to the core once).
//!
//! Every object is one or a few triangle meshes with baked gradients,
//! highlights and outlines: no textures to load, crisp on a TV at any
//! resolution, and cheap to draw.
//!
//! Shapes are appended in painter's order: later shapes cover earlier ones
//! (the core alpha-blends a mesh's triangles in order).

pub use glam::Vec2;

/// Segments for a full circle; arcs use a share of it.
const CIRCLE_SEGMENTS: usize = 40;

/// A colour, kept as linear RGBA (what the GPU blends in). Constructed from
/// sRGB like Bevy's `Color::srgb`, so palettes read the same.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Color(pub [f32; 4]);

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl Color {
    pub const WHITE: Color = Color([1.0, 1.0, 1.0, 1.0]);
    pub const BLACK: Color = Color([0.0, 0.0, 0.0, 1.0]);
    pub const NONE: Color = Color([0.0, 0.0, 0.0, 0.0]);

    pub fn srgb(r: f32, g: f32, b: f32) -> Color {
        Color::srgba(r, g, b, 1.0)
    }

    pub fn srgba(r: f32, g: f32, b: f32, a: f32) -> Color {
        Color([srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a])
    }

    pub fn linear_rgba(r: f32, g: f32, b: f32, a: f32) -> Color {
        Color([r, g, b, a])
    }

    pub fn with_alpha(self, a: f32) -> Color {
        Color([self.0[0], self.0[1], self.0[2], a])
    }

    pub fn alpha(self) -> f32 {
        self.0[3]
    }

    pub fn to_linear_array(self) -> [f32; 4] {
        self.0
    }
}

/// Mixes two colours (in linear space, like the GPU would).
pub fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    let mut out = [0.0; 4];
    for i in 0..4 {
        out[i] = a.0[i] + (b.0[i] - a.0[i]) * t;
    }
    Color(out)
}

/// Scales a colour's brightness (linear RGB), keeping alpha.
pub fn shade(c: Color, k: f32) -> Color {
    Color([c.0[0] * k, c.0[1] * k, c.0[2] * k, c.0[3]])
}

/// Triangles with a colour per vertex.
#[derive(Default, Clone)]
pub struct Shape {
    pub pos: Vec<[f32; 2]>,
    pub col: Vec<[f32; 4]>,
    pub idx: Vec<u32>,
}

impl Shape {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }

    fn vertex(&mut self, p: Vec2, c: Color) -> u32 {
        self.pos.push([p.x, p.y]);
        self.col.push(c.0);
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

    /// Vertical gradient: `top` at the top of the polygon, `bottom` at the bottom.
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
            *p = [v.x, v.y];
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_matches_bevy_conversion() {
        // Bevy: Color::srgb(0.5, 0.5, 0.5).to_linear() = 0.21404114.
        let c = Color::srgb(0.5, 0.5, 0.5);
        assert!((c.0[0] - 0.214_041_14).abs() < 1e-6);
        assert_eq!(Color::srgb(1.0, 0.0, 0.0).0, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn shapes_index_their_vertices() {
        let mut s = Shape::new();
        s.circle(Vec2::ZERO, 10.0, Color::WHITE);
        s.quad([Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y], [Color::WHITE; 4]);
        assert!(s.idx.iter().all(|&i| (i as usize) < s.pos.len()));
        assert_eq!(s.pos.len(), s.col.len());
    }
}
