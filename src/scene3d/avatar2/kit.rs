//! The modelling kit the next avatars are built with: clean, analytic,
//! quad-gridded primitives (lathed limbs and capsules, star-shaped heads,
//! torsos and superellipsoid shoes and hands, face decals that hug the
//! head), each bound to bones as it is made. No signed-distance fields, no
//! remeshing: every surface keeps its designed shape and smooth normals.

use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::render::render_asset::RenderAssetUsages;

/// Bones: the engine's ten (avatar.rs order), then the feet.
pub const SPINE: u16 = 0;
pub const HEAD: u16 = 1;
pub const L_UPPER: u16 = 2;
pub const L_FORE: u16 = 3;
pub const R_UPPER: u16 = 4;
pub const R_FORE: u16 = 5;
pub const L_THIGH: u16 = 6;
pub const L_SHIN: u16 = 7;
pub const R_THIGH: u16 = 8;
pub const R_SHIN: u16 = 9;
pub const L_FOOT: u16 = 10;
pub const R_FOOT: u16 = 11;
/// The hands (at the wrists) and the fingers (at the knuckles): a hand
/// turns to what it holds and its fingers curl round it (limbs.rs).
pub const L_HAND: u16 = 12;
pub const R_HAND: u16 = 13;
pub const L_FING: u16 = 14;
pub const R_FING: u16 = 15;

/// The bone on the other side (a body built facing +Z, turned to face -Z).
pub fn mirror_bone(b: u16) -> u16 {
    match b {
        L_UPPER => R_UPPER,
        R_UPPER => L_UPPER,
        L_FORE => R_FORE,
        R_FORE => L_FORE,
        L_THIGH => R_THIGH,
        R_THIGH => L_THIGH,
        L_SHIN => R_SHIN,
        R_SHIN => L_SHIN,
        L_FOOT => R_FOOT,
        R_FOOT => L_FOOT,
        L_HAND => R_HAND,
        R_HAND => L_HAND,
        L_FING => R_FING,
        R_FING => L_FING,
        x => x,
    }
}

/// How a surface follows the bones.
#[derive(Clone, Copy, Debug)]
pub enum Bind {
    /// Wholly on one bone (a segment that turns in its ball joint).
    Rigid(u16),
    /// From bone `a` to bone `b` across the joint: by where the vertex lies
    /// along `p0`..`p1` (0..1), blended over `at` ± `w`.
    Blend {
        a: u16,
        b: u16,
        p0: Vec3,
        p1: Vec3,
        at: f32,
        w: f32,
    },
}

impl Bind {
    fn weights(&self, p: Vec3) -> ([u16; 4], [f32; 4]) {
        match *self {
            Bind::Rigid(b) => ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            Bind::Blend {
                a,
                b,
                p0,
                p1,
                at,
                w,
            } => {
                let d = p1 - p0;
                let t = (p - p0).dot(d) / d.length_squared().max(1e-6);
                let k = ((t - (at - w)) / (2.0 * w).max(1e-4)).clamp(0.0, 1.0);
                let k = k * k * (3.0 - 2.0 * k);
                ([a, b, 0, 0], [1.0 - k, k, 0.0, 0.0])
            }
        }
    }
}

/// A surface's paint: linear colour, the shader's class (avatar_rim.wgsl:
/// 0 gloss, 0.75 cloth, 1 skin/plastic) and how much ink outline it gets
/// (the hull's width times this: 0 for the face's details).
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub col: Vec3,
    pub class: f32,
    pub line: f32,
}

impl Paint {
    pub fn skin(col: Vec3) -> Paint {
        Paint {
            col,
            class: 1.0,
            line: 1.0,
        }
    }
    pub fn cloth(col: Vec3) -> Paint {
        Paint {
            col,
            class: 0.75,
            line: 1.0,
        }
    }
    pub fn detail(col: Vec3) -> Paint {
        Paint {
            col,
            class: 1.0,
            line: 0.0,
        }
    }
    pub fn gloss(col: Vec3) -> Paint {
        Paint {
            col,
            class: 0.0,
            line: 0.0,
        }
    }
}

/// Tessellation: segments around a limb, rings per metre, the sphere grid
/// (the low-poly finish uses fewer; the blocky one squares everything).
#[derive(Clone, Copy, Debug)]
pub struct Tess {
    pub around: u32,
    pub per_m: f32,
    pub sphere: (u32, u32),
    pub boxy: bool,
}

impl Tess {
    pub fn for_finish(finish: u8) -> Tess {
        match finish {
            2 => Tess {
                around: 7,
                per_m: 14.0,
                sphere: (9, 6),
                boxy: false,
            },
            5 => Tess {
                around: 4,
                per_m: 6.0,
                sphere: (4, 3),
                boxy: true,
            },
            _ => Tess {
                around: 12,
                per_m: 16.0,
                sphere: (18, 11),
                boxy: false,
            },
        }
    }
}

/// A local frame: origin and axes (x right, y up the part, z its front).
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub o: Vec3,
    pub m: Mat3,
}

impl Frame {
    pub fn at(o: Vec3) -> Frame {
        Frame {
            o,
            m: Mat3::IDENTITY,
        }
    }
    /// Along a bone from `a` to `b`, the part's front toward `front`.
    pub fn along(a: Vec3, b: Vec3, front: Vec3) -> Frame {
        let y = (b - a).normalize_or(Vec3::Y);
        let mut z = front - y * front.dot(y);
        if z.length_squared() < 1e-6 {
            z = Vec3::Z - y * y.z;
        }
        let z = z.normalize();
        let x = y.cross(z);
        Frame {
            o: a,
            m: Mat3::from_cols(x, y, z),
        }
    }
    pub fn rotated(o: Vec3, q: Quat) -> Frame {
        Frame {
            o,
            m: Mat3::from_quat(q),
        }
    }
    fn p(&self, l: Vec3) -> Vec3 {
        self.o + self.m * l
    }
    fn n(&self, l: Vec3) -> Vec3 {
        (self.m * l).normalize_or(Vec3::Y)
    }
}

#[derive(Default)]
pub struct Builder {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    col: Vec<[f32; 4]>,
    ji: Vec<[u16; 4]>,
    jw: Vec<[f32; 4]>,
    line: Vec<f32>,
    /// The live face (avatar_rim.wgsl): uv.y tags the vertex (1 the face's
    /// canvas, NO_RIM a part the rim skips, 0 neither); UV_1 is where it
    /// lies on the head (yaw, pitch from the face's front).
    tag: Vec<f32>,
    face: Vec<[f32; 2]>,
    idx: Vec<u32>,
}

/// Vertex tags (uv.y): the face's canvas; a part the Fresnel rim skips
/// (the nose: a small bump that would catch a ring of light).
pub const CANVAS: f32 = 1.0;
pub const NO_RIM: f32 = 0.5;

impl Builder {
    pub fn tris(&self) -> usize {
        self.idx.len() / 3
    }

    /// Vertices so far (to tag what is built next).
    pub fn verts(&self) -> usize {
        self.pos.len()
    }

    /// The vertices from `from` on are the face's canvas: each gets its
    /// direction from the head's centre as (yaw, pitch) (the shader draws
    /// the eyes, brows and mouth there). The back of the head is left
    /// untagged, so the yaw's wrap there never draws a face.
    pub fn face_canvas(&mut self, from: usize, centre: Vec3) {
        for i in from..self.pos.len() {
            let d = (self.pos[i] - centre).normalize_or(Vec3::Z);
            self.face[i] = [d.x.atan2(d.z), d.y.clamp(-1.0, 1.0).asin()];
            self.tag[i] = if self.face[i][0].abs() < 1.9 {
                CANVAS
            } else {
                0.0
            };
        }
    }

    /// The vertices from `from` on lean their normals toward `dir` by `k`
    /// (a soft bump that shades into the surface it sits on).
    pub fn lean_normals(&mut self, from: usize, dir: Vec3, k: f32) {
        for n in &mut self.nrm[from..] {
            *n = n.lerp(dir, k).normalize_or(dir);
        }
    }

    /// The vertices from `from` on get no rim (NO_RIM).
    pub fn no_rim(&mut self, from: usize) {
        for t in &mut self.tag[from..] {
            *t = NO_RIM;
        }
    }

    fn vert(&mut self, p: Vec3, n: Vec3, paint: Paint, bind: Bind) -> u32 {
        let (j, w) = bind.weights(p);
        self.pos.push(p);
        self.nrm.push(n);
        self.col
            .push([paint.col.x, paint.col.y, paint.col.z, paint.class]);
        self.ji.push(j);
        self.jw.push(w);
        self.line.push(paint.line);
        self.tag.push(0.0);
        self.face.push([0.0, 0.0]);
        (self.pos.len() - 1) as u32
    }

    /// A grid of `rows` x `cols` vertices (closed around in u), quads
    /// split into triangles.
    fn grid(
        &mut self,
        rows: u32,
        cols: u32,
        mut f: impl FnMut(u32, u32) -> (Vec3, Vec3),
        paint: Paint,
        bind: Bind,
    ) {
        let base = self.pos.len() as u32;
        for r in 0..rows {
            for c in 0..=cols {
                let (p, n) = f(r, c % cols.max(1));
                self.vert(p, n, paint, bind);
            }
        }
        let w = cols + 1;
        for r in 0..rows.saturating_sub(1) {
            for c in 0..cols {
                let a = base + r * w + c;
                let b = a + 1;
                let d = a + w;
                let e = d + 1;
                self.idx.extend([a, b, d, b, e, d]);
            }
        }
    }

    /// A surface of revolution about the frame's y: `profile` is (height,
    /// half-width, half-depth) from bottom to top (0 closes a pole).
    pub fn lathe(
        &mut self,
        fr: Frame,
        profile: &[(f32, f32, f32)],
        t: &Tess,
        paint: Paint,
        bind: Bind,
    ) {
        let around = t.around;
        let n = profile.len();
        // The profile's slope (radius against height) for the normals.
        let slope: Vec<Vec2> = (0..n)
            .map(|i| {
                let a = profile[i.saturating_sub(1)];
                let b = profile[(i + 1).min(n - 1)];
                let dr = (b.1 + b.2 - a.1 - a.2) * 0.5;
                let dh = b.0 - a.0;
                Vec2::new(dh, -dr).normalize_or(Vec2::X)
            })
            .collect();
        let off = if t.boxy {
            std::f32::consts::FRAC_PI_4
        } else {
            0.0
        };
        let sq = if t.boxy {
            std::f32::consts::SQRT_2
        } else {
            1.0
        };
        self.grid(
            n as u32,
            around,
            |r, c| {
                let (h, rx, rz) = profile[r as usize];
                let th = c as f32 / around as f32 * std::f32::consts::TAU + off;
                let (s, co) = th.sin_cos();
                let local = Vec3::new(s * rx * sq, h, co * rz * sq);
                let m = (rx + rz) * 0.5;
                let radial = Vec3::new(s * m / rx.max(1e-4), 0.0, co * m / rz.max(1e-4))
                    .normalize_or(Vec3::Z);
                let nn = slope[r as usize];
                let mut nl = radial * nn.x + Vec3::Y * nn.y;
                if rx.max(rz) < 1e-5 {
                    nl = Vec3::Y * if r == 0 { -1.0 } else { 1.0 };
                }
                (fr.p(local), fr.n(nl))
            },
            paint,
            bind,
        );
    }

    /// A tapered capsule from `a` (radius `ra`) to `b` (`rb`), elliptic by
    /// `sx`/`sz`, its front toward `front`.
    #[allow(clippy::too_many_arguments)]
    pub fn capsule(
        &mut self,
        a: Vec3,
        b: Vec3,
        ra: f32,
        rb: f32,
        front: Vec3,
        (sx, sz): (f32, f32),
        t: &Tess,
        paint: Paint,
        bind: Bind,
    ) {
        let fr = Frame::along(a, b, front);
        let len = a.distance(b);
        let mut prof = Vec::new();
        let cap = if t.boxy { 2 } else { 3 };
        for i in 0..=cap {
            let th =
                -std::f32::consts::FRAC_PI_2 + i as f32 / cap as f32 * std::f32::consts::FRAC_PI_2;
            prof.push((th.sin() * ra, th.cos() * ra * sx, th.cos() * ra * sz));
        }
        let mid = ((len * t.per_m) as usize).max(1);
        for i in 1..mid {
            let k = i as f32 / mid as f32;
            let r = ra + (rb - ra) * k;
            prof.push((k * len, r * sx, r * sz));
        }
        for i in 0..=cap {
            let th = i as f32 / cap as f32 * std::f32::consts::FRAC_PI_2;
            prof.push((len + th.sin() * rb, th.cos() * rb * sx, th.cos() * rb * sz));
        }
        // Thin parts (fingers of a thumb, a wrist) need fewer sides.
        let around =
            ((t.around as f32 * (ra.max(rb) / 0.06).sqrt().clamp(0.6, 1.0)).round() as u32).max(4);
        self.lathe(fr, &prof, &Tess { around, ..*t }, paint, bind);
    }

    /// A star-shaped closed surface about the frame's origin: its radius
    /// along each (local, unit) direction.
    pub fn star(&mut self, fr: Frame, r: &dyn Fn(Vec3) -> f32, t: &Tess, paint: Paint, bind: Bind) {
        // Fewer segments on small parts (an ear, a thumb) than on the head.
        let size = [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_Y]
            .iter()
            .map(|d| r(*d))
            .fold(0.0, f32::max);
        let k = (size / 0.18).sqrt().clamp(0.45, 1.0);
        let cols = ((t.sphere.0 as f32 * k).round() as u32).max(4);
        let rows = ((t.sphere.1 as f32 * k).round() as u32).max(3) + 1;
        let g = |l: Vec3| -> f32 {
            let len = l.length().max(1e-6);
            len / r(l / len)
        };
        self.grid(
            rows,
            cols,
            |ri, c| {
                let v = ri as f32 / (rows - 1) as f32;
                let ph = -std::f32::consts::FRAC_PI_2 + v * std::f32::consts::PI;
                let th = c as f32 / cols as f32 * std::f32::consts::TAU
                    + if t.boxy {
                        std::f32::consts::FRAC_PI_4
                    } else {
                        0.0
                    };
                let d = Vec3::new(ph.cos() * th.sin(), ph.sin(), ph.cos() * th.cos());
                let p = d * r(d);
                let e = 1e-3;
                let gn = Vec3::new(
                    g(p + Vec3::X * e) - g(p - Vec3::X * e),
                    g(p + Vec3::Y * e) - g(p - Vec3::Y * e),
                    g(p + Vec3::Z * e) - g(p - Vec3::Z * e),
                );
                (fr.p(p), fr.n(gn.normalize_or(d)))
            },
            paint,
            bind,
        );
    }

    /// A rounded box (superellipsoid of exponent `pw`; 2: an ellipsoid).
    pub fn blob(&mut self, fr: Frame, radii: Vec3, pw: f32, t: &Tess, paint: Paint, bind: Bind) {
        let pw = if t.boxy { pw.max(6.0) } else { pw };
        self.star(
            fr,
            &move |d: Vec3| superellipse(d, radii, pw),
            t,
            paint,
            bind,
        );
    }

    /// A decal hugging a star surface (the head): a filled ellipse at
    /// (yaw, pitch) radians from the frame's front, `size` its half-extents
    /// in radians, turned by `tilt`, raised `lift` off the surface.
    #[allow(clippy::too_many_arguments)]
    pub fn decal(
        &mut self,
        fr: Frame,
        r: &dyn Fn(Vec3) -> f32,
        at: Vec2,
        size: Vec2,
        tilt: f32,
        lift: f32,
        paint: Paint,
        bind: Bind,
    ) {
        let (rings, segs) = (3u32, 14u32);
        let base = self.pos.len() as u32;
        let (ts, tc) = tilt.sin_cos();
        let point = |u: Vec2| -> (Vec3, Vec3) {
            let a = at + Vec2::new(u.x * tc - u.y * ts, u.x * ts + u.y * tc);
            let d = Vec3::new(a.y.cos() * a.x.sin(), a.y.sin(), a.y.cos() * a.x.cos());
            let p = d * (r(d) + lift);
            (fr.p(p), fr.n(d))
        };
        let (c, n) = point(Vec2::ZERO);
        self.vert(c, n, paint, bind);
        for ri in 1..=rings {
            let k = ri as f32 / rings as f32;
            for s in 0..segs {
                let th = s as f32 / segs as f32 * std::f32::consts::TAU;
                let (p, n) = point(Vec2::new(th.cos() * size.x * k, th.sin() * size.y * k));
                self.vert(p, n, paint, bind);
            }
        }
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            self.idx.extend([base, base + 1 + s, base + 1 + s1]);
        }
        for ri in 1..rings {
            let r0 = base + 1 + (ri - 1) * segs;
            let r1 = r0 + segs;
            for s in 0..segs {
                let s1 = (s + 1) % segs;
                self.idx
                    .extend([r0 + s, r1 + s, r0 + s1, r0 + s1, r1 + s, r1 + s1]);
            }
        }
    }

    /// A stroke hugging a star surface: a curved band through `pts`
    /// (yaw, pitch), `width` radians thick (tapered at the ends).
    #[allow(clippy::too_many_arguments)]
    pub fn stroke(
        &mut self,
        fr: Frame,
        r: &dyn Fn(Vec3) -> f32,
        pts: &[Vec2],
        width: f32,
        lift: f32,
        paint: Paint,
        bind: Bind,
    ) {
        let n = 12usize;
        let curve = |t: f32| -> Vec2 {
            // Quadratic/cubic Bezier through the control points.
            let mut q: Vec<Vec2> = pts.to_vec();
            while q.len() > 1 {
                q = q.windows(2).map(|w| w[0].lerp(w[1], t)).collect();
            }
            q[0]
        };
        let base = self.pos.len() as u32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            let c = curve(t);
            let tan =
                (curve((t + 0.01).min(1.0)) - curve((t - 0.01).max(0.0))).normalize_or(Vec2::X);
            let nrm = Vec2::new(-tan.y, tan.x);
            let w = width * 0.5 * (1.0 - (2.0 * t - 1.0).powi(4)).max(0.25);
            for s in [-1.0f32, 1.0] {
                let a = c + nrm * w * s;
                let d = Vec3::new(a.y.cos() * a.x.sin(), a.y.sin(), a.y.cos() * a.x.cos());
                let p = d * (r(d) + lift);
                self.vert(fr.p(p), fr.n(d), paint, bind);
            }
        }
        for i in 0..n as u32 {
            let a = base + i * 2;
            self.idx.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }

    /// Hair: a shell over a star surface from the hairline (its pitch for
    /// each yaw, 0 the front) up over the crown, `thick` out from the
    /// surface, its lower edge tucked in to the surface (a clean lip).
    #[allow(clippy::too_many_arguments)]
    pub fn shell(
        &mut self,
        fr: Frame,
        r: &dyn Fn(Vec3) -> f32,
        hairline: &dyn Fn(f32) -> f32,
        thick: &dyn Fn(Vec3) -> f32,
        t: &Tess,
        paint: Paint,
        bind: Bind,
    ) {
        let (cols, rows) = (t.sphere.0 + t.sphere.0 / 2, t.sphere.1);
        // The shell thins to a fine edge at the hairline (no wide lip).
        let outer = |d: Vec3| {
            let yaw = d.x.atan2(d.z);
            let above = d.y.clamp(-1.0, 1.0).asin() - hairline(yaw);
            r(d) + thick(d) * (0.3 + 0.7 * sstep(0.0, 0.3, above))
        };
        let g = |l: Vec3| -> f32 {
            let len = l.length().max(1e-6);
            len / outer(l / len)
        };
        let dir = |yaw: f32, pitch: f32| {
            Vec3::new(
                pitch.cos() * yaw.sin(),
                pitch.sin(),
                pitch.cos() * yaw.cos(),
            )
        };
        self.grid(
            rows + 2,
            cols,
            |ri, c| {
                let yaw = c as f32 / cols as f32 * std::f32::consts::TAU
                    + if t.boxy {
                        std::f32::consts::FRAC_PI_4
                    } else {
                        0.0
                    };
                let low = hairline(yaw);
                let k = ri.saturating_sub(1) as f32 / rows as f32;
                let pitch = low + (std::f32::consts::FRAC_PI_2 - low) * k;
                let d = dir(yaw, pitch);
                let p = if ri == 0 {
                    d * (r(d) + 0.002)
                } else {
                    d * outer(d)
                };
                let e = 1e-3;
                let q = d * outer(d);
                let mut n = Vec3::new(
                    g(q + Vec3::X * e) - g(q - Vec3::X * e),
                    g(q + Vec3::Y * e) - g(q - Vec3::Y * e),
                    g(q + Vec3::Z * e) - g(q - Vec3::Z * e),
                )
                .normalize_or(d);
                if ri == 0 {
                    // The lip faces down, out of the hairline.
                    let down = (dir(yaw, pitch - 0.1) - d).normalize_or(-Vec3::Y);
                    n = (n * 0.3 + down).normalize_or(n);
                }
                (fr.p(p), fr.n(n))
            },
            paint,
            bind,
        );
    }

    /// Everything turned to face -Z (a figure seen from behind), each bone
    /// swapped for its mirror (the left arm is still on screen left).
    pub fn turn_around(&mut self) {
        for p in self.pos.iter_mut() {
            *p = Vec3::new(-p.x, p.y, -p.z);
        }
        for n in self.nrm.iter_mut() {
            *n = Vec3::new(-n.x, n.y, -n.z);
        }
        for j in self.ji.iter_mut() {
            *j = j.map(mirror_bone);
        }
    }

    pub fn mesh(self) -> Mesh {
        let uv: Vec<[f32; 2]> = self
            .line
            .iter()
            .zip(&self.tag)
            .map(|(l, t)| [*l, *t])
            .collect();
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            self.pos.iter().map(|v| v.to_array()).collect::<Vec<_>>(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_NORMAL,
            self.nrm.iter().map(|v| v.to_array()).collect::<Vec<_>>(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, self.face)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.col)
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(self.ji),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, self.jw)
        .with_inserted_indices(Indices::U32(self.idx))
    }
}

/// A superellipsoid's radius along a unit direction.
pub fn superellipse(d: Vec3, r: Vec3, p: f32) -> f32 {
    let s = (d.x / r.x).abs().powf(p) + (d.y / r.y).abs().powf(p) + (d.z / r.z).abs().powf(p);
    s.powf(-1.0 / p)
}

/// Smoothstep.
pub fn sstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
