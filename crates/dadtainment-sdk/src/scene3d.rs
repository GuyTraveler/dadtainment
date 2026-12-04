//! The 3D tier: a lit, shadowed, post-processed 3D scene behind the 2D
//! layer, game WGSL materials, paint targets, secondary views, and the
//! players as sculpted 3D avatars or relit camera cut-outs.
//! docs/SDK3D.md is the reference; this is the game side.
//!
//! Units are metres, +Y up, right-handed; a camera or light looks down its
//! local -Z. The 3D scene renders at a reduced resolution and is upscaled
//! (sharpened) to the TV; the game's 2D nodes (text, HUD) still draw at the
//! TV's resolution, on top.
//!
//! ```ignore
//! if !ctx.has_3d() { /* an older core: show a message, or a 2D fallback */ }
//! ctx.scene3d(&Scene3d::default());
//! ctx.camera3d(&Camera3::looking_at(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 1.0, 0.0)));
//! ctx.light3d(&Light::sun(Color::srgb(1.0, 0.9, 0.8), 20_000.0, 1), None, Tf3::looking_dir(Vec3::new(-0.3, -1.0, -0.4)));
//! let ground = ctx.mesh3d(&Mesh3::plane(40.0, 40.0));
//! let grass = ctx.material3d(&Pbr { base: Color::srgb(0.3, 0.5, 0.2), ..Pbr::default() });
//! ctx.spawn3d(Some(ground), Some(grass), None, Tf3::IDENTITY);
//! ctx.avatar3d(None, &Avatar3d { style: op::AV3_EXPLORER, ..Avatar3d::default() });
//! ```

pub use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

use crate::protocol::{PaintCoverage, op};
use crate::{Color, Ctx, MeshId, Node, Vec2};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MaterialId(pub u32);

/// As a parent: the main camera (a node then moves with it, e.g. a
/// full-screen composite quad at z = -0.5).
pub const CAMERA: Node = Node(op::PARENT_CAMERA);

/// A texture: uploaded, a view's or paint target's, or an engine one.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TexId(pub u32);

impl TexId {
    pub const NONE: TexId = TexId(0);
    pub const WHITE: TexId = TexId(op::TEX_WHITE);
    pub const BLACK: TexId = TexId(op::TEX_BLACK);
    /// Tiling RGBA value noise, one octave per channel (256 x 256).
    pub const NOISE: TexId = TexId(op::TEX_NOISE);
    /// A player's cut-out (rgb, alpha = matte), while their card is on.
    pub fn player_card(slot: usize) -> TexId {
        TexId(op::TEX_PLAYER_CARD + slot as u32)
    }
}

/// A 3D placement relative to the parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tf3 {
    pub pos: Vec3,
    pub rot: Quat,
    pub scale: Vec3,
}

impl Default for Tf3 {
    fn default() -> Self {
        Tf3::IDENTITY
    }
}

impl Tf3 {
    pub const IDENTITY: Tf3 = Tf3 {
        pos: Vec3::ZERO,
        rot: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    pub fn at(x: f32, y: f32, z: f32) -> Tf3 {
        Tf3 {
            pos: Vec3::new(x, y, z),
            ..Tf3::IDENTITY
        }
    }
    pub fn at_v(pos: Vec3) -> Tf3 {
        Tf3 {
            pos,
            ..Tf3::IDENTITY
        }
    }
    pub fn rotated(self, rot: Quat) -> Tf3 {
        Tf3 { rot, ..self }
    }
    pub fn scaled(self, s: f32) -> Tf3 {
        Tf3 {
            scale: Vec3::splat(s),
            ..self
        }
    }
    pub fn scaled_xyz(self, scale: Vec3) -> Tf3 {
        Tf3 { scale, ..self }
    }
    /// Turned so its -Z looks at `target` (Y up).
    pub fn looking_at(self, target: Vec3) -> Tf3 {
        Tf3 {
            rot: look_rotation(target - self.pos, Vec3::Y),
            ..self
        }
    }
    /// At the origin, -Z along `dir` (a sun's direction of travel).
    pub fn looking_dir(dir: Vec3) -> Tf3 {
        Tf3 {
            rot: look_rotation(dir, Vec3::Y),
            ..Tf3::IDENTITY
        }
    }
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rot, self.pos)
    }
}

/// The rotation that points -Z along `forward` with +Y as near `up` as it
/// can be (as Bevy's `looking_to`).
pub fn look_rotation(forward: Vec3, up: Vec3) -> Quat {
    let back = (-forward).try_normalize().unwrap_or(Vec3::Z);
    let up = up.try_normalize().unwrap_or(Vec3::Y);
    let right = up
        .cross(back)
        .try_normalize()
        .unwrap_or_else(|| back.any_orthonormal_vector());
    let up = back.cross(right);
    Quat::from_mat3(&Mat3::from_cols(right, up, back))
}

fn tf(w: &mut crate::protocol::Writer, t: &Tf3) {
    w.f32s(&t.pos.to_array())
        .f32s(&t.rot.to_array())
        .f32s(&t.scale.to_array());
}

/// The scene: SCENE3D. Render scale 0 lets the engine choose per device
/// (about 0.667: 720p for a 1080p TV).
#[derive(Clone, Copy, Debug)]
pub struct Scene3d {
    pub msaa: u8,
    pub render_scale: f32,
    /// The upscale's sharpening, 0..1.
    pub sharpen: f32,
    pub clear: Color,
}

impl Default for Scene3d {
    fn default() -> Self {
        Scene3d {
            msaa: 1,
            render_scale: 0.0,
            sharpen: 0.35,
            clear: Color::srgb(0.05, 0.05, 0.08),
        }
    }
}

/// The main camera: CAMERA3D.
#[derive(Clone, Copy, Debug)]
pub struct Camera3 {
    pub pos: Vec3,
    pub rot: Quat,
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    /// Render layers it draws (bit 0: nodes' default layer).
    pub layers: u32,
}

impl Default for Camera3 {
    fn default() -> Self {
        Camera3 {
            pos: Vec3::new(0.0, 1.6, 5.0),
            rot: Quat::IDENTITY,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 1000.0,
            layers: 1,
        }
    }
}

impl Camera3 {
    pub fn looking_at(pos: Vec3, target: Vec3) -> Camera3 {
        Camera3 {
            pos,
            rot: look_rotation(target - pos, Vec3::Y),
            ..Camera3::default()
        }
    }

    /// Where a world point shows on the TV, in the 2D layer's units (the
    /// play field: 1080 high, origin at the centre); None behind the
    /// camera. For text and HUD that follows something in 3D.
    pub fn project(&self, p: Vec3, field: Vec2) -> Option<Vec2> {
        let local = self.rot.inverse() * (p - self.pos);
        if local.z >= -1e-4 {
            return None;
        }
        let f = 1.0 / (self.fov_y_deg.to_radians() * 0.5).tan();
        let aspect = field.x / field.y.max(1.0);
        let ndc = Vec2::new(local.x * f / aspect / -local.z, local.y * f / -local.z);
        Some(ndc * field * 0.5)
    }
}

/// FOG3D.
#[derive(Clone, Copy, Debug)]
pub enum Fog {
    Off,
    Linear {
        color: Color,
        start: f32,
        end: f32,
    },
    Exp {
        color: Color,
        density: f32,
    },
    Exp2 {
        color: Color,
        density: f32,
    },
    /// Colour-dependent extinction and inscattering (Bevy's atmospheric).
    Atmospheric {
        color: Color,
        extinction: f32,
        inscattering: f32,
    },
}

/// Post: POST3D.
#[derive(Clone, Copy, Debug)]
pub struct Post {
    pub tonemap: u8,
    pub exposure_ev: f32,
    /// Bloom intensity (0: off; ~0.15 natural, 0.3+ neon).
    pub bloom: f32,
    pub bloom_boost: f32,
    pub bloom_threshold: f32,
}

impl Default for Post {
    fn default() -> Self {
        Post {
            tonemap: op::TONEMAP_TONY,
            exposure_ev: 0.0,
            bloom: 0.15,
            bloom_boost: 0.7,
            bloom_threshold: 0.0,
        }
    }
}

/// The colour grade (GRADE3D), applied in the upscale pass: per channel
/// `gain * (x + lift * (1 - x)) ^ (1 / gamma)`, then contrast around mid
/// grey, saturation, tint (multiplied) and a vignette.
#[derive(Clone, Copy, Debug)]
pub struct Grade {
    pub lift: Vec3,
    pub gamma: Vec3,
    pub gain: Vec3,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette: f32,
    pub vignette_softness: f32,
    pub tint: Vec3,
}

impl Default for Grade {
    fn default() -> Self {
        Grade {
            lift: Vec3::ZERO,
            gamma: Vec3::ONE,
            gain: Vec3::ONE,
            contrast: 1.0,
            saturation: 1.0,
            vignette: 0.0,
            vignette_softness: 0.5,
            tint: Vec3::ONE,
        }
    }
}

/// A 3D mesh: MESH3D. Positions and normals always; the rest optional.
/// Colours are linear RGBA (`Color::to_linear_array`).
#[derive(Clone, Debug, Default)]
pub struct Mesh3 {
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub uv1: Vec<[f32; 2]>,
    pub col: Vec<[f32; 4]>,
    pub tangent: Vec<[f32; 4]>,
    pub idx: Vec<u32>,
    /// Have the engine generate tangents from the uvs (normal maps).
    pub gen_tangents: bool,
}

impl Mesh3 {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a vertex (uv, colour optional: they're written if any vertex
    /// has them, so give them to all or none); returns its index.
    pub fn vertex(&mut self, p: Vec3, n: Vec3, uv: Option<Vec2>, col: Option<Color>) -> u32 {
        self.pos.push(p.to_array());
        self.nrm.push(n.to_array());
        if let Some(uv) = uv {
            self.uv.push(uv.to_array());
        }
        if let Some(c) = col {
            self.col.push(c.to_linear_array());
        }
        (self.pos.len() - 1) as u32
    }

    pub fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.idx.extend([a, b, c]);
    }

    /// Appends another mesh (merging static pieces into one draw).
    pub fn extend(&mut self, other: &Mesh3, tf: &Tf3) {
        let base = self.pos.len() as u32;
        let m = tf.matrix();
        let nm = Mat3::from_mat4(m).inverse().transpose();
        self.pos.extend(
            other
                .pos
                .iter()
                .map(|p| m.transform_point3(Vec3::from(*p)).to_array()),
        );
        self.nrm.extend(
            other
                .nrm
                .iter()
                .map(|n| (nm * Vec3::from(*n)).normalize_or_zero().to_array()),
        );
        self.uv.extend(&other.uv);
        self.uv1.extend(&other.uv1);
        self.col.extend(&other.col);
        self.tangent.extend(&other.tangent);
        self.idx.extend(other.idx.iter().map(|i| i + base));
    }

    /// Every vertex this colour.
    pub fn colored(mut self, c: Color) -> Mesh3 {
        self.col = vec![c.to_linear_array(); self.pos.len()];
        self
    }

    /// A flat rectangle on y = 0, facing +Y, uvs 0..1.
    pub fn plane(w: f32, d: f32) -> Mesh3 {
        let mut m = Mesh3::new();
        for (x, z, u, v) in [
            (-0.5, 0.5, 0.0, 1.0),
            (0.5, 0.5, 1.0, 1.0),
            (0.5, -0.5, 1.0, 0.0),
            (-0.5, -0.5, 0.0, 0.0),
        ] {
            m.vertex(
                Vec3::new(x * w, 0.0, z * d),
                Vec3::Y,
                Some(Vec2::new(u, v)),
                None,
            );
        }
        m.idx = vec![0, 1, 2, 0, 2, 3];
        m
    }

    /// A rectangle on z = 0 facing +Z (a card, a fullscreen pass quad).
    pub fn quad(w: f32, h: f32) -> Mesh3 {
        let mut m = Mesh3::new();
        for (x, y, u, v) in [
            (-0.5, -0.5, 0.0, 1.0),
            (0.5, -0.5, 1.0, 1.0),
            (0.5, 0.5, 1.0, 0.0),
            (-0.5, 0.5, 0.0, 0.0),
        ] {
            m.vertex(
                Vec3::new(x * w, y * h, 0.0),
                Vec3::Z,
                Some(Vec2::new(u, v)),
                None,
            );
        }
        m.idx = vec![0, 1, 2, 0, 2, 3];
        m
    }

    /// A box centred on the origin, flat-shaded, uvs 0..1 per face.
    pub fn cuboid(size: Vec3) -> Mesh3 {
        let h = size * 0.5;
        let mut m = Mesh3::new();
        for n in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let u = if n.y.abs() > 0.5 {
                Vec3::X
            } else {
                n.cross(Vec3::Y)
            };
            let v = n.cross(u);
            let b = m.pos.len() as u32;
            for (a, c, tu, tv) in [
                (-1.0, -1.0, 0.0, 1.0),
                (1.0, -1.0, 1.0, 1.0),
                (1.0, 1.0, 1.0, 0.0),
                (-1.0, 1.0, 0.0, 0.0),
            ] {
                let p = (n + u * a + v * c) * h;
                m.vertex(p, n, Some(Vec2::new(tu, tv)), None);
            }
            m.idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        m
    }

    /// A UV sphere.
    pub fn sphere(r: f32, segments: u32, rings: u32) -> Mesh3 {
        let (segments, rings) = (segments.max(3), rings.max(2));
        let mut m = Mesh3::new();
        for j in 0..=rings {
            let v = j as f32 / rings as f32;
            let phi = v * core::f32::consts::PI;
            for i in 0..=segments {
                let u = i as f32 / segments as f32;
                let th = u * core::f32::consts::TAU;
                let n = Vec3::new(phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin());
                m.vertex(n * r, n, Some(Vec2::new(u, v)), None);
            }
        }
        let w = segments + 1;
        for j in 0..rings {
            for i in 0..segments {
                let (a, b) = (j * w + i, (j + 1) * w + i);
                m.idx.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
        m
    }

    /// An upright cylinder (capped), base at y = 0.
    pub fn cylinder(r: f32, h: f32, segments: u32) -> Mesh3 {
        let segments = segments.max(3);
        let mut m = Mesh3::new();
        for i in 0..=segments {
            let u = i as f32 / segments as f32;
            let a = u * core::f32::consts::TAU;
            let n = Vec3::new(a.cos(), 0.0, a.sin());
            m.vertex(n * r, n, Some(Vec2::new(u, 1.0)), None);
            m.vertex(n * r + Vec3::Y * h, n, Some(Vec2::new(u, 0.0)), None);
        }
        for i in 0..segments {
            let a = i * 2;
            m.idx.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
        for (y, n) in [(0.0, -Vec3::Y), (h, Vec3::Y)] {
            let c = m.vertex(Vec3::new(0.0, y, 0.0), n, Some(Vec2::splat(0.5)), None);
            for i in 0..segments {
                let a0 = i as f32 / segments as f32 * core::f32::consts::TAU;
                let a1 = (i + 1) as f32 / segments as f32 * core::f32::consts::TAU;
                let p0 = m.vertex(
                    Vec3::new(a0.cos() * r, y, a0.sin() * r),
                    n,
                    Some(Vec2::new(0.5 + a0.cos() * 0.5, 0.5 + a0.sin() * 0.5)),
                    None,
                );
                let p1 = m.vertex(
                    Vec3::new(a1.cos() * r, y, a1.sin() * r),
                    n,
                    Some(Vec2::new(0.5 + a1.cos() * 0.5, 0.5 + a1.sin() * 0.5)),
                    None,
                );
                if n.y > 0.0 {
                    m.tri(c, p1, p0)
                } else {
                    m.tri(c, p0, p1)
                }
            }
        }
        m
    }

    /// Smooth normals from the triangles (area-weighted).
    pub fn compute_normals(&mut self) {
        let mut acc = vec![Vec3::ZERO; self.pos.len()];
        for t in self.idx.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(self.pos[i as usize]));
            let n = (b - a).cross(c - a);
            for &i in t {
                acc[i as usize] += n;
            }
        }
        self.nrm = acc
            .iter()
            .map(|n| n.normalize_or(Vec3::Y).to_array())
            .collect();
    }
}

/// How a material blends.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Alpha {
    #[default]
    Opaque,
    /// Cut out below this alpha.
    Mask(f32),
    Blend,
    Premultiplied,
    Add,
    Multiply,
}

impl Alpha {
    fn wire(self) -> (u8, f32) {
        match self {
            Alpha::Opaque => (op::ALPHA_OPAQUE, 0.5),
            Alpha::Mask(c) => (op::ALPHA_MASK, c),
            Alpha::Blend => (op::ALPHA_BLEND, 0.5),
            Alpha::Premultiplied => (op::ALPHA_PREMULTIPLIED, 0.5),
            Alpha::Add => (op::ALPHA_ADD, 0.5),
            Alpha::Multiply => (op::ALPHA_MULTIPLY, 0.5),
        }
    }
}

/// A standard material (MATERIAL3D): PBR, unlit or emissive. Mesh vertex
/// colours multiply the base colour.
#[derive(Clone, Copy, Debug)]
pub struct Pbr {
    pub base: Color,
    /// Linear HDR emission (values above 1 bloom).
    pub emissive: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub reflectance: f32,
    pub alpha: Alpha,
    pub unlit: bool,
    pub double_sided: bool,
    pub fog: bool,
    pub base_tex: TexId,
    pub normal_tex: TexId,
    pub emissive_tex: TexId,
}

impl Default for Pbr {
    fn default() -> Self {
        Pbr {
            base: Color::WHITE,
            emissive: Vec3::ZERO,
            roughness: 0.6,
            metallic: 0.0,
            reflectance: 0.5,
            alpha: Alpha::Opaque,
            unlit: false,
            double_sided: false,
            fog: true,
            base_tex: TexId::NONE,
            normal_tex: TexId::NONE,
            emissive_tex: TexId::NONE,
        }
    }
}

impl Pbr {
    /// Glows in `color` times `strength` (unlit; blooms above ~1).
    pub fn glow(color: Color, strength: f32) -> Pbr {
        let c = color.to_linear_array();
        Pbr {
            base: color,
            emissive: Vec3::new(c[0], c[1], c[2]) * strength,
            unlit: true,
            ..Pbr::default()
        }
    }
}

/// Where a shader material's WGSL comes from.
#[derive(Clone, Copy, Debug)]
pub enum ShaderSrc<'a> {
    /// A file in the game's package (e.g. "shaders/clouds.wgsl").
    Asset(&'a str),
    /// The WGSL text itself.
    Inline(&'a str),
}

/// A material drawn by game WGSL (MATERIAL_SHADER); see docs/SDK3D.md for
/// what the WGSL gets and must define.
#[derive(Clone, Copy, Debug)]
pub struct ShaderMat<'a> {
    pub source: ShaderSrc<'a>,
    pub alpha: Alpha,
    /// The WGSL defines `dad_vertex` (moves vertices: wind, particles).
    pub vertex: bool,
    pub double_sided: bool,
    pub depth_write: bool,
    pub depth_test: bool,
    pub fog: bool,
    /// Up to 16 vec4 params (`dad_param(i)` in WGSL).
    pub params: &'a [[f32; 4]],
    pub textures: [TexId; 4],
}

impl<'a> ShaderMat<'a> {
    pub fn new(source: ShaderSrc<'a>) -> Self {
        ShaderMat {
            source,
            alpha: Alpha::Opaque,
            vertex: false,
            double_sided: false,
            depth_write: true,
            depth_test: true,
            fog: true,
            params: &[],
            textures: [TexId::NONE; 4],
        }
    }
}

/// A light (LIGHT3D). Lights are nodes: move them with set_transform3d
/// (they shine down their -Z), hide them with set_visible, remove them
/// with despawn.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    pub kind: u8,
    pub color: Color,
    /// Lux for the sun, lumens for point and spot lights.
    pub intensity: f32,
    pub range: f32,
    pub radius: f32,
    pub inner_deg: f32,
    pub outer_deg: f32,
    /// The sun: shadow cascades 0..2 (0: no shadows). Others: 0 or 1.
    pub shadows: u8,
    /// How far the sun's shadows reach (metres).
    pub shadow_distance: f32,
}

impl Light {
    pub fn sun(color: Color, lux: f32, cascades: u8) -> Light {
        Light {
            kind: op::LIGHT_SUN,
            color,
            intensity: lux,
            range: 0.0,
            radius: 0.0,
            inner_deg: 0.0,
            outer_deg: 0.0,
            shadows: cascades.min(2),
            shadow_distance: 40.0,
        }
    }
    pub fn point(color: Color, lumens: f32, range: f32) -> Light {
        Light {
            kind: op::LIGHT_POINT,
            color,
            intensity: lumens,
            range,
            radius: 0.0,
            inner_deg: 0.0,
            outer_deg: 0.0,
            shadows: 0,
            shadow_distance: 0.0,
        }
    }
    pub fn spot(color: Color, lumens: f32, range: f32, inner_deg: f32, outer_deg: f32) -> Light {
        Light {
            kind: op::LIGHT_SPOT,
            color,
            intensity: lumens,
            range,
            radius: 0.0,
            inner_deg,
            outer_deg,
            shadows: 0,
            shadow_distance: 0.0,
        }
    }
}

/// A secondary camera into a texture (VIEW3D): reflections, low-res
/// passes, picture-in-picture. Drawn before the main view each frame.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub mode: u8,
    /// Of the main 3D target's size (0.5: half); 0 to use `size`.
    pub scale: f32,
    pub size: [u32; 2],
    pub hdr: bool,
    /// Keep a depth prepass that shader materials in it can read.
    pub depth: bool,
    pub clear: Color,
    pub layers: u32,
    /// VIEW_MIRROR: the mirror plane's height.
    pub plane_y: f32,
    /// VIEW_FREE: its own pose and lens.
    pub pos: Vec3,
    pub rot: Quat,
    pub fov_y_deg: f32,
    /// Split screen: the main camera (CAMERA3D_VIEW's index, 0..3) a
    /// VIEW_FOLLOW or VIEW_MIRROR view follows, and whose part of the
    /// screen `scale` is of. 0: the main camera.
    pub camera: u8,
}

impl Default for View {
    fn default() -> Self {
        View {
            mode: op::VIEW_FOLLOW,
            scale: 0.5,
            size: [0, 0],
            hdr: true,
            depth: false,
            clear: Color::NONE,
            layers: 1,
            plane_y: 0.0,
            pos: Vec3::ZERO,
            rot: Quat::IDENTITY,
            fov_y_deg: 50.0,
            camera: 0,
        }
    }
}

/// One splat quad drawn into a paint target (PAINT_STAMPS).
#[derive(Clone, Copy, Debug)]
pub struct Stamp {
    /// Centre, in the target's uv (0..1, v down).
    pub uv: Vec2,
    /// Size in uv units (the quad's width and height).
    pub size: Vec2,
    pub angle: f32,
    /// Alpha is the opacity.
    pub color: Color,
    /// op::BRUSH_* or a game brush (Ctx::paint_brush).
    pub brush: u32,
    /// Shape variation (splat lobes, drip length).
    pub seed: u32,
    /// Coverage channel 0..7, op::CHANNEL_NONE or CHANNEL_ERASE.
    pub channel: u8,
}

/// The engine's 3D avatar for a player (AVATAR3D).
#[derive(Clone, Copy, Debug)]
pub struct Avatar3d {
    pub style: u8,
    pub view: u8,
    /// The body's core opacity (the rim is always solid): 1 opaque,
    /// ~0.55 for the own-avatar-from-behind look.
    pub alpha: f32,
    /// Player-colour Fresnel rim strength.
    pub rim: f32,
    /// Player-colour outline width (metres; 0 none, ~0.012 typical).
    pub outline: f32,
    /// Hair / hat / outfit variant; 255: picked from the player.
    pub variant: u8,
    pub flags: u8,
}

impl Default for Avatar3d {
    fn default() -> Self {
        Avatar3d {
            style: op::AV3_PLAIN,
            view: op::AV3_BEHIND,
            alpha: 0.6,
            rim: 1.0,
            outline: 0.012,
            variant: 255,
            flags: op::AV3F_SHADOW | op::AV3F_CONTACT,
        }
    }
}

/// The mood a 3D avatar's face shows (`Ctx::avatar_mood`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mood {
    /// From the body: arms up or a jump is joy, a fast move effort,
    /// standing still calm, otherwise a gentle smile.
    #[default]
    Auto,
    /// Relaxed lids, a soft smile.
    Calm,
    /// A gentle smile.
    Happy,
    /// An open-mouth grin, raised brows, eyes squeezed into happy arcs.
    Joy,
    /// Determined: brows down, flat upper lids, a set mouth.
    Focus,
    /// Wide eyes, brows up, a round open mouth.
    Surprise,
    /// Strain (climbing, pushing): eyes squeezed shut, gritted teeth.
    Effort,
}

impl Mood {
    pub const ALL: [Mood; 7] = [
        Mood::Auto,
        Mood::Calm,
        Mood::Happy,
        Mood::Joy,
        Mood::Focus,
        Mood::Surprise,
        Mood::Effort,
    ];

    pub fn to_wire(self) -> u8 {
        match self {
            Mood::Auto => op::MOOD_AUTO,
            Mood::Calm => op::MOOD_CALM,
            Mood::Happy => op::MOOD_HAPPY,
            Mood::Joy => op::MOOD_JOY,
            Mood::Focus => op::MOOD_FOCUS,
            Mood::Surprise => op::MOOD_SURPRISE,
            Mood::Effort => op::MOOD_EFFORT,
        }
    }

    /// The wire value back (unknown: Auto).
    pub fn from_wire(v: u8) -> Mood {
        Mood::ALL
            .into_iter()
            .find(|m| m.to_wire() == v)
            .unwrap_or(Mood::Auto)
    }

    /// By name (`calm`, `joy`, ...; start options, tools).
    pub fn named(name: &str) -> Option<Mood> {
        Some(match name {
            "auto" => Mood::Auto,
            "calm" => Mood::Calm,
            "happy" => Mood::Happy,
            "joy" => Mood::Joy,
            "focus" => Mood::Focus,
            "surprise" => Mood::Surprise,
            "effort" => Mood::Effort,
            _ => return None,
        })
    }
}

/// An avatar limb (AVATAR3D_LIMB).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limb {
    LeftHand = 0,
    RightHand = 1,
    LeftFoot = 2,
    RightFoot = 3,
}

impl Limb {
    pub const ALL: [Limb; 4] = [
        Limb::LeftHand,
        Limb::RightHand,
        Limb::LeftFoot,
        Limb::RightFoot,
    ];
    pub fn is_hand(self) -> bool {
        matches!(self, Limb::LeftHand | Limb::RightHand)
    }
}

/// How a hand holds (AVATAR3D_LIMB).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Grip {
    /// Flat: pressing, pushing, a palm on a surface.
    #[default]
    Open = 0,
    /// Curled round a hold or a handle.
    Hold = 1,
    /// The fingertips on a small edge.
    Pinch = 2,
}

/// A limb pinned to a point (`Ctx::avatar_limb`).
#[derive(Clone, Copy, Debug)]
pub struct LimbPin {
    /// World metres: the palm's centre for a hand, the toe for a foot.
    pub target: Vec3,
    /// The surface's outward normal there (zero: none): the palm presses
    /// against it, the toes point into it, a move lifts off along it.
    pub normal: Vec3,
    /// 1: on the point; less blends with the player's own pose.
    pub weight: f32,
    pub grip: Grip,
    /// Seconds a move to a new target takes (an arc); 0 snaps.
    pub blend: f32,
}

impl Default for LimbPin {
    fn default() -> Self {
        LimbPin {
            target: Vec3::ZERO,
            normal: Vec3::Z,
            weight: 1.0,
            grip: Grip::Hold,
            blend: 0.45,
        }
    }
}

/// The body's shape (`Ctx::avatar_body`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BodyShape {
    /// Radians: the upper body bent forward at the hips (toward where the
    /// figure faces); negative leans back.
    pub lean: f32,
    /// Metres, in the figure's frame (x right on screen, y up, z toward
    /// where it faces): the hips moved.
    pub hips: Vec3,
    /// 0..1: the hips follow the pinned feet on their own (the weight over
    /// the foot that moved last).
    pub shift: f32,
    /// Seconds to blend to this shape.
    pub blend: f32,
}

/// A player's camera cut-out in the scene (PLAYER_CARD).
#[derive(Clone, Copy, Debug)]
pub struct Card {
    pub mode: u8,
    /// Metres tall (0: from the player's own build).
    pub height: f32,
    /// Player-colour outline (pixels of the cut-out).
    pub outline: f32,
    /// Ground shadow opacity (0: none).
    pub shadow: f32,
    pub rim: f32,
    /// A paint target painted over the card (its uv: the card's).
    pub paint: TexId,
}

impl Default for Card {
    fn default() -> Self {
        Card {
            mode: op::CARD_CUTOUT,
            height: 0.0,
            outline: 2.0,
            shadow: 0.85,
            rim: 0.7,
            paint: TexId::NONE,
        }
    }
}

/// How the cut-outs are relit (PLAYER_CARD_LIGHT).
#[derive(Clone, Copy, Debug)]
pub struct CardLight {
    /// From the scene's first sun and its ambient light (the rest unused).
    pub from_sun: bool,
    /// Towards the key light.
    pub key_dir: Vec3,
    pub key: Color,
    pub sky: Color,
    pub ground: Color,
    /// Light wrap: how much of the background bleeds over the edge.
    pub wrap: f32,
}

impl Default for CardLight {
    fn default() -> Self {
        CardLight {
            from_sun: true,
            key_dir: Vec3::new(-0.6, 0.5, -0.3),
            key: Color::WHITE,
            sky: Color::srgb(0.4, 0.5, 0.8),
            ground: Color::srgb(0.4, 0.3, 0.25),
            wrap: 0.35,
        }
    }
}

fn col(w: &mut crate::protocol::Writer, c: Color) {
    w.f32s(&c.to_linear_array());
}

impl Ctx {
    // ---- 3D input -------------------------------------------------------

    /// The core has the 3D tier (else these ops would stop the frame).
    pub fn has_3d(&self) -> bool {
        self.input.flags & crate::protocol::FLAG_3D != 0
    }

    /// A paint region's coverage per channel (0..1), as last reported.
    pub fn paint_coverage(&self, target: TexId, region: u32) -> Option<[f32; 8]> {
        self.input
            .paint
            .iter()
            .find(|p| p.target == target.0 && p.region == region)
            .map(|p| p.channels)
    }

    pub fn paint_reports(&self) -> &[PaintCoverage] {
        &self.input.paint
    }

    /// Shader materials whose WGSL failed this frame (drawn plain).
    pub fn material_errors(&self) -> impl Iterator<Item = MaterialId> + '_ {
        self.input.material_errors.iter().map(|&m| MaterialId(m))
    }

    /// The share of recent frames that missed the core's pacing deadline
    /// (smoothed ~1 s): 0 all on time, 0.5 every other one late, 1 none
    /// keeps up. The phone paces frames to its camera (~30 fps), so use
    /// this, not fps. 0 from an older core: no signal.
    pub fn frame_load(&self) -> f32 {
        self.input.frame_load
    }

    /// Where a player's 3D avatar (or card) joint was drawn last frame.
    pub fn avatar_joint(&self, slot: usize, joint: u8) -> Option<Vec3> {
        let j = self
            .input
            .avatar3d
            .get(slot)?
            .as_ref()?
            .get(joint as usize)?;
        Some(Vec3::from(*j))
    }

    /// Where a player's avatar's hand (its palm's centre) was drawn last
    /// frame: `right` the pose's right hand (op::JOINT_RIGHT_WRIST's).
    pub fn avatar_hand(&self, slot: usize, right: bool) -> Option<Vec3> {
        let (el, wr) = if right {
            (op::JOINT_RIGHT_ELBOW, op::JOINT_RIGHT_WRIST)
        } else {
            (op::JOINT_LEFT_ELBOW, op::JOINT_LEFT_WRIST)
        };
        let (e, w) = (self.avatar_joint(slot, el)?, self.avatar_joint(slot, wr)?);
        Some(w + (w - e) * op::HAND_OF_FOREARM)
    }

    // ---- scene ----------------------------------------------------------

    /// Turns the 3D scene on (or updates its settings).
    pub fn scene3d(&mut self, s: &Scene3d) {
        self.out
            .u8(op::SCENE3D)
            .u8(1)
            .u8(s.msaa)
            .f32(s.render_scale)
            .f32(s.sharpen);
        col(&mut self.out, s.clear);
    }

    /// Turns the 3D scene off (its nodes stay, undrawn).
    pub fn scene3d_off(&mut self) {
        self.out.u8(op::SCENE3D).u8(0).u8(1).f32(0.0).f32(0.0);
        col(&mut self.out, Color::BLACK);
    }

    /// The one main camera, full screen (also ends a split screen).
    pub fn camera3d(&mut self, c: &Camera3) {
        self.out
            .u8(op::CAMERA3D)
            .f32s(&c.pos.to_array())
            .f32s(&c.rot.to_array())
            .f32(c.fov_y_deg)
            .f32(c.near)
            .f32(c.far)
            .u32(c.layers);
    }

    /// Whether the core can split the 3D screen between main cameras
    /// (`camera3d_view`, `camera3d_split`).
    pub fn split3d_available(&self) -> bool {
        self.input.flags & crate::protocol::FLAG_SPLIT3D != 0
    }

    /// Main camera `index` (0..op::MAX_VIEWS3D) drawing in `rect` (x, y, w,
    /// h: fractions of the screen, y down from the top): split screen. Each
    /// camera gets its own shadows, fog, bloom and grade; its picture's
    /// aspect is its rect's. Index 0 is the main camera; an empty rect (w or
    /// h 0) turns one off; `camera3d` goes back to one camera. Check
    /// `split3d_available` first. Rects may change every frame (a sliding
    /// divider).
    pub fn camera3d_view(&mut self, index: u8, c: &Camera3, rect: [f32; 4]) {
        self.out
            .u8(op::CAMERA3D_VIEW)
            .u8(index)
            .f32s(&rect)
            .f32s(&c.pos.to_array())
            .f32s(&c.rot.to_array())
            .f32(c.fov_y_deg)
            .f32(c.near)
            .f32(c.far)
            .u32(c.layers);
    }

    /// Two players, a half each: `left` in the left half, `right` in the
    /// right (`camera3d_view` 0 and 1).
    pub fn camera3d_split(&mut self, left: &Camera3, right: &Camera3) {
        self.camera3d_view(0, left, [0.0, 0.0, 0.5, 1.0]);
        self.camera3d_view(1, right, [0.5, 0.0, 0.5, 1.0]);
    }

    pub fn ambient3d(&mut self, color: Color, brightness: f32) {
        self.out.u8(op::AMBIENT3D);
        col(&mut self.out, color);
        self.out.f32(brightness);
    }

    /// Distance fog; `sun` (colour, exponent) adds the sun's glow to it.
    pub fn fog3d(&mut self, fog: &Fog, sun: Option<(Color, f32)>) {
        let (mode, c, a, b) = match *fog {
            Fog::Off => (op::FOG_OFF, Color::NONE, 0.0, 0.0),
            Fog::Linear { color, start, end } => (op::FOG_LINEAR, color, start, end),
            Fog::Exp { color, density } => (op::FOG_EXP, color, density, 0.0),
            Fog::Exp2 { color, density } => (op::FOG_EXP2, color, density, 0.0),
            Fog::Atmospheric {
                color,
                extinction,
                inscattering,
            } => (op::FOG_ATMOSPHERIC, color, extinction, inscattering),
        };
        let (sc, se) = sun.unwrap_or((Color::NONE, 8.0));
        self.out.u8(op::FOG3D).u8(mode);
        col(&mut self.out, c);
        col(&mut self.out, sc);
        self.out.f32(se).f32(a).f32(b);
    }

    pub fn post3d(&mut self, p: &Post) {
        self.out
            .u8(op::POST3D)
            .u8(p.tonemap)
            .f32(p.exposure_ev)
            .f32(p.bloom)
            .f32(p.bloom_boost)
            .f32(p.bloom_threshold);
    }

    pub fn grade3d(&mut self, g: &Grade) {
        self.out
            .u8(op::GRADE3D)
            .f32s(&g.lift.to_array())
            .f32s(&g.gamma.to_array())
            .f32s(&g.gain.to_array());
        self.out
            .f32(g.contrast)
            .f32(g.saturation)
            .f32(g.vignette)
            .f32(g.vignette_softness)
            .f32s(&g.tint.to_array());
    }

    // ---- resources ------------------------------------------------------

    /// A PNG (or JPEG) from the package as a texture (op::TEXF_* flags).
    pub fn texture_asset(&mut self, name: &str, flags: u8) -> TexId {
        let id = self.id();
        self.out
            .u8(op::TEXTURE3D)
            .u32(id)
            .u8(op::TEXSRC_ASSET)
            .u8(flags)
            .str(name);
        TexId(id)
    }

    /// A texture from RGBA8 pixels (row by row, w * h * 4 bytes).
    pub fn texture_rgba(&mut self, w: u32, h: u32, rgba: &[u8], flags: u8) -> TexId {
        let id = self.id();
        self.texture_rgba_into(TexId(id), w, h, rgba, flags);
        TexId(id)
    }

    /// Replaces a texture's pixels (a game-made texture each so often).
    pub fn texture_rgba_into(&mut self, tex: TexId, w: u32, h: u32, rgba: &[u8], flags: u8) {
        self.out
            .u8(op::TEXTURE3D)
            .u32(tex.0)
            .u8(op::TEXSRC_RGBA8)
            .u8(flags)
            .u32(w)
            .u32(h)
            .u32(rgba.len() as u32);
        self.out.buf.extend_from_slice(rgba);
    }

    /// Uploads a 3D mesh once; nodes then reuse it.
    pub fn mesh3d(&mut self, m: &Mesh3) -> MeshId {
        let id = MeshId(self.id());
        self.replace_mesh3d(id, m);
        id
    }

    /// Replaces a 3D mesh's contents everywhere it's drawn (a ribbon).
    pub fn replace_mesh3d(&mut self, id: MeshId, m: &Mesh3) {
        let n = m.pos.len();
        let has = |len: usize| len == n && n > 0;
        let mut flags = 0;
        if has(m.uv.len()) {
            flags |= op::MESHF_UV;
        }
        if has(m.uv1.len()) {
            flags |= op::MESHF_UV1;
        }
        if has(m.col.len()) {
            flags |= op::MESHF_COLOR;
        }
        if has(m.tangent.len()) {
            flags |= op::MESHF_TANGENT;
        } else if m.gen_tangents && has(m.uv.len()) {
            flags |= op::MESHF_GEN_TANGENTS;
        }
        let w = &mut self.out;
        w.u8(op::MESH3D)
            .u32(id.0)
            .u8(flags)
            .u32(n as u32)
            .u32(m.idx.len() as u32);
        for p in &m.pos {
            w.f32s(p);
        }
        for i in 0..n {
            w.f32s(m.nrm.get(i).unwrap_or(&[0.0, 1.0, 0.0]));
        }
        if flags & op::MESHF_UV != 0 {
            for v in &m.uv {
                w.f32s(v);
            }
        }
        if flags & op::MESHF_UV1 != 0 {
            for v in &m.uv1 {
                w.f32s(v);
            }
        }
        if flags & op::MESHF_COLOR != 0 {
            for v in &m.col {
                w.f32s(v);
            }
        }
        if flags & op::MESHF_TANGENT != 0 {
            for v in &m.tangent {
                w.f32s(v);
            }
        }
        for &i in &m.idx {
            w.u32(i);
        }
    }

    /// A standard material.
    pub fn material3d(&mut self, m: &Pbr) -> MaterialId {
        let id = MaterialId(self.id());
        self.set_material3d(id, m);
        id
    }

    /// Changes a standard material (every node using it).
    pub fn set_material3d(&mut self, id: MaterialId, m: &Pbr) {
        let (alpha, cutoff) = m.alpha.wire();
        let mut flags = 0;
        if m.unlit {
            flags |= op::MATF_UNLIT;
        }
        if m.double_sided {
            flags |= op::MATF_DOUBLE_SIDED;
        }
        if !m.fog {
            flags |= op::MATF_NO_FOG;
        }
        self.out.u8(op::MATERIAL3D).u32(id.0);
        col(&mut self.out, m.base);
        self.out.f32s(&m.emissive.to_array()).f32(1.0);
        self.out
            .f32(m.roughness)
            .f32(m.metallic)
            .f32(m.reflectance)
            .u8(alpha)
            .f32(cutoff)
            .u8(flags);
        self.out
            .u32(m.base_tex.0)
            .u32(m.normal_tex.0)
            .u32(m.emissive_tex.0);
    }

    /// A material drawn by the game's WGSL (docs/SDK3D.md). If the WGSL
    /// fails, the core logs why, reports it (`material_errors`) and draws
    /// a plain default material instead.
    pub fn shader_material(&mut self, m: &ShaderMat) -> MaterialId {
        let id = self.id();
        let (alpha, _) = m.alpha.wire();
        let (src, text) = match m.source {
            ShaderSrc::Asset(a) => (op::SHADER_ASSET, a),
            ShaderSrc::Inline(t) => (op::SHADER_INLINE, t),
        };
        let mut flags = 0;
        if m.double_sided {
            flags |= op::MATF_DOUBLE_SIDED;
        }
        if !m.fog {
            flags |= op::MATF_NO_FOG;
        }
        if !m.depth_write {
            flags |= op::MATF_NO_DEPTH_WRITE;
        }
        if !m.depth_test {
            flags |= op::MATF_NO_DEPTH_TEST;
        }
        if m.vertex {
            flags |= op::MATF_VERTEX;
        }
        let n = m.params.len().min(16);
        self.out
            .u8(op::MATERIAL_SHADER)
            .u32(id)
            .u8(src)
            .str(text)
            .u8(alpha)
            .u8(flags)
            .u8(n as u8);
        for p in &m.params[..n] {
            self.out.f32s(p);
        }
        for t in m.textures {
            self.out.u32(t.0);
        }
        MaterialId(id)
    }

    /// Sets params `first..` of a shader material (per frame is fine).
    pub fn set_params(&mut self, mat: MaterialId, first: usize, params: &[[f32; 4]]) {
        let first = first.min(15);
        let n = params.len().min(16 - first);
        self.out
            .u8(op::MATERIAL_PARAMS)
            .u32(mat.0)
            .u8(first as u8)
            .u8(n as u8);
        for p in &params[..n] {
            self.out.f32s(p);
        }
    }

    pub fn set_material_texture(&mut self, mat: MaterialId, slot: usize, tex: TexId) {
        self.out
            .u8(op::MATERIAL_TEXTURE)
            .u32(mat.0)
            .u8(slot.min(3) as u8)
            .u32(tex.0);
    }

    // ---- nodes ----------------------------------------------------------

    /// A 3D node: a mesh with a material, or (both None) a group.
    pub fn spawn3d(
        &mut self,
        mesh: Option<MeshId>,
        material: Option<MaterialId>,
        parent: Option<Node>,
        t: Tf3,
    ) -> Node {
        self.spawn3d_with(mesh, material, parent, t, op::NODEF_DEFAULT, 1)
    }

    /// spawn3d with node flags (op::NODEF_*) and render layers.
    pub fn spawn3d_with(
        &mut self,
        mesh: Option<MeshId>,
        material: Option<MaterialId>,
        parent: Option<Node>,
        t: Tf3,
        flags: u8,
        layers: u32,
    ) -> Node {
        let id = self.id();
        self.out
            .u8(op::SPAWN3D)
            .u32(id)
            .u32(parent.map_or(0, |p| p.0))
            .u32(mesh.map_or(0, |m| m.0))
            .u32(material.map_or(0, |m| m.0));
        tf(&mut self.out, &t);
        self.out.u8(flags).u32(layers);
        Node(id)
    }

    pub fn set_transform3d(&mut self, node: Node, t: Tf3) {
        self.out.u8(op::TRANSFORM3D).u32(node.0);
        tf(&mut self.out, &t);
    }

    /// Shows another mesh and/or material on a 3D node.
    pub fn set_mesh3d(&mut self, node: Node, mesh: Option<MeshId>, material: Option<MaterialId>) {
        self.out
            .u8(op::SET_MESH3D)
            .u32(node.0)
            .u32(mesh.map_or(0, |m| m.0))
            .u32(material.map_or(0, |m| m.0));
    }

    /// Many copies of one mesh in one draw: a group node (move, hide or
    /// despawn them all through it).
    pub fn instances3d(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        parent: Option<Node>,
        items: &[Tf3],
        flags: u8,
        layers: u32,
    ) -> Node {
        let id = self.id();
        self.out
            .u8(op::INSTANCES3D)
            .u32(id)
            .u32(parent.map_or(0, |p| p.0))
            .u32(mesh.0)
            .u32(material.0)
            .u8(flags)
            .u32(layers)
            .u32(items.len() as u32);
        for t in items {
            tf(&mut self.out, t);
        }
        Node(id)
    }

    /// Moves copies `first..` of an instance group.
    pub fn set_instances3d(&mut self, group: Node, first: usize, items: &[Tf3]) {
        self.out
            .u8(op::INSTANCES3D_SET)
            .u32(group.0)
            .u32(first as u32)
            .u32(items.len() as u32);
        for t in items {
            tf(&mut self.out, t);
        }
    }

    /// A light node.
    pub fn light3d(&mut self, l: &Light, parent: Option<Node>, t: Tf3) -> Node {
        let id = self.id();
        self.out
            .u8(op::LIGHT3D)
            .u32(id)
            .u32(parent.map_or(0, |p| p.0))
            .u8(l.kind);
        col(&mut self.out, l.color);
        self.out
            .f32(l.intensity)
            .f32(l.range)
            .f32(l.radius)
            .f32(l.inner_deg)
            .f32(l.outer_deg)
            .u8(l.shadows)
            .f32(l.shadow_distance);
        self.out.f32s(&t.pos.to_array()).f32s(&t.rot.to_array());
        Node(id)
    }

    // ---- views and paint ------------------------------------------------

    /// A secondary camera into a texture (use it in materials).
    pub fn view3d(&mut self, v: &View) -> TexId {
        let id = TexId(self.id());
        self.set_view3d(id, v);
        id
    }

    pub fn set_view3d(&mut self, tex: TexId, v: &View) {
        let mut flags = 0;
        if v.hdr {
            flags |= op::VIEWF_HDR;
        }
        if v.depth {
            flags |= op::VIEWF_DEPTH;
        }
        flags |= (v.camera.min(op::MAX_VIEWS3D - 1) << op::VIEWF_CAMERA_SHIFT) & op::VIEWF_CAMERA;
        self.out
            .u8(op::VIEW3D)
            .u32(tex.0)
            .u8(v.mode)
            .f32(v.scale)
            .u32(v.size[0])
            .u32(v.size[1])
            .u8(flags);
        col(&mut self.out, v.clear);
        self.out
            .u32(v.layers)
            .f32(v.plane_y)
            .f32s(&v.pos.to_array())
            .f32s(&v.rot.to_array())
            .f32(v.fov_y_deg);
    }

    pub fn view3d_off(&mut self, tex: TexId) {
        self.set_view3d(
            tex,
            &View {
                mode: op::VIEW_OFF,
                ..View::default()
            },
        );
    }

    /// A paint target (w x h texels, filled with `clear`) that keeps every
    /// stamp until cleared.
    pub fn paint_target(&mut self, w: u32, h: u32, clear: Color) -> TexId {
        let id = self.id();
        self.out.u8(op::PAINT_TARGET).u32(id).u32(w).u32(h);
        col(&mut self.out, clear);
        TexId(id)
    }

    /// Draws splat quads into a paint target.
    pub fn paint_stamps(&mut self, target: TexId, stamps: &[Stamp]) {
        self.out
            .u8(op::PAINT_STAMPS)
            .u32(target.0)
            .u32(stamps.len() as u32);
        for s in stamps {
            self.out
                .f32(s.uv.x)
                .f32(s.uv.y)
                .f32(s.size.x)
                .f32(s.size.y)
                .f32(s.angle);
            col(&mut self.out, s.color);
            self.out.u32(s.brush).u32(s.seed).u8(s.channel);
        }
    }

    /// A brush from a package PNG; returns its id for Stamp::brush.
    pub fn paint_brush(&mut self, asset: &str) -> u32 {
        let id = self.id() + 16;
        self.out.u8(op::PAINT_BRUSH).u32(id).str(asset);
        id
    }

    /// Reports this region's coverage in the input (paint_coverage).
    pub fn paint_region(&mut self, target: TexId, region: u32, uv_min: Vec2, uv_max: Vec2) {
        self.out
            .u8(op::PAINT_REGION)
            .u32(target.0)
            .u32(region)
            .f32(uv_min.x)
            .f32(uv_min.y)
            .f32(uv_max.x)
            .f32(uv_max.y);
    }

    pub fn paint_clear(&mut self, target: TexId, color: Color) {
        self.out.u8(op::PAINT_CLEAR).u32(target.0);
        col(&mut self.out, color);
    }

    // ---- players --------------------------------------------------------

    /// Draws a player (None: every player) as the engine's 3D avatar.
    pub fn avatar3d(&mut self, slot: Option<usize>, a: &Avatar3d) {
        self.out
            .u8(op::AVATAR3D)
            .u8(slot.map_or(255, |s| s.min(254) as u8))
            .u8(1)
            .u8(a.style)
            .u8(a.view)
            .f32(a.alpha)
            .f32(a.rim)
            .f32(a.outline)
            .u8(a.variant)
            .u8(a.flags);
    }

    /// Whether the core takes game-given avatar poses (`avatar3d_pose`).
    pub fn avatar_pose_available(&self) -> bool {
        self.input.flags & crate::protocol::FLAG_AVATAR_POSE != 0
    }

    /// Poses a player's avatar (None slot: every one) as the game says
    /// instead of from the player (crate::poses: `poses::named("cheer")`),
    /// drawn even with nobody in the seat; None pose: back to the player's
    /// own. Check `avatar_pose_available` first.
    pub fn avatar3d_pose(&mut self, slot: Option<usize>, pose: Option<&crate::poses::Pose>) {
        self.out
            .u8(op::AVATAR3D_POSE)
            .u8(slot.map_or(255, |s| s.min(254) as u8))
            .u8(pose.is_some() as u8);
        if let Some(p) = pose {
            for v in p {
                self.out.f32s(&v.to_array());
            }
        }
    }

    /// Whether the core pins avatar limbs (`avatar_limb`, `avatar_body`).
    pub fn avatar_limbs_available(&self) -> bool {
        self.input.flags & crate::protocol::FLAG_AVATAR_LIMBS != 0
    }

    /// Pins a player's hand or foot to a point (a hold, a handle, a seat's
    /// side), or lets it go (None): see `LimbPin`. The engine solves the
    /// arm or leg with natural bends and moves it there in an arc. Skipped
    /// on an older core, so it is always safe to call.
    pub fn avatar_limb(&mut self, slot: usize, limb: Limb, pin: Option<&LimbPin>) {
        if !self.avatar_limbs_available() {
            return;
        }
        let p = pin.copied().unwrap_or(LimbPin {
            weight: 0.0,
            ..LimbPin::default()
        });
        let fin = |v: f32, d: f32| if v.is_finite() { v } else { d };
        self.out
            .u8(op::AVATAR3D_LIMB)
            .u8(slot.min(254) as u8)
            .u8(limb as u8)
            .f32(fin(p.weight, 0.0).clamp(0.0, 1.0));
        self.out
            .f32s(&p.target.to_array())
            .f32s(&p.normal.to_array())
            .u8(p.grip as u8)
            .f32(fin(p.blend, 0.0).clamp(0.0, 5.0));
    }

    /// Shapes a player's body (see `BodyShape`); `BodyShape::default()`:
    /// the player's own. Skipped on an older core.
    pub fn avatar_body(&mut self, slot: usize, b: &BodyShape) {
        if !self.avatar_limbs_available() {
            return;
        }
        self.out
            .u8(op::AVATAR3D_BODY)
            .u8(slot.min(254) as u8)
            .f32(b.lean)
            .f32s(&b.hips.to_array())
            .f32(b.shift.clamp(0.0, 1.0))
            .f32(b.blend.max(0.0));
    }

    /// Whether the core takes game-given avatar moods (`avatar_mood`).
    pub fn avatar_mood_available(&self) -> bool {
        self.input.flags & crate::protocol::FLAG_AVATAR_MOOD != 0
    }

    /// Sets the mood a player's 3D avatar face shows (`Mood::Joy` on a
    /// goal, `Mood::Effort` on a climb), blended in over `secs` seconds;
    /// it holds until the next call. `Mood::Auto` (the default) hands it
    /// back to the body. Skipped on an older core (which would stop
    /// reading the frame at it), so it is always safe to call.
    pub fn avatar_mood(&mut self, slot: usize, mood: Mood, secs: f32) {
        self.avatar_mood_to(Some(slot), mood, secs);
    }

    /// `avatar_mood` for every player at once.
    pub fn avatar_mood_all(&mut self, mood: Mood, secs: f32) {
        self.avatar_mood_to(None, mood, secs);
    }

    fn avatar_mood_to(&mut self, slot: Option<usize>, mood: Mood, secs: f32) {
        if !self.avatar_mood_available() {
            return;
        }
        let secs = if secs.is_finite() {
            secs.clamp(0.0, 10.0)
        } else {
            0.3
        };
        self.out
            .u8(op::AVATAR3D_MOOD)
            .u8(slot.map_or(255, |s| s.min(254) as u8))
            .u8(mood.to_wire())
            .f32(secs);
    }

    pub fn avatar3d_off(&mut self, slot: Option<usize>) {
        let a = Avatar3d::default();
        self.out
            .u8(op::AVATAR3D)
            .u8(slot.map_or(255, |s| s.min(254) as u8))
            .u8(0)
            .u8(a.style)
            .u8(a.view)
            .f32(a.alpha)
            .f32(a.rim)
            .f32(a.outline)
            .u8(a.variant)
            .u8(a.flags);
    }

    /// Where a player's avatar or card stands: `pos` between the feet,
    /// turned by `rot` (identity: facing +Z, toward a camera on +Z, in the
    /// front view; AV3_BEHIND turns the body itself), `scale` times the
    /// player's own size, moving `follow` metres across as they cross the
    /// camera's whole view.
    pub fn avatar3d_place(&mut self, slot: usize, pos: Vec3, rot: Quat, scale: f32, follow: f32) {
        self.out
            .u8(op::AVATAR3D_PLACE)
            .u8(slot.min(254) as u8)
            .f32s(&pos.to_array())
            .f32s(&rot.to_array())
            .f32(scale)
            .f32(follow);
    }

    /// Makes a 3D node follow a player's joint (op::JOINT_*), `offset`
    /// metres in the joint's frame; with `rotate` it turns with the bone.
    pub fn attach3d(&mut self, node: Node, slot: usize, joint: u8, offset: Vec3, rotate: bool) {
        self.out
            .u8(op::ATTACH3D)
            .u32(node.0)
            .u8(slot.min(254) as u8)
            .u8(joint)
            .f32s(&offset.to_array())
            .u8(if rotate { op::ATTACHF_ROTATE } else { 0 });
    }

    /// Makes a 3D node follow a player's avatar's hand (its palm's centre:
    /// something held), `offset` metres added in world space; `right` the
    /// pose's right hand.
    pub fn attach3d_hand(&mut self, node: Node, slot: usize, right: bool, offset: Vec3) {
        let joint = if right {
            op::JOINT_RIGHT_WRIST
        } else {
            op::JOINT_LEFT_WRIST
        };
        self.out
            .u8(op::ATTACH3D)
            .u32(node.0)
            .u8(slot.min(254) as u8)
            .u8(joint)
            .f32s(&offset.to_array())
            .u8(op::ATTACHF_HAND);
    }

    pub fn detach3d(&mut self, node: Node) {
        self.out
            .u8(op::ATTACH3D)
            .u32(node.0)
            .u8(255)
            .u8(0)
            .f32s(&[0.0; 3])
            .u8(0);
    }

    /// Draws a player (None: every player) as their relit camera cut-out.
    pub fn player_card(&mut self, slot: Option<usize>, c: &Card) {
        self.out
            .u8(op::PLAYER_CARD)
            .u8(slot.map_or(255, |s| s.min(254) as u8))
            .u8(c.mode)
            .f32(c.height)
            .f32(c.outline)
            .f32(c.shadow)
            .f32(c.rim)
            .u32(c.paint.0);
    }

    pub fn player_card_light(&mut self, l: &CardLight) {
        self.out
            .u8(op::PLAYER_CARD_LIGHT)
            .u8(l.from_sun as u8)
            .f32s(&l.key_dir.to_array());
        col(&mut self.out, l.key);
        col(&mut self.out, l.sky);
        col(&mut self.out, l.ground);
        self.out.f32(l.wrap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Reader;

    #[test]
    fn look_rotation_points_minus_z() {
        let q = look_rotation(Vec3::new(1.0, 0.0, 0.0), Vec3::Y);
        assert!((q * -Vec3::Z - Vec3::X).length() < 1e-5);
        let c = Camera3::looking_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let p = c.project(Vec3::ZERO, Vec2::new(1920.0, 1080.0)).unwrap();
        assert!(p.length() < 1e-3);
        assert!(
            c.project(Vec3::new(0.0, 0.0, 10.0), Vec2::new(1920.0, 1080.0))
                .is_none()
        );
    }

    #[test]
    fn mesh3d_writes_what_it_flags() {
        let mut ctx = Ctx::new();
        let m = Mesh3::cuboid(Vec3::ONE).colored(Color::WHITE);
        ctx.mesh3d(&m);
        let mut r = Reader::new(ctx.commands());
        assert_eq!(r.u8(), op::MESH3D);
        r.u32();
        assert_eq!(r.u8(), op::MESHF_UV | op::MESHF_COLOR);
        let (n, ni) = (r.u32() as usize, r.u32() as usize);
        assert_eq!((n, ni), (24, 36));
        // pos, nrm, uv, col, idx
        assert_eq!(
            ctx.commands().len(),
            1 + 4 + 1 + 4 + 4 + n * (12 + 12 + 8 + 16) + ni * 4
        );
    }

    /// Moods: skipped on an older core (it would stop reading the frame);
    /// written as slot, mood, blend on a core that takes them.
    #[test]
    fn avatar_mood_is_written_only_to_a_core_that_takes_it() {
        let frame = |flags: u32| {
            let mut w = crate::protocol::Writer::default();
            crate::protocol::Input {
                flags,
                ..Default::default()
            }
            .encode(&mut w);
            let mut ctx = Ctx::new();
            assert!(ctx.begin_frame(&w.buf));
            ctx
        };
        let mut old = frame(crate::protocol::FLAG_3D);
        old.avatar_mood(0, Mood::Joy, 0.4);
        assert!(old.commands().is_empty());
        let mut ctx = frame(crate::protocol::FLAG_3D | crate::protocol::FLAG_AVATAR_MOOD);
        ctx.avatar_mood(2, Mood::Effort, 0.25);
        ctx.avatar_mood_all(Mood::Auto, f32::NAN);
        let mut r = Reader::new(ctx.commands());
        assert_eq!(
            (r.u8(), r.u8(), r.u8(), r.f32()),
            (op::AVATAR3D_MOOD, 2, op::MOOD_EFFORT, 0.25)
        );
        assert_eq!(
            (r.u8(), r.u8(), r.u8()),
            (op::AVATAR3D_MOOD, 255, op::MOOD_AUTO)
        );
        assert!(r.f32().is_finite());
        assert!(r.done());
        for m in Mood::ALL {
            assert_eq!(Mood::from_wire(m.to_wire()), m);
        }
        assert_eq!(Mood::from_wire(200), Mood::Auto);
        assert_eq!(Mood::named("surprise"), Some(Mood::Surprise));
    }

    #[test]
    fn avatar_limbs_write_their_ops_only_to_a_core_that_has_them() {
        let frame = |flags: u32| {
            let mut w = crate::protocol::Writer::default();
            crate::protocol::Input {
                flags,
                ..Default::default()
            }
            .encode(&mut w);
            let mut ctx = Ctx::new();
            assert!(ctx.begin_frame(&w.buf));
            ctx
        };
        let mut old = frame(crate::protocol::FLAG_3D);
        old.avatar_limb(0, Limb::LeftHand, Some(&LimbPin::default()));
        old.avatar_body(0, &BodyShape::default());
        assert!(old.commands().is_empty());
        let mut ctx = frame(crate::protocol::FLAG_3D | crate::protocol::FLAG_AVATAR_LIMBS);
        ctx.avatar_limb(
            1,
            Limb::RightFoot,
            Some(&LimbPin {
                target: Vec3::new(0.5, 1.0, -0.2),
                normal: Vec3::Z,
                weight: 2.0,
                grip: Grip::Pinch,
                blend: 0.3,
            }),
        );
        ctx.avatar_limb(1, Limb::LeftHand, None);
        ctx.avatar_body(
            1,
            &BodyShape {
                lean: 0.2,
                hips: Vec3::new(0.0, 0.0, 0.1),
                shift: 0.5,
                blend: 0.4,
            },
        );
        let mut r = Reader::new(ctx.commands());
        assert_eq!(
            (r.u8(), r.u8(), r.u8(), r.f32()),
            (op::AVATAR3D_LIMB, 1, op::LIMB_RIGHT_FOOT, 1.0)
        );
        assert_eq!((r.f32(), r.f32(), r.f32()), (0.5, 1.0, -0.2));
        assert_eq!(
            (r.f32(), r.f32(), r.f32(), r.u8(), r.f32()),
            (0.0, 0.0, 1.0, op::GRIP_PINCH, 0.3)
        );
        assert_eq!(
            (r.u8(), r.u8(), r.u8(), r.f32()),
            (op::AVATAR3D_LIMB, 1, op::LIMB_LEFT_HAND, 0.0)
        );
        for _ in 0..6 {
            r.f32();
        }
        r.u8();
        r.f32();
        assert_eq!((r.u8(), r.u8(), r.f32()), (op::AVATAR3D_BODY, 1, 0.2));
        assert_eq!(
            (r.f32(), r.f32(), r.f32(), r.f32(), r.f32()),
            (0.0, 0.0, 0.1, 0.5, 0.4)
        );
        assert!(r.done());
    }
}
