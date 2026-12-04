//! The 3D avatars (ops AVATAR3D, AVATAR3D_PLACE; ATTACH3D's joints): one
//! engine service for every game:
//!
//! - **Bake once** (on a worker thread, per player and style): the body
//!   avatar2/ models in code (Cartoon) in the
//!   player's colour, their own skin and hair colours from the camera, the
//!   style's gear (hiker, flyer, painter, boxer) and the finish's
//!   tessellation, skinned to 12 bones (the 10 below and two feet).
//! - **GPU-skinned** by Bevy (SkinnedMesh): per frame only 12 joint
//!   transforms change.
//! - **Posed from the keypoints**: the 2D skeleton is lifted to 3D (depth
//!   from foreshortening against the bones' lengths), every joint smoothed
//!   (exponential, depth smoothed more), so the body never jitters (house
//!   rule "visual stability first"); then conformed to the design's own
//!   bone lengths (avatar2::conform); feet stay flat on the ground.
//! - Player-colour Fresnel rim, translucent core (the rim stays solid),
//!   an inverted-hull outline that also casts the body's shadow, and a
//!   contact shadow.

use bevy::pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
    NotShadowCaster, NotShadowReceiver,
};
use bevy::prelude::*;
use bevy::render::mesh::MeshVertexBufferLayoutRef;
use bevy::render::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::render::render_resource::{
    AsBindGroup, Face, RenderPipelineDescriptor, ShaderRef, ShaderType,
    SpecializedMeshPipelineError,
};
use bevy::render::view::NoFrustumCulling;
use dadtainment_sdk::protocol::{Reader, op};

use super::World3d;

use crate::pose::{MAX_PLAYERS, Players};

const RIM_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x7a41_2c90_5e3b_4d81_b6f2_19c4_8e0d_7a12);
const OUTLINE_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x7a41_2c90_5e3b_4d81_b6f2_19c4_8e0d_7a13);
const CONTACT_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x7a41_2c90_5e3b_4d81_b6f2_19c4_8e0d_7a14);

pub type AvatarMat = ExtendedMaterial<StandardMaterial, RimExt>;

// ---- materials ------------------------------------------------------------

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct RimExt {
    #[uniform(100)]
    pub rim: LinearRgba,
    /// x rim power, y rim strength, z core alpha.
    #[uniform(101)]
    pub params: Vec4,
    /// The Cartoon's live face (avatar2/life.rs; avatar_rim.wgsl `Face`).
    #[uniform(102)]
    pub face: FaceUniform,
}

/// The face's numbers as the shader reads them (avatar_rim.wgsl `Face`).
#[derive(ShaderType, Reflect, Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceUniform {
    /// gaze x, y (eye radii), blink, widen.
    pub eyes: Vec4,
    /// happy squint, strain, flat upper lid, droop.
    pub lids: Vec4,
    /// smile, open, the opening's share above the line, width.
    pub mouth: Vec4,
    /// brow raise, brow tilt, teeth, blush.
    pub brows: Vec4,
    /// brow colour (linear rgb), feminine (0/1).
    pub tone: Vec4,
}

impl FaceUniform {
    /// A frame of the face's life, in the player's brow colour (from the
    /// hair, darkened so it reads) and the bake's build. Rounded to
    /// 1/512 so a value that has settled doesn't re-upload the material.
    pub fn new(o: &super::avatar2::life::FaceOut, hair: Vec3, feminine: bool) -> FaceUniform {
        let e = &o.expr;
        let q = |v: Vec4| (v * 512.0).round() / 512.0;
        // (Light hair: brows a darker shade of it, at most this bright.)
        let brow = hair * 0.45;
        let l = brow.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        let brow = if l > 0.05 { brow * (0.05 / l) } else { brow };
        FaceUniform {
            eyes: q(Vec4::new(o.gaze.x, o.gaze.y, o.blink, e.widen)),
            lids: q(Vec4::new(e.squint, e.strain, e.flat, e.droop)),
            mouth: q(Vec4::new(e.smile, e.open, e.upper, e.width)),
            brows: q(Vec4::new(e.raise, e.tilt, e.teeth, e.blush)),
            tone: q(brow.extend(feminine as u8 as f32)),
        }
    }
}

impl MaterialExtension for RimExt {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Handle(RIM_SHADER)
    }
    fn specialize(
        _: &MaterialExtensionPipeline,
        d: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // Translucent but depth-writing: a far limb can't blend through a
        // near one twice.
        if let Some(ds) = d.depth_stencil.as_mut() {
            ds.depth_write_enabled = true;
        }
        Ok(())
    }
}

#[derive(ShaderType, Clone, Copy, Debug, Default)]
pub struct OutlineParams {
    pub color: LinearRgba,
    /// x width (m; 0: no outline, shadow only).
    pub misc: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct OutlineMat {
    #[uniform(0)]
    pub p: OutlineParams,
}

impl Material for OutlineMat {
    fn vertex_shader() -> ShaderRef {
        ShaderRef::Handle(OUTLINE_SHADER)
    }
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Handle(OUTLINE_SHADER)
    }
    fn specialize(
        _: &bevy::pbr::MaterialPipeline<Self>,
        d: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if !d.label.as_ref().is_some_and(|l| l.contains("prepass")) {
            d.primitive.cull_mode = Some(Face::Front);
        }
        Ok(())
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct ContactMat {
    #[uniform(0)]
    pub color: LinearRgba,
}

impl Material for ContactMat {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Handle(CONTACT_SHADER)
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn depth_bias(&self) -> f32 {
        4.0
    }
}

pub struct AvatarPlugin3d;

impl Plugin for AvatarPlugin3d {
    fn build(&self, app: &mut App) {
        bevy::asset::load_internal_asset!(app, RIM_SHADER, "avatar_rim.wgsl", Shader::from_wgsl);
        bevy::asset::load_internal_asset!(
            app,
            OUTLINE_SHADER,
            "avatar_outline.wgsl",
            Shader::from_wgsl
        );
        bevy::asset::load_internal_asset!(
            app,
            CONTACT_SHADER,
            "avatar_contact.wgsl",
            Shader::from_wgsl
        );
        app.init_resource::<BakeCache>();
        app.add_plugins((
            MaterialPlugin::<AvatarMat> {
                shadows_enabled: false,
                ..default()
            },
            MaterialPlugin::<OutlineMat>::default(),
            MaterialPlugin::<ContactMat> {
                shadows_enabled: false,
                ..default()
            },
        ))
        .add_systems(
            Update,
            (update_avatars, super::card::update_cards, attach)
                .chain()
                .in_set(super::Scene3dSystems)
                .after(super::sync_scene),
        )
        .add_systems(
            PostUpdate,
            debug_bodies.after(bevy::render::view::VisibilitySystems::CheckVisibility),
        );
    }
}

// ---- state ----------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AvatarCfg {
    pub style: u8,
    pub view: u8,
    pub alpha: f32,
    pub rim: f32,
    pub outline: f32,
    pub variant: u8,
    pub flags: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub pos: Vec3,
    pub rot: Quat,
    pub scale: f32,
    pub follow: f32,
}

impl Default for Place {
    fn default() -> Self {
        Place {
            pos: Vec3::ZERO,
            rot: Quat::IDENTITY,
            scale: 1.0,
            follow: 3.0,
        }
    }
}

/// What a bake is of (a change rebakes).
#[derive(Clone, Copy, Debug, PartialEq)]
struct BakeKey {
    style: u8,
    view: u8,
    variant: u8,
    colors: [[u8; 3]; 3],
    dress: Dress,
    /// The finish's shape (the facets and the blocks are baked).
    finish: u8,
}

/// The colours a player's avatar is baked with: their look's once it's
/// set, or for someone new; while it settles, the bake already shown
/// (`shown`: its colours and whose look it was).
fn bake_colors(
    shown: Option<([[u8; 3]; 3], Option<u32>)>,
    live: [[u8; 3]; 3],
    seed: Option<u32>,
    locked: bool,
) -> [[u8; 3]; 3] {
    match shown {
        Some((colors, whose)) if whose == seed && !locked => colors,
        _ => live,
    }
}

/// Finished bakes, kept for the session (a few): a game that turns the
/// avatars off and on (Skybound between flights), or the next game, gets
/// the same body again without baking it (the same key bakes the same
/// mesh).
#[derive(Resource, Default)]
pub struct BakeCache(Vec<(BakeKey, Baked)>);

const BAKE_CACHE: usize = 8;

impl BakeCache {
    fn get(&self, key: &BakeKey) -> Option<Baked> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, b)| b.clone())
    }

    fn put(&mut self, key: BakeKey, baked: &Baked) {
        self.0.retain(|(k, _)| *k != key);
        if self.0.len() >= BAKE_CACHE {
            self.0.remove(0);
        }
        self.0.push((key, baked.clone()));
    }
}

impl BakeKey {
    /// What differs from `new` (the bake log).
    fn changes(&self, new: &BakeKey) -> String {
        let mut what = Vec::new();
        if (self.style, self.view, self.variant) != (new.style, new.view, new.variant) {
            what.push(format!(
                "style {}/{}/{} -> {}/{}/{}",
                self.style, self.view, self.variant, new.style, new.view, new.variant
            ));
        }
        for (i, name) in ["colour", "skin", "hair"].iter().enumerate() {
            if self.colors[i] != new.colors[i] {
                what.push(format!(
                    "{name} {:?} -> {:?}",
                    self.colors[i], new.colors[i]
                ));
            }
        }
        if self.dress != new.dress {
            what.push(format!("dress {:?} -> {:?}", self.dress, new.dress));
        }
        what.join(", ")
    }
}

/// The body's options in the bake: long hair, the build (shoulder, hip
/// and depth against a typical body, in steps of 5%) and the body build.
/// Nothing sets the first two in play now (typical, short); they stay as
/// hooks with the tests that bake them.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Dress {
    pub long_hair: bool,
    /// Percent of typical: shoulders, hips, depth (0: typical).
    pub build: [u8; 3],
    /// The body build (0 unset, 1 masculine, 2 feminine; unset is
    /// masculine): avatar3d::chosen_body, never inferred from the camera.
    pub body: u8,
}

impl Dress {
    /// The build's scales (1 typical).
    pub fn scales(&self) -> Vec3 {
        let s = |v: u8, lo: f32, hi: f32| {
            if v == 0 {
                1.0
            } else {
                (v as f32 / 100.0).clamp(lo, hi)
            }
        };
        Vec3::new(
            s(self.build[0], 0.85, 1.2),
            s(self.build[1], 0.85, 1.25),
            s(self.build[2], 0.85, 1.25),
        )
    }
}

#[derive(Clone)]
pub struct Baked {
    mesh: Mesh,
    rest_bones: [(Vec3, Vec3); NB],
    rest: [Vec3; KP],
}

#[cfg(test)]
impl Baked {
    /// Triangles in the body (tests).
    pub fn mesh_tris(&self) -> usize {
        self.mesh.indices().map_or(0, |i| i.len() / 3)
    }
}

#[derive(Default)]
pub struct SlotState {
    root: Option<Entity>,
    body: Option<Entity>,
    hull: Option<Entity>,
    contact: Option<Entity>,
    joints: Vec<Entity>,
    key: Option<BakeKey>,
    task: Option<(BakeKey, super::Background<Baked>)>,
    /// Whose look the bake is of (their identity seed).
    seed: Option<u32>,
    rig: Option<Rig>,
    materials: Option<(Handle<AvatarMat>, Handle<OutlineMat>)>,
    lift: Lift,
    /// The face's life (blinks, darts, the mood) and what the body did
    /// last frame (for its speed and a jump).
    face: Option<super::avatar2::life::FaceLife>,
    body_was: Option<([Vec3; KP], Option<Vec2>)>,
}

struct Rig {
    rest_bones: [(Vec3, Vec3); NB],
    rest: [Vec3; KP],
}

#[derive(Default)]
pub struct Avatars {
    pub cfg: [Option<AvatarCfg>; MAX_PLAYERS],
    pub place: [Place; MAX_PLAYERS],
    pub slots: [SlotState; MAX_PLAYERS],
    /// Per slot, where the body's joints (op::JOINT_*) were drawn: world
    /// transforms (rotation: the bone's), for ATTACH3D and the input.
    pub joints_out: [Option<[Transform; op::JOINTS]>; MAX_PLAYERS],
    /// Per slot, a pose the game gave (op::AVATAR3D_POSE): body keypoints
    /// (metres, z toward where the figure faces), drawn instead of the
    /// player's, with or without anyone in the seat.
    pub pose: [Option<[Vec3; KP]>; MAX_PLAYERS],
    /// Per slot, the mood the game gave the face (op::AVATAR3D_MOOD) and
    /// its blend in seconds; MOOD_AUTO (the default): the body's.
    pub mood: [(u8, f32); MAX_PLAYERS],
    /// Per slot, the pinned limbs (op::AVATAR3D_LIMB, LIMB_* order) and
    /// the body's shape (op::AVATAR3D_BODY): avatar2/limbs.rs.
    pub limbs: [[super::avatar2::limbs::Limb; 4]; MAX_PLAYERS],
    pub body: [super::avatar2::limbs::Body; MAX_PLAYERS],
}

impl Avatars {
    pub fn any_on(&self) -> bool {
        self.cfg.iter().any(Option::is_some)
    }
}

pub fn apply_op(code: u8, r: &mut Reader, w: &mut World3d, images: &mut Assets<Image>) {
    match code {
        op::AVATAR3D => {
            let (slot, on, style, view, alpha, rim, outline, variant, flags) = (
                r.u8(),
                r.u8() != 0,
                r.u8(),
                r.u8(),
                r.f32(),
                r.f32(),
                r.f32(),
                r.u8(),
                r.u8(),
            );
            let cfg = on.then_some(AvatarCfg {
                style: style.min(op::AV3_PAINTER),
                view: view.min(1),
                alpha: if alpha.is_finite() {
                    alpha.clamp(0.05, 1.0)
                } else {
                    1.0
                },
                rim: if rim.is_finite() {
                    rim.clamp(0.0, 4.0)
                } else {
                    1.0
                },
                outline: if outline.is_finite() {
                    outline.clamp(0.0, 0.05)
                } else {
                    0.0
                },
                variant,
                flags,
            });
            for s in slots(slot) {
                w.avatars.cfg[s] = cfg;
            }
        }
        op::AVATAR3D_PLACE => {
            let (slot, pos, rot, scale, follow) = (
                r.u8() as usize,
                super::v3(r),
                super::quat(r),
                r.f32(),
                r.f32(),
            );
            if slot < MAX_PLAYERS {
                w.avatars.place[slot] = Place {
                    pos: super::finite(pos, Vec3::ZERO),
                    rot,
                    scale: if scale.is_finite() && scale > 0.0 {
                        scale.min(20.0)
                    } else {
                        1.0
                    },
                    follow: if follow.is_finite() {
                        follow.clamp(-50.0, 50.0)
                    } else {
                        0.0
                    },
                };
            }
        }
        op::AVATAR3D_POSE => {
            let (slot, on) = (r.u8(), r.u8() != 0);
            let pose = on.then(|| {
                let mut kp = [Vec3::ZERO; KP];
                for p in kp.iter_mut() {
                    *p = super::finite(super::v3(r), Vec3::ZERO)
                        .clamp(Vec3::splat(-4.0), Vec3::splat(4.0));
                }
                kp
            });
            for s in slots(slot) {
                w.avatars.pose[s] = pose;
            }
        }
        op::AVATAR3D_MOOD => {
            let (slot, mood, secs) = (r.u8(), r.u8(), r.f32());
            let mood = if mood <= op::MOOD_LAST {
                mood
            } else {
                op::MOOD_AUTO
            };
            let secs = if secs.is_finite() {
                secs.clamp(0.0, 10.0)
            } else {
                0.3
            };
            for s in slots(slot) {
                w.avatars.mood[s] = (mood, secs);
            }
        }
        op::AVATAR3D_LIMB => {
            let (slot, limb, weight, target, normal, grip, blend) = (
                r.u8(),
                r.u8() as usize,
                r.f32(),
                super::v3(r),
                super::v3(r),
                r.u8(),
                r.f32(),
            );
            let pin = (weight.is_finite() && weight > 0.0).then(|| super::avatar2::limbs::Pin {
                target: super::finite(target, Vec3::ZERO),
                normal: super::finite(normal, Vec3::ZERO),
                weight: weight.min(1.0),
                grip: grip.min(op::GRIP_PINCH),
                blend: if blend.is_finite() {
                    blend.clamp(0.0, 5.0)
                } else {
                    0.0
                },
            });
            if limb < 4 {
                for s in slots(slot) {
                    w.avatars.limbs[s][limb].set(pin);
                }
            }
        }
        op::AVATAR3D_BODY => {
            let (slot, lean, hips, shift, blend) =
                (r.u8(), r.f32(), super::v3(r), r.f32(), r.f32());
            for s in slots(slot) {
                let b = &mut w.avatars.body[s];
                b.goal_lean = if lean.is_finite() {
                    lean.clamp(-1.0, 1.2)
                } else {
                    0.0
                };
                b.goal_hips =
                    super::finite(hips, Vec3::ZERO).clamp(Vec3::splat(-0.6), Vec3::splat(0.6));
                b.shift = if shift.is_finite() {
                    shift.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                b.blend = if blend.is_finite() {
                    blend.clamp(0.0, 5.0)
                } else {
                    0.0
                };
            }
        }
        op::PLAYER_CARD | op::PLAYER_CARD_LIGHT => super::card::apply_op(code, r, w, images),
        _ => {}
    }
}

pub fn slots(slot: u8) -> std::ops::Range<usize> {
    if slot == 255 {
        0..MAX_PLAYERS
    } else {
        (slot as usize).min(MAX_PLAYERS)..(slot as usize + 1).min(MAX_PLAYERS)
    }
}

// ---- the body: keypoints, bones, the SDF ------------------------------------

/// The keypoints the body uses.
pub const KP: usize = 15;
pub const NOSE: usize = 0;
pub const L_EAR: usize = 1;
pub const R_EAR: usize = 2;
pub const L_SH: usize = 3;
pub const R_SH: usize = 4;
pub const L_EL: usize = 5;
pub const R_EL: usize = 6;
pub const L_WR: usize = 7;
pub const R_WR: usize = 8;
pub const L_HIP: usize = 9;
pub const R_HIP: usize = 10;
pub const L_KN: usize = 11;
pub const R_KN: usize = 12;
pub const L_AN: usize = 13;
pub const R_AN: usize = 14;
/// Their landmarks (BlazePose numbering, which the tracker uses).
pub const LANDMARKS: [usize; KP] = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

pub const NB: usize = 10;
const SPINE: usize = 0;
const HEAD: usize = 1;
const L_UPPER: usize = 2;
const L_FORE: usize = 3;
const R_UPPER: usize = 4;
const R_FORE: usize = 5;
const L_THIGH: usize = 6;
const L_SHIN: usize = 7;
const R_THIGH: usize = 8;
const R_SHIN: usize = 9;

pub fn head_centre(p: &[Vec3; KP]) -> Vec3 {
    let ears = (p[L_EAR] + p[R_EAR]) * 0.5;
    ears.lerp(p[NOSE], 0.25) + Vec3::Y * 0.05
}

pub fn bones(p: &[Vec3; KP]) -> [(Vec3, Vec3); NB] {
    let hip = (p[L_HIP] + p[R_HIP]) * 0.5;
    let sh = (p[L_SH] + p[R_SH]) * 0.5;
    [
        (hip, sh),
        (sh, head_centre(p)),
        (p[L_SH], p[L_EL]),
        (p[L_EL], p[L_WR]),
        (p[R_SH], p[R_EL]),
        (p[R_EL], p[R_WR]),
        (p[L_HIP], p[L_KN]),
        (p[L_KN], p[L_AN]),
        (p[R_HIP], p[R_KN]),
        (p[R_KN], p[R_AN]),
    ]
}

fn side(p: &[Vec3; KP]) -> Vec3 {
    (p[R_SH] - p[L_SH] + (p[R_HIP] - p[L_HIP]) * 0.5).normalize_or(Vec3::X)
}

fn basis(dir: Vec3, side: Vec3) -> Mat3 {
    let y = dir.normalize_or(Vec3::Y);
    let z = side.cross(y).normalize_or(Vec3::Z);
    let x = y.cross(z);
    Mat3::from_cols(x, y, z)
}

/// How an unseen arm hangs (the old rest pose).
const HANG_ARM_OUT: f32 = 0.42;

/// A typical adult's rest pose (metres, 1.75 m tall, feet at y = 0; the
/// tests' reference body; each avatar2 design has its own). The pose's
/// left joints are on screen left (-x), as the tracker reports them.
#[cfg(test)]
pub fn rest_pose(arm_out: f32) -> [Vec3; KP] {
    let mut p = [Vec3::ZERO; KP];
    for (s, (sh, el, wr, hip, kn, an)) in [
        (-1.0f32, (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN)),
        (1.0, (R_SH, R_EL, R_WR, R_HIP, R_KN, R_AN)),
    ] {
        p[an] = Vec3::new(0.14 * s, 0.08, 0.0);
        p[kn] = Vec3::new(0.14 * s, 0.50, 0.0);
        p[hip] = Vec3::new(0.11 * s, 0.93, 0.0);
        p[sh] = Vec3::new(0.19 * s, 1.43, 0.0);
        let d = Vec3::new(arm_out.sin() * s, -arm_out.cos(), 0.0);
        p[el] = p[sh] + d * 0.29;
        p[wr] = p[el] + d * 0.26;
    }
    p[L_EAR] = Vec3::new(-0.075, 1.62, 0.0);
    p[R_EAR] = Vec3::new(0.075, 1.62, 0.0);
    p[NOSE] = Vec3::new(0.0, 1.60, 0.0);
    p
}

pub struct Palette {
    pub player: Vec3,
    pub skin: Vec3,
    pub hair: Vec3,
}

impl Palette {
    pub fn new(player: Vec3, skin: Vec3, hair: Vec3) -> Palette {
        Palette { player, skin, hair }
    }
}

/// The body for a player and style: avatar2's design (Cartoon; Toy and
/// Mannequin behind the switch), modelled in code and bound to the bones
/// (the engine's ten and the two feet).
pub fn bake(style: u8, view: u8, variant: u8, colors: &Palette, dress: Dress, finish: u8) -> Baked {
    let (mesh, rest) = super::avatar2::bake(style, view, variant, colors, &dress, finish);
    Baked {
        mesh,
        rest_bones: bones(&rest),
        rest,
    }
}

// ---- lifting the 2D pose to 3D, smoothed ------------------------------------

/// Per player: smoothed state of the lift.
#[derive(Default, Clone)]
pub struct Lift {
    init: bool,
    kp: [Vec3; KP],
    torso_px: f32,
    size: f32,
    /// Running max of each segment's seen 2D length (metres), per bone.
    reach: [f32; NB],
    /// Smoothed depth per limb segment.
    depth: [f32; NB],
    root_x: f32,
}

/// Exponential smoothing factor for a time constant.
fn ease(dt: f32, tau: f32) -> f32 {
    1.0 - (-dt / tau).exp()
}

impl Lift {
    /// The body's keypoints (metres, feet on y = 0, x as on screen,
    /// limbs' depth toward `facing`), and the player's horizontal place in
    /// the camera's view (-0.5..0.5 of its width).
    pub fn update(
        &mut self,
        joints: &[Option<Vec2>; KP],
        field: Vec2,
        rest: &[Vec3; KP],
        size_hint: f32,
        facing: f32,
        dt: f32,
    ) -> Option<([Vec3; KP], f32, f32)> {
        let (lsh, rsh) = (joints[L_SH]?, joints[R_SH]?);
        let sh = (lsh + rsh) * 0.5;
        let first = !self.init;
        // The hips out of the picture (a small child close to the camera,
        // cut off at the bottom of the frame: 2026-11-15, only the arms were
        // drawn): straight under the shoulders, a torso down (as
        // last seen, else from the shoulders' width in the rest pose's
        // proportions); the legs then stand as at rest, feet on the floor.
        let seen_hips = joints[L_HIP].zip(joints[R_HIP]);
        let hip = match seen_hips {
            Some((lhip, rhip)) => (lhip + rhip) * 0.5,
            None => {
                let rest_ratio = ((rest[L_SH] + rest[R_SH]) * 0.5)
                    .distance((rest[L_HIP] + rest[R_HIP]) * 0.5)
                    / rest[L_SH].distance(rest[R_SH]).max(1e-3);
                let torso = if first {
                    lsh.distance(rsh).max(8.0) * rest_ratio
                } else {
                    self.torso_px
                };
                sh - Vec2::new(0.0, torso)
            }
        };
        let torso_px = sh.distance(hip).max(8.0);
        if seen_hips.is_some() || first {
            self.torso_px = if first {
                torso_px
            } else {
                self.torso_px + (torso_px - self.torso_px) * ease(dt, 0.25)
            };
        }
        self.size = if first {
            size_hint
        } else {
            self.size + (size_hint - self.size) * ease(dt, 1.0)
        };
        let rest_torso =
            ((rest[L_SH] + rest[R_SH]) * 0.5).distance((rest[L_HIP] + rest[R_HIP]) * 0.5);
        let s = rest_torso / self.torso_px;
        let flat = |p: Vec2| {
            let q = (p - hip) * s;
            Vec3::new(q.x, q.y, 0.0)
        };
        let rest_hip = (rest[L_HIP] + rest[R_HIP]) * 0.5;
        let mut kp = [Vec3::ZERO; KP];
        for i in [NOSE, L_EAR, R_EAR, L_SH, R_SH, L_HIP, R_HIP] {
            kp[i] = match joints[i] {
                Some(p) => flat(p),
                None => rest[i] - rest_hip,
            };
        }
        // Limbs: each child from its parent, depth from foreshortening.
        let segs = [
            (L_UPPER, L_SH, L_EL, 1.0),
            (L_FORE, L_EL, L_WR, 1.0),
            (R_UPPER, R_SH, R_EL, 1.0),
            (R_FORE, R_EL, R_WR, 1.0),
            (L_THIGH, L_HIP, L_KN, 1.0),
            (L_SHIN, L_KN, L_AN, -1.0),
            (R_THIGH, R_HIP, R_KN, 1.0),
            (R_SHIN, R_KN, R_AN, -1.0),
        ];
        let decay = (-dt / 20.0).exp();
        for (b, a, c, sign) in segs {
            let rest_len = rest[a].distance(rest[c]);
            let from = kp[a];
            let d2 = match (joints[a], joints[c]) {
                (Some(pa), Some(pc)) => Some((pc - pa) * s),
                // Unseen (feet cropped, a hand out of view): hang as at rest.
                _ => None,
            };
            let (dir2, len2) = match d2 {
                Some(d) => (d, d.length()),
                None => {
                    let mut r = rest[c] - rest[a];
                    if b <= R_FORE {
                        // An arm hangs (the rest pose holds it out).
                        r = Vec3::new(r.x.signum() * HANG_ARM_OUT.sin(), -HANG_ARM_OUT.cos(), 0.0)
                            * r.length();
                    }
                    (Vec2::new(r.x, r.y), Vec2::new(r.x, r.y).length())
                }
            };
            self.reach[b] = (self.reach[b] * decay).max(len2).max(rest_len * 0.8);
            let len = self.reach[b].min(rest_len * 1.3);
            let depth = (len * len - len2 * len2).max(0.0).sqrt() * sign * facing;
            self.depth[b] = if first {
                depth
            } else {
                self.depth[b] + (depth - self.depth[b]) * ease(dt, 0.12)
            };
            kp[c] = from + Vec3::new(dir2.x, dir2.y, self.depth[b]);
        }
        // Feet on the ground: the lower ankle at its rest height.
        let ground = kp[L_AN].y.min(kp[R_AN].y);
        let lift = rest[L_AN].y - ground;
        for p in kp.iter_mut() {
            p.y += lift;
        }
        // Smooth every joint (the tracker already filters; this keeps the
        // lifted depth and bone stretch calm too).
        if first {
            self.kp = kp;
        } else {
            let a = ease(dt, 0.055);
            for (o, n) in self.kp.iter_mut().zip(kp) {
                *o += (n - *o) * a;
            }
        }
        let x = (hip.x / field.x.max(1.0)).clamp(-0.6, 0.6);
        self.root_x = if first {
            x
        } else {
            self.root_x + (x - self.root_x) * ease(dt, 0.08)
        };
        self.init = true;
        Some((self.kp, self.root_x, self.size))
    }
}

/// The joint transforms for posed keypoints (bone frames), relative to the
/// rest bones: what the skinning and attachments use.
pub fn pose_bones(
    rest_bones: &[(Vec3, Vec3); NB],
    rest: &[Vec3; KP],
    posed: &[Vec3; KP],
) -> [(Vec3, Quat); NB] {
    let pb = bones(posed);
    let ps = side(posed);
    let rs = side(rest);
    let spine = basis(pb[SPINE].1 - pb[SPINE].0, ps)
        * basis(rest_bones[SPINE].1 - rest_bones[SPINE].0, rs).transpose();
    let mut out = [(Vec3::ZERO, Quat::IDENTITY); NB];
    out[SPINE] = (pb[SPINE].0, Quat::from_mat3(&spine).normalize());
    let head = basis(pb[HEAD].1 - pb[HEAD].0, ps)
        * basis(rest_bones[HEAD].1 - rest_bones[HEAD].0, rs).transpose();
    out[HEAD] = (pb[HEAD].0, Quat::from_mat3(&head).normalize());
    let spine_q = out[SPINE].1;
    for i in 2..NB {
        let d0 = spine_q * (rest_bones[i].1 - rest_bones[i].0).normalize_or(Vec3::NEG_Y);
        let d1 = (pb[i].1 - pb[i].0).normalize_or(d0);
        out[i] = (
            pb[i].0,
            (Quat::from_rotation_arc(d0, d1) * spine_q).normalize(),
        );
    }
    out
}

/// op::JOINT_* frames from the posed bones (model space).
pub fn joint_frames(posed: &[Vec3; KP], b: &[(Vec3, Quat); NB]) -> [Transform; op::JOINTS] {
    let t = |p: Vec3, q: Quat| Transform {
        translation: p,
        rotation: q,
        ..default()
    };
    let pb = bones(posed);
    [
        t(pb[HEAD].1, b[HEAD].1),
        t(pb[SPINE].1, b[SPINE].1),
        t(pb[SPINE].0, b[SPINE].1),
        t(posed[L_SH], b[L_UPPER].1),
        t(posed[R_SH], b[R_UPPER].1),
        t(posed[L_EL], b[L_FORE].1),
        t(posed[R_EL], b[R_FORE].1),
        t(posed[L_WR], b[L_FORE].1),
        t(posed[R_WR], b[R_FORE].1),
        t(posed[L_KN], b[L_SHIN].1),
        t(posed[R_KN], b[R_SHIN].1),
        t(posed[L_AN], b[L_SHIN].1),
        t(posed[R_AN], b[R_SHIN].1),
    ]
}

/// The tracked joints a body uses, if the player is drawn.
pub fn tracked(players: &Players, slot: usize) -> Option<[Option<Vec2>; KP]> {
    let (p, _) = players.drawn(slot)?;
    Some(LANDMARKS.map(|i| p.joint(i)))
}

/// Relative size: a player's torso against the biggest one in view, so a
/// child next to a grown-up comes out a little smaller; 1 alone. Only a
/// little (SIZE_MIN): every player's avatar stands at about the same,
/// clearly visible size on the scene's floor line. (It was down to 0.6: in
/// Sky Show, where the jetty's view shows the players from the chest up, a
/// small child's figure sank below the bottom edge and only their raised
/// arms showed, 2026-11-15. The camera's sizes say more about who stands
/// nearer than about who is taller, too.)
pub fn size_hint(players: &Players, slot: usize) -> f32 {
    let torso = |s: usize| {
        players
            .drawn(s)
            .map(|(p, _)| p.torso_length())
            .filter(|t| *t > 1.0)
    };
    let Some(mine) = torso(slot) else {
        return 1.0;
    };
    let max = (0..MAX_PLAYERS).filter_map(torso).fold(mine, f32::max);
    relative_size(mine / max)
}

/// The smallest avatar against the biggest in view.
pub const SIZE_MIN: f32 = 0.92;

/// A torso ratio (smaller / biggest) to the avatar's relative size: from
/// SIZE_MIN (a ratio of 0.6 or less: a small child by a grown-up) to 1.
pub fn relative_size(ratio: f32) -> f32 {
    let t = ((ratio - 0.6) / 0.4).clamp(0.0, 1.0);
    SIZE_MIN + (1.0 - SIZE_MIN) * t
}

fn srgb_u8(c: Vec3) -> [u8; 3] {
    (c.clamp(Vec3::ZERO, Vec3::ONE) * 255.0)
        .round()
        .to_array()
        .map(|x| x as u8)
}

fn v3_lin(c: Color) -> Vec3 {
    let l = c.to_linear();
    Vec3::new(l.red, l.green, l.blue)
}

#[allow(clippy::too_many_arguments)]
fn update_avatars(
    mut commands: Commands,
    time: Res<Time>,
    mut w: ResMut<World3d>,
    players: Res<Players>,
    looks: Res<crate::pose::looks::PlayerLooks>,
    field: Res<crate::pose::PlayField>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut binds: ResMut<Assets<SkinnedMeshInverseBindposes>>,
    (mut mats, mut outlines, mut contacts): (
        ResMut<Assets<AvatarMat>>,
        ResMut<Assets<OutlineMat>>,
        ResMut<Assets<ContactMat>>,
    ),
    mut tfs: Query<&mut Transform>,
    mut vis: Query<&mut Visibility>,
    (casters, mut cache): (Query<Has<NotShadowCaster>>, ResMut<BakeCache>),
) {
    let w = &mut *w;
    let dt = time.delta_secs().clamp(0.0, 0.1);
    let root3d = w.root;
    for slot in 0..MAX_PLAYERS {
        let cfg = w.avatars.cfg[slot];
        let place = w.avatars.place[slot];
        let mood = w.avatars.mood[slot];
        let st = &mut w.avatars.slots[slot];
        let Some(cfg) = cfg.filter(|_| w.on) else {
            if let Some(e) = st.root.take() {
                commands.entity(e).despawn_recursive();
            }
            *st = SlotState::default();
            w.avatars.joints_out[slot] = None;
            w.avatars.limbs[slot] = Default::default();
            w.avatars.body[slot] = Default::default();
            continue;
        };
        // The bake: the player's colour, skin and hair.
        let look = looks.drawn(slot);
        let player = v3_lin(crate::theme::PLAYER_COLORS[slot]);
        let skin = look.map_or(Vec3::new(0.80, 0.62, 0.50), |l| v3_lin(l.skin));
        let hair = look.map_or(Vec3::new(0.18, 0.11, 0.07), |l| v3_lin(l.hair));
        let variant = if cfg.variant == 255 {
            look.map_or(slot as u8, |l| (l.seed % 4) as u8)
        } else {
            cfg.variant
        };
        // The body build: masculine unless something chose (the hook:
        // avatar3d::chosen_body); a typical build, short hair.
        let dress = Dress {
            body: look.map_or(0, |l| crate::avatar3d::chosen_body(l.seed)),
            ..Dress::default()
        };
        // A player's look is set a few seconds after they join and never
        // changes after (looks.rs `Locks`). Until then their avatar is
        // baked once from how they look on joining, and kept: the camera's
        // wandering reading of them doesn't re-bake it. So a player gets at
        // most two bakes: on joining, and once their look is set.
        let seed = look.map(|l| l.seed);
        let mut key = BakeKey {
            style: cfg.style,
            view: cfg.view,
            variant,
            colors: [srgb_u8(player), srgb_u8(skin), srgb_u8(hair)],
            dress,
            finish: super::avatar2::finish::baked(cfg.flags >> 4),
        };
        key.colors = bake_colors(
            st.key.map(|k| (k.colors, st.seed)),
            key.colors,
            seed,
            looks.locked(slot),
        );
        // One bake at a time per player, on its own thread; a newer look
        // waits for it (and is baked next).
        if st.key != Some(key) && st.task.is_none() {
            if let Some(baked) = cache.get(&key) {
                // Baked before (this session): the same body again, now.
                info!(
                    "avatar bake: {} reused (no bake)",
                    dadtainment_sdk::ui::player_name(slot)
                );
                st.key = Some(key);
                st.seed = seed;
                if let Some(e) = st.root.take() {
                    commands.entity(e).despawn_recursive();
                }
                spawn_body(
                    &mut commands,
                    st,
                    baked,
                    root3d,
                    &mut meshes,
                    &mut binds,
                    &mut mats,
                    &mut outlines,
                    &mut contacts,
                );
            }
        }
        if st.key != Some(key) && st.task.is_none() {
            st.seed = seed;
            let [skin, hair] = [key.colors[1], key.colors[2]];
            let lin = |c: [u8; 3]| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) / 255.0;
            let palette = Palette::new(player, lin(skin), lin(hair));
            info!(
                "avatar bake: {} ({})",
                dadtainment_sdk::ui::player_name(slot),
                st.key.map_or(
                    format!("first: skin {:?}, hair {:?}", key.colors[1], key.colors[2]),
                    |old| old.changes(&key)
                )
            );
            st.task = Some((
                key,
                super::Background::spawn("avatar bake", move || {
                    bake(
                        key.style,
                        key.view,
                        key.variant,
                        &palette,
                        key.dress,
                        key.finish,
                    )
                }),
            ));
        }
        if st.task.as_ref().is_some_and(|t| t.1.failed()) {
            st.task = None;
        }
        if let Some((k, task)) = st.task.as_mut() {
            if let Some(baked) = task.poll() {
                let k = *k;
                st.task = None;
                cache.put(k, &baked);
                st.key = Some(k);
                if let Some(e) = st.root.take() {
                    commands.entity(e).despawn_recursive();
                }
                spawn_body(
                    &mut commands,
                    st,
                    baked,
                    root3d,
                    &mut meshes,
                    &mut binds,
                    &mut mats,
                    &mut outlines,
                    &mut contacts,
                );
            }
        }
        let (Some(root), Some(rig)) = (st.root, st.rig.as_ref()) else {
            continue;
        };
        // Materials follow the game's settings.
        if let Some((m, o)) = &st.materials {
            let rim = crate::theme::PLAYER_COLORS[slot].to_linear() * 2.0;
            // (Compared first: get_mut alone would re-prepare them every frame.)
            // The body drawn in the game's finish (avatar2/finish.rs).
            let finish = cfg.flags >> 4;
            let (power, rim_k, core, width, ink) =
                super::avatar2::finish::shading(finish, cfg.alpha, cfg.outline);
            let params = Vec4::new(power, cfg.rim * rim_k, core, finish as f32);
            let alpha = if core < 0.99 {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            };
            if mats.get(m).is_some_and(|x| {
                x.extension.params != params || x.base.alpha_mode != alpha || x.extension.rim != rim
            }) {
                if let Some(x) = mats.get_mut(m) {
                    x.extension.params = params;
                    x.extension.rim = rim;
                    x.base.alpha_mode = alpha;
                }
            }
            let misc = Vec4::new(width, 0.0, 0.0, 0.0);
            // (A see-through body shows the outline's shell behind it: pale
            // starlight there, not the player's colour.)
            let line = if ink {
                LinearRgba::new(0.01, 0.01, 0.015, 1.0)
            } else if finish == super::avatar2::finish::STARLIGHT {
                LinearRgba::new(0.5, 0.65, 1.0, 1.0)
            } else {
                rim
            };
            if outlines
                .get(o)
                .is_some_and(|x| x.p.misc != misc || x.p.color != line)
            {
                if let Some(x) = outlines.get_mut(o) {
                    x.p.misc = misc;
                    x.p.color = line;
                }
            }
        }
        if let Some(h) = st.hull {
            // Only on a change (a component inserted every frame is a
            // change Bevy reacts to every frame).
            let cast = cfg.flags & op::AV3F_SHADOW != 0;
            if casters.get(h).map_or(true, |not| not == cast) {
                if cast {
                    commands.entity(h).remove::<NotShadowCaster>();
                } else {
                    commands.entity(h).insert(NotShadowCaster);
                }
            }
        }
        if let Some(c) = st.contact {
            if let Ok(mut v) = vis.get_mut(c) {
                v.set_if_neq(if cfg.flags & op::AV3F_CONTACT != 0 {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                });
            }
        }
        // Pose.
        let facing = if cfg.view == op::AV3_FRONT { 1.0 } else { -1.0 };
        let posed = match w.avatars.pose[slot] {
            // The game's pose (op::AVATAR3D_POSE): as given, depth turned
            // to the view, the lower foot on the floor.
            Some(given) => {
                let mut kp = given.map(|p| Vec3::new(p.x, p.y, p.z * facing));
                let lift = rig.rest[L_AN].y - kp[L_AN].y.min(kp[R_AN].y);
                for p in kp.iter_mut() {
                    p.y += lift;
                }
                Some((kp, 0.0, 1.0))
            }
            None => tracked(&players, slot).and_then(|j| {
                st.lift.update(
                    &j,
                    field.size,
                    &rig.rest,
                    size_hint(&players, slot),
                    facing,
                    dt,
                )
            }),
        };
        let shown = posed.is_some();
        if let Ok(mut v) = vis.get_mut(root) {
            v.set_if_neq(if shown {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            });
        }
        let Some((kp, x, size)) = posed else {
            w.avatars.joints_out[slot] = None;
            continue;
        };
        let root_tf = Transform {
            translation: place.pos + place.rot * Vec3::X * (x * place.follow),
            rotation: place.rot,
            scale: Vec3::splat(place.scale * size),
        };
        if let Ok(mut t) = tfs.get_mut(root) {
            *t = root_tf;
        }
        // (avatar2: test poses; the next designs' proportions and feet.)
        let kp = super::avatar2::conform(slot, &rig.rest, kp, facing);
        // Seated (a sled): the legs forward, maybe the hands on the sides.
        let sit = cfg.flags & op::AV3F_SIT != 0;
        let mut kp = if sit {
            super::avatar2::seat(&rig.rest, &kp, facing, cfg.flags & op::AV3F_SIT_HOLD != 0)
        } else {
            kp
        };
        // Pinned limbs and the body's shape (avatar2/limbs.rs): the game's
        // points are in the world; the solve is in the body's frame.
        let shapes = {
            use super::avatar2::limbs::{HandShape, Pins};
            let to_world = root_tf.compute_matrix();
            let to_model = to_world.inverse();
            let palm = |kp: &[Vec3; KP], el: usize, wr: usize| {
                kp[wr]
                    + (kp[wr] - kp[el]).normalize_or_zero()
                        * rig.rest[el].distance(rig.rest[wr])
                        * op::HAND_OF_FOREARM
            };
            let toe = |kp: &[Vec3; KP], an: usize| kp[an] + Vec3::new(0.0, -0.045, facing * 0.09);
            let free = [
                palm(&kp, L_EL, L_WR),
                palm(&kp, R_EL, R_WR),
                toe(&kp, L_AN),
                toe(&kp, R_AN),
            ]
            .map(|p| to_world.transform_point3(p));
            let mut pins: Pins = [None; 4];
            let mut shapes = [HandShape::default(); 2];
            let limbs = &mut w.avatars.limbs[slot];
            for k in 0..4 {
                if let Some((t, n, wt)) = limbs[k].step(dt, free[k]) {
                    pins[k] = Some((
                        to_model.transform_point3(t),
                        to_model.transform_vector3(n).normalize_or_zero(),
                        wt,
                    ));
                }
                if k < 2 {
                    shapes[k] = HandShape {
                        press: pins[k]
                            .map_or(Vec3::ZERO, |p| if p.2 > 0.5 { p.1 } else { Vec3::ZERO }),
                        curl: limbs[k].curl,
                        pinch: limbs[k].pinch,
                    };
                }
            }
            let body = &mut w.avatars.body[slot];
            body.step(dt);
            // The weight over the foot that moved last (op::AVATAR3D_BODY's shift).
            let hc = (kp[L_HIP] + kp[R_HIP]) * 0.5;
            let last = [2usize, 3]
                .into_iter()
                .filter(|&k| pins[k].is_some())
                .min_by(|&a, &b| limbs[a].since().total_cmp(&limbs[b].since()));
            let over_goal = last.map_or(0.0, |k| {
                ((pins[k].unwrap().0.x - hc.x) * 0.4 * body.shift).clamp(-0.12, 0.12)
            });
            body.over += (over_goal - body.over) * (1.0 - (-dt / 0.25).exp());
            if pins.iter().any(Option::is_some) || body.active() {
                super::avatar2::limbs::solve(&mut kp, &rig.rest, &pins, body, facing);
            }
            shapes
        };
        let b = pose_bones(&rig.rest_bones, &rig.rest, &kp);
        let feet = super::avatar2::extra_bones(&kp, sit.then_some(facing));
        let hands =
            super::avatar2::limbs::hand_bones(&kp, &rig.rest, [b[L_FORE].1, b[R_FORE].1], shapes);
        let extras = [feet[0], feet[1], hands[0], hands[1], hands[2], hands[3]];
        for (i, &e) in st.joints.iter().enumerate() {
            if let Ok(mut t) = tfs.get_mut(e) {
                let (p, q) = b.get(i).copied().unwrap_or(extras[(i - NB).min(5)]);
                t.translation = p;
                t.rotation = q;
            }
        }
        let frames = joint_frames(&kp, &b);
        // The face: its life this frame, from the game's mood or the body.
        let hips2d = match w.avatars.pose[slot] {
            Some(_) => None,
            None => tracked(&players, slot).and_then(|j| {
                let (hip, sh) = ((j[L_HIP]? + j[R_HIP]?) * 0.5, (j[L_SH]? + j[R_SH]?) * 0.5);
                Some(Vec2::new(hip.y, sh.distance(hip).max(8.0)))
            }),
        };
        let mut body = super::avatar2::life::Body::default();
        if let (Some((was, hips_was)), true) = (st.body_was, dt > 1e-4) {
            let moved: f32 = [L_WR, R_WR, L_AN, R_AN]
                .iter()
                .map(|&i| kp[i].distance(was[i]))
                .sum();
            body.speed = moved / 4.0 / dt;
            if let (Some(h), Some(hw)) = (hips2d, hips_was) {
                body.rise = (h.x - hw.x) / dt / h.y;
            }
        }
        let head = head_centre(&kp);
        body.arms_up = kp[L_WR].y > head.y && kp[R_WR].y > head.y;
        st.body_was = Some((kp, hips2d));
        let life = st.face.get_or_insert_with(|| {
            let mut l = super::avatar2::life::FaceLife::new(
                seed.unwrap_or(0) ^ (slot as u32 + 1).wrapping_mul(0x9e37_79b9),
            );
            l.idle = super::avatar2::face_still();
            l
        });
        let out = life.step(dt, mood, &body);
        if let (Some((m, _)), Some(key)) = (&st.materials, st.key) {
            let hair = Vec3::new(
                key.colors[2][0] as f32,
                key.colors[2][1] as f32,
                key.colors[2][2] as f32,
            ) / 255.0;
            let fu = FaceUniform::new(&out, hair, super::avatar2::feminine(key.dress.body));
            // (Compared first: only a change re-uploads the material.)
            if mats.get(m).is_some_and(|x| x.extension.face != fu) {
                if let Some(x) = mats.get_mut(m) {
                    x.extension.face = fu;
                }
            }
        }
        w.avatars.joints_out[slot] = Some(frames.map(|f| root_tf * f));
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_body(
    commands: &mut Commands,
    st: &mut SlotState,
    baked: Baked,
    parent: Option<Entity>,
    meshes: &mut Assets<Mesh>,
    binds: &mut Assets<SkinnedMeshInverseBindposes>,
    mats: &mut Assets<AvatarMat>,
    outlines: &mut Assets<OutlineMat>,
    contacts: &mut Assets<ContactMat>,
) {
    let mesh = meshes.add(baked.mesh);
    let root = commands
        .spawn((Transform::default(), Visibility::Hidden, super::Node3d))
        .id();
    if let Some(p) = parent {
        commands.entity(p).add_child(root);
    }
    let heads = super::avatar2::joint_heads(&baked.rest_bones, &baked.rest);
    let joints: Vec<Entity> = heads
        .iter()
        .map(|a| {
            commands
                .spawn((Transform::from_translation(*a), Visibility::Inherited))
                .set_parent(root)
                .id()
        })
        .collect();
    let inverse = binds.add(SkinnedMeshInverseBindposes::from(
        heads
            .iter()
            .map(|a| Mat4::from_translation(-*a))
            .collect::<Vec<_>>(),
    ));
    let skin = SkinnedMesh {
        inverse_bindposes: inverse,
        joints: joints.clone(),
    };
    let m = mats.add(AvatarMat {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.42,
            reflectance: 0.5,
            alpha_mode: AlphaMode::Blend,
            ..default()
        },
        extension: RimExt {
            rim: LinearRgba::WHITE,
            params: Vec4::new(2.5, 1.0, 0.6, 0.0),
            face: FaceUniform::default(),
        },
    });
    let o = outlines.add(OutlineMat {
        p: OutlineParams {
            color: LinearRgba::BLACK,
            misc: Vec4::ZERO,
        },
    });
    let body = commands
        .spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(m.clone()),
            skin.clone(),
            NotShadowCaster,
            NoFrustumCulling,
            Transform::default(),
            Visibility::Inherited,
        ))
        .set_parent(root)
        .id();
    let hull = commands
        .spawn((
            Mesh3d(mesh),
            MeshMaterial3d(o.clone()),
            skin,
            NotShadowReceiver,
            NoFrustumCulling,
            Transform::default(),
            Visibility::Inherited,
        ))
        .set_parent(root)
        .id();
    let contact = commands
        .spawn((
            Mesh3d(meshes.add(Plane3d::default().mesh().size(0.9, 0.6))),
            MeshMaterial3d(contacts.add(ContactMat {
                color: LinearRgba::new(0.0, 0.0, 0.02, 0.55),
            })),
            Transform::from_xyz(0.0, 0.01, 0.0),
            NotShadowCaster,
            NotShadowReceiver,
            Visibility::Inherited,
        ))
        .set_parent(root)
        .id();
    st.root = Some(root);
    st.body = Some(body);
    st.hull = Some(hull);
    st.contact = Some(contact);
    st.joints = joints;
    st.rig = Some(Rig {
        rest_bones: baked.rest_bones,
        rest: baked.rest,
    });
    st.materials = Some((m, o));
}

pub fn debug_bodies(
    time: Res<Time>,
    w: Res<World3d>,
    q: Query<(
        &ViewVisibility,
        &InheritedVisibility,
        &GlobalTransform,
        Option<&Mesh3d>,
    )>,
    meshes: Res<Assets<Mesh>>,
    cams: Query<(
        Entity,
        &Camera,
        &bevy::render::view::VisibleEntities,
        Option<&bevy::render::view::RenderLayers>,
    )>,
) {
    if std::env::var("DAD_DEBUG3D").is_err() || (time.elapsed_secs() % 1.0) > time.delta_secs() {
        return;
    }
    info!(
        "scene3d debug: on {} camera cfg {} main {:?} target {:?} size {}",
        w.on, w.camera.pos, w.main_camera, w.target, w.target_size
    );
    for (e, c, v, l) in &cams {
        if let Ok((_, _, g, _)) = q.get(e) {
            info!("camera {e} at {} target {:?}", g.translation(), c.target);
        }
        let list = v.get::<With<Mesh3d>>();
        let body = w.avatars.slots[0].body;
        info!(
            "camera {e} order {} active {} layers {:?}: {} visible meshes, body in: {}",
            c.order,
            c.is_active,
            l,
            list.len(),
            body.is_some_and(|b| list.contains(&b))
        );
    }
    for s in &w.avatars.slots {
        for e in [s.root, s.body, s.hull, s.contact].into_iter().flatten() {
            if let Ok((v, i, g, m)) = q.get(e) {
                info!(
                    "avatar debug {e}: view {} inherited {} at {} mesh {:?}",
                    v.get(),
                    i.get(),
                    g.translation(),
                    m.map(|m| meshes.get(&m.0).map(|x| x.count_vertices()))
                );
            }
        }
    }
}

/// Nodes that follow a joint (ATTACH3D).
fn attach(w: Res<World3d>, mut tfs: Query<&mut Transform>) {
    for &(e, slot, joint, offset, flags) in w.attach.values() {
        let Some(frames) = w.avatars.joints_out[slot].or(w.cards.joints_out[slot]) else {
            continue;
        };
        let mut f = frames[joint];
        // The hand: the palm's centre, on along the forearm from the wrist.
        let wrists = [
            op::JOINT_LEFT_WRIST as usize,
            op::JOINT_RIGHT_WRIST as usize,
        ];
        if flags & op::ATTACHF_HAND != 0 && wrists.contains(&joint) {
            let elbow = frames[joint - 2].translation;
            f.translation += (f.translation - elbow) * op::HAND_OF_FOREARM;
        }
        if let Ok(mut t) = tfs.get_mut(e) {
            if flags & op::ATTACHF_ROTATE != 0 {
                t.translation = f.translation + f.rotation * (offset * f.scale);
                t.rotation = f.rotation;
            } else {
                t.translation = f.translation + offset * f.scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::render::mesh::VertexAttributeValues;

    /// AVATAR3D_MOOD from the SDK's own writer to the engine's state: one
    /// slot, every slot, and unknown moods or bad blends made safe; an
    /// older game never sends it and stays on auto.
    #[test]
    fn avatar_mood_round_trips_from_the_sdk() {
        use dadtainment_sdk::scene3d::Mood;
        let mut input = dadtainment_sdk::protocol::Writer::default();
        dadtainment_sdk::protocol::Input {
            flags: dadtainment_sdk::protocol::FLAG_3D | dadtainment_sdk::protocol::FLAG_AVATAR_MOOD,
            ..Default::default()
        }
        .encode(&mut input);
        let mut ctx = dadtainment_sdk::Ctx::new();
        assert!(ctx.begin_frame(&input.buf));
        assert!(ctx.avatar_mood_available());
        let mut w = World3d::default();
        let mut images = Assets::<Image>::default();
        assert!(w.avatars.mood.iter().all(|m| m.0 == op::MOOD_AUTO));
        ctx.avatar_mood(1, Mood::Joy, 0.5);
        ctx.avatar_mood(3, Mood::Effort, 99.0);
        let mut r = Reader::new(ctx.commands());
        while !r.done() {
            let code = r.u8();
            apply_op(code, &mut r, &mut w, &mut images);
        }
        assert_eq!(
            w.avatars.mood,
            [
                (op::MOOD_AUTO, 0.0),
                (op::MOOD_JOY, 0.5),
                (op::MOOD_AUTO, 0.0),
                (op::MOOD_EFFORT, 10.0)
            ]
        );
        // Every slot; an unknown mood and a NaN blend from a hand-made buffer.
        ctx.avatar_mood_all(Mood::Surprise, 0.2);
        let mut bytes = ctx.commands().to_vec();
        let mut bad = dadtainment_sdk::protocol::Writer::default();
        bad.u8(op::AVATAR3D_MOOD).u8(2).u8(77).f32(f32::NAN);
        bytes.extend(bad.buf);
        let mut r = Reader::new(&bytes);
        while !r.done() {
            let code = r.u8();
            apply_op(code, &mut r, &mut w, &mut images);
        }
        assert_eq!(w.avatars.mood[0], (op::MOOD_SURPRISE, 0.2));
        assert_eq!(w.avatars.mood[2], (op::MOOD_AUTO, 0.3));
        for m in Mood::ALL {
            assert!(m.to_wire() <= op::MOOD_LAST);
        }
    }

    /// The Cartoon's head carries the face's canvas (its front only) and
    /// the nose skips the rim; the shader's uniform rounds settled values.
    #[test]
    fn the_cartoon_head_is_a_face_canvas() {
        let palette = Palette {
            player: Vec3::new(0.9, 0.1, 0.1),
            skin: Vec3::splat(0.6),
            hair: Vec3::splat(0.1),
        };
        for view in [op::AV3_FRONT, op::AV3_BEHIND] {
            let baked = bake(op::AV3_PLAIN, view, 0, &palette, Dress::default(), 0);
            let Some(VertexAttributeValues::Float32x2(uv)) =
                baked.mesh.attribute(Mesh::ATTRIBUTE_UV_0)
            else {
                panic!()
            };
            let Some(VertexAttributeValues::Float32x2(face)) =
                baked.mesh.attribute(Mesh::ATTRIBUTE_UV_1)
            else {
                panic!()
            };
            let canvas: Vec<[f32; 2]> = uv
                .iter()
                .zip(face)
                .filter(|(u, _)| u[1] == super::super::avatar2::kit::CANVAS)
                .map(|(_, f)| *f)
                .collect();
            let nose = uv
                .iter()
                .filter(|u| u[1] == super::super::avatar2::kit::NO_RIM)
                .count();
            assert!(canvas.len() > 100 && nose > 20, "{} {nose}", canvas.len());
            // The front of the head, where the eyes and mouth are drawn.
            // (The poles, under the hair and the chin, have any yaw.)
            assert!(canvas.iter().all(|f| f[0].abs() < 1.9));
            assert!(
                canvas
                    .iter()
                    .any(|f| f[0].abs() < 0.2 && (f[1] + 0.44).abs() < 0.15),
                "the mouth's place"
            );
        }
        let o = super::super::avatar2::life::FaceOut {
            gaze: Vec2::new(0.1, 0.0),
            blink: 0.3333,
            expr: super::super::avatar2::life::Expr::of(op::MOOD_JOY),
        };
        let a = FaceUniform::new(&o, Vec3::new(0.9, 0.8, 0.5), false);
        assert_eq!(a, FaceUniform::new(&o, Vec3::new(0.9, 0.8, 0.5), false));
        assert!((a.eyes.z * 512.0).fract() == 0.0);
        // Blond hair still gives brows that read.
        assert!(a.tone.truncate().max_element() < 0.2);
    }

    #[test]
    fn a_player_bakes_on_joining_and_once_set_never_from_drifting_readings() {
        use crate::pose::looks::{Look, PlayerLooks, Proportions, Traits};
        let look = |seed: u32, skin: f32| Look {
            shirt: Color::WHITE,
            trousers: Color::BLACK,
            skin: Color::srgb(skin, 0.4, 0.35),
            hair: Color::srgb(0.1, 0.05, 0.03),
            traits: Traits::default(),
            proportions: Proportions::default(),
            seed,
            version: 0,
        };
        type Shown = Option<([[u8; 3]; 3], Option<u32>)>;
        fn frame(
            looks: &mut PlayerLooks,
            shown: &mut Shown,
            bakes: &mut Vec<(f32, u32)>,
            l: Look,
            t: f32,
        ) {
            let mut slots = [None; MAX_PLAYERS];
            slots[1] = Some(l);
            looks.set(slots, [true; MAX_PLAYERS], [None; MAX_PLAYERS], t);
            let l = looks.drawn(1).unwrap();
            let live = [
                [0, 0, 255],
                srgb_u8(v3_lin(l.skin)),
                srgb_u8(v3_lin(l.hair)),
            ];
            let want = bake_colors(*shown, live, Some(l.seed), looks.locked(1));
            if *shown != Some((want, Some(l.seed))) {
                *shown = Some((want, Some(l.seed)));
                bakes.push((t, l.seed));
            }
        }
        let mut looks = PlayerLooks::default();
        let (mut shown, mut bakes): (Shown, Vec<(f32, u32)>) = (None, Vec::new());
        // Blue at the edge of the picture: a reading that never settles,
        // for five minutes.
        let mut t = 0.0f32;
        while t < 300.0 {
            frame(
                &mut looks,
                &mut shown,
                &mut bakes,
                look(7, 0.45 + 0.15 * (t * 2.1).sin()),
                t,
            );
            t += 1.0 / 30.0;
        }
        assert!(
            bakes.len() <= 2 && bakes.iter().all(|b| b.0 < 6.5),
            "{bakes:?}"
        );
        // Someone else takes the seat: their own avatar.
        frame(&mut looks, &mut shown, &mut bakes, look(8, 0.8), 301.0);
        assert_eq!(bakes.last().map(|b| b.1), Some(8));
    }

    #[test]
    fn bakes_a_closed_skinned_body_for_every_style() {
        let palette = Palette::new(Vec3::new(1.0, 0.1, 0.1), Vec3::splat(0.6), Vec3::splat(0.1));
        for style in [
            op::AV3_PLAIN,
            op::AV3_EXPLORER,
            op::AV3_FLYER,
            op::AV3_BOXER,
            op::AV3_PAINTER,
        ] {
            let b = bake(style, op::AV3_BEHIND, 1, &palette, Dress::default(), 0);
            let n = b.mesh.count_vertices();
            let tris = b.mesh.indices().map_or(0, |i| i.len() / 3);
            assert!(
                n > 2000 && tris > 4000,
                "style {style}: {n} vertices, {tris} triangles"
            );
            assert!(tris < 60_000, "style {style}: {tris} triangles");
        }
    }

    #[test]
    fn the_styles_keep_their_own_gear_and_the_build_scales() {
        // A broad build with long hair bakes in budget, front and back.
        let dress = Dress {
            long_hair: true,
            build: [110, 95, 105],
            body: 0,
        };
        let palette = Palette::new(Vec3::new(0.1, 0.3, 1.0), Vec3::splat(0.6), Vec3::splat(0.1));
        for view in [op::AV3_BEHIND, op::AV3_FRONT] {
            let b = bake(op::AV3_PLAIN, view, 0, &palette, dress, 0);
            let tris = b.mesh_tris();
            assert!(tris > 3000 && tris < 12_000, "{tris} triangles");
        }
        // Every game's gear adds to the plain body: the hiker's pack, the
        // flyer's wings, the boxer's gloves, the painter's cap and bucket.
        let tris =
            |style: u8| bake(style, op::AV3_BEHIND, 0, &palette, Dress::default(), 0).mesh_tris();
        let plain = tris(op::AV3_PLAIN);
        for style in [
            op::AV3_EXPLORER,
            op::AV3_FLYER,
            op::AV3_BOXER,
            op::AV3_PAINTER,
        ] {
            assert!(tris(style) != plain, "style {style}: no gear");
        }
        // The build scales (1 typical).
        let wide = Dress {
            build: [120, 100, 100],
            ..Default::default()
        };
        assert!((wide.scales().x - 1.2).abs() < 1e-5 && Dress::default().scales() == Vec3::ONE);
    }

    #[test]
    fn rest_pose_lifts_to_rest_and_posing_is_identity_at_rest() {
        let rest = rest_pose(0.42);
        // The rest keypoints as a camera would see them (px, 300 px torso).
        let px = 300.0 / 0.5;
        let joints = rest.map(|p| Some(Vec2::new(p.x, p.y) * px));
        let mut lift = Lift::default();
        let (kp, _, _) = lift
            .update(
                &joints,
                Vec2::new(1920.0, 1080.0),
                &rest,
                1.0,
                -1.0,
                1.0 / 30.0,
            )
            .unwrap();
        for (a, b) in kp.iter().zip(rest.iter()) {
            assert!(a.distance(*b) < 0.02, "{a} vs {b}");
        }
        let rb = bones(&rest);
        for (p, q) in pose_bones(&rb, &rest, &rest) {
            assert!(q.angle_between(Quat::IDENTITY) < 1e-3, "{p} {q}");
        }
    }

    /// A 1 m child near the bottom of the camera's picture at several
    /// distances (their torso 0.3 m; the picture 1080 units high showing
    /// `view` metres of the room, its bottom edge at `bottom` m above the
    /// floor): whatever the camera cuts off, the lifted body stands whole,
    /// feet on the floor, a full body tall, arms up as seen.
    #[test]
    fn a_small_child_cut_off_at_the_bottom_still_stands_whole() {
        let rest = rest_pose(0.42);
        let child = 1.0 / 1.75;
        // From far (whole, the floor in view) to close (the hips and legs
        // below the picture).
        for (view, bottom) in [(3.4, -0.6), (2.4, 0.15), (1.8, 0.35), (1.4, 0.6)] {
            let px = 1080.0 / view;
            // Arms thrown up (a launch), the rest standing.
            let mut body = rest.map(|p| p * child);
            for (sh, el, wr) in [(L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)] {
                let s = body[sh].x.signum();
                body[el] = body[sh] + Vec3::new(0.06 * s, 0.17, 0.0);
                body[wr] = body[el] + Vec3::new(0.02 * s, 0.15, 0.0);
            }
            let joints = body.map(|p| {
                let y = (p.y - bottom) * px - 540.0;
                (y > -540.0).then_some(Vec2::new(p.x * px, y))
            });
            let mut lift = Lift::default();
            let mut out = None;
            for _ in 0..30 {
                out = lift.update(
                    &joints,
                    Vec2::new(1920.0, 1080.0),
                    &rest,
                    relative_size(0.6),
                    -1.0,
                    1.0 / 30.0,
                );
            }
            let (kp, _, size) = out.unwrap_or_else(|| panic!("view {view}: no body"));
            let feet = kp[L_AN].y.min(kp[R_AN].y);
            assert!(
                (feet - rest[L_AN].y).abs() < 0.02,
                "view {view}: feet at {feet}"
            );
            // A whole body's height (head over hips over feet).
            assert!(
                kp[NOSE].y > 1.4 && kp[L_HIP].y > 0.7 && kp[L_HIP].y < 1.1,
                "view {view}: nose {} hip {}",
                kp[NOSE].y,
                kp[L_HIP].y
            );
            // The raised hands over the head.
            assert!(
                kp[L_WR].y > kp[NOSE].y && kp[R_WR].y > kp[NOSE].y,
                "view {view}"
            );
            assert!(size >= SIZE_MIN, "{size}");
        }
    }

    #[test]
    fn a_child_beside_a_grown_up_is_only_a_little_smaller() {
        assert_eq!(relative_size(1.0), 1.0);
        assert_eq!(relative_size(0.6), SIZE_MIN);
        assert_eq!(relative_size(0.3), SIZE_MIN);
        assert!(relative_size(0.8) > SIZE_MIN && relative_size(0.8) < 1.0);
    }

    #[test]
    fn jitter_is_smoothed_and_reaching_forward_has_depth() {
        let rest = rest_pose(0.42);
        let px = 600.0;
        let mut lift = Lift::default();
        let base = rest.map(|p| Vec2::new(p.x, p.y) * px);
        let mut wrist_x = Vec::new();
        for f in 0..60 {
            let mut j = base.map(Some);
            // 3 px of tracker jitter on the wrist.
            let jitter = if f % 2 == 0 { 3.0 } else { -3.0 };
            j[L_WR] = Some(base[L_WR] + Vec2::new(jitter, 0.0));
            let (kp, _, _) = lift
                .update(&j, Vec2::new(1920.0, 1080.0), &rest, 1.0, -1.0, 1.0 / 30.0)
                .unwrap();
            wrist_x.push(kp[L_WR].x);
        }
        let swing = wrist_x[40..]
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max);
        // ±3 px is ±5 mm here (10 mm frame to frame, a worst case: the
        // tracker's own filter comes first); smoothed to well under half.
        assert!(swing < 0.004, "{swing}");
        // The forearm pointing at the camera (no 2D length): full depth, away from the viewer when seen from behind.
        let mut j = base.map(Some);
        j[L_WR] = j[L_EL];
        let mut lift = Lift::default();
        let (kp, _, _) = lift
            .update(&j, Vec2::new(1920.0, 1080.0), &rest, 1.0, -1.0, 1.0 / 30.0)
            .unwrap();
        assert!(kp[L_WR].z < -0.2, "{}", kp[L_WR]);
    }

    /// Test poses (screen metres, the player's left on screen left).
    pub(super) fn test_pose(name: &str) -> [Vec2; KP] {
        let mut p = [Vec2::ZERO; KP];
        let both = |p: &mut [Vec2; KP], l: usize, r: usize, v: Vec2| {
            p[l] = Vec2::new(-v.x, v.y);
            p[r] = v;
        };
        p[NOSE] = Vec2::new(0.0, 1.6);
        both(&mut p, L_EAR, R_EAR, Vec2::new(0.075, 1.62));
        both(&mut p, L_SH, R_SH, Vec2::new(0.19, 1.43));
        both(&mut p, L_HIP, R_HIP, Vec2::new(0.11, 0.93));
        both(&mut p, L_KN, R_KN, Vec2::new(0.12, 0.5));
        both(&mut p, L_AN, R_AN, Vec2::new(0.12, 0.08));
        let (el, wr) = match name {
            "hips" => (Vec2::new(0.4, 1.2), Vec2::new(0.19, 0.98)),
            "overhead" => (Vec2::new(0.3, 1.68), Vec2::new(0.16, 1.93)),
            "tpose" => (Vec2::new(0.48, 1.43), Vec2::new(0.74, 1.43)),
            "guard" => (Vec2::new(0.3, 1.2), Vec2::new(0.17, 1.45)),
            _ => (Vec2::new(0.24, 1.16), Vec2::new(0.27, 0.9)),
        };
        both(&mut p, L_EL, R_EL, el);
        both(&mut p, L_WR, R_WR, wr);
        match name {
            "crossed" => {
                both(&mut p, L_EL, R_EL, Vec2::new(0.2, 1.22));
                p[L_WR] = Vec2::new(0.06, 1.24);
                p[R_WR] = Vec2::new(-0.06, 1.28);
            }
            "knee" => {
                p[R_KN] = Vec2::new(0.14, 0.82);
                p[R_AN] = Vec2::new(0.16, 0.45);
            }
            "kick" => {
                p[R_KN] = Vec2::new(0.42, 0.7);
                p[R_AN] = Vec2::new(0.7, 0.47);
            }
            // One arm swept from hanging, out to the side, to overhead
            // (sweep0..6), and reaching at the camera (sweepfwd).
            "sweepfwd" => {
                p[R_EL] = p[R_SH] + Vec2::new(0.02, -0.06);
                p[R_WR] = p[R_EL] + Vec2::new(0.0, -0.04);
            }
            _ if name.starts_with("sweep") => {
                let a: f32 = [0.12, 0.6, 1.1, 1.57, 2.1, 2.6, 3.0]
                    [name[5..].parse::<usize>().unwrap_or(0).min(6)];
                let d = Vec2::new(a.sin(), -a.cos());
                p[R_EL] = p[R_SH] + d * 0.29;
                p[R_WR] = p[R_EL] + d * 0.26;
            }
            _ => {}
        }
        p
    }

    /// The skin's joint matrices for a lifted pose, as update_avatars
    /// poses the body (conformed; the ten bones and the feet).
    fn skin_mats(baked: &Baked, kp: [Vec3; KP], facing: f32) -> Vec<Mat4> {
        let kp = super::super::avatar2::conform(0, &baked.rest, kp, facing);
        let b = pose_bones(&baked.rest_bones, &baked.rest, &kp);
        let heads = super::super::avatar2::joint_heads(&baked.rest_bones, &baked.rest);
        let feet = super::super::avatar2::extra_bones(&kp, None);
        (0..heads.len())
            .map(|i| {
                let (p, q) = b.get(i).copied().unwrap_or_else(|| {
                    feet.get(i - NB)
                        .copied()
                        .unwrap_or((heads[i], Quat::IDENTITY))
                });
                Mat4::from_rotation_translation(q, p) * Mat4::from_translation(-heads[i])
            })
            .collect()
    }

    /// Skinned positions of a bake in a pose (as the GPU skins them).
    fn skin_in_pose(baked: &Baked, pose: &str, facing: f32) -> Vec<Vec3> {
        let joints = test_pose(pose).map(|v| Some(v * 600.0));
        let mut lift = Lift::default();
        let mut kp = baked.rest;
        for _ in 0..90 {
            kp = lift
                .update(
                    &joints,
                    Vec2::new(1920.0, 1080.0),
                    &baked.rest,
                    1.0,
                    facing,
                    1.0 / 30.0,
                )
                .unwrap()
                .0;
        }
        let mats = skin_mats(baked, kp, facing);
        let (
            Some(VertexAttributeValues::Float32x3(pos)),
            Some(VertexAttributeValues::Uint16x4(ji)),
            Some(VertexAttributeValues::Float32x4(jw)),
        ) = (
            baked.mesh.attribute(Mesh::ATTRIBUTE_POSITION),
            baked.mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX),
            baked.mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT),
        )
        else {
            panic!("skinned mesh attributes")
        };
        (0..pos.len())
            .map(|v| {
                let m = (0..4).fold(Mat4::ZERO, |m, s| m + mats[ji[v][s] as usize] * jw[v][s]);
                m.transform_point3(Vec3::from(pos[v]))
            })
            .collect()
    }

    #[test]
    fn trunk_and_hips_stay_still_while_an_arm_sweeps() {
        // The trunk below the armpit, the back and the hips must not move
        // at all as one arm swings (the arm's skin once dragged them out).
        let palette = Palette::new(Vec3::new(1.0, 0.1, 0.1), Vec3::splat(0.6), Vec3::splat(0.1));
        for style in [
            op::AV3_PLAIN,
            op::AV3_EXPLORER,
            op::AV3_BOXER,
            op::AV3_PAINTER,
        ] {
            let baked = bake(style, op::AV3_FRONT, 1, &palette, Dress::default(), 0);
            let Some(VertexAttributeValues::Float32x3(rest)) =
                baked.mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!()
            };
            // (The trunk inside the shoulders' joints: the sleeves and arms
            // start at the shoulder balls.)
            let still: Vec<usize> = (0..rest.len())
                .filter(|&i| rest[i][1] > 0.9 && rest[i][1] < 1.15 && rest[i][0].abs() < 0.1)
                .collect();
            assert!(still.len() > 40, "{} trunk vertices", still.len());
            let base = skin_in_pose(&baked, "sweep0", 1.0);
            for pose in [
                "sweep1", "sweep2", "sweep3", "sweep4", "sweep5", "sweep6", "sweepfwd", "hips",
            ] {
                let now = skin_in_pose(&baked, pose, 1.0);
                let moved = still
                    .iter()
                    .map(|&i| now[i].distance(base[i]))
                    .fold(0.0, f32::max);
                assert!(
                    moved < 0.002,
                    "style {style}, {pose}: the trunk moved {moved} m"
                );
            }
        }
    }

    /// Contact sheets of the skinned bodies in test poses (CPU skinning as
    /// the GPU does it, a plain z-buffer): `DAD_AVATAR_SHEETS=<dir> cargo
    /// test --lib avatar_pose_sheets -- --ignored` writes one PPM per style.
    #[test]
    #[ignore]
    fn avatar_pose_sheets() {
        let Ok(dir) = std::env::var("DAD_AVATAR_SHEETS") else {
            return;
        };
        const POSES: [&str; 8] = [
            "down", "hips", "overhead", "crossed", "tpose", "guard", "knee", "kick",
        ];
        const SWEEP: [&str; 8] = [
            "sweep0", "sweep1", "sweep2", "sweep3", "sweep4", "sweep5", "sweep6", "sweepfwd",
        ];
        let (cw, ch) = (300usize, 470usize);
        let looks: [(&str, u8, u8, Dress); 10] = [
            ("plain", op::AV3_PLAIN, op::AV3_FRONT, Dress::default()),
            (
                "sweep_plain",
                op::AV3_PLAIN,
                op::AV3_FRONT,
                Dress::default(),
            ),
            (
                "sweep_behind",
                op::AV3_PLAIN,
                op::AV3_BEHIND,
                Dress::default(),
            ),
            (
                "plain_behind",
                op::AV3_PLAIN,
                op::AV3_BEHIND,
                Dress::default(),
            ),
            ("hiker", op::AV3_EXPLORER, op::AV3_FRONT, Dress::default()),
            ("flyer", op::AV3_FLYER, op::AV3_FRONT, Dress::default()),
            ("boxer", op::AV3_BOXER, op::AV3_FRONT, Dress::default()),
            ("painter", op::AV3_PAINTER, op::AV3_FRONT, Dress::default()),
            (
                "broad_long_hair",
                op::AV3_PLAIN,
                op::AV3_FRONT,
                Dress {
                    long_hair: true,
                    build: [115, 110, 110],
                    body: 0,
                },
            ),
            (
                "feminine",
                op::AV3_PLAIN,
                op::AV3_FRONT,
                Dress {
                    body: 2,
                    ..Default::default()
                },
            ),
        ];
        for (name, style, view, dress) in looks {
            let palette = Palette::new(
                Vec3::new(0.9, 0.12, 0.1),
                Vec3::new(0.62, 0.42, 0.3),
                Vec3::splat(0.05),
            );
            let baked = bake(style, view, 1, &palette, dress, 0);
            let facing = if view == op::AV3_FRONT { 1.0 } else { -1.0 };
            let pos = match baked.mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
                Some(VertexAttributeValues::Float32x3(v)) => v.clone(),
                _ => panic!(),
            };
            let nrm = match baked.mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
                Some(VertexAttributeValues::Float32x3(v)) => v.clone(),
                _ => panic!(),
            };
            let col = match baked.mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
                Some(VertexAttributeValues::Float32x4(v)) => v.clone(),
                _ => panic!(),
            };
            let ji = match baked.mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX) {
                Some(VertexAttributeValues::Uint16x4(v)) => v.clone(),
                _ => panic!(),
            };
            let jw = match baked.mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT) {
                Some(VertexAttributeValues::Float32x4(v)) => v.clone(),
                _ => panic!(),
            };
            let ind: Vec<u32> = baked
                .mesh
                .indices()
                .unwrap()
                .iter()
                .map(|i| i as u32)
                .collect();
            eprintln!(
                "{name}: {} vertices, {} triangles",
                pos.len(),
                ind.len() / 3
            );
            let (w, h) = (cw * POSES.len(), ch);
            let mut img = vec![[28u8, 26, 40]; w * h];
            let mut zb = vec![f32::MIN; w * h];
            let poses = if name.starts_with("sweep") {
                SWEEP
            } else {
                POSES
            };
            for (k, pose) in poses.iter().enumerate() {
                let px = 600.0;
                let joints = test_pose(pose).map(|v| Some(v * px));
                let mut lift = Lift::default();
                let mut kp = baked.rest;
                for _ in 0..90 {
                    kp = lift
                        .update(
                            &joints,
                            Vec2::new(1920.0, 1080.0),
                            &baked.rest,
                            1.0,
                            facing,
                            1.0 / 30.0,
                        )
                        .unwrap()
                        .0;
                }
                let mats = skin_mats(&baked, kp, facing);
                let skinned: Vec<(Vec3, Vec3)> = (0..pos.len())
                    .map(|v| {
                        let mut m = Mat4::ZERO;
                        for s in 0..4 {
                            m += mats[ji[v][s] as usize] * jw[v][s];
                        }
                        (
                            m.transform_point3(Vec3::from(pos[v])),
                            m.transform_vector3(Vec3::from(nrm[v]))
                                .normalize_or(Vec3::Z),
                        )
                    })
                    .collect();
                let scale = 200.0;
                let to_px = |p: Vec3| {
                    Vec3::new(
                        (k * cw) as f32 + cw as f32 * 0.5 + p.x * scale,
                        h as f32 - 20.0 - p.y * scale,
                        p.z,
                    )
                };
                let light = Vec3::new(-0.4, 0.6, 0.7).normalize();
                for t in ind.chunks(3) {
                    let [a, bb, c] = [t[0], t[1], t[2]].map(|i| to_px(skinned[i as usize].0));
                    let area = (bb.x - a.x) * (c.y - a.y) - (bb.y - a.y) * (c.x - a.x);
                    if area.abs() < 1e-6 {
                        continue;
                    }
                    let (x0, x1) = (
                        a.x.min(bb.x).min(c.x).floor().max((k * cw) as f32) as usize,
                        a.x.max(bb.x).max(c.x).ceil().min(((k + 1) * cw - 1) as f32) as usize,
                    );
                    let (y0, y1) = (
                        a.y.min(bb.y).min(c.y).floor().max(0.0) as usize,
                        a.y.max(bb.y).max(c.y).ceil().min((h - 1) as f32) as usize,
                    );
                    for y in y0..=y1 {
                        for x in x0..=x1 {
                            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                            let w0 = ((bb.x - fx) * (c.y - fy) - (bb.y - fy) * (c.x - fx)) / area;
                            let w1 = ((c.x - fx) * (a.y - fy) - (c.y - fy) * (a.x - fx)) / area;
                            let w2 = 1.0 - w0 - w1;
                            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                                continue;
                            }
                            let z = a.z * w0 + bb.z * w1 + c.z * w2;
                            let i = y * w + x;
                            if z <= zb[i] {
                                continue;
                            }
                            zb[i] = z;
                            let [ia, ib, ic] = [t[0], t[1], t[2]].map(|i| i as usize);
                            let n = (skinned[ia].1 * w0 + skinned[ib].1 * w1 + skinned[ic].1 * w2)
                                .normalize_or(Vec3::Z);
                            let cc = Vec3::from_slice(&col[ia][..3]) * w0
                                + Vec3::from_slice(&col[ib][..3]) * w1
                                + Vec3::from_slice(&col[ic][..3]) * w2;
                            let lit = cc * (0.3 + 0.8 * n.dot(light).max(0.0))
                                + Vec3::splat(0.25 * (1.0 - n.z.abs()).powi(3));
                            let srgb = lit
                                .clamp(Vec3::ZERO, Vec3::ONE)
                                .to_array()
                                .map(|v| (v.powf(1.0 / 2.2) * 255.0) as u8);
                            img[i] = srgb;
                        }
                    }
                }
            }
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(img.iter().flatten());
            std::fs::write(format!("{dir}/{name}.ppm"), out).unwrap();
        }
    }
}

/// Left / right (pose/symmetry.rs has the tracker's stages): a pose and its
/// mirror image (x flipped, the player's left and right swapped) lift to
/// mirror-image bodies, a raised left arm as exactly as a raised right.
#[cfg(test)]
mod symmetry_tests {
    use super::*;

    fn twin(i: usize) -> usize {
        match i {
            NOSE => NOSE,
            _ if i % 2 == 1 => i + 1,
            _ => i - 1,
        }
    }

    fn bone_twin(b: usize) -> usize {
        match b {
            L_UPPER => R_UPPER,
            R_UPPER => L_UPPER,
            L_FORE => R_FORE,
            R_FORE => L_FORE,
            L_THIGH => R_THIGH,
            R_THIGH => L_THIGH,
            L_SHIN => R_SHIN,
            R_SHIN => L_SHIN,
            b => b,
        }
    }

    fn flip(v: Vec3) -> Vec3 {
        Vec3::new(-v.x, v.y, v.z)
    }

    #[test]
    fn mirrored_poses_lift_to_mirrored_bodies() {
        let rest = rest_pose(0.42);
        let rb = bones(&rest);
        let field = Vec2::new(1920.0, 1080.0);
        for name in ["down", "hips", "overhead", "tpose", "guard"] {
            let base = tests::test_pose(name);
            // One-sided: only the left arm takes the test pose, the right
            // one hangs; the body stands off centre, the left knee lifted.
            let rest2 = tests::test_pose("down");
            let mut p = base;
            p[R_EL] = rest2[R_EL];
            p[R_WR] = rest2[R_WR];
            p[L_KN] += Vec2::new(0.05, 0.2);
            p[L_AN] += Vec2::new(0.02, 0.25);
            let at = |v: Vec2, sx: f32| Vec2::new(v.x * sx + 0.3 * sx, v.y) * 500.0;
            let joints: [Option<Vec2>; KP] = std::array::from_fn(|i| Some(at(p[i], 1.0)));
            let mirrored: [Option<Vec2>; KP] = std::array::from_fn(|i| Some(at(p[twin(i)], -1.0)));
            for facing in [1.0, -1.0] {
                let (mut la, mut lb) = (Lift::default(), Lift::default());
                let mut out = None;
                for _ in 0..20 {
                    out = la
                        .update(&joints, field, &rest, 1.0, facing, 1.0 / 30.0)
                        .zip(lb.update(&mirrored, field, &rest, 1.0, facing, 1.0 / 30.0));
                }
                let ((ka, xa, _), (kb, xb, _)) = out.unwrap();
                assert!((xa + xb).abs() < 1e-5, "{name}: root {xa} vs {xb}");
                for i in 0..KP {
                    let d = ka[i].distance(flip(kb[twin(i)]));
                    assert!(
                        d < 1e-4,
                        "{name}, facing {facing}: keypoint {i} {} vs mirrored {}",
                        ka[i],
                        kb[twin(i)]
                    );
                }
                // Every bone points the mirrored way.
                let (ba, bb) = (pose_bones(&rb, &rest, &ka), pose_bones(&rb, &rest, &kb));
                for b in 0..NB {
                    let t = bone_twin(b);
                    let da = ba[b].1 * (rb[b].1 - rb[b].0).normalize();
                    let db = bb[t].1 * (rb[t].1 - rb[t].0).normalize();
                    assert!(
                        da.distance(flip(db)) < 1e-3,
                        "{name}: bone {b} {da} vs mirrored {db}"
                    );
                }
                // The raised left arm's hand lands where it was tracked, as the right would.
                let wrist = |k: &[Vec3; KP], i: usize, j: &[Option<Vec2>; KP], s: f32| {
                    let hip = (j[L_HIP].unwrap() + j[R_HIP].unwrap()) * 0.5;
                    let torso = ((j[L_SH].unwrap() + j[R_SH].unwrap()) * 0.5).distance(hip);
                    let rest_torso = ((rest[L_SH] + rest[R_SH]) * 0.5)
                        .distance((rest[L_HIP] + rest[R_HIP]) * 0.5);
                    let want = (j[i].unwrap() - hip) * rest_torso / torso;
                    (k[i].truncate() - (k[L_HIP] + k[R_HIP]).truncate() * 0.5 - want).length() * s
                };
                let (ea, eb) = (
                    wrist(&ka, L_WR, &joints, 1.0),
                    wrist(&kb, R_WR, &mirrored, 1.0),
                );
                assert!(
                    (ea - eb).abs() < 1e-4,
                    "{name}: left hand off by {ea}, mirrored right by {eb}"
                );
            }
        }
    }
}
