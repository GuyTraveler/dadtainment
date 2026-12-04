//! The avatar service: how each player is drawn, for every game.
//!
//! Games ask for avatar *types* in order of preference (game modules:
//! `Ctx::avatar_type`, and `"avatars"` in manifest.json; the older
//! `avatar_style` maps onto the 2D types). Each player gets the first type
//! the game allows (or their own pick in `AvatarPicks`, if the game allows
//! it; nothing picks now). The types:
//!
//! - 2D (avatar.rs): cartoon (Popcorn's), dancer, mannequin.
//! - 3D (here): neon_suit, comic_ink, chrome, crystal, particle_swarm,
//!   shadow_dancer. One rigged CC0 character (Quaternius "Universal Base
//!   Characters", bundled/avatar) in the player's fingerprint (pose/looks.rs:
//!   clothes, sleeves, shorts, skin, hair colour and length; the identity
//!   seed for the rest), restyled per type.
//!
//! Detail: five levels per 3D type (5 everything .. 1 flat), chosen only
//! by the governor below from the phone's thermal state; games read it
//! (`Ctx::avatar_detail`) to scale their own effects.
//!
//! Drawing: the character is skinned on the GPU by a 2D material
//! (avatar3d.wgsl) in the 2D scene's own render pass, its depth squashed
//! into the player's avatar layer: no 3D pipeline, no extra render pass,
//! and it layers with each game's art like the 2D avatars. Posing: rig.rs
//! puts every joint where the tracker saw it (hit zones line up).

mod asset;
mod rig;

use bevy::asset::load_internal_asset;
use bevy::prelude::*;
use bevy::render::mesh::MeshVertexBufferLayoutRef;
use bevy::render::render_resource::{
    AsBindGroup, Face, RenderPipelineDescriptor, ShaderRef, SpecializedMeshPipelineError,
};
use bevy::render::storage::ShaderStorageBuffer;
use bevy::render::view::NoFrustumCulling;
use bevy::sprite::{AlphaMode2d, Material2d, Material2dKey, Material2dPlugin};

use crate::avatar::{AvatarDim, AvatarFade};
use crate::pose::looks::{Legs, PlayerLooks};
use crate::pose::{MAX_PLAYERS, Players, PoseSystems};
use crate::theme::z;
use asset::{Skeleton, Vertices};
use rig::{Rig, RigState};

const SHADER: Handle<Shader> = Handle::weak_from_u128(0x2b7d_91e4_5c0a_4f3e_8a61_d2c9_7f10_3e55);
/// Joint matrices per avatar (the shader's array; the characters have 65).
const JOINTS: usize = 68;
/// World depth (pixels) to layer depth.
const SQUASH: f32 = 0.0004;
/// Positions kept per hand for its light trail (one per frame: ~0.4 s).
const TRAIL: usize = 12;

/// Avatar types (ids on the wire: protocol op::AVATAR_TYPE).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum AvatarType {
    Cartoon = 0,
    Dancer = 1,
    Mannequin = 2,
    NeonSuit = 3,
    ComicInk = 4,
    Chrome = 5,
    Crystal = 6,
    ParticleSwarm = 7,
    ShadowDancer = 8,
    /// Soft vinyl in the outfit's own colours.
    Toy = 9,
}

impl AvatarType {
    pub const ALL: [AvatarType; 10] = [
        AvatarType::Cartoon,
        AvatarType::Dancer,
        AvatarType::Mannequin,
        AvatarType::NeonSuit,
        AvatarType::ComicInk,
        AvatarType::Chrome,
        AvatarType::Crystal,
        AvatarType::ParticleSwarm,
        AvatarType::ShadowDancer,
        AvatarType::Toy,
    ];

    pub fn from_id(id: u8) -> Option<AvatarType> {
        AvatarType::ALL.get(id as usize).copied()
    }

    pub fn from_name(name: &str) -> Option<AvatarType> {
        AvatarType::ALL.into_iter().find(|t| t.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            AvatarType::Cartoon => "cartoon",
            AvatarType::Dancer => "dancer",
            AvatarType::Mannequin => "mannequin",
            AvatarType::NeonSuit => "neon_suit",
            AvatarType::ComicInk => "comic_ink",
            AvatarType::Chrome => "chrome",
            AvatarType::Crystal => "crystal",
            AvatarType::ParticleSwarm => "particle_swarm",
            AvatarType::ShadowDancer => "shadow_dancer",
            AvatarType::Toy => "toy",
        }
    }

    pub fn is_3d(self) -> bool {
        self as u8 >= 3
    }

    /// The 2D style that draws a 2D type.
    fn style_2d(self) -> crate::avatar::AvatarStyle {
        match self {
            AvatarType::Dancer => crate::avatar::AvatarStyle::Dancer,
            AvatarType::Mannequin => crate::avatar::AvatarStyle::Mannequin,
            _ => crate::avatar::AvatarStyle::Cartoon,
        }
    }
}

/// What the running game allows, in order of preference.
#[derive(Resource, Clone, Debug, PartialEq)]
pub struct AvatarRequest(pub Vec<AvatarType>);

impl Default for AvatarRequest {
    fn default() -> Self {
        AvatarRequest(vec![AvatarType::Cartoon])
    }
}

/// Players' own avatar type picks, by identity seed: kept for the session,
/// found again when a player steps back in (looks.rs). A hook: nothing
/// picks now (the avatar creator was removed), so it stays empty.
#[derive(Resource, Default)]
pub struct AvatarPicks(pub std::collections::HashMap<u32, AvatarType>);

/// The body build a player chose (0 none, 1 masculine, 2 feminine), by
/// identity seed: the hook for a future way to choose one (no UI now).
/// Nothing chooses, so every avatar is built masculine; the build is never
/// inferred from the camera. Both renderers ask it (here and
/// scene3d/avatar.rs's Dress::body).
pub fn chosen_body(_seed: u32) -> u8 {
    0
}

/// Accessory colours (the seed picks one of the first ten).
pub const OUTFIT_COLOURS: [Color; 16] = [
    Color::srgb(0.92, 0.2, 0.25),
    Color::srgb(1.0, 0.5, 0.15),
    Color::srgb(1.0, 0.82, 0.2),
    Color::srgb(0.55, 0.85, 0.25),
    Color::srgb(0.15, 0.65, 0.35),
    Color::srgb(0.2, 0.8, 0.8),
    Color::srgb(0.25, 0.55, 1.0),
    Color::srgb(0.15, 0.25, 0.65),
    Color::srgb(0.55, 0.3, 0.9),
    Color::srgb(1.0, 0.45, 0.75),
    Color::srgb(0.98, 0.98, 0.98),
    Color::srgb(0.6, 0.62, 0.66),
    Color::srgb(0.12, 0.12, 0.14),
    Color::srgb(0.5, 0.32, 0.18),
    Color::srgb(0.85, 0.75, 0.6),
    Color::srgb(0.45, 0.6, 0.3),
];

/// Shoe colours (the seed picks one).
pub const SHOE_COLOURS: [[f32; 3]; 4] = [
    [0.92, 0.92, 0.9],
    [0.05, 0.05, 0.06],
    [0.3, 0.17, 0.08],
    [0.75, 0.12, 0.12],
];

/// The avatars' detail level (1..5), set by the governor.
#[derive(Resource)]
pub struct AvatarDetail {
    pub level: u8,
    /// Fixed by a test switch (DAD_AVATAR_DETAIL, --ei avatardetail).
    pub fixed: Option<u8>,
    /// When the phone last allowed a higher level than the current one.
    cool_since: Option<f32>,
    /// Seconds of headroom a step up needs now (RECOVER_SECS, doubled
    /// each time a step up was followed by a step down: MAX_RECOVER_SECS).
    recover: f32,
    /// The last change was a step up (a step down now is a flap).
    stepped_up: bool,
}

/// The level a session starts at: with the heaviest type (the particle
/// swarm) a 4-player 8-minute run on the S21 FE stayed within thermal
/// status 2.
pub const START_LEVEL: u8 = 4;
/// Seconds the phone must allow a higher level before it goes back up a
/// step. Visual stability first: a detail change shows, so it comes down
/// once and stays down; going back up waits for minutes of headroom.
const RECOVER_SECS: f32 = 300.0;
/// The wait a level that keeps coming back down grows to (it doubles).
const MAX_RECOVER_SECS: f32 = 1800.0;

impl Default for AvatarDetail {
    fn default() -> Self {
        AvatarDetail {
            level: START_LEVEL,
            fixed: None,
            cool_since: None,
            recover: RECOVER_SECS,
            stepped_up: false,
        }
    }
}

impl AvatarDetail {
    /// One frame: the level the phone allows now (`thermal::avatar_ceiling`)
    /// at `now` seconds. Down at once (heat comes first); up one step only
    /// after `recover` seconds of continuous headroom. A step down right
    /// after a step up doubles that wait (the phone sits on a threshold:
    /// stay down). Returns the change made, for the log.
    pub fn govern(&mut self, allowed: u8, now: f32) -> Option<(u8, u8)> {
        let old = self.level;
        if allowed < self.level {
            if self.stepped_up {
                self.recover = (self.recover * 2.0).min(MAX_RECOVER_SECS);
            }
            self.level = allowed;
            self.cool_since = None;
            self.stepped_up = false;
        } else if allowed > self.level {
            let since = *self.cool_since.get_or_insert(now);
            if now - since >= self.recover {
                self.level += 1;
                self.cool_since = Some(now);
                self.stepped_up = true;
            }
        } else {
            self.cool_since = None;
        }
        (self.level != old).then_some((old, self.level))
    }
}

/// Seen from behind (a game's behind-the-player view).
#[derive(Resource, Default, Clone, Copy, PartialEq)]
pub struct AvatarView {
    pub back: bool,
}

/// Test switches (desktop env, phone intent extras).
static FIXED_DETAIL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static FORCED_TYPE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

pub fn set_fixed_detail(level: u8) {
    FIXED_DETAIL.store(level.min(5), std::sync::atomic::Ordering::Relaxed);
}

static BACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test switch: always the back view.
pub fn set_back_override(back: bool) {
    BACK.store(back, std::sync::atomic::Ordering::Relaxed);
}

pub fn force_type(name: &str) {
    if let Some(t) = AvatarType::from_name(name) {
        FORCED_TYPE.store(t as u8, std::sync::atomic::Ordering::Relaxed);
    }
}

mod uniform {
    // (The ShaderType derive's generated size checks trip dead-code warnings.)
    #![allow(dead_code)]
    use bevy::prelude::*;
    use bevy::render::render_resource::ShaderType;

    /// The material's uniform (avatar3d.wgsl's `Avatar`): what changes
    /// rarely (colours, type, level, flags). The pose lives in the player's
    /// frame buffer (`Frame`).
    #[derive(Clone, Copy, ShaderType, Debug, PartialEq)]
    pub struct AvatarUniform {
        pub shirt: Vec4,
        pub trousers: Vec4,
        pub skin: Vec4,
        pub hair: Vec4,
        pub shoes: Vec4,
        pub accent: Vec4,
        pub params: Vec4,
        pub body: Vec4,
        pub extra: Vec4,
        /// x: a body-piece theme, y: a shirt pattern: always 0 (none,
        /// plain) since the avatar creator that chose them was removed;
        /// the shader keeps its paths for them.
        pub theme: Vec4,
    }
}
use uniform::AvatarUniform;

/// Floats in a player's frame buffer (avatar3d.wgsl's `Frame`): the joint
/// matrices, the hand trails (TRAIL positions per hand; w: 1 seen), and
/// x: time, y: scale (pixels per model unit).
const FRAME_FLOATS: usize = JOINTS * 16 + 2 * TRAIL * 4 + 4;

/// Each player's frame this frame, written into their storage buffer in
/// place by the render world (no buffer or bind group is made per frame:
/// that cost ~13% of a core on the S21 FE when the pose rode the material).
#[derive(Resource, Clone, Default, bevy::render::extract_resource::ExtractResource)]
struct AvatarFrames(Vec<(AssetId<ShaderStorageBuffer>, Vec<u8>)>);

fn write_frames(
    frames: Res<AvatarFrames>,
    buffers: Res<
        bevy::render::render_asset::RenderAssets<bevy::render::storage::GpuShaderStorageBuffer>,
    >,
    queue: Res<bevy::render::renderer::RenderQueue>,
) {
    for (id, bytes) in &frames.0 {
        if let Some(gpu) = buffers.get(*id) {
            queue.write_buffer(&gpu.buffer, 0, bytes);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct AvatarKey {
    hull: bool,
}

#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
#[bind_group_data(AvatarKey)]
pub struct AvatarMaterial {
    #[uniform(0)]
    u: AvatarUniform,
    #[texture(1)]
    #[sampler(2)]
    body: Handle<Image>,
    #[texture(3)]
    #[sampler(4)]
    hair: Handle<Image>,
    /// The player's pose this frame (written in place, write_frames).
    #[storage(5, read_only)]
    frame: Handle<ShaderStorageBuffer>,
    hull: bool,
    blend: bool,
}

impl From<&AvatarMaterial> for AvatarKey {
    fn from(m: &AvatarMaterial) -> Self {
        AvatarKey { hull: m.hull }
    }
}

impl Material2d for AvatarMaterial {
    fn vertex_shader() -> ShaderRef {
        SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }
    fn alpha_mode(&self) -> AlphaMode2d {
        if self.blend {
            AlphaMode2d::Blend
        } else {
            AlphaMode2d::Opaque
        }
    }
    fn specialize(
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        key: Material2dKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(4),
            Mesh::ATTRIBUTE_JOINT_INDEX.at_shader_location(6),
            Mesh::ATTRIBUTE_JOINT_WEIGHT.at_shader_location(7),
        ])?;
        descriptor.vertex.buffers = vec![vertex];
        // Closed meshes: back faces are never seen (the ink hull: only them).
        descriptor.primitive.cull_mode = Some(if key.bind_group_data.hull {
            Face::Front
        } else {
            Face::Back
        });
        Ok(())
    }
}

/// One body shape: its skeleton, rig, meshes.
struct Body {
    skeleton: Skeleton,
    rig: Rig,
    mesh: Handle<Mesh>,
    /// Particle-swarm beads per detail level (index level - 1).
    beads: [Handle<Mesh>; 5],
    texture: Handle<Image>,
    /// Rest-pose outfit lines: sleeve ends (short, long) and the waist.
    sleeve: (f32, f32),
    waist: f32,
}

#[derive(Resource)]
struct Bodies {
    shapes: [Body; 2],
    /// Hairstyles (long, buns, parted, buzzed) and their textures.
    hair: [(Handle<Mesh>, Handle<Image>); 4],
}

/// One player's 3D avatar.
#[derive(Component)]
struct Avatar3d {
    slot: usize,
    body: Entity,
    hair: Entity,
    hull: Entity,
    beads: Entity,
    trail: Entity,
    material: Handle<AvatarMaterial>,
    hull_material: Handle<AvatarMaterial>,
    /// The hand trails (blended over the scene).
    trail_material: Handle<AvatarMaterial>,
    /// The player's frame buffer, and the look its materials were last
    /// given (they change only when it does).
    frame: Handle<ShaderStorageBuffer>,
    look: Option<AvatarUniform>,
    /// Recent hand positions (newest first), per hand.
    hands: [std::collections::VecDeque<Vec2>; 2],
    state: RigState,
    shown: bool,
    /// What the meshes were set up for: body shape, hair, beads level.
    setup: Option<(usize, usize, u8, AvatarType)>,
}

/// The trail ribbons: per hand, TRAIL rows of two vertices; the shader
/// places them from the hand's recent positions (position: row, side,
/// hand; group 10).
fn trail_mesh() -> Mesh {
    let mut v = Vertices {
        pos: vec![],
        nrm: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
        group: vec![],
        indices: vec![],
    };
    for hand in 0..2 {
        for row in 0..TRAIL {
            for side in [-1.0f32, 1.0] {
                v.pos.push([row as f32, side, hand as f32]);
                v.nrm.push([0.0, 0.0, 1.0]);
                v.uv.push([row as f32 / (TRAIL - 1) as f32, side]);
                v.joints.push([0; 4]);
                v.weights.push([1.0, 0.0, 0.0, 0.0]);
                v.group.push(10);
            }
        }
        let base = (hand * TRAIL * 2) as u16;
        for row in 0..TRAIL as u16 - 1 {
            let a = base + row * 2;
            v.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }
    v.mesh()
}

pub struct Avatar3dPlugin;

impl Plugin for Avatar3dPlugin {
    fn build(&self, app: &mut App) {
        load_internal_asset!(app, SHADER, "avatar3d.wgsl", Shader::from_wgsl);
        app.add_plugins(Material2dPlugin::<AvatarMaterial>::default())
            .init_resource::<AvatarRequest>()
            .init_resource::<AvatarPicks>()
            .init_resource::<AvatarDetail>()
            .init_resource::<AvatarView>()
            .add_systems(Startup, setup)
            .init_resource::<AvatarFrames>()
            .add_plugins(bevy::render::extract_resource::ExtractResourcePlugin::<
                AvatarFrames,
            >::default())
            .add_systems(
                Update,
                (govern_detail, resolve_2d, pose_avatars)
                    .chain()
                    .after(PoseSystems),
            );
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.add_systems(
                bevy::render::Render,
                write_frames.in_set(bevy::render::RenderSet::PrepareResources),
            );
        }
    }
}

fn image(bytes: &[u8]) -> Image {
    Image::from_buffer(
        bytes,
        bevy::image::ImageType::Extension("png"),
        bevy::image::CompressedImageFormats::NONE,
        true,
        bevy::image::ImageSampler::linear(),
        bevy::asset::RenderAssetUsages::RENDER_WORLD,
    )
    .expect("bundled avatar texture")
}

/// Beads for the particle swarm: one per triangle (every `step`th), at a
/// random spot on it, riding its first vertex's joints.
fn beads(v: &Vertices, count: usize) -> Mesh {
    let tris = v.indices.len() / 3;
    let step = (tris / count.max(1)).max(1);
    let mut out = Vertices {
        pos: vec![],
        nrm: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
        group: vec![],
        indices: vec![],
    };
    let mut colours: Vec<[f32; 4]> = Vec::new();
    let mut seed = 0x2545_f491u32;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    for t in (0..tris).step_by(step) {
        let [a, b, c] = [0, 1, 2].map(|k| v.indices[t * 3 + k] as usize);
        if v.group[a] == 8 {
            continue;
        }
        let (mut u, mut w) = (rand(), rand());
        if u + w > 1.0 {
            (u, w) = (1.0 - u, 1.0 - w);
        }
        let p = |i: usize| Vec3::from(v.pos[i]);
        let at = p(a) + (p(b) - p(a)) * u + (p(c) - p(a)) * w;
        let size = 0.006 + 0.008 * rand();
        let base = out.pos.len() as u16;
        for corner in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
            out.pos.push(at.to_array());
            out.nrm.push(v.nrm[a]);
            out.uv.push(corner);
            out.joints.push(v.joints[a]);
            out.weights.push(v.weights[a]);
            out.group.push(v.group[a]);
            colours.push([v.group[a] as f32 / 8.0, 1.0, size, 1.0]);
        }
        out.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mut mesh = out.mesh();
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colours);
    mesh
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<AvatarMaterial>>,
    mut buffers: ResMut<Assets<ShaderStorageBuffer>>,
) {
    let started = std::time::Instant::now();
    let shapes = [
        (
            &include_bytes!("../../bundled/avatar/male.dxav")[..],
            &include_bytes!("../../bundled/avatar/body_male.png")[..],
        ),
        (
            &include_bytes!("../../bundled/avatar/female.dxav")[..],
            &include_bytes!("../../bundled/avatar/body_female.png")[..],
        ),
    ]
    .map(|(model, tex)| {
        let (skeleton, verts) = asset::read(model);
        let eyes = verts.centre_of(8).unwrap_or(Vec3::new(0.0, 1.65, 0.08));
        let rig = Rig::new(&skeleton, eyes);
        let x = |n: &str| {
            skeleton
                .find(n)
                .map_or(0.5, |i| skeleton.rest_pos(i).x.abs())
        };
        let sleeve = (
            (x("upperarm_l") + x("lowerarm_l")) * 0.5,
            x("hand_l") - 0.02,
        );
        let waist = skeleton
            .find("pelvis")
            .map_or(0.97, |i| skeleton.rest_pos(i).y + 0.04);
        let beads = [600, 1500, 2500, 4000, 6000].map(|n| meshes.add(beads(&verts, n)));
        Body {
            mesh: meshes.add(verts.mesh()),
            beads,
            texture: images.add(image(tex)),
            skeleton,
            rig,
            sleeve,
            waist,
        }
    });
    let hair_tex = [
        images.add(image(include_bytes!("../../bundled/avatar/hair_1.png"))),
        images.add(image(include_bytes!("../../bundled/avatar/hair_2.png"))),
    ];
    let hair_mesh = |bytes: &[u8]| asset::read(bytes).1.mesh();
    let hair = [
        (
            meshes.add(hair_mesh(include_bytes!(
                "../../bundled/avatar/hair_long.dxav"
            ))),
            hair_tex[1].clone(),
        ),
        (
            meshes.add(hair_mesh(include_bytes!(
                "../../bundled/avatar/hair_buns.dxav"
            ))),
            hair_tex[1].clone(),
        ),
        (
            meshes.add(hair_mesh(include_bytes!(
                "../../bundled/avatar/hair_simpleparted.dxav"
            ))),
            hair_tex[0].clone(),
        ),
        (
            meshes.add(hair_mesh(include_bytes!(
                "../../bundled/avatar/hair_buzzed.dxav"
            ))),
            hair_tex[0].clone(),
        ),
    ];
    let trail_mesh = meshes.add(trail_mesh());
    for slot in 0..MAX_PLAYERS {
        let layer = z::AVATAR + slot as f32 * 0.5 + 0.25;
        let uniform = AvatarUniform {
            shirt: Vec4::ONE,
            trousers: Vec4::ONE,
            skin: Vec4::ONE,
            hair: Vec4::ONE,
            shoes: Vec4::ONE,
            accent: Vec4::ONE,
            params: Vec4::new(3.0, SQUASH, 0.0, START_LEVEL as f32),
            body: Vec4::new(0.6, 0.0, 0.97, 0.0),
            extra: Vec4::ZERO,
            theme: Vec4::ZERO,
        };
        // The player's frame buffer: written in place every frame.
        let mut buffer = ShaderStorageBuffer::with_size(
            FRAME_FLOATS * 4,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        buffer.buffer_description.usage |= bevy::render::render_resource::BufferUsages::COPY_DST;
        let frame = buffers.add(buffer);
        let make = |hull: bool, blend: bool| AvatarMaterial {
            u: uniform,
            body: shapes[0].texture.clone(),
            hair: hair[0].1.clone(),
            frame: frame.clone(),
            hull,
            blend,
        };
        let material = materials.add(make(false, false));
        let hull_material = materials.add(make(true, false));
        let trail_material = materials.add(make(false, true));
        let mut spawn = |mesh: &Handle<Mesh>, material: &Handle<AvatarMaterial>, z: f32| {
            commands
                .spawn((
                    crate::render_exp::ExpPart(crate::render_exp::NO_AVATARS),
                    Mesh2d(mesh.clone()),
                    MeshMaterial2d(material.clone()),
                    Transform::from_xyz(0.0, 0.0, z),
                    Visibility::Hidden,
                    NoFrustumCulling,
                ))
                .id()
        };
        let body = spawn(&shapes[0].mesh, &material, layer);
        let hair_e = spawn(&hair[0].0, &material, layer);
        let hull = spawn(&shapes[0].mesh, &hull_material, layer - 0.001);
        let beads_e = spawn(&shapes[0].beads[4], &material, layer);
        let trail = spawn(&trail_mesh, &trail_material, layer + 0.2);
        commands.spawn(Avatar3d {
            slot,
            body,
            hair: hair_e,
            hull,
            beads: beads_e,
            trail,
            material,
            hull_material,
            trail_material,
            frame,
            look: None,
            hands: Default::default(),
            state: RigState::default(),
            shown: false,
            setup: None,
        });
    }
    commands.insert_resource(Bodies { shapes, hair });
    info!(
        "avatar3d: characters ready in {:.0} ms",
        started.elapsed().as_secs_f64() * 1000.0
    );
}

/// The detail level from the phone's thermal state (`AvatarDetail::govern`).
fn govern_detail(time: Res<Time<Real>>, mut detail: ResMut<AvatarDetail>) {
    let fixed = FIXED_DETAIL.load(std::sync::atomic::Ordering::Relaxed);
    if fixed > 0 {
        if detail.level != fixed {
            detail.level = fixed;
            detail.fixed = Some(fixed);
        }
        return;
    }
    match detail.govern(crate::thermal::avatar_ceiling(), time.elapsed_secs()) {
        Some((from, to)) if to < from => info!(
            "avatar detail: L{from} -> L{to} (thermal; back up after {:.0} s of headroom)",
            detail.recover
        ),
        Some((_, to)) => info!("avatar detail: up to L{to}"),
        None => {}
    }
}

#[cfg(test)]
mod governor_tests {
    use super::*;

    /// Runs the governor at 10 Hz over `secs` with the ceiling `allowed(t)`;
    /// returns the changes.
    fn run(
        d: &mut AvatarDetail,
        from: f32,
        secs: f32,
        allowed: impl Fn(f32) -> u8,
    ) -> Vec<(f32, u8, u8)> {
        let mut changes = Vec::new();
        let mut t = from;
        while t < from + secs {
            if let Some((a, b)) = d.govern(allowed(t), t) {
                changes.push((t, a, b));
            }
            t += 0.1;
        }
        changes
    }

    #[test]
    fn a_ceiling_flickering_on_a_threshold_steps_down_once_and_stays() {
        // The 35-minute Skybound run: the ceiling flips 3 <-> 2 every
        // minute or so (headroom around 0.9) for ten minutes.
        let mut d = AvatarDetail {
            level: 3,
            ..Default::default()
        };
        let changes = run(&mut d, 0.0, 600.0, |t| {
            if (t / 70.0) as u32 % 2 == 0 { 2 } else { 3 }
        });
        assert_eq!(changes.len(), 1, "{changes:?}");
        assert_eq!((changes[0].1, changes[0].2), (3, 2));
        assert_eq!(d.level, 2);
    }

    #[test]
    fn steps_up_only_after_minutes_of_headroom_and_flaps_double_the_wait() {
        let mut d = AvatarDetail {
            level: 2,
            ..Default::default()
        };
        // Four minutes of headroom: not enough.
        assert!(run(&mut d, 0.0, 240.0, |_| 5).is_empty());
        // A brief warm spell resets it; then a full five minutes: one step.
        d.govern(2, 240.0);
        let up = run(&mut d, 240.1, 301.0, |_| 5);
        assert_eq!(up.len(), 1, "{up:?}");
        assert_eq!(d.level, 3);
        // Straight back down: a flap. The next step up waits ten minutes.
        d.govern(2, 600.0);
        assert_eq!(d.level, 2);
        assert!(run(&mut d, 600.1, 590.0, |_| 5).is_empty());
        assert_eq!(run(&mut d, 1190.1, 20.0, |_| 5).len(), 1);
        // Heat always steps down at once.
        assert_eq!(d.govern(1, 1300.0), Some((3, 1)));
    }
}

/// The type each slot gets: the player's pick if the game allows it, else
/// the game's first choice.
pub(crate) fn slot_type(
    request: &AvatarRequest,
    picks: &AvatarPicks,
    seed: Option<u32>,
) -> AvatarType {
    let forced = FORCED_TYPE.load(std::sync::atomic::Ordering::Relaxed);
    if let Some(t) = AvatarType::from_id(forced) {
        return t;
    }
    let first = request.0.first().copied().unwrap_or(AvatarType::Cartoon);
    seed.and_then(|s| picks.0.get(&s))
        .copied()
        .filter(|t| request.0.contains(t) && t.is_3d() == first.is_3d())
        .unwrap_or(first)
}

/// 2D types draw with avatar.rs; 3D ones hide it.
fn resolve_2d(
    request: Res<AvatarRequest>,
    picks: Res<AvatarPicks>,
    mut style: ResMut<crate::avatar::AvatarStyle>,
) {
    let t = slot_type(&request, &picks, None);
    let want = if t.is_3d() {
        crate::avatar::AvatarStyle::Hidden
    } else {
        t.style_2d()
    };
    if *style != want {
        *style = want;
    }
}

fn linear(c: Color) -> Vec4 {
    let l = c.to_linear();
    Vec4::new(l.red, l.green, l.blue, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn pose_avatars(
    time: Res<Time>,
    players: Res<Players>,
    looks: Res<PlayerLooks>,
    request: Res<AvatarRequest>,
    picks: Res<AvatarPicks>,
    detail: Res<AvatarDetail>,
    view: Res<AvatarView>,
    (fade, dim): (Res<AvatarFade>, Res<AvatarDim>),
    bodies: Option<Res<Bodies>>,
    mut materials: ResMut<Assets<AvatarMaterial>>,
    mut frames: ResMut<AvatarFrames>,
    mut avatars: Query<&mut Avatar3d>,
    mut parts: Query<(&mut Visibility, &mut Mesh2d)>,
) {
    let Some(bodies) = bodies else {
        return;
    };
    frames.0.clear();
    let dt = time.delta_secs().min(0.1);
    for mut a in &mut avatars {
        let slot = a.slot;
        let drawn = players.drawn(slot);
        let player = drawn
            .map(|d| d.0)
            .filter(|_| !crate::avatar::hidden_for_3d());
        // Not joined or not ready yet: grey and see-through, no outline or
        // trails.
        let grey = drawn.is_some_and(|d| d.1);
        let look = looks.drawn(slot);
        let t = slot_type(&request, &picks, look.map(|l| l.seed));
        let entities = [a.body, a.hair, a.hull, a.beads, a.trail];
        let Some(p) = player.filter(|_| t.is_3d()) else {
            if a.shown {
                a.shown = false;
                for e in entities {
                    if let Ok((mut vis, _)) = parts.get_mut(e) {
                        *vis = Visibility::Hidden;
                    }
                }
            }
            continue;
        };
        let level = detail.level.clamp(1, 5);
        // Body shape and hairstyle: the player's (seed; hair length from
        // the fingerprint).
        let seed = look.map_or(slot as u32, |l| l.seed);
        // The body build: masculine unless something chose (chosen_body);
        // never inferred from the camera.
        let shape = (chosen_body(seed) == 2) as usize;
        let long = look.is_some_and(|l| l.traits.long_hair);
        let hairstyle = if long {
            (seed >> 1 & 1) as usize
        } else {
            2 + (seed >> 1 & 1) as usize
        };
        let body = &bodies.shapes[shape];
        // Which parts show: hair from L2; the ink hull for comic ink from
        // L3; the particle swarm is beads (fewer at lower levels; at L1 the
        // flat body); hand trails at L5.
        let swarm = t == AvatarType::ParticleSwarm && level >= 2;
        let show = [
            !swarm,
            level >= 2 && !swarm,
            t == AvatarType::ComicInk && level >= 3 && !grey,
            swarm,
            level >= 5 && !grey,
        ];
        if a.setup != Some((shape, hairstyle, level, t)) {
            a.setup = Some((shape, hairstyle, level, t));
            let trail_mesh = parts
                .get(a.trail)
                .map(|(_, m)| m.0.clone())
                .unwrap_or_default();
            let meshes = [
                &body.mesh,
                &bodies.hair[hairstyle].0,
                &body.mesh,
                &body.beads[level as usize - 1],
                &trail_mesh,
            ];
            for (e, m) in entities.iter().zip(meshes) {
                if let Ok((_, mut mesh)) = parts.get_mut(*e) {
                    mesh.0 = m.clone();
                }
            }
            for h in [&a.material, &a.hull_material] {
                if let Some(m) = materials.get_mut(h) {
                    m.body = body.texture.clone();
                    m.hair = bodies.hair[hairstyle].1.clone();
                    // Crystal is see-through at full detail.
                    m.blend = t == AvatarType::Crystal && level >= 5 && !m.hull;
                }
            }
        }
        for (e, s) in entities.iter().zip(show) {
            if let Ok((mut vis, _)) = parts.get_mut(*e) {
                let v = if s {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
                if *vis != v {
                    *vis = v;
                }
            }
        }
        a.shown = true;

        // Pose and dress.
        let mut joints = [Mat4::IDENTITY; JOINTS];
        let mut state = a.state;
        let back = view.back || BACK.load(std::sync::atomic::Ordering::Relaxed);
        let Some(scale) = body
            .rig
            .pose(&body.skeleton, p, &mut state, dt, back, &mut joints)
        else {
            continue;
        };
        // A joint held in (the tracker put it on someone else): to the
        // log, once and then every 30 such frames.
        if state.held_in != a.state.held_in && state.held_in % 30 == 1 {
            info!(
                "avatar3d: player {}'s pose had a joint out of reach, left out (kinds {:#b}: 1 arm, 2 leg, 4 face, 8 hips; {} frames so far)",
                slot + 1,
                state.held_kinds,
                state.held_in
            );
        }
        a.state = state;
        // The hands' recent path (screen-left hand first).
        let wrists = [
            crate::pose::landmark::LEFT_WRIST,
            crate::pose::landmark::RIGHT_WRIST,
        ]
        .map(|i| p.joint(i));
        let mut ordered = wrists;
        if let [Some(l), Some(r)] = wrists {
            if l.x > r.x {
                ordered = [Some(r), Some(l)];
            }
        }
        for (k, w) in ordered.iter().enumerate() {
            let history = &mut a.hands[k];
            match w {
                Some(w) => history.push_front(*w),
                None => history.clear(),
            }
            history.truncate(TRAIL);
        }
        let mut trail = [Vec4::ZERO; 2 * TRAIL];
        for k in 0..2 {
            for (i, at) in a.hands[k].iter().enumerate() {
                trail[k * TRAIL + i] = Vec4::new(at.x, at.y, 0.0, 1.0);
            }
        }
        let traits = look.map(|l| l.traits).unwrap_or_default();
        let shoes = SHOE_COLOURS[(seed >> 3) as usize % SHOE_COLOURS.len()];
        let colours = look.map(|l| {
            (
                linear(l.shirt),
                linear(l.trousers),
                linear(l.skin),
                linear(l.hair),
            )
        });
        let (shirt, trousers, skin, hair) = colours.unwrap_or((
            Vec4::new(0.8, 0.2, 0.3, 1.0),
            Vec4::new(0.1, 0.1, 0.2, 1.0),
            Vec4::new(0.7, 0.45, 0.3, 1.0),
            Vec4::new(0.05, 0.03, 0.02, 1.0),
        ));
        // The accent: a friendly contrast to the shirt.
        let accent = linear(OUTFIT_COLOURS[(seed >> 5) as usize % OUTFIT_COLOURS.len()]);
        let hide_eyes = matches!(
            t,
            AvatarType::NeonSuit
                | AvatarType::Chrome
                | AvatarType::Crystal
                | AvatarType::ShadowDancer
        ) || level <= 1;
        // The look: the materials change only when it does (their buffers
        // and bind groups are rebuilt then, never per frame).
        let short_sleeves = traits.short_sleeves;
        let shorts = traits.legs != Legs::Trousers;
        let sleeve = if short_sleeves {
            body.sleeve.0
        } else {
            body.sleeve.1
        };
        let look_now = AvatarUniform {
            shirt,
            trousers,
            skin,
            hair,
            shoes: linear(Color::srgb(shoes[0], shoes[1], shoes[2])),
            accent,
            // Faded (results), or dim (waiting for their turn): a cool
            // silhouette, the dim one lighter.
            params: Vec4::new(
                t as u8 as f32,
                SQUASH,
                if fade.0 {
                    0.85
                } else if dim.0[slot] {
                    0.65
                } else {
                    0.0
                },
                level as f32,
            ),
            body: Vec4::new(sleeve, shorts as u8 as f32, body.waist, 0.0),
            extra: Vec4::new(0.0, 0.012, hide_eyes as u8 as f32, grey as u8 as f32),
            theme: Vec4::ZERO,
        };
        if a.look != Some(look_now) {
            a.look = Some(look_now);
            for (h, hull) in [
                (&a.material, false),
                (&a.hull_material, true),
                (&a.trail_material, false),
            ] {
                if let Some(m) = materials.get_mut(h) {
                    m.u = look_now;
                    m.u.extra.x = hull as u8 as f32;
                }
            }
        }
        // The pose: written into the player's frame buffer in place.
        let mut floats: Vec<f32> = Vec::with_capacity(FRAME_FLOATS);
        for m in &joints {
            floats.extend_from_slice(&m.to_cols_array());
        }
        for v in &trail {
            floats.extend_from_slice(&v.to_array());
        }
        floats.extend_from_slice(&[time.elapsed_secs(), scale, 0.0, 0.0]);
        let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        frames.0.push((a.frame.id(), bytes));
    }
}
