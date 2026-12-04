//! The 3D tier for game modules (SDK ops 32–60, docs/SDK3D.md).
//!
//! A game that turns it on (SCENE3D) gets one perspective camera drawing
//! an HDR scene (bloom, filmic tone mapping, fog, PBR lights and shadows)
//! into a reduced-resolution target; the core's 2D camera then presents it
//! with one full-screen pass (Catmull-Rom upscale with deringing and
//! adaptive sharpening, the game's colour grade and vignette: the
//! tech-upscale recipe) under the game's 2D nodes, which stay at the TV's
//! resolution. Nothing here runs for 2D games: without SCENE3D no 3D camera
//! exists and the frame is what it was.
//!
//! - material.rs: game WGSL materials (checked, wrapped, with fallback);
//! - paint.rs: persistent paint targets (stamps rasterised here, uploaded
//!   as dirty rectangles; coverage);
//! - avatar.rs: the 3D avatars' service (baked once, GPU-skinned, posed
//!   and smoothed from the keypoints), placement, attachments; avatar2/:
//!   the body itself (Cartoon), modelled in code, and the finishes;
//! - card.rs: the players' relit camera cut-outs;
//! - bloom.rs: Bevy's bloom without its per-frame GPU objects;
//! - blit.rs: the views' final copy with a bind group kept per view;
//! - shadow_cull.rs: sun shadow casters that can't shadow the view skipped.

pub mod avatar;
pub mod avatar2;
pub mod blit;
pub mod bloom;
pub mod card;
pub mod load;
pub mod material;
pub mod paint;
pub mod shadow_cull;

use std::collections::HashMap;

use bevy::asset::load_internal_asset;
use bevy::core_pipeline::bloom::{Bloom, BloomPrefilter};
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::pbr::{CascadeShadowConfigBuilder, NotShadowCaster, NotShadowReceiver};
use bevy::prelude::*;
use bevy::render::camera::{Exposure, RenderTarget, Viewport};
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    AsBindGroup, Extent3d, ShaderRef, ShaderType, TextureDimension, TextureFormat, TextureUsages,
};
use bevy::render::view::{NoFrustumCulling, RenderLayers};
use bevy::sprite::{AlphaMode2d, Material2d, Material2dPlugin};
use bevy::window::PrimaryWindow;
use dadtainment_sdk::protocol::{Reader, op};

use material::GameMaterial;

const PRESENT_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x5d3e_0a71_2b94_4c18_9e07_3f6a_d1c2_8b40);
/// Behind every 2D node (the 2D camera sees z in -1000..1000).
const PRESENT_Z: f32 = -900.0;
/// The device default for render_scale 0: 720p on a 1080p TV; less warm.
const DEFAULT_SCALE: f32 = 0.667;

/// The 3D resolution under heat, for games that left render_scale at the
/// default (0); a game that set its own scale handles heat itself (its
/// own quality tiers, `ctx.thermal_level()`). The UI stays native.
/// ThermalGuard level >= 1 steps it down; still warm after HEAVY_SECS, a
/// second step; back up one step only after COOL_SECS at level 0
/// (hysteresis: no flicker between steps).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleGovernor {
    pub step: u8,
    warm_for: f32,
    cool_for: f32,
}

impl Default for ScaleGovernor {
    fn default() -> Self {
        ScaleGovernor {
            step: 0,
            warm_for: 0.0,
            cool_for: 0.0,
        }
    }
}

pub const SCALE_STEPS: [f32; 3] = [DEFAULT_SCALE, 0.55, 0.5];
const HEAVY_SECS: f32 = 60.0;
const COOL_SECS: f32 = 45.0;

impl ScaleGovernor {
    /// One frame at ThermalGuard `level`, `dt` seconds of real time; the
    /// default-scale 3D resolution now.
    pub fn update(&mut self, level: u32, dt: f32) -> f32 {
        if level >= 1 {
            self.cool_for = 0.0;
            self.warm_for += dt;
            if self.step == 0 {
                self.step = 1;
                self.warm_for = 0.0;
            } else if self.step == 1 && self.warm_for >= HEAVY_SECS {
                self.step = 2;
            }
        } else {
            self.warm_for = 0.0;
            self.cool_for += dt;
            if self.step > 0 && self.cool_for >= COOL_SECS {
                self.step -= 1;
                self.cool_for = 0.0;
            }
        }
        SCALE_STEPS[self.step as usize]
    }
}

pub struct Scene3dPlugin;

impl Plugin for Scene3dPlugin {
    fn build(&self, app: &mut App) {
        load_internal_asset!(app, PRESENT_SHADER, "present.wgsl", Shader::from_wgsl);
        app.add_plugins((
            MaterialPlugin::<GameMaterial>::default(),
            Material2dPlugin::<PresentMaterial>::default(),
            avatar::AvatarPlugin3d,
            avatar2::NextPlugin,
            card::CardPlugin,
            paint::PaintPlugin,
            load::FrameLoadPlugin,
            bloom::DadBloomPlugin,
            blit::Blit3dPlugin,
            shadow_cull::ShadowCullPlugin,
        ))
        .init_resource::<World3d>()
        .add_systems(Update, probe_hdr_msaa.before(Scene3dSystems))
        .add_systems(
            Update,
            sync_scene
                .in_set(Scene3dSystems)
                .after(crate::modules::ModuleFrame),
        );
        // Game materials' GPU objects, kept between uniform-only changes.
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.init_resource::<material::GameMatCache>();
        }
    }
}

/// The 3D tier's per-frame work, after the module's commands.
#[derive(SystemSet, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Scene3dSystems;

/// A material on the wire: standard, or the game's WGSL.
#[derive(Clone, Debug)]
pub enum MatRef {
    Std(Handle<StandardMaterial>),
    Game(Handle<GameMaterial>),
}

#[derive(Clone, Copy, Debug)]
pub struct CameraCfg {
    pub pos: Vec3,
    pub rot: Quat,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
    pub layers: u32,
}

impl Default for CameraCfg {
    fn default() -> Self {
        CameraCfg {
            pos: Vec3::new(0.0, 1.6, 5.0),
            rot: Quat::IDENTITY,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            far: 1000.0,
            layers: 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PostCfg {
    pub tonemap: u8,
    pub exposure_ev: f32,
    pub bloom: f32,
    pub bloom_boost: f32,
    pub bloom_threshold: f32,
}

impl Default for PostCfg {
    fn default() -> Self {
        PostCfg {
            tonemap: op::TONEMAP_TONY,
            exposure_ev: 0.0,
            bloom: 0.15,
            bloom_boost: 0.7,
            bloom_threshold: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GradeCfg {
    pub lift: Vec3,
    pub gamma: Vec3,
    pub gain: Vec3,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette: f32,
    pub softness: f32,
    pub tint: Vec3,
}

impl Default for GradeCfg {
    fn default() -> Self {
        GradeCfg {
            lift: Vec3::ZERO,
            gamma: Vec3::ONE,
            gain: Vec3::ONE,
            contrast: 1.0,
            saturation: 1.0,
            vignette: 0.0,
            softness: 0.5,
            tint: Vec3::ONE,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FogCfg {
    pub mode: u8,
    pub color: LinearRgba,
    pub sun: LinearRgba,
    pub sun_exponent: f32,
    pub a: f32,
    pub b: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ViewCfg {
    pub mode: u8,
    pub scale: f32,
    pub size: UVec2,
    pub flags: u8,
    pub clear: LinearRgba,
    pub layers: u32,
    pub plane_y: f32,
    pub pos: Vec3,
    pub rot: Quat,
    pub fov_y: f32,
}

/// One more main camera for split screen (op::CAMERA3D_VIEW, index 1..):
/// its settings, the part of the screen it draws in (x, y, w, h fractions,
/// y down), its entity.
pub struct ExtraCam {
    pub cfg: CameraCfg,
    pub rect: [f32; 4],
    pub entity: Option<Entity>,
}

pub struct ViewState {
    pub cfg: ViewCfg,
    pub entity: Option<Entity>,
    pub size: UVec2,
    pub changed: bool,
}

/// Everything the running game's 3D scene is (reset when it ends).
#[derive(Resource)]
pub struct World3d {
    pub on: bool,
    pub msaa: u8,
    pub render_scale: f32,
    pub sharpen: f32,
    pub clear: LinearRgba,
    pub camera: CameraCfg,
    /// Split screen (op::CAMERA3D_VIEW): the main camera's part of the
    /// screen (None: all of it), and the other main cameras (index 1..,
    /// None where there is none).
    pub camera_rect: Option<[f32; 4]>,
    pub extra_cams: Vec<Option<ExtraCam>>,
    pub post: PostCfg,
    pub grade: GradeCfg,
    pub fog: Option<FogCfg>,
    pub ambient: Option<(LinearRgba, f32)>,
    /// Settings changed since the camera was last set up.
    pub dirty: bool,
    pub root: Option<Entity>,
    pub main_camera: Option<Entity>,
    pub present: Option<Entity>,
    pub present_material: Option<Handle<PresentMaterial>>,
    pub target: Option<Handle<Image>>,
    pub target_size: UVec2,
    pub meshes: HashMap<u32, Handle<Mesh>>,
    pub materials: HashMap<u32, MatRef>,
    pub textures: HashMap<u32, Handle<Image>>,
    pub engine_textures: HashMap<u32, Handle<Image>>,
    pub default_material: Option<Handle<StandardMaterial>>,
    pub views: HashMap<u32, ViewState>,
    /// Material ids whose WGSL failed, to report (once each).
    pub errors: Vec<u32>,
    /// The game's clock against Bevy's (dad_time).
    pub time_offset: f32,
    /// Instance groups: their children, in order, and whether a child
    /// parked at zero scale may be hidden (see `parked`).
    pub instances: HashMap<u32, (Vec<Entity>, bool)>,
    pub avatars: avatar::Avatars,
    pub cards: card::Cards,
    pub paint: paint::Paint,
    /// Nodes that follow a joint: node id -> (entity, slot, joint, offset,
    /// op::ATTACHF_* flags).
    pub attach: HashMap<u32, (Entity, usize, usize, Vec3, u8)>,
    /// Frames left to have every material rebind its textures (an image
    /// was replaced under a handle materials hold: views, uploads).
    pub retouch: u8,
    /// The default render scale under heat (ScaleGovernor).
    pub governor: ScaleGovernor,
    /// The play field size the present quad was made for.
    pub present_size: Vec2,
    /// Bevy's own bloom node instead of bloom.rs (render_exp BEVY_BLOOM).
    pub bevy_bloom: bool,
}

impl Default for World3d {
    fn default() -> Self {
        World3d {
            on: false,
            msaa: 1,
            render_scale: 0.0,
            sharpen: 0.35,
            clear: LinearRgba::BLACK,
            camera: CameraCfg::default(),
            camera_rect: None,
            extra_cams: Vec::new(),
            post: PostCfg::default(),
            grade: GradeCfg::default(),
            fog: None,
            ambient: None,
            dirty: true,
            root: None,
            main_camera: None,
            present: None,
            present_material: None,
            target: None,
            target_size: UVec2::ZERO,
            meshes: HashMap::new(),
            materials: HashMap::new(),
            textures: HashMap::new(),
            engine_textures: HashMap::new(),
            default_material: None,
            views: HashMap::new(),
            errors: Vec::new(),
            time_offset: 0.0,
            instances: HashMap::new(),
            avatars: Default::default(),
            cards: Default::default(),
            paint: Default::default(),
            attach: HashMap::new(),
            retouch: 0,
            governor: ScaleGovernor::default(),
            present_size: Vec2::ZERO,
            bevy_bloom: false,
        }
    }
}

impl World3d {
    /// Whether players are drawn by this tier (the 2D avatars then hide).
    pub fn draws_players(&self) -> bool {
        self.avatars.any_on() || self.cards.any_on()
    }
}

/// What a frame's 3D commands touch.
#[derive(bevy::ecs::system::SystemParam)]
pub struct Params<'w> {
    pub w: ResMut<'w, World3d>,
    pub std: ResMut<'w, Assets<StandardMaterial>>,
    pub game: ResMut<'w, Assets<GameMaterial>>,
    pub images: ResMut<'w, Assets<Image>>,
    pub shaders: ResMut<'w, Assets<Shader>>,
}

/// Marks the 3D tier's entities.
#[derive(Component)]
pub struct Node3d;

/// Work done off the frame on its own thread (the avatar bakes).
/// Not Bevy's task pools: on the phone Bevy runs single-threaded, and its
/// pool runs a spawned task to the end inside `spawn`, so a 0.3 s bake was
/// a 0.3 s frame.
pub struct Background<T> {
    thread: Option<std::thread::JoinHandle<Option<T>>>,
    ready: Option<T>,
}

impl<T: Send + 'static> Background<T> {
    pub fn spawn<F: FnOnce() -> T + Send + 'static>(name: &str, f: F) -> Self {
        let work = std::sync::Arc::new(std::sync::Mutex::new(Some(f)));
        let theirs = work.clone();
        let take = |w: &std::sync::Mutex<Option<F>>| w.lock().ok().and_then(|mut f| f.take());
        match std::thread::Builder::new()
            .name(name.into())
            .spawn(move || take(&theirs).map(|f| f()))
        {
            Ok(h) => Background {
                thread: Some(h),
                ready: None,
            },
            // No thread to be had: done here, as before.
            Err(_) => Background {
                thread: None,
                ready: take(&work).map(|f| f()),
            },
        }
    }

    /// The result, once it's ready (None while it runs; if the work
    /// panicked, never).
    pub fn poll(&mut self) -> Option<T> {
        if let Some(t) = self.ready.take() {
            return Some(t);
        }
        if self.thread.as_ref().is_some_and(|h| h.is_finished()) {
            return self.thread.take().and_then(|h| h.join().ok()).flatten();
        }
        None
    }

    /// Finished without a result (the work panicked): drop it.
    pub fn failed(&self) -> bool {
        self.thread.is_none() && self.ready.is_none()
    }
}

fn lin(r: &mut Reader) -> LinearRgba {
    LinearRgba::new(r.f32(), r.f32(), r.f32(), r.f32())
}

fn v3(r: &mut Reader) -> Vec3 {
    Vec3::new(r.f32(), r.f32(), r.f32())
}

fn quat(r: &mut Reader) -> Quat {
    let q = Quat::from_xyzw(r.f32(), r.f32(), r.f32(), r.f32());
    if q.is_finite() && q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn finite(v: Vec3, or: Vec3) -> Vec3 {
    if v.is_finite() { v } else { or }
}

fn read_tf(r: &mut Reader) -> Transform {
    let (t, q, s) = (v3(r), quat(r), v3(r));
    Transform {
        translation: finite(t, Vec3::ZERO),
        rotation: q,
        scale: finite(s, Vec3::ONE),
    }
}

/// An instance parked out of sight: games keep spare instances (particles,
/// pickups not in play) at zero scale. Collapsed on two axes or more its
/// triangles have no area and draw nothing, but Bevy still extracts,
/// queues and draws it every frame; hidden, it draws the same nothing for
/// free. Only for materials whose vertex stage is the engine's (a game's
/// own vertex shader may place vertices without the node's scale).
fn parked(tf: &Transform) -> bool {
    tf.scale.to_array().iter().filter(|s| **s == 0.0).count() >= 2
}

fn parked_visibility(tf: &Transform, hideable: bool) -> Visibility {
    if hideable && parked(tf) {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    }
}

pub fn layers(bits: u32) -> RenderLayers {
    let bits = if bits == 0 { 1 } else { bits };
    RenderLayers::from_layers(&(0..32).filter(|i| bits >> i & 1 == 1).collect::<Vec<_>>())
}

fn alpha_mode(a: u8, cutoff: f32) -> AlphaMode {
    match a {
        op::ALPHA_MASK => AlphaMode::Mask(cutoff),
        op::ALPHA_BLEND => AlphaMode::Blend,
        op::ALPHA_PREMULTIPLIED => AlphaMode::Premultiplied,
        op::ALPHA_ADD => AlphaMode::Add,
        op::ALPHA_MULTIPLY => AlphaMode::Multiply,
        _ => AlphaMode::Opaque,
    }
}

pub fn sampler(flags: u8) -> ImageSampler {
    let address = if flags & op::TEXF_REPEAT != 0 {
        ImageAddressMode::Repeat
    } else {
        ImageAddressMode::ClampToEdge
    };
    let filter = if flags & op::TEXF_NEAREST != 0 {
        ImageFilterMode::Nearest
    } else {
        ImageFilterMode::Linear
    };
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address,
        address_mode_v: address,
        address_mode_w: address,
        mag_filter: filter,
        min_filter: filter,
        ..default()
    })
}

/// A render target texture.
pub fn target_image(size: UVec2, hdr: bool) -> Image {
    let format = if hdr {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8UnormSrgb
    };
    let mut img = Image::new_fill(
        Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        if hdr {
            &[0, 0, 0, 0, 0, 0, 0, 0]
        } else {
            &[0, 0, 0, 0]
        },
        format,
        // Kept in the main world too: a camera reads its target's size
        // from the asset there. Render-world only, the asset went after
        // the first upload, the camera lost its size, and Bevy kept
        // drawing the last view it had extracted (a frozen camera, and
        // nothing spawned later on screen).
        RenderAssetUsages::default(),
    );
    img.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT;
    img.sampler = sampler(0);
    img
}

impl World3d {
    /// A texture by id: the game's, a view's or paint target's, or the
    /// engine's. An id not made yet gets a reserved handle its maker fills.
    pub fn texture(&mut self, images: &mut Assets<Image>, id: u32) -> Option<Handle<Image>> {
        if id == 0 {
            return None;
        }
        if id >= op::TEX_WHITE {
            return Some(self.engine_texture(images, id));
        }
        Some(
            self.textures
                .entry(id)
                .or_insert_with(|| images.reserve_handle())
                .clone(),
        )
    }

    fn engine_texture(&mut self, images: &mut Assets<Image>, id: u32) -> Handle<Image> {
        if let Some(h) = self.engine_textures.get(&id) {
            return h.clone();
        }
        let h = if (op::TEX_PLAYER_CARD..op::TEX_PLAYER_CARD + 4).contains(&id) {
            self.cards
                .texture(images, (id - op::TEX_PLAYER_CARD) as usize)
        } else {
            let img = match id {
                op::TEX_BLACK => Image::new_fill(
                    Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    TextureDimension::D2,
                    &[0, 0, 0, 255],
                    TextureFormat::Rgba8UnormSrgb,
                    RenderAssetUsages::RENDER_WORLD,
                ),
                op::TEX_NOISE => noise_image(),
                _ => Image::new_fill(
                    Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    TextureDimension::D2,
                    &[255, 255, 255, 255],
                    TextureFormat::Rgba8UnormSrgb,
                    RenderAssetUsages::RENDER_WORLD,
                ),
            };
            images.add(img)
        };
        self.engine_textures.insert(id, h.clone());
        h
    }

    fn material(&self, id: u32) -> MatRef {
        self.materials
            .get(&id)
            .cloned()
            .unwrap_or_else(|| MatRef::Std(self.default_material.clone().unwrap_or_default()))
    }

    fn parent(
        &mut self,
        commands: &mut Commands,
        nodes: &HashMap<u32, Entity>,
        parent: u32,
    ) -> Option<Entity> {
        if parent == op::PARENT_CAMERA {
            return Some(self.camera_entity(commands));
        }
        nodes.get(&parent).copied().or(self.root)
    }

    /// The main camera's entity (made now if the scene isn't on yet; it
    /// becomes the camera when it is).
    fn camera_entity(&mut self, commands: &mut Commands) -> Entity {
        *self.main_camera.get_or_insert_with(|| {
            commands
                .spawn((
                    Transform::default(),
                    Visibility::default(),
                    Node3d,
                    StateScoped(crate::launcher::Mode::Module),
                ))
                .id()
        })
    }
}

/// 256 x 256 tiling value noise, a different octave in each channel.
fn noise_image() -> Image {
    const N: usize = 256;
    let hash = |x: usize, y: usize, s: u32| -> f32 {
        let mut h = (x as u32).wrapping_mul(374_761_393)
            ^ (y as u32).wrapping_mul(668_265_263)
            ^ s.wrapping_mul(2_246_822_519);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
    };
    let mut data = vec![0u8; N * N * 4];
    for (c, cells) in [8usize, 16, 32, 64].into_iter().enumerate() {
        let step = N / cells;
        for y in 0..N {
            for x in 0..N {
                let (cx, cy) = (x / step, y / step);
                let (fx, fy) = (
                    (x % step) as f32 / step as f32,
                    (y % step) as f32 / step as f32,
                );
                let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
                let g = |i: usize, j: usize| hash(i % cells, j % cells, c as u32 + 1);
                let a = g(cx, cy) + (g(cx + 1, cy) - g(cx, cy)) * sx;
                let b = g(cx, cy + 1) + (g(cx + 1, cy + 1) - g(cx, cy + 1)) * sx;
                data[(y * N + x) * 4 + c] = ((a + (b - a) * sy) * 255.0) as u8;
            }
        }
    }
    let mut img = Image::new(
        Extent3d {
            width: N as u32,
            height: N as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = sampler(op::TEXF_REPEAT);
    img
}

/// Starts a game's 3D state (an empty, switched-off scene).
pub fn start(commands: &mut Commands, w: &mut World3d, std: &mut Assets<StandardMaterial>) {
    *w = World3d::default();
    material::new_generation();
    w.root = Some(
        commands
            .spawn((
                Transform::default(),
                Visibility::default(),
                Node3d,
                StateScoped(crate::launcher::Mode::Module),
            ))
            .id(),
    );
    w.default_material = Some(std.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.75, 0.75),
        perceptual_roughness: 0.8,
        ..default()
    }));
}

/// Ends it: its entities go with the mode (StateScoped).
pub fn end(w: &mut World3d, ambient: &mut AmbientLight) {
    *w = World3d::default();
    *ambient = AmbientLight::default();
}

fn insert_material(e: &mut EntityCommands, m: &MatRef) {
    match m {
        MatRef::Std(h) => {
            e.remove::<MeshMaterial3d<GameMaterial>>()
                .insert(MeshMaterial3d(h.clone()));
        }
        MatRef::Game(h) => {
            e.remove::<MeshMaterial3d<StandardMaterial>>()
                .insert(MeshMaterial3d(h.clone()));
        }
    }
}

/// A camera's fields as CAMERA3D (and CAMERA3D_VIEW) send them: pos, rot,
/// fov_y_deg, near, far, layers (`last`: the position kept if not finite).
fn read_camera(r: &mut Reader, last: Vec3) -> CameraCfg {
    let (pos, rot, fov, near, far, bits) = (v3(r), quat(r), r.f32(), r.f32(), r.f32(), r.u32());
    CameraCfg {
        pos: finite(pos, last),
        rot,
        fov_y: fov.clamp(5.0, 150.0).to_radians(),
        near: near.max(0.01),
        far: far.max(near.max(0.01) + 1.0),
        layers: bits,
    }
}

/// The physical viewport of a split-screen camera: `rect` (x, y, w, h
/// fractions, y down) of a target `size` pixels big (at least a pixel).
fn viewport_of(rect: [f32; 4], size: UVec2) -> Viewport {
    let s = size.as_vec2();
    let pos = (Vec2::new(rect[0], rect[1]) * s)
        .round()
        .as_uvec2()
        .min(size - UVec2::ONE);
    let end = (Vec2::new(rect[0] + rect[2], rect[1] + rect[3]) * s)
        .round()
        .as_uvec2()
        .min(size)
        .max(pos + UVec2::ONE);
    Viewport {
        physical_position: pos,
        physical_size: end - pos,
        ..default()
    }
}

fn node_flags(e: &mut EntityCommands, flags: u8, bits: u32) {
    if flags & op::NODEF_CAST_SHADOW == 0 {
        e.insert(NotShadowCaster);
    }
    if flags & op::NODEF_RECEIVE_SHADOW == 0 {
        e.insert(NotShadowReceiver);
    }
    if flags & op::NODEF_NO_CULL != 0 {
        e.insert(NoFrustumCulling);
    }
    e.insert(layers(bits));
}

/// Applies one 3D command (the module's frame decoder hands every op in
/// 32..=60 here). `nodes` is the module's node map (3D nodes share it, so
/// VISIBLE and DESPAWN work on them); `files` its package.
#[allow(clippy::too_many_arguments)]
pub fn apply_op(
    code: u8,
    r: &mut Reader,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    nodes: &mut HashMap<u32, Entity>,
    files: &HashMap<String, Vec<u8>>,
    game_time_offset: f32,
    p: &mut Params,
) {
    let w = &mut *p.w;
    match code {
        op::SCENE3D => {
            let (on, msaa, scale, sharpen, clear) = (r.u8() != 0, r.u8(), r.f32(), r.f32(), lin(r));
            w.on = on;
            w.msaa = msaa;
            w.render_scale = if scale.is_finite() { scale } else { 0.0 };
            w.sharpen = sharpen.clamp(0.0, 1.0);
            w.clear = clear;
            w.dirty = true;
        }
        op::CAMERA3D => {
            w.camera = read_camera(r, w.camera.pos);
            // Back to the one camera, full screen.
            w.camera_rect = None;
            for e in w.extra_cams.drain(..).flatten().filter_map(|c| c.entity) {
                commands.entity(e).despawn_recursive();
            }
        }
        op::CAMERA3D_VIEW => {
            let index = r.u8() as usize;
            let rect = [r.f32(), r.f32(), r.f32(), r.f32()];
            let rect = rect.map(|v| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            });
            let off = rect[2] <= 0.0 || rect[3] <= 0.0;
            if index == 0 {
                w.camera = read_camera(r, w.camera.pos);
                w.camera_rect = Some(rect);
            } else if index < op::MAX_VIEWS3D as usize {
                if w.extra_cams.len() < index {
                    w.extra_cams.resize_with(index, || None);
                }
                let k = index - 1;
                let prev = w.extra_cams[k]
                    .as_ref()
                    .map_or(CameraCfg::default().pos, |c| c.cfg.pos);
                let cfg = read_camera(r, prev);
                if off {
                    if let Some(e) = w.extra_cams[k].take().and_then(|c| c.entity) {
                        commands.entity(e).despawn_recursive();
                    }
                } else {
                    match &mut w.extra_cams[k] {
                        Some(c) => {
                            c.cfg = cfg;
                            c.rect = rect;
                        }
                        slot => {
                            *slot = Some(ExtraCam {
                                cfg,
                                rect,
                                entity: None,
                            })
                        }
                    }
                }
            } else {
                read_camera(r, Vec3::ZERO);
            }
        }
        op::AMBIENT3D => {
            w.ambient = Some((lin(r), r.f32()));
        }
        op::FOG3D => {
            let f = FogCfg {
                mode: r.u8(),
                color: lin(r),
                sun: lin(r),
                sun_exponent: r.f32(),
                a: r.f32(),
                b: r.f32(),
            };
            w.fog = (f.mode != op::FOG_OFF).then_some(f);
            w.dirty = true;
        }
        op::POST3D => {
            w.post = PostCfg {
                tonemap: r.u8(),
                exposure_ev: r.f32(),
                bloom: r.f32(),
                bloom_boost: r.f32(),
                bloom_threshold: r.f32(),
            };
            w.dirty = true;
        }
        op::GRADE3D => {
            w.grade = GradeCfg {
                lift: v3(r),
                gamma: v3(r),
                gain: v3(r),
                contrast: r.f32(),
                saturation: r.f32(),
                vignette: r.f32(),
                softness: r.f32(),
                tint: v3(r),
            };
            w.dirty = true;
        }
        op::TEXTURE3D => {
            let (id, source, flags) = (r.u32(), r.u8(), r.u8());
            let srgb = flags & op::TEXF_SRGB != 0;
            let img = match source {
                op::TEXSRC_ASSET => {
                    let name = r.str();
                    let ext = name
                        .rsplit('.')
                        .next()
                        .unwrap_or("png")
                        .to_ascii_lowercase();
                    files
                        .get(name)
                        .ok_or_else(|| format!("no asset {name}"))
                        .and_then(|bytes| {
                            Image::from_buffer(
                                bytes,
                                bevy::image::ImageType::Extension(&ext),
                                bevy::image::CompressedImageFormats::NONE,
                                srgb,
                                sampler(flags),
                                RenderAssetUsages::RENDER_WORLD,
                            )
                            .map_err(|e| format!("{name}: {e}"))
                        })
                }
                _ => {
                    let (iw, ih, data) = read_raw_texture(r);
                    if iw == 0
                        || ih == 0
                        || iw > 8192
                        || ih > 8192
                        || data.len() != (iw * ih * 4) as usize
                    {
                        Err(format!("{iw}x{ih} with {} bytes", data.len()))
                    } else {
                        let format = if srgb {
                            TextureFormat::Rgba8UnormSrgb
                        } else {
                            TextureFormat::Rgba8Unorm
                        };
                        Ok(Image::new(
                            Extent3d {
                                width: iw,
                                height: ih,
                                depth_or_array_layers: 1,
                            },
                            TextureDimension::D2,
                            data,
                            format,
                            RenderAssetUsages::RENDER_WORLD,
                        ))
                    }
                }
            };
            match img {
                Ok(mut img) => {
                    img.sampler = sampler(flags);
                    let h = w
                        .textures
                        .entry(id)
                        .or_insert_with(|| p.images.reserve_handle())
                        .clone();
                    p.images.insert(&h, img);
                    w.retouch = 4;
                }
                Err(e) => warn!("game texture {id}: {e}"),
            }
        }
        op::MESH3D => {
            let (id, flags, nv, ni) = (r.u32(), r.u8(), r.u32() as usize, r.u32() as usize);
            let nv = nv.min(4_000_000);
            let pos: Vec<[f32; 3]> = (0..nv).map(|_| [r.f32(), r.f32(), r.f32()]).collect();
            let nrm: Vec<[f32; 3]> = (0..nv).map(|_| [r.f32(), r.f32(), r.f32()]).collect();
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::default(),
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm);
            if flags & op::MESHF_UV != 0 {
                mesh.insert_attribute(
                    Mesh::ATTRIBUTE_UV_0,
                    (0..nv).map(|_| [r.f32(), r.f32()]).collect::<Vec<_>>(),
                );
            }
            if flags & op::MESHF_UV1 != 0 {
                mesh.insert_attribute(
                    Mesh::ATTRIBUTE_UV_1,
                    (0..nv).map(|_| [r.f32(), r.f32()]).collect::<Vec<_>>(),
                );
            }
            if flags & op::MESHF_COLOR != 0 {
                mesh.insert_attribute(
                    Mesh::ATTRIBUTE_COLOR,
                    (0..nv)
                        .map(|_| [r.f32(), r.f32(), r.f32(), r.f32()])
                        .collect::<Vec<_>>(),
                );
            }
            if flags & op::MESHF_TANGENT != 0 {
                mesh.insert_attribute(
                    Mesh::ATTRIBUTE_TANGENT,
                    (0..nv)
                        .map(|_| [r.f32(), r.f32(), r.f32(), r.f32()])
                        .collect::<Vec<_>>(),
                );
            }
            let idx: Vec<u32> = (0..ni.min(12_000_000)).map(|_| r.u32()).collect();
            let idx: Vec<u32> = idx
                .chunks_exact(3)
                .filter(|t| t.iter().all(|&i| (i as usize) < nv))
                .flatten()
                .copied()
                .collect();
            mesh.insert_indices(Indices::U32(idx));
            if flags & op::MESHF_GEN_TANGENTS != 0 && flags & op::MESHF_UV != 0 {
                if let Err(e) = mesh.generate_tangents() {
                    warn!("game mesh {id}: tangents: {e}");
                }
            }
            match w.meshes.get(&id) {
                Some(h) => {
                    meshes.insert(h, mesh);
                }
                None => {
                    w.meshes.insert(id, meshes.add(mesh));
                }
            }
        }
        op::MATERIAL3D => {
            let (id, base, emissive, rough, metal, refl, alpha, cutoff, flags) = (
                r.u32(),
                lin(r),
                lin(r),
                r.f32(),
                r.f32(),
                r.f32(),
                r.u8(),
                r.f32(),
                r.u8(),
            );
            let (bt, nt, et) = (r.u32(), r.u32(), r.u32());
            let m = StandardMaterial {
                base_color: base.into(),
                emissive: LinearRgba::rgb(emissive.red, emissive.green, emissive.blue),
                perceptual_roughness: rough.clamp(0.045, 1.0),
                metallic: metal.clamp(0.0, 1.0),
                reflectance: refl.clamp(0.0, 1.0),
                alpha_mode: alpha_mode(alpha, cutoff),
                unlit: flags & op::MATF_UNLIT != 0,
                double_sided: flags & op::MATF_DOUBLE_SIDED != 0,
                cull_mode: if flags & op::MATF_DOUBLE_SIDED != 0 {
                    None
                } else {
                    Some(bevy::render::render_resource::Face::Back)
                },
                fog_enabled: flags & op::MATF_NO_FOG == 0,
                base_color_texture: w.texture(&mut p.images, bt),
                normal_map_texture: w.texture(&mut p.images, nt),
                emissive_texture: w.texture(&mut p.images, et),
                ..default()
            };
            match w.materials.get(&id) {
                Some(MatRef::Std(h)) => {
                    p.std.insert(h, m);
                }
                _ => {
                    w.materials.insert(id, MatRef::Std(p.std.add(m)));
                }
            }
        }
        op::MATERIAL_SHADER => {
            let (id, source) = (r.u32(), r.u8());
            let text = r.str().to_string();
            let (alpha, flags, n) = (r.u8(), r.u8(), (r.u8() as usize).min(material::MAX_PARAMS));
            let mut u = material::GameUniform::default();
            for i in 0..n {
                u.params[i] = Vec4::new(r.f32(), r.f32(), r.f32(), r.f32());
            }
            let tex = [r.u32(), r.u32(), r.u32(), r.u32()];
            let code = if source == op::SHADER_ASSET {
                files
                    .get(&text)
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .ok_or_else(|| format!("no shader asset {text}"))
            } else {
                Ok(text.clone())
            };
            let shader = code
                .and_then(|c| material::register(&mut p.shaders, &c, flags & op::MATF_VERTEX != 0));
            match shader {
                Ok(index) => {
                    u.misc = Vec4::new(
                        game_time_offset,
                        0.5,
                        if alpha == op::ALPHA_MASK { 1.0 } else { 0.0 },
                        0.0,
                    );
                    let [t0, t1, t2, t3] = tex.map(|t| w.texture(&mut p.images, t));
                    let m = GameMaterial {
                        u,
                        t0,
                        t1,
                        t2,
                        t3,
                        shader: index,
                        flags,
                        alpha: alpha_mode(alpha, 0.5),
                        serial: material::next_serial(),
                    };
                    w.materials.insert(id, MatRef::Game(p.game.add(m)));
                }
                Err(e) => {
                    error!(
                        "game material {id}: its WGSL failed; drawing the default material instead.\n{e}"
                    );
                    w.errors.push(id);
                    let fallback = w.default_material.clone().unwrap_or_default();
                    w.materials.insert(id, MatRef::Std(fallback));
                }
            }
        }
        op::MATERIAL_PARAMS => {
            let (id, first, count) = (r.u32(), r.u8() as usize, r.u8() as usize);
            let vals: Vec<Vec4> = (0..count)
                .map(|_| Vec4::new(r.f32(), r.f32(), r.f32(), r.f32()))
                .collect();
            match w.materials.get(&id) {
                Some(MatRef::Game(h)) => {
                    // Unchanged values: no write (a write re-prepares the
                    // material: a new uniform buffer and bind group).
                    let same = p.game.get(h).is_some_and(|m| {
                        vals.iter()
                            .enumerate()
                            .all(|(i, v)| m.u.params.get(first + i).is_none_or(|s| s == v))
                    });
                    if let Some(m) = p.game.get_mut(h).filter(|_| !same) {
                        for (i, v) in vals.into_iter().enumerate() {
                            if let Some(slot) = m.u.params.get_mut(first + i) {
                                *slot = v;
                            }
                        }
                    }
                }
                Some(MatRef::Std(h)) if w.default_material.as_ref() != Some(h) => {
                    let set = |m: &mut StandardMaterial| {
                        for (i, v) in vals.iter().enumerate() {
                            match first + i {
                                0 => m.base_color = LinearRgba::new(v.x, v.y, v.z, v.w).into(),
                                1 => m.emissive = LinearRgba::rgb(v.x, v.y, v.z),
                                _ => {}
                            }
                        }
                    };
                    // Compared first: get_mut alone re-prepares it.
                    let changed = p.std.get(h).is_some_and(|m| {
                        let (base, emissive) = (m.base_color, m.emissive);
                        let mut c = StandardMaterial {
                            base_color: base,
                            emissive,
                            ..default()
                        };
                        set(&mut c);
                        c.base_color != base || c.emissive != emissive
                    });
                    if changed {
                        if let Some(m) = p.std.get_mut(h) {
                            set(m);
                        }
                    }
                }
                _ => {}
            }
        }
        op::MATERIAL_TEXTURE => {
            let (id, slot, tex) = (r.u32(), r.u8() as usize, r.u32());
            if let Some(MatRef::Game(h)) = w.materials.get(&id).cloned() {
                let t = w.texture(&mut p.images, tex);
                if let Some(m) = p.game.get_mut(&h) {
                    if let Some(s) = m.textures_mut().into_iter().nth(slot) {
                        *s = t;
                    }
                }
            }
        }
        op::SPAWN3D => {
            let (id, parent, mesh, mat) = (r.u32(), r.u32(), r.u32(), r.u32());
            let tf = read_tf(r);
            let (flags, bits) = (r.u8(), r.u32());
            let vis = if flags & op::NODEF_VISIBLE != 0 {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
            let mut e = commands.spawn((tf, vis, Node3d, crate::modules::ModuleNode));
            if mesh != 0 {
                e.insert(Mesh3d(w.meshes.get(&mesh).cloned().unwrap_or_default()));
                insert_material(&mut e, &w.material(mat));
                node_flags(&mut e, flags, bits);
            }
            let entity = e.id();
            if let Some(p) = w.parent(commands, nodes, parent) {
                commands.entity(p).add_child(entity);
            }
            nodes.insert(id, entity);
        }
        op::TRANSFORM3D => {
            let id = r.u32();
            let tf = read_tf(r);
            if let Some(&e) = nodes.get(&id) {
                commands.entity(e).insert(tf);
            }
        }
        op::SET_MESH3D => {
            let (id, mesh, mat) = (r.u32(), r.u32(), r.u32());
            if let Some(&e) = nodes.get(&id) {
                let mut ec = commands.entity(e);
                if let Some(h) = (mesh != 0).then(|| w.meshes.get(&mesh).cloned()).flatten() {
                    ec.insert(Mesh3d(h));
                }
                if mat != 0 {
                    insert_material(&mut ec, &w.material(mat));
                }
            }
        }
        op::INSTANCES3D => {
            let (id, parent, mesh, mat, flags, bits, count) = (
                r.u32(),
                r.u32(),
                r.u32(),
                r.u32(),
                r.u8(),
                r.u32(),
                (r.u32() as usize).min(100_000),
            );
            let group = commands
                .spawn((
                    Transform::default(),
                    Visibility::Inherited,
                    Node3d,
                    crate::modules::ModuleNode,
                ))
                .id();
            if let Some(p) = w.parent(commands, nodes, parent) {
                commands.entity(p).add_child(group);
            }
            let (mesh, m) = (
                w.meshes.get(&mesh).cloned().unwrap_or_default(),
                w.material(mat),
            );
            let hideable = match &m {
                MatRef::Std(_) => true,
                MatRef::Game(h) => p
                    .game
                    .get(h)
                    .is_some_and(|g| g.flags & op::MATF_VERTEX == 0),
            };
            let mut kids = Vec::with_capacity(count);
            for _ in 0..count {
                let tf = read_tf(r);
                let mut e = commands.spawn((
                    parked_visibility(&tf, hideable),
                    tf,
                    Mesh3d(mesh.clone()),
                    Node3d,
                ));
                insert_material(&mut e, &m);
                node_flags(&mut e, flags, bits);
                kids.push(e.id());
            }
            commands.entity(group).add_children(&kids);
            if flags & op::NODEF_VISIBLE == 0 {
                commands.entity(group).insert(Visibility::Hidden);
            }
            w.instances.insert(id, (kids, hideable));
            nodes.insert(id, group);
        }
        op::INSTANCES3D_SET => {
            let (id, first, count) = (r.u32(), r.u32() as usize, (r.u32() as usize).min(100_000));
            let (kids, hideable) = w
                .instances
                .get(&id)
                .map_or((None, false), |(k, h)| (Some(k), *h));
            for i in 0..count {
                let tf = read_tf(r);
                if let Some(&e) = kids.and_then(|k| k.get(first + i)) {
                    commands
                        .entity(e)
                        .insert((parked_visibility(&tf, hideable), tf));
                }
            }
        }
        op::LIGHT3D => {
            let (id, parent, kind, color) = (r.u32(), r.u32(), r.u8(), lin(r));
            let (intensity, range, radius, inner, outer, shadows, dist) =
                (r.f32(), r.f32(), r.f32(), r.f32(), r.f32(), r.u8(), r.f32());
            let (pos, rot) = (v3(r), quat(r));
            let color: Color = LinearRgba::rgb(color.red, color.green, color.blue).into();
            let tf = Transform {
                translation: finite(pos, Vec3::ZERO),
                rotation: rot,
                ..default()
            };
            let mut e = commands.spawn((
                tf,
                Visibility::Inherited,
                Node3d,
                crate::modules::ModuleNode,
            ));
            match kind {
                op::LIGHT_POINT => {
                    e.insert(PointLight {
                        color,
                        intensity,
                        range: range.max(0.01),
                        radius,
                        shadows_enabled: shadows > 0,
                        ..default()
                    });
                }
                op::LIGHT_SPOT => {
                    let outer = outer.to_radians().clamp(0.01, 1.5);
                    e.insert(SpotLight {
                        color,
                        intensity,
                        range: range.max(0.01),
                        radius,
                        shadows_enabled: shadows > 0,
                        inner_angle: inner.to_radians().clamp(0.0, outer),
                        outer_angle: outer,
                        ..default()
                    });
                }
                _ => {
                    let cascades = shadows.min(2) as usize;
                    let dist = if dist > 0.0 { dist } else { 40.0 };
                    e.insert((
                        DirectionalLight {
                            color,
                            illuminance: intensity,
                            shadows_enabled: cascades > 0,
                            ..default()
                        },
                        CascadeShadowConfigBuilder {
                            num_cascades: cascades.max(1),
                            maximum_distance: dist,
                            first_cascade_far_bound: if cascades > 1 { dist * 0.3 } else { dist },
                            minimum_distance: 0.1,
                            ..default()
                        }
                        .build(),
                    ));
                }
            }
            let entity = e.id();
            if let Some(p) = w.parent(commands, nodes, parent) {
                commands.entity(p).add_child(entity);
            }
            nodes.insert(id, entity);
        }
        op::VIEW3D => {
            let (id, mode, scale, vw, vh, flags, clear, bits, plane_y) = (
                r.u32(),
                r.u8(),
                r.f32(),
                r.u32(),
                r.u32(),
                r.u8(),
                lin(r),
                r.u32(),
                r.f32(),
            );
            let (pos, rot, fov) = (v3(r), quat(r), r.f32());
            let cfg = ViewCfg {
                mode,
                scale,
                size: UVec2::new(vw.min(4096), vh.min(4096)),
                flags,
                clear,
                layers: bits,
                plane_y,
                pos: finite(pos, Vec3::ZERO),
                rot,
                fov_y: fov.clamp(5.0, 150.0).to_radians(),
            };
            // Its texture handle exists from now on (materials may use it).
            w.texture(&mut p.images, id);
            match w.views.get_mut(&id) {
                Some(v) => {
                    v.cfg = cfg;
                    v.changed = true;
                }
                None => {
                    w.views.insert(
                        id,
                        ViewState {
                            cfg,
                            entity: None,
                            size: UVec2::ZERO,
                            changed: true,
                        },
                    );
                }
            }
        }
        op::PAINT_TARGET
        | op::PAINT_STAMPS
        | op::PAINT_BRUSH
        | op::PAINT_REGION
        | op::PAINT_CLEAR => {
            paint::apply_op(code, r, w, &mut p.images, files);
        }
        op::AVATAR3D
        | op::AVATAR3D_PLACE
        | op::AVATAR3D_POSE
        | op::AVATAR3D_MOOD
        | op::AVATAR3D_LIMB
        | op::AVATAR3D_BODY
        | op::PLAYER_CARD
        | op::PLAYER_CARD_LIGHT => {
            avatar::apply_op(code, r, w, &mut p.images);
        }
        op::ATTACH3D => {
            let (node, slot, joint, offset, flags) = (r.u32(), r.u8(), r.u8(), v3(r), r.u8());
            match nodes.get(&node) {
                Some(&e)
                    if (slot as usize) < crate::pose::MAX_PLAYERS
                        && (joint as usize) < op::JOINTS =>
                {
                    w.attach.insert(
                        node,
                        (
                            e,
                            slot as usize,
                            joint as usize,
                            finite(offset, Vec3::ZERO),
                            flags,
                        ),
                    );
                }
                _ => {
                    w.attach.remove(&node);
                }
            }
        }
        _ => {}
    }
}

/// Raw RGBA8 texture payloads (TEXTURE3D, TEXSRC_RGBA8) are bytes, not
/// UTF-8: read them here (the generic arm above can't use `str`).
pub fn read_raw_texture(r: &mut Reader) -> (u32, u32, Vec<u8>) {
    let (w, h, n) = (r.u32(), r.u32(), r.u32() as usize);
    let start = r.at.min(r.data.len());
    let end = (r.at.saturating_add(n)).min(r.data.len());
    let bytes = r.data[start..end].to_vec();
    r.at = r.at.saturating_add(n);
    (w, h, bytes)
}

// ---- the present pass ---------------------------------------------------

#[derive(ShaderType, Clone, Copy, Debug, Default)]
pub struct PresentParams {
    /// w, h, 1/w, 1/h of the 3D target.
    pub src: Vec4,
    /// x mode (1 sharp), y sharpness, z vignette, w vignette softness.
    pub misc: Vec4,
    pub lift: Vec4,
    pub gamma: Vec4,
    /// rgb gain, w contrast.
    pub gain: Vec4,
    /// rgb tint, w saturation.
    pub tint: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct PresentMaterial {
    #[uniform(0)]
    pub p: PresentParams,
    #[texture(1)]
    #[sampler(2)]
    pub src: Handle<Image>,
}

impl Material2d for PresentMaterial {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Handle(PRESENT_SHADER)
    }
    fn alpha_mode(&self) -> AlphaMode2d {
        AlphaMode2d::Opaque
    }
}

/// The present pass's upscaler (present.wgsl): 1 Catmull-Rom with
/// deringing and adaptive sharpening (the default); render_exp picks 2
/// SGSR 1 or 0 bilinear for comparisons and phone measurements.
fn upscale_mode() -> f32 {
    use crate::render_exp::{FULL_RES_3D, RENDER_EXP, UPSCALE_BILINEAR, UPSCALE_SGSR};
    let bits = RENDER_EXP.load(std::sync::atomic::Ordering::Relaxed);
    // At full resolution a plain copy (the reference shots).
    if bits & (FULL_RES_3D | UPSCALE_BILINEAR) != 0 {
        0.0
    } else if bits & UPSCALE_SGSR != 0 {
        2.0
    } else {
        1.0
    }
}

fn present_params(w: &World3d) -> PresentParams {
    let s = w.target_size.as_vec2().max(Vec2::ONE);
    let g = &w.grade;
    PresentParams {
        src: Vec4::new(s.x, s.y, 1.0 / s.x, 1.0 / s.y),
        misc: Vec4::new(upscale_mode(), w.sharpen, g.vignette, g.softness),
        lift: g.lift.extend(0.0),
        gamma: g.gamma.max(Vec3::splat(0.05)).extend(0.0),
        gain: g.gain.extend(g.contrast),
        tint: g.tint.extend(g.saturation),
    }
}

fn tonemapping(t: u8) -> Tonemapping {
    match t {
        op::TONEMAP_NONE => Tonemapping::None,
        op::TONEMAP_REINHARD => Tonemapping::Reinhard,
        op::TONEMAP_ACES => Tonemapping::AcesFitted,
        op::TONEMAP_AGX => Tonemapping::AgX,
        op::TONEMAP_BLENDER => Tonemapping::BlenderFilmic,
        _ => Tonemapping::TonyMcMapface,
    }
}

fn distance_fog(f: &FogCfg) -> DistanceFog {
    let falloff = match f.mode {
        op::FOG_LINEAR => FogFalloff::Linear {
            start: f.a,
            end: f.b.max(f.a + 0.01),
        },
        op::FOG_EXP => FogFalloff::Exponential {
            density: f.a.max(0.0),
        },
        op::FOG_EXP2 => FogFalloff::ExponentialSquared {
            density: f.a.max(0.0),
        },
        _ => FogFalloff::Atmospheric {
            extinction: Vec3::splat(f.a.max(0.0)),
            inscattering: Vec3::splat(f.b.max(0.0)),
        },
    };
    DistanceFog {
        color: f.color.into(),
        directional_light_color: f.sun.into(),
        directional_light_exponent: f.sun_exponent.max(1.0),
        falloff,
    }
}

/// Whether the GPU can take 2x MSAA on the 3D views' HDR colour format
/// (Rgba16Float): 0 not yet known, 1 yes, 2 no. WebGPU only promises 1x and
/// 4x; the Pixel 9a's Mali refuses 2x, and asking for it crashed the app as
/// a game opened (wgpu validation error on 'main_texture_sampled').
static HDR_MSAA2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Finds out once, from the adapter, whether 2x is allowed (see [`HDR_MSAA2`]).
fn probe_hdr_msaa(adapter: Option<Res<bevy::render::renderer::RenderAdapter>>) {
    use std::sync::atomic::Ordering;
    if HDR_MSAA2.load(Ordering::Relaxed) != 0 {
        return;
    }
    if let Some(a) = adapter {
        let ok = a
            .get_texture_format_features(bevy::render::render_resource::TextureFormat::Rgba16Float)
            .flags
            .sample_count_supported(2);
        HDR_MSAA2.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
        info!(
            "scene3d: 2x anti-aliasing {}",
            if ok {
                "available"
            } else {
                "not available on this GPU: 4x instead"
            }
        );
    }
}

fn msaa(n: u8) -> Msaa {
    msaa_for(n, HDR_MSAA2.load(std::sync::atomic::Ordering::Relaxed) == 1)
}

/// A game's anti-aliasing ask, as the GPU allows: 2x becomes 4x (cheap on
/// tile-based phone GPUs) where 2x isn't supported, or isn't known yet.
fn msaa_for(n: u8, two_ok: bool) -> Msaa {
    match n {
        2 if two_ok => Msaa::Sample2,
        2 | 4 => Msaa::Sample4,
        _ => Msaa::Off,
    }
}

/// The main camera's and the views' transforms for this frame.
fn view_transform(main: &CameraCfg, v: &ViewCfg) -> (Transform, f32) {
    match v.mode {
        op::VIEW_MIRROR => {
            let pos = Vec3::new(main.pos.x, 2.0 * v.plane_y - main.pos.y, main.pos.z);
            let f = main.rot * Vec3::NEG_Z;
            let f = Vec3::new(f.x, -f.y, f.z);
            (
                Transform::from_translation(pos).looking_to(f, Vec3::Y),
                main.fov_y,
            )
        }
        op::VIEW_FREE => (
            Transform {
                translation: v.pos,
                rotation: v.rot,
                ..default()
            },
            v.fov_y,
        ),
        _ => (
            Transform {
                translation: main.pos,
                rotation: main.rot,
                ..default()
            },
            main.fov_y,
        ),
    }
}

/// Writes a camera's projection only if it differs.
fn set_projection(proj: &mut Mut<Projection>, new: Projection) {
    let same = match (&**proj, &new) {
        (Projection::Perspective(a), Projection::Perspective(b)) => {
            a.fov == b.fov && a.near == b.near && a.far == b.far && a.aspect_ratio == b.aspect_ratio
        }
        _ => false,
    };
    if !same {
        **proj = new;
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_scene(
    mut commands: Commands,
    real: Res<Time<Real>>,
    mut w: ResMut<World3d>,
    windows: Query<&Window, With<PrimaryWindow>>,
    field: Res<crate::pose::PlayField>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut presents: ResMut<Assets<PresentMaterial>>,
    mut ambient: ResMut<AmbientLight>,
    mut cams: Query<
        (
            &mut Transform,
            &mut Projection,
            Option<&RenderLayers>,
            &mut Camera,
        ),
        With<Camera3d>,
    >,
    (mut game, mut std, mut people): (
        ResMut<Assets<GameMaterial>>,
        ResMut<Assets<StandardMaterial>>,
        ResMut<Assets<card::PersonMat>>,
    ),
) {
    // Rebind materials for a few frames after an image was replaced under
    // their handle (the new texture is on the GPU by then).
    if w.retouch > 0 {
        w.retouch -= 1;
        let ids: Vec<_> = game.ids().collect();
        for id in ids {
            game.get_mut(id);
        }
        let ids: Vec<_> = std.ids().collect();
        for id in ids {
            std.get_mut(id);
        }
        let ids: Vec<_> = people.ids().collect();
        for id in ids {
            people.get_mut(id);
        }
    }
    let mut retouch = false;
    let w = &mut *w;
    let hide = w.on && w.draws_players();
    if crate::avatar::hidden_for_3d() != hide {
        crate::avatar::HIDDEN_FOR_3D.store(hide, std::sync::atomic::Ordering::Relaxed);
    }
    crate::avatar::SCENE_3D_ON.store(w.on, std::sync::atomic::Ordering::Relaxed);
    if !w.on {
        if let Some(e) = w.main_camera.take() {
            commands.entity(e).despawn_recursive();
        }
        for c in w.extra_cams.iter_mut().flatten() {
            if let Some(e) = c.entity.take() {
                commands.entity(e).despawn_recursive();
            }
        }
        if let Some(e) = w.present.take() {
            commands.entity(e).despawn_recursive();
        }
        for v in w.views.values_mut() {
            if let Some(e) = v.entity.take() {
                commands.entity(e).despawn_recursive();
            }
        }
        return;
    }
    // The 3D target: the window's size times the render scale.
    let Ok(window) = windows.get_single() else {
        return;
    };
    // A game's own scale as it is; the default one follows the heat.
    let governed = w
        .governor
        .update(crate::thermal::level(), real.delta_secs().min(0.5));
    let full = crate::render_exp::RENDER_EXP.load(std::sync::atomic::Ordering::Relaxed)
        & crate::render_exp::FULL_RES_3D
        != 0;
    let scale = if full {
        1.0
    } else if w.render_scale > 0.0 {
        w.render_scale
    } else {
        governed
    }
    .clamp(0.25, 1.0);
    let size = (Vec2::new(
        window.physical_width() as f32,
        window.physical_height() as f32,
    ) * scale)
        .round()
        .as_uvec2()
        .max(UVec2::splat(16));
    let resized = size != w.target_size;
    if resized {
        w.target_size = size;
        // A new image (not a new asset under the old handle): a material
        // bound to the old texture isn't rebound when its image changes,
        // and the present pass then showed the first target forever.
        w.target = Some(images.add(target_image(size, false)));
        w.dirty = true;
        w.retouch = 4;
        for v in w.views.values_mut() {
            v.changed = true;
        }
    }
    let target = w.target.clone().unwrap_or_default();
    let fog = w.fog.as_ref().map(distance_fog);
    let bevy_bloom = crate::render_exp::RENDER_EXP.load(std::sync::atomic::Ordering::Relaxed)
        & crate::render_exp::BEVY_BLOOM
        != 0;
    if bevy_bloom != w.bevy_bloom {
        w.bevy_bloom = bevy_bloom;
        w.dirty = true;
    }

    // The main camera (in its part of the screen when split), then the
    // others drawn after it into the same picture (split screen, op
    // CAMERA3D_VIEW): each with its own shadows, fog, bloom and grade.
    let main_vp = w.camera_rect.map(|r| viewport_of(r, size));
    let dirty = w.dirty;
    let main_cfg = w.camera;
    let main_entity = if dirty || w.main_camera.is_none() {
        None
    } else {
        w.main_camera
    };
    let mut cams_now: Vec<(CameraCfg, Option<Viewport>, isize, Option<Entity>, usize)> =
        vec![(main_cfg, main_vp, -10, main_entity, usize::MAX)];
    for (k, c) in w.extra_cams.iter().enumerate() {
        if let Some(c) = c {
            let entity = if dirty { None } else { c.entity };
            cams_now.push((
                c.cfg,
                Some(viewport_of(c.rect, size)),
                -9 + k as isize,
                entity,
                k,
            ));
        }
    }
    for (cfg, vp, order, entity, extra) in cams_now {
        let cam_tf = Transform {
            translation: cfg.pos,
            rotation: cfg.rot,
            ..default()
        };
        let px = vp
            .as_ref()
            .map_or(size, |v| v.physical_size)
            .max(UVec2::ONE);
        let projection = Projection::Perspective(PerspectiveProjection {
            fov: cfg.fov_y,
            near: cfg.near,
            far: cfg.far,
            aspect_ratio: px.x as f32 / px.y as f32,
        });
        match entity.and_then(|e| cams.get_mut(e).ok().map(|q| (e, q))) {
            Some((e, (mut t, mut proj, l, mut camera))) => {
                if *t != cam_tf {
                    *t = cam_tf;
                }
                // Written only when they change: a changed projection,
                // viewport or layers makes Bevy redo the camera's frustum
                // and more.
                set_projection(&mut proj, projection);
                let key = |v: &Option<Viewport>| {
                    v.as_ref().map(|v| (v.physical_position, v.physical_size))
                };
                if key(&camera.viewport) != key(&vp) {
                    camera.viewport = vp;
                }
                if l.is_none_or(|l| *l != layers(cfg.layers)) {
                    commands.entity(e).insert(layers(cfg.layers));
                }
            }
            None => {
                // The first camera clears the picture; the others draw over
                // it in their own parts.
                let clear = if extra == usize::MAX {
                    ClearColorConfig::Custom(w.clear.into())
                } else {
                    ClearColorConfig::None
                };
                let e = if extra == usize::MAX {
                    w.camera_entity(&mut commands)
                } else {
                    let slot = w.extra_cams[extra].as_mut().expect("extra camera");
                    *slot.entity.get_or_insert_with(|| {
                        commands
                            .spawn((
                                Transform::default(),
                                Visibility::default(),
                                Node3d,
                                StateScoped(crate::launcher::Mode::Module),
                            ))
                            .id()
                    })
                };
                let mut ec = commands.entity(e);
                ec.insert((
                    Camera3d::default(),
                    Camera {
                        hdr: true,
                        order,
                        target: RenderTarget::Image(target.clone()),
                        clear_color: clear,
                        viewport: vp,
                        ..default()
                    },
                    projection,
                    cam_tf,
                    tonemapping(w.post.tonemap),
                    DebandDither::Enabled,
                    msaa(w.msaa),
                    layers(cfg.layers),
                    Exposure {
                        ev100: Exposure::default().ev100 - w.post.exposure_ev,
                    },
                ));
                if w.post.bloom > 0.0 {
                    let b = Bloom {
                        intensity: w.post.bloom,
                        low_frequency_boost: w.post.bloom_boost.clamp(0.0, 1.0),
                        prefilter: BloomPrefilter {
                            threshold: w.post.bloom_threshold.max(0.0),
                            threshold_softness: 0.3,
                        },
                        ..Bloom::NATURAL
                    };
                    // Bevy's bloom, drawn without its per-frame GPU objects
                    // (bloom.rs); Bevy's own node only for comparisons.
                    if w.bevy_bloom {
                        ec.remove::<bloom::DadBloom>().insert(b);
                    } else {
                        ec.remove::<Bloom>().insert(bloom::DadBloom(b));
                    }
                } else {
                    ec.remove::<(Bloom, bloom::DadBloom)>();
                }
                match &fog {
                    Some(f) => {
                        ec.insert(f.clone());
                    }
                    None => {
                        ec.remove::<DistanceFog>();
                    }
                }
                if extra == usize::MAX {
                    if let Some((c, b)) = w.ambient {
                        *ambient = AmbientLight {
                            color: c.into(),
                            brightness: b,
                        };
                    }
                }
            }
        }
    }
    if let Some((c, b)) = w.ambient {
        if ambient.color != Color::from(c) || ambient.brightness != b {
            *ambient = AmbientLight {
                color: c.into(),
                brightness: b,
            };
        }
    }

    // The present quad on the 2D camera (under every 2D node).
    let params = present_params(w);
    match (&w.present, &w.present_material) {
        (Some(e), Some(m)) => {
            // The upscaler can change with render_exp (comparison shots).
            let mode_changed = presents
                .get(m)
                .is_some_and(|mat| mat.p.misc.x != params.misc.x);
            if w.dirty || resized || mode_changed {
                if let Some(mat) = presents.get_mut(m) {
                    mat.p = params;
                    mat.src = target.clone();
                }
            }
            // A new quad only when the field's size changes (re-adding
            // it every frame re-uploaded a mesh per frame).
            if w.present_size != field.size {
                w.present_size = field.size;
                commands.entity(*e).insert(Mesh2d(
                    meshes.add(Rectangle::new(field.size.x, field.size.y)),
                ));
            }
        }
        _ => {
            let m = presents.add(PresentMaterial {
                p: params,
                src: target.clone(),
            });
            w.present_material = Some(m.clone());
            w.present_size = field.size;
            w.present = Some(
                commands
                    .spawn((
                        Mesh2d(meshes.add(Rectangle::new(field.size.x, field.size.y))),
                        MeshMaterial2d(m),
                        Transform::from_xyz(0.0, 0.0, PRESENT_Z),
                        Visibility::Inherited,
                        Node3d,
                        StateScoped(crate::launcher::Mode::Module),
                    ))
                    .id(),
            );
        }
    }
    w.dirty = false;

    // Views: textures and cameras. A following view follows its main
    // camera (VIEWF_CAMERA: split screen's, 0 the main one), sized to that
    // camera's part of the screen.
    let main = w.camera;
    let followed = |k: usize, w: &World3d| -> (CameraCfg, UVec2) {
        let part =
            |rect: Option<[f32; 4]>| rect.map_or(size, |r| viewport_of(r, size).physical_size);
        match k
            .checked_sub(1)
            .and_then(|i| w.extra_cams.get(i))
            .and_then(|c| c.as_ref())
        {
            Some(c) => (c.cfg, part(Some(c.rect))),
            None => (main, part(w.camera_rect)),
        }
    };
    let follow: HashMap<u32, (CameraCfg, UVec2)> = w
        .views
        .iter()
        .map(|(&id, v)| {
            (
                id,
                followed(
                    ((v.cfg.flags & op::VIEWF_CAMERA) >> op::VIEWF_CAMERA_SHIFT) as usize,
                    w,
                ),
            )
        })
        .collect();
    let mut removed = Vec::new();
    // Views draw in the order they were made (by id), all before the main view.
    let mut ids: Vec<u32> = w.views.keys().copied().collect();
    ids.sort_unstable();
    for (&id, v) in w.views.iter_mut() {
        let order = -1000 + ids.iter().position(|i| *i == id).unwrap_or(0) as isize;
        if v.cfg.mode == op::VIEW_OFF {
            if let Some(e) = v.entity.take() {
                commands.entity(e).despawn_recursive();
            }
            removed.push(id);
            continue;
        }
        let (cam, part) = follow.get(&id).copied().unwrap_or((main, size));
        let (tf, fov) = view_transform(&cam, &v.cfg);
        // A following view of a split camera is that camera's part of the
        // screen times its scale (Bevy takes a camera's aspect from its
        // target, so the texture must have the part's shape), the width in
        // steps of 1/16 of the screen: a sliding divider reallocates it a
        // few times, not every frame.
        let base = if v.cfg.mode == op::VIEW_FREE || part == size {
            size
        } else {
            let step = (size.x / 16).max(1);
            UVec2::new(
                ((part.x + step / 2) / step * step).clamp(step, size.x),
                part.y,
            )
        };
        let vsize = if v.cfg.scale > 0.0 {
            (base.as_vec2() * v.cfg.scale.min(2.0)).round().as_uvec2()
        } else {
            v.cfg.size
        }
        .max(UVec2::splat(8));
        let aspect = vsize.x as f32 / vsize.y as f32;
        let handle = w.textures.get(&id).cloned().unwrap_or_default();
        if vsize != v.size {
            v.size = vsize;
            images.insert(
                &handle,
                target_image(vsize, v.cfg.flags & op::VIEWF_HDR != 0),
            );
            retouch = true;
        }
        let projection = Projection::Perspective(PerspectiveProjection {
            fov,
            near: cam.near,
            far: cam.far,
            aspect_ratio: aspect,
        });
        match v.entity {
            Some(e) if !v.changed => {
                if let Ok((mut t, mut proj, _, _)) = cams.get_mut(e) {
                    t.set_if_neq(tf);
                    set_projection(&mut proj, projection);
                }
            }
            _ => {
                let e = *v.entity.get_or_insert_with(|| {
                    commands
                        .spawn((Node3d, StateScoped(crate::launcher::Mode::Module)))
                        .id()
                });
                let mut ec = commands.entity(e);
                ec.insert((
                    Camera3d::default(),
                    Camera {
                        hdr: v.cfg.flags & op::VIEWF_HDR != 0,
                        order,
                        target: RenderTarget::Image(handle.clone()),
                        clear_color: ClearColorConfig::Custom(v.cfg.clear.into()),
                        ..default()
                    },
                    projection,
                    tf,
                    Tonemapping::None,
                    Msaa::Off,
                    layers(v.cfg.layers),
                ));
                if v.cfg.flags & op::VIEWF_DEPTH != 0 {
                    ec.insert(DepthPrepass);
                } else {
                    ec.remove::<DepthPrepass>();
                }
                match &fog {
                    Some(f) => {
                        ec.insert(f.clone());
                    }
                    None => {
                        ec.remove::<DistanceFog>();
                    }
                }
                v.changed = false;
            }
        }
    }
    for id in removed {
        w.views.remove(&id);
    }
    if retouch {
        w.retouch = 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heat_steps_the_default_scale_down_and_back_with_hysteresis() {
        let mut g = ScaleGovernor::default();
        let dt = 1.0 / 30.0;
        assert_eq!(g.update(0, dt), SCALE_STEPS[0]);
        // Warm: one step at once, a second after a minute still warm.
        assert_eq!(g.update(1, dt), SCALE_STEPS[1]);
        for _ in 0..(30 * 59) {
            g.update(1, dt);
        }
        assert_eq!(g.step, 1);
        for _ in 0..(30 * 2) {
            g.update(1, dt);
        }
        assert_eq!(g.step, 2);
        // Cool for less than COOL_SECS, warm a moment, cool again: no flicker.
        for _ in 0..(30 * 30) {
            g.update(0, dt);
        }
        g.update(1, dt);
        for _ in 0..(30 * 30) {
            g.update(0, dt);
        }
        assert_eq!(g.step, 2);
        // A long cool spell: one step up per COOL_SECS.
        for _ in 0..(30 * 46) {
            g.update(0, dt);
        }
        assert_eq!(g.step, 1);
        for _ in 0..(30 * 46) {
            g.update(0, dt);
        }
        assert_eq!(g.update(0, dt), SCALE_STEPS[0]);
    }

    #[test]
    fn two_x_msaa_only_where_the_gpu_allows_it() {
        assert_eq!(msaa_for(2, true), Msaa::Sample2);
        // The Pixel's Mali: never ask for 2x on the HDR format.
        assert_eq!(msaa_for(2, false), Msaa::Sample4);
        assert_eq!(msaa_for(4, false), Msaa::Sample4);
        assert_eq!(msaa_for(1, false), Msaa::Off);
        assert_eq!(msaa_for(0, true), Msaa::Off);
    }

    /// 2x MSAA crashed the Pixel twice (2D, then 3D): only the guarded
    /// paths may ask for it. Anything else asking for Sample2 fails here.
    #[test]
    fn nothing_else_asks_for_2x_msaa() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let allowed = ["scene3d/mod.rs", "thermal.rs", "dev.rs"];
        let mut stack = vec![root.clone()];
        let mut bad = Vec::new();
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let rel = p
                        .strip_prefix(&root)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/");
                    let text = std::fs::read_to_string(&p).unwrap();
                    if text.contains("Sample2") && !allowed.contains(&rel.as_str()) {
                        bad.push(rel);
                    }
                }
            }
        }
        assert!(
            bad.is_empty(),
            "2x MSAA asked for outside the guarded paths: {bad:?}"
        );
    }
}
