//! The players' camera cut-outs in the 3D scene (ops PLAYER_CARD,
//! PLAYER_CARD_LIGHT), from an earlier proof of concept: a camera-facing card per
//! player, relit to the scene (matte-derived normals, wrap diffuse from the
//! key light, sky/ground fill, a rim where the key is behind them, light
//! wrap, a de-lighting gain), grounded by a sun-projected, contact-hardening
//! shadow and a contact pool, depth-tested so the scene passes in front of
//! and behind them; outlined in the player's colour (which also hides
//! matte noise); optionally painted (a paint target over the matte).
//!
//! Where the matte comes from:
//! - Desktop: an offline matte of your own recorded frames (made with the
//!   MediaPipe selfie segmenter, Apache-2.0, by a tool not included here):
//!   `DAD_CUTOUTS=<dir>` with `p<slot>.png` (sRGB, alpha = matte) and
//!   `p<slot>_h.png` (the "bulge" height map), or `solo.png` for a lone
//!   player. Pictures of people: keep them local, never commit them.
//! - Phone: **TODO, needs the phone test.** The LiteRT/NPU selfie
//!   segmenter (Apache-2.0) on the camera frame, one pass, pixels assigned
//!   to players by their pose boxes, a temporal filter on the matte, the
//!   crop uploaded per frame. Until then a card has no matte and isn't
//!   drawn (the game's avatar fallback applies).

use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
use bevy::pbr::{MaterialPipeline, MaterialPipelineKey, NotShadowCaster, NotShadowReceiver};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    AsBindGroup, Extent3d, RenderPipelineDescriptor, ShaderRef, ShaderType,
    SpecializedMeshPipelineError, TextureDimension, TextureFormat,
};
use dadtainment_sdk::protocol::{Reader, op};

use super::World3d;
use super::avatar::{KP, L_AN, L_HIP, LANDMARKS, NOSE, R_AN, R_HIP};
use crate::pose::{MAX_PLAYERS, Players};

const PERSON_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x3c55_8e21_9a07_4b6d_a1f3_5e2c_7d90_4b31);
const SHADOW_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x3c55_8e21_9a07_4b6d_a1f3_5e2c_7d90_4b32);
/// Light from the scene's sun is in physical units (lux): the card shader
/// multiplies it by the view's exposure, as Bevy's PBR does, so cards
/// follow POST3D's exposure like everything else. (A fixed default
/// exposure washed cards out to white under bright suns or a raised EV.)
const PHYSICAL: f32 = 1.0;

#[derive(ShaderType, Clone, Copy, Default, Debug)]
pub struct PersonParams {
    key_dir: Vec4,
    key_col: Vec4,
    sky_col: Vec4,
    ground_col: Vec4,
    rim_col: Vec4,
    right: Vec4,
    up: Vec4,
    out_dir: Vec4,
    gain: Vec4,
    /// xy 1/size, z mode (1 cut-out, 2 silhouette), w normal strength.
    texel: Vec4,
    wrap_col: Vec4,
    /// rgb player colour, w outline (px).
    outline: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct PersonMat {
    #[uniform(0)]
    p: PersonParams,
    #[texture(1)]
    #[sampler(2)]
    cut: Handle<Image>,
    #[texture(3)]
    #[sampler(4)]
    height: Handle<Image>,
    #[texture(5)]
    #[sampler(6)]
    paint: Option<Handle<Image>>,
}

impl Material for PersonMat {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Handle(PERSON_SHADER)
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn specialize(
        _: &MaterialPipeline<Self>,
        d: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        d.primitive.cull_mode = None;
        // Depth-written where solid, so scene objects sort against the body.
        if let Some(ds) = d.depth_stencil.as_mut() {
            ds.depth_write_enabled = true;
        }
        Ok(())
    }
}

#[derive(ShaderType, Clone, Copy, Default, Debug)]
pub struct ShadowParams {
    col: Vec4,
    texel: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct CardShadowMat {
    #[uniform(0)]
    p: ShadowParams,
    #[texture(1)]
    #[sampler(2)]
    cut: Handle<Image>,
}

impl Material for CardShadowMat {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Handle(SHADOW_SHADER)
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn depth_bias(&self) -> f32 {
        2.0
    }
    fn specialize(
        _: &MaterialPipeline<Self>,
        d: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        d.primitive.cull_mode = None;
        Ok(())
    }
}

pub struct CardPlugin;

impl Plugin for CardPlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::load_internal_asset!(
            app,
            PERSON_SHADER,
            "card_person.wgsl",
            Shader::from_wgsl
        );
        bevy::asset::load_internal_asset!(
            app,
            SHADOW_SHADER,
            "card_shadow.wgsl",
            Shader::from_wgsl
        );
        app.add_plugins((
            MaterialPlugin::<PersonMat> {
                shadows_enabled: false,
                ..default()
            },
            MaterialPlugin::<CardShadowMat> {
                shadows_enabled: false,
                ..default()
            },
        ));
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CardCfg {
    pub mode: u8,
    pub height: f32,
    pub outline: f32,
    pub shadow: f32,
    pub rim: f32,
    pub paint: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct CardLight {
    pub from_sun: bool,
    pub key_dir: Vec3,
    pub key: LinearRgba,
    pub sky: LinearRgba,
    pub ground: LinearRgba,
    pub wrap: f32,
}

impl Default for CardLight {
    fn default() -> Self {
        CardLight {
            from_sun: true,
            key_dir: Vec3::new(-0.6, 0.5, -0.3).normalize(),
            key: LinearRgba::WHITE,
            sky: LinearRgba::rgb(0.4, 0.5, 0.8),
            ground: LinearRgba::rgb(0.4, 0.3, 0.25),
            wrap: 0.35,
        }
    }
}

/// A loaded cut-out: colour + matte, its height map, size, mean colour.
pub struct Cut {
    cut: Handle<Image>,
    height: Handle<Image>,
    size: Vec2,
    mean: Vec3,
}

#[derive(Default)]
pub struct CardSlot {
    card: Option<Entity>,
    shadow: Option<Entity>,
    pool: Option<Entity>,
    material: Option<Handle<PersonMat>>,
    shadow_mat: Option<Handle<CardShadowMat>>,
    cut: Option<Cut>,
    tried: bool,
    x: f32,
    /// What the shadow mesh was built for (rebuilt only when it changes).
    shadow_shape: Option<(Vec3, Vec3, f32)>,
    /// Fed live by the phone's segmenter (and its last cut-out's serial,
    /// frames left to rebind the material).
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    live: bool,
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    serial: u64,
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    touch: u8,
}

#[derive(Default)]
pub struct Cards {
    pub cfg: [Option<CardCfg>; MAX_PLAYERS],
    pub light: CardLight,
    pub slots: [CardSlot; MAX_PLAYERS],
    pub joints_out: [Option<[Transform; op::JOINTS]>; MAX_PLAYERS],
    /// The cut-out textures games may sample (TEX_PLAYER_CARD + slot).
    textures: [Option<Handle<Image>>; MAX_PLAYERS],
    warned: bool,
}

impl Cards {
    pub fn any_on(&self) -> bool {
        self.cfg
            .iter()
            .any(|c| c.is_some_and(|c| c.mode != op::CARD_OFF))
    }

    pub fn texture(&mut self, images: &mut Assets<Image>, slot: usize) -> Handle<Image> {
        self.textures[slot.min(MAX_PLAYERS - 1)]
            .get_or_insert_with(|| images.reserve_handle())
            .clone()
    }
}

pub fn apply_op(code: u8, r: &mut Reader, w: &mut World3d, _images: &mut Assets<Image>) {
    match code {
        op::PLAYER_CARD => {
            let (slot, mode, height, outline, shadow, rim, paint) =
                (r.u8(), r.u8(), r.f32(), r.f32(), r.f32(), r.f32(), r.u32());
            let fin = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { lo };
            let cfg = (mode != op::CARD_OFF).then_some(CardCfg {
                mode: mode.min(op::CARD_SILHOUETTE),
                height: fin(height, 0.0, 10.0),
                outline: fin(outline, 0.0, 16.0),
                shadow: fin(shadow, 0.0, 1.0),
                rim: fin(rim, 0.0, 4.0),
                paint,
            });
            for s in super::avatar::slots(slot) {
                w.cards.cfg[s] = cfg;
            }
        }
        op::PLAYER_CARD_LIGHT => {
            let from_sun = r.u8() != 0;
            let key_dir = super::v3(r).normalize_or(Vec3::Y);
            w.cards.light = CardLight {
                from_sun,
                key_dir,
                key: super::lin(r),
                sky: super::lin(r),
                ground: super::lin(r),
                wrap: r.f32().clamp(0.0, 1.0),
            };
        }
        _ => {}
    }
}

/// The desktop's offline matte for a slot (see the module docs).
fn load_cut(
    slot: usize,
    alone: bool,
    images: &mut Assets<Image>,
    target: Handle<Image>,
) -> Option<Cut> {
    let dir = std::path::PathBuf::from(std::env::var("DAD_CUTOUTS").ok()?);
    let name = if alone && dir.join("solo.png").exists() {
        "solo".to_string()
    } else {
        format!("p{slot}")
    };
    let load = |file: String, srgb: bool| -> Option<Image> {
        let bytes = std::fs::read(dir.join(&file)).ok()?;
        Image::from_buffer(
            &bytes,
            ImageType::Extension("png"),
            CompressedImageFormats::NONE,
            srgb,
            ImageSampler::linear(),
            RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
        )
        .ok()
    };
    let cut = load(format!("{name}.png"), true)?;
    let height = load(format!("{name}_h.png"), false)?;
    // Alpha-weighted mean colour (for the de-lighting gain).
    let mut s = Vec3::ZERO;
    let mut n = 0.0;
    if cut.texture_descriptor.format == TextureFormat::Rgba8UnormSrgb {
        for px in cut.data.chunks_exact(4) {
            let a = px[3] as f32 / 255.0;
            if a > 0.5 {
                let c = Color::srgb_u8(px[0], px[1], px[2]).to_linear();
                s += Vec3::new(c.red, c.green, c.blue) * a;
                n += a;
            }
        }
    }
    let size = Vec2::new(cut.width() as f32, cut.height() as f32);
    images.insert(&target, cut);
    Some(Cut {
        cut: target,
        height: images.add(height),
        size,
        mean: if n > 0.0 { s / n } else { Vec3::splat(0.3) },
    })
}

fn radial_pool() -> Image {
    let n = 64u32;
    let mut data = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let a = (1.0 - (u * u + v * v).sqrt()).clamp(0.0, 1.0).powf(1.6);
            data.extend_from_slice(&[0, 0, 0, (a * 255.0) as u8]);
        }
    }
    Image::new(
        Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// The card projected onto the ground along the light (an affine map, so
/// its uvs stay exact; uv.y = 1 at the feet), in the card's local frame.
fn shadow_mesh(right: Vec3, w: f32, h: f32, to_light: Vec3, lift: f32) -> Mesh {
    let proj = |p: Vec3| {
        let t = p.y / to_light.y.max(0.15);
        let q = p - to_light * t;
        Vec3::new(q.x, lift, q.z)
    };
    let bl = -right * w * 0.5;
    let br = right * w * 0.5;
    let tl = proj(bl + Vec3::Y * h);
    let tr = proj(br + Vec3::Y * h);
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [bl.x, lift, bl.z],
            [br.x, lift, br.z],
            tr.to_array(),
            tl.to_array(),
        ],
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; 4])
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    )
    .with_inserted_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]))
}

fn v4(v: Vec3, w: f32) -> Vec4 {
    v.extend(w)
}

#[allow(clippy::too_many_arguments)]
pub fn update_cards(
    mut commands: Commands,
    time: Res<Time>,
    mut w: ResMut<World3d>,
    players: Res<Players>,
    field: Res<crate::pose::PlayField>,
    suns: Query<(&DirectionalLight, &GlobalTransform)>,
    ambient: Res<AmbientLight>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut people: ResMut<Assets<PersonMat>>,
    mut shadows: ResMut<Assets<CardShadowMat>>,
    mut std: ResMut<Assets<StandardMaterial>>,
    mut tfs: Query<&mut Transform>,
) {
    let w = &mut *w;
    // The phone's segmenter runs only while a game shows cards.
    #[cfg(target_os = "android")]
    crate::pose::rustpipe::segment::WANTED.store(
        w.on && w.cards.any_on(),
        std::sync::atomic::Ordering::Relaxed,
    );
    let dt = time.delta_secs().clamp(0.0, 0.1);
    let alone = players.count() <= 1;
    let cam = w.camera.pos;
    // The light the cards get.
    let l = w.cards.light;
    let physical = l.from_sun && !suns.is_empty();
    let (to_key, key, sky) = match suns.iter().next().filter(|_| l.from_sun) {
        Some((sun, gt)) => {
            let c = sun.color.to_linear();
            let to = -gt.forward().as_vec3();
            let a = ambient.color.to_linear();
            (
                to,
                Vec3::new(c.red, c.green, c.blue) * sun.illuminance / std::f32::consts::PI,
                Vec3::new(a.red, a.green, a.blue) * ambient.brightness,
            )
        }
        None => (
            l.key_dir,
            Vec3::new(l.key.red, l.key.green, l.key.blue),
            Vec3::new(l.sky.red, l.sky.green, l.sky.blue),
        ),
    };
    let ground = if physical {
        Vec3::new(0.55, 0.42, 0.30) * sky.length() * 0.9
    } else {
        Vec3::new(l.ground.red, l.ground.green, l.ground.blue)
    };
    for slot in 0..MAX_PLAYERS {
        let cfg = w.cards.cfg[slot].filter(|_| w.on);
        let place = w.avatars.place[slot];
        let paint = cfg
            .and_then(|c| (c.paint != 0).then_some(c.paint))
            .and_then(|id| w.textures.get(&id).cloned());
        let texture = w.cards.texture(&mut images, slot);
        let cards = &mut w.cards;
        let st = &mut cards.slots[slot];
        let present = players.drawn(slot).map(|(p, _)| p);
        let Some((cfg, p)) = cfg.zip(present) else {
            for e in [st.card.take(), st.shadow.take(), st.pool.take()]
                .into_iter()
                .flatten()
            {
                commands.entity(e).despawn_recursive();
            }
            if cfg.is_none() {
                st.cut = None;
                st.tried = false;
            }
            cards.joints_out[slot] = None;
            continue;
        };
        if st.cut.is_none() && !st.tried {
            st.tried = true;
            st.cut = load_cut(slot, alone, &mut images, texture.clone());
            #[cfg(target_os = "android")]
            if st.cut.is_none() {
                // The phone: live cut-outs from the segmenter (rustpipe/segment.rs).
                use crate::pose::rustpipe::segment::{CUT_H, CUT_W};
                let blank = |v: u8| {
                    Image::new_fill(
                        Extent3d {
                            width: CUT_W as u32,
                            height: CUT_H as u32,
                            depth_or_array_layers: 1,
                        },
                        TextureDimension::D2,
                        &[v, v, v, 0],
                        TextureFormat::Rgba8UnormSrgb,
                        RenderAssetUsages::RENDER_WORLD,
                    )
                };
                images.insert(&texture, blank(0));
                st.cut = Some(Cut {
                    cut: texture.clone(),
                    height: images.add(blank(0)),
                    size: Vec2::new(CUT_W as f32, CUT_H as f32),
                    mean: Vec3::splat(0.3),
                });
                st.live = true;
            }
            if st.cut.is_none() && !cards.warned {
                cards.warned = true;
                warn!("player cards: no matte source (desktop: DAD_CUTOUTS)");
            }
        }
        // Live cut-outs (the phone): the newest matte for this player (by
        // where they stand), uploaded when it changes; the card's material
        // rebinds over the next frames (the new texture is on the GPU then).
        #[cfg(target_os = "android")]
        if st.live {
            use crate::pose::rustpipe::segment::{CUT_H, CUT_W, latest};
            let x = p
                .joint(23)
                .zip(p.joint(24))
                .map(|(a, b)| ((a.x + b.x) * 0.5 / field.size.x.max(1.0) + 0.5).clamp(0.0, 1.0));
            let found = x.and_then(|x| {
                latest()
                    .into_iter()
                    .filter(|c| (c.x - x).abs() < 0.15)
                    .min_by(|a, b| (a.x - x).abs().total_cmp(&(b.x - x).abs()))
            });
            if let (Some(c), Some(cut)) = (found.filter(|c| c.serial != st.serial), st.cut.as_mut())
            {
                st.serial = c.serial;
                let image = |data: Vec<u8>, srgb: bool| {
                    Image::new(
                        Extent3d {
                            width: CUT_W as u32,
                            height: CUT_H as u32,
                            depth_or_array_layers: 1,
                        },
                        TextureDimension::D2,
                        data,
                        if srgb {
                            TextureFormat::Rgba8UnormSrgb
                        } else {
                            TextureFormat::Rgba8Unorm
                        },
                        RenderAssetUsages::RENDER_WORLD,
                    )
                };
                images.insert(&cut.cut, image(c.rgba, true));
                images.insert(&cut.height, image(c.height, false));
                cut.mean = Vec3::from(c.mean);
                st.touch = 3;
            }
            if st.touch > 0 {
                st.touch -= 1;
                if let Some(m) = &st.material {
                    people.get_mut(m);
                }
            }
        }
        let Some(cut) = &st.cut else {
            cards.joints_out[slot] = None;
            continue;
        };
        // Size and place: the player's height (or the game's), standing at
        // the placement, moving with them across the view, facing the camera.
        let size = super::avatar::size_hint(&players, slot);
        let body_h = if cfg.height > 0.0 {
            cfg.height
        } else {
            1.7 * size
        } * place.scale;
        let h = body_h * cut.size.y / (cut.size.y - 24.0).max(1.0);
        let wdt = h * cut.size.x / cut.size.y;
        let hip = p.joint(23).zip(p.joint(24)).map(|(a, b)| (a + b) * 0.5);
        let x = hip.map_or(st.x, |h| (h.x / field.size.x.max(1.0)).clamp(-0.6, 0.6));
        st.x += (x - st.x) * (1.0 - (-dt / 0.08).exp());
        let base = place.pos + place.rot * Vec3::X * (st.x * place.follow);
        let to_cam = (cam - base) * Vec3::new(1.0, 0.0, 1.0);
        let rot = Quat::from_rotation_y(to_cam.x.atan2(to_cam.z));
        let (right, out) = (rot * Vec3::X, rot * Vec3::Z);
        let lum = cut.mean.dot(Vec3::new(0.2126, 0.7152, 0.0722)).max(1e-3);
        let expo = (0.10 / lum).clamp(0.7, 1.8);
        let cast = Vec3::new(
            lum / cut.mean.x.max(1e-3),
            lum / cut.mean.y.max(1e-3),
            lum / cut.mean.z.max(1e-3),
        )
        .powf(0.6);
        let colour = crate::theme::PLAYER_COLORS[slot].to_linear();
        let params = PersonParams {
            key_dir: v4(to_key, 0.0),
            // w: the light is physical (from the sun): times the exposure.
            key_col: v4(key, if physical { PHYSICAL } else { 0.0 }),
            sky_col: v4(sky * 1.3, 0.0),
            ground_col: v4(ground, 0.0),
            rim_col: v4(
                Vec3::new(colour.red, colour.green, colour.blue).lerp(key.normalize_or_zero(), 0.4)
                    * 1.4,
                cfg.rim,
            ),
            right: v4(right, 0.0),
            up: v4(Vec3::Y, 0.0),
            out_dir: v4(out, 0.0),
            gain: v4(cast * expo, 0.9),
            texel: Vec4::new(1.0 / cut.size.x, 1.0 / cut.size.y, cfg.mode as f32, 5.0),
            wrap_col: v4(sky * 0.3, l.wrap),
            outline: Vec4::new(colour.red, colour.green, colour.blue, cfg.outline),
        };
        let card_tf = Transform::from_translation(base).with_rotation(rot);
        match (st.card, &st.material) {
            (Some(e), Some(m)) => {
                if people.get(m).is_some_and(|x| {
                    x.p.right != params.right
                        || x.p.key_dir != params.key_dir
                        || x.p.texel.z != params.texel.z
                        || x.p.outline != params.outline
                        || x.paint != paint
                        || x.p.key_col != params.key_col
                        || x.p.gain != params.gain
                }) {
                    if let Some(x) = people.get_mut(m) {
                        x.p = params;
                        x.paint = paint.clone();
                    }
                }
                if let Ok(mut t) = tfs.get_mut(e) {
                    *t = card_tf;
                }
            }
            _ => {
                let m = people.add(PersonMat {
                    p: params,
                    cut: cut.cut.clone(),
                    height: cut.height.clone(),
                    paint: paint.clone(),
                });
                let mesh = Mesh::from(Rectangle::new(wdt, h)).translated_by(Vec3::Y * h * 0.5);
                let e = commands
                    .spawn((
                        Mesh3d(meshes.add(mesh)),
                        MeshMaterial3d(m.clone()),
                        card_tf,
                        Visibility::Inherited,
                        NotShadowCaster,
                        NotShadowReceiver,
                        super::Node3d,
                    ))
                    .id();
                if let Some(r) = w.root {
                    commands.entity(r).add_child(e);
                }
                st.card = Some(e);
                st.material = Some(m);
            }
        }
        // The shadow (a sun-facing card's projection) and the contact pool.
        let sun_flat = Vec3::new(to_key.x, 0.0, to_key.z).normalize_or(Vec3::X);
        let s_right = Vec3::Y.cross(sun_flat).normalize_or(Vec3::X);
        let s_right = if s_right.dot(right) < 0.0 {
            -s_right
        } else {
            s_right
        };
        let shape = (s_right, to_key, h);
        let shadow_tf = Transform::from_translation(base);
        if cfg.shadow > 0.0 {
            let rebuild = st.shadow_shape.is_none_or(|(a, b, c)| {
                a.distance(shape.0) > 1e-3
                    || b.distance(shape.1) > 1e-3
                    || (c - shape.2).abs() > 1e-3
            });
            let new_mesh = if rebuild {
                Some(meshes.add(shadow_mesh(s_right, wdt, h, to_key, 0.012)))
            } else {
                None
            };
            st.shadow_shape = Some(shape);
            match st.shadow {
                Some(e) => {
                    if let Some(m) = new_mesh {
                        commands.entity(e).insert(Mesh3d(m));
                    }
                    if let Ok(mut t) = tfs.get_mut(e) {
                        *t = shadow_tf;
                    }
                }
                None => {
                    let m = shadows.add(CardShadowMat {
                        p: ShadowParams {
                            col: Vec4::new(0.02, 0.02, 0.05, cfg.shadow),
                            texel: Vec4::new(1.0 / cut.size.x, 1.0 / cut.size.y, 9.0, 0.9),
                        },
                        cut: cut.cut.clone(),
                    });
                    let mesh = new_mesh
                        .unwrap_or_else(|| meshes.add(shadow_mesh(s_right, wdt, h, to_key, 0.012)));
                    let e = commands
                        .spawn((
                            Mesh3d(mesh),
                            MeshMaterial3d(m.clone()),
                            shadow_tf,
                            Visibility::Inherited,
                            NotShadowCaster,
                            NotShadowReceiver,
                            super::Node3d,
                        ))
                        .id();
                    let pool = std.add(StandardMaterial {
                        base_color: Color::srgba(0.05, 0.04, 0.05, 0.8 * cfg.shadow),
                        base_color_texture: Some(images.add(radial_pool())),
                        unlit: true,
                        alpha_mode: AlphaMode::Blend,
                        depth_bias: 2.0,
                        ..default()
                    });
                    let pe = commands
                        .spawn((
                            Mesh3d(meshes.add(Plane3d::default().mesh().size(wdt * 0.75, 0.55))),
                            MeshMaterial3d(pool),
                            Transform::from_translation(base + Vec3::new(0.0, 0.015, 0.0)),
                            Visibility::Inherited,
                            NotShadowCaster,
                            NotShadowReceiver,
                            super::Node3d,
                        ))
                        .id();
                    if let Some(r) = w.root {
                        commands.entity(r).add_children(&[e, pe]);
                    }
                    st.shadow = Some(e);
                    st.pool = Some(pe);
                    st.shadow_mat = Some(m);
                }
            }
            if let Some(pe) = st.pool {
                if let Ok(mut t) = tfs.get_mut(pe) {
                    t.translation = base + Vec3::new(0.0, 0.015, 0.0);
                }
            }
        }
        // Joints on the card's plane (for ATTACH3D): the live pose around
        // the hips, scaled to the card.
        cards.joints_out[slot] = card_joints(p, card_tf, body_h);
    }
}

fn card_joints(
    p: &crate::pose::TrackedPlayer,
    card: Transform,
    body_h: f32,
) -> Option<[Transform; op::JOINTS]> {
    let j: [Option<Vec2>; KP] = LANDMARKS.map(|i| p.joint(i));
    let hip = (j[L_HIP]? + j[R_HIP]?) * 0.5;
    let top = j[NOSE]?.y;
    let bottom = j[L_AN]
        .zip(j[R_AN])
        .map_or(hip.y - (top - hip.y) * 1.1, |(a, b)| a.y.min(b.y));
    let s = body_h / (top - bottom).max(10.0) * 0.92;
    let at = |q: Option<Vec2>| q.map(|q| Vec3::new((q.x - hip.x) * s, (q.y - bottom) * s, 0.02));
    let kp = |i: usize| at(j[i]).unwrap_or(Vec3::new(0.0, (hip.y - bottom) * s, 0.02));
    use super::avatar::{L_EL, L_KN, L_SH, L_WR, R_EL, R_KN, R_SH, R_WR};
    let pts = [
        kp(NOSE) + Vec3::Y * 0.05,
        (kp(L_SH) + kp(R_SH)) * 0.5 - Vec3::Y * 0.1,
        (kp(L_HIP) + kp(R_HIP)) * 0.5,
        kp(L_SH),
        kp(R_SH),
        kp(L_EL),
        kp(R_EL),
        kp(L_WR),
        kp(R_WR),
        kp(L_KN),
        kp(R_KN),
        kp(L_AN),
        kp(R_AN),
    ];
    Some(pts.map(|q| card * Transform::from_translation(q)))
}
