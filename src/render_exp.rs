//! Render cost experiments (benchmarks only): `--ei renderexp <bits>` on
//! the phone switches parts of the picture off, to measure what each costs
//! the GPU. 1: no MSAA, 2: no stage, 4: no text outlines, 8: no avatars,
//! 16: no marquee bulbs, 32: no audio, 64: Bevy's separate render passes
//! (2D and 3D), 512: Bevy's own bloom node for the 3D scene, 1024: no
//! frustum culling for 3D meshes, 2048: game materials rebuilt on every
//! change, 4096: no sun shadows in 3D, 8192: no 3D bloom, 16384: no 3D
//! MSAA, 32768: a 1024 sun shadow map, 65536: every sun shadow caster
//! drawn (no receiver culling), 131072: hardware 2x2 shadow filtering;
//! presentation: 128 swapchain frame latency 1 (default 2), 256 Mailbox
//! present mode (default Fifo). The no-loss rendering candidates
//! (to compare against before any default changes): 262144 the 3D scene at full resolution
//! (reference shots for upscalers), 524288 SGSR 1 upscaling in the present
//! pass, 1048576 plain bilinear upscaling (reference), 2097152 the lean
//! bloom chain; shadow cost probes (measurements only, they change the
//! picture and stay on for the run): 4194304 no shadow casters at all (the
//! pass runs empty), 8388608 avatars cast no shadow, 16777216 nothing
//! receives shadows; 33554432 no 3D point lights.

use std::sync::atomic::{AtomicU32, Ordering};

use bevy::prelude::*;

use crate::theme::LabelOutline;

pub static RENDER_EXP: AtomicU32 = AtomicU32::new(0);

// Bits 2 (no stage) and 16 (no marquee bulbs) belonged to the retired
// built-in Popcorn's set; the Popcorn package draws its own.
pub const NO_MSAA: u32 = 1;
pub const NO_OUTLINES: u32 = 4;
pub const NO_AVATARS: u32 = 8;
pub const NO_AUDIO: u32 = 32;
/// Bevy's two render passes instead of one (see single_pass.rs).
pub const TWO_PASSES: u32 = 64;
pub const FRAME_LATENCY_1: u32 = 128;
pub const MAILBOX: u32 = 256;
/// The 3D scene's bloom drawn by Bevy's own bloom node (scene3d/bloom.rs
/// draws the same with its GPU objects kept; for comparison shots).
pub const BEVY_BLOOM: u32 = 512;
/// Every 3D mesh drawn without frustum culling (comparison shots: culling
/// must never remove anything visible).
pub const NO_CULLING: u32 = 1024;
/// Game materials rebuilt on every change (Bevy's way) instead of their
/// uniform written in place (scene3d/material.rs; comparison shots).
pub const MATERIAL_REBUILD: u32 = 2048;
/// 3D cost probes (for finding what heats a phone): the sun's shadows
/// off, the 3D bloom off, the 3D cameras' MSAA off, the sun's shadow map at
/// 1024 instead of 2048. They change the picture: measurements only.
pub const NO_SHADOWS_3D: u32 = 4096;
pub const NO_BLOOM_3D: u32 = 8192;
pub const NO_MSAA_3D: u32 = 16384;
pub const SHADOW_MAP_1K: u32 = 32768;
/// Every caster Bevy finds drawn into the sun's shadow map, instead of only
/// those that can shadow the view (scene3d/shadow_cull.rs; A/B shots).
pub const ALL_CASTERS: u32 = 65536;
/// The 3D cameras' shadow filter: hardware 2x2 instead of Bevy's Gaussian
/// (a probe of the receivers' filtering cost; changes the picture).
pub const SHADOW_HW2X2: u32 = 131072;
/// The 3D scene at full resolution whatever its render scale (the
/// reference for upscaler comparison shots).
pub const FULL_RES_3D: u32 = 262144;
/// The present pass upscales with Snapdragon Game Super Resolution 1
/// (present.wgsl; BSD-3-Clause) instead of the Catmull-Rom path.
pub const UPSCALE_SGSR: u32 = 524288;
/// The present pass upscales bilinearly (reference shots).
pub const UPSCALE_BILINEAR: u32 = 1048576;
/// The 3D bloom's lean chain (scene3d/bloom.rs): its first level never
/// above half the scene's height.
pub const BLOOM_LEAN: u32 = 2097152;
/// Shadow cost probes: every mesh NotShadowCaster (the sun's pass still
/// runs, empty), the skinned avatars NotShadowCaster, every mesh
/// NotShadowReceiver. Applied once and kept (measurement runs).
pub const SHADOW_NO_CASTERS: u32 = 4194304;
pub const SHADOW_NO_AVATAR_CASTERS: u32 = 8388608;
pub const SHADOW_NO_RECEIVERS: u32 = 16777216;
/// No point lights in 3D (their per-fragment cost on the phone; Spooky
/// Party's lamps and party lights). Measurement only.
pub const NO_POINT_LIGHTS_3D: u32 = 33554432;

#[cfg(not(target_arch = "wasm32"))]
/// Applies the 3D cost probes every frame (the 3D tier re-creates cameras
/// and lights as games ask, so a one-off change wouldn't stick).
fn probes_3d(
    mut commands: Commands,
    mut suns: Query<&mut DirectionalLight>,
    mut cams: Query<(Entity, &mut Msaa), With<Camera3d>>,
    blooms: Query<Entity, (With<Camera3d>, With<crate::scene3d::bloom::DadBloom>)>,
    map: Option<ResMut<bevy::pbr::DirectionalLightShadowMap>>,
    points: Query<Entity, With<PointLight>>,
) {
    let bits = RENDER_EXP.load(Ordering::Relaxed);
    if bits
        & (NO_SHADOWS_3D
            | NO_BLOOM_3D
            | NO_MSAA_3D
            | SHADOW_MAP_1K
            | SHADOW_HW2X2
            | NO_POINT_LIGHTS_3D)
        == 0
    {
        return;
    }
    if bits & NO_POINT_LIGHTS_3D != 0 {
        for e in &points {
            commands.entity(e).remove::<PointLight>();
        }
    }
    if bits & SHADOW_HW2X2 != 0 {
        for (e, _) in &cams {
            commands
                .entity(e)
                .insert(bevy::pbr::ShadowFilteringMethod::Hardware2x2);
        }
    }
    if bits & NO_SHADOWS_3D != 0 {
        for mut s in &mut suns {
            if s.shadows_enabled {
                s.shadows_enabled = false;
            }
        }
    }
    if bits & NO_MSAA_3D != 0 {
        for (_, mut m) in &mut cams {
            if *m != Msaa::Off {
                *m = Msaa::Off;
            }
        }
    }
    if bits & NO_BLOOM_3D != 0 {
        for e in &blooms {
            commands
                .entity(e)
                .remove::<crate::scene3d::bloom::DadBloom>();
        }
    }
    if let (true, Some(mut map)) = (bits & SHADOW_MAP_1K != 0, map) {
        if map.size != 1024 {
            map.size = 1024;
        }
    }
}

/// Marks meshes NO_CULLING switched culling off for.
#[derive(Component)]
struct ExpNoCull;

/// Marks entities an experiment can hide.
#[derive(Component, Clone, Copy)]
pub struct ExpPart(pub u32);

pub struct RenderExpPlugin;

impl Plugin for RenderExpPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostUpdate, (apply, no_culling));
        #[cfg(not(target_arch = "wasm32"))]
        app.add_systems(PostUpdate, (probes_3d, shadow_probes));
    }
}

#[cfg(not(target_arch = "wasm32"))]
/// The shadow cost probes (SHADOW_NO_*): where the sun's shadow cost lives
/// on a tiler (the pass itself, its casters, or the receivers' lookups).
fn shadow_probes(
    mut commands: Commands,
    meshes: Query<
        (Entity, Has<bevy::render::mesh::skinning::SkinnedMesh>),
        (With<Mesh3d>, Without<ExpShadowProbe>),
    >,
) {
    use bevy::pbr::{NotShadowCaster, NotShadowReceiver};
    let bits = RENDER_EXP.load(Ordering::Relaxed);
    if bits & (SHADOW_NO_CASTERS | SHADOW_NO_AVATAR_CASTERS | SHADOW_NO_RECEIVERS) == 0 {
        return;
    }
    for (e, skinned) in &meshes {
        let mut ec = commands.entity(e);
        ec.insert(ExpShadowProbe);
        if bits & SHADOW_NO_CASTERS != 0 || (bits & SHADOW_NO_AVATAR_CASTERS != 0 && skinned) {
            ec.insert(NotShadowCaster);
        }
        if bits & SHADOW_NO_RECEIVERS != 0 {
            ec.insert(NotShadowReceiver);
        }
    }
}

/// Marks meshes the shadow probes have seen.
#[derive(Component)]
struct ExpShadowProbe;

fn no_culling(
    mut commands: Commands,
    meshes: Query<Entity, (With<Mesh3d>, Without<bevy::render::view::NoFrustumCulling>)>,
    marked: Query<Entity, With<ExpNoCull>>,
) {
    if RENDER_EXP.load(Ordering::Relaxed) & NO_CULLING != 0 {
        for e in &meshes {
            commands
                .entity(e)
                .insert((bevy::render::view::NoFrustumCulling, ExpNoCull));
        }
    } else {
        for e in &marked {
            commands
                .entity(e)
                .remove::<(bevy::render::view::NoFrustumCulling, ExpNoCull)>();
        }
    }
}

fn apply(
    mut windows: Query<&mut Window>,
    mut cameras: Query<&mut Msaa, With<Camera2d>>,
    mut parts: Query<(&ExpPart, &mut Visibility)>,
    mut outlines: Query<&mut Visibility, (With<LabelOutline>, Without<ExpPart>)>,
) {
    let bits = RENDER_EXP.load(Ordering::Relaxed);
    if bits == 0 {
        return;
    }
    for mut w in &mut windows {
        let latency = (bits & FRAME_LATENCY_1 != 0).then(|| std::num::NonZeroU32::new(1).unwrap());
        if w.desired_maximum_frame_latency != latency {
            w.desired_maximum_frame_latency = latency;
        }
        let mode = if bits & MAILBOX != 0 {
            bevy::window::PresentMode::Mailbox
        } else {
            w.present_mode
        };
        if w.present_mode != mode {
            w.present_mode = mode;
        }
    }
    for mut msaa in &mut cameras {
        if bits & NO_MSAA != 0 && *msaa != Msaa::Off {
            *msaa = Msaa::Off;
        }
    }
    for (part, mut vis) in &mut parts {
        if bits & part.0 != 0 {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
    if bits & NO_OUTLINES != 0 {
        for mut vis in &mut outlines {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}
