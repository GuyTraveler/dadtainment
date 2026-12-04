//! What the game does as the phone warms. The Android side decides
//! (ThermalGuard.java: a profile per device, from Android's thermal status
//! and forecast headroom, with hysteresis) and passes a level:
//!
//! - 0 normal.
//! - 1 eased: 2x instead of 4x anti-aliasing (side by side the two are
//!   nearly indistinguishable on this art; it cuts GPU work).
//! - 2 paused: the camera and pose engine are off (ThermalGuard), the game
//!   is frozen (virtual time and music paused) under a "cooling down" card,
//!   and frames drop to one a second, until the phone has cooled.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use bevy::audio::AudioSink;
use bevy::prelude::*;

use crate::art::{ArtMaterial, Shape};
use crate::theme::{GOLD, GameFont, INK, spawn_label, z};

/// Latest level from ThermalGuard: 0 normal, 1 eased, 2 paused.
pub static THERMAL_LEVEL: AtomicU32 = AtomicU32::new(0);

pub fn level() -> u32 {
    THERMAL_LEVEL.load(Ordering::Relaxed)
}

/// Android's thermal status (PowerManager.THERMAL_STATUS_*: 0 none,
/// 1 light, 2 moderate, 3 severe...) and the 30 s headroom forecast (1.0:
/// severe expected; f32 bits, NaN where the phone has none), from
/// ThermalGuard every few seconds.
pub static THERMAL_STATUS: AtomicU32 = AtomicU32::new(0);
pub static THERMAL_HEADROOM: AtomicU32 = AtomicU32::new(0x7fc0_0000);

/// The highest avatar detail level the phone's state allows (avatar3d's
/// governor steps down to it at once and back up slowly): 5 while cool,
/// 3 at light status or when the forecast passes 0.75, 2 at moderate or
/// past 0.9, 1 from severe (and while the game is paused to cool down).
pub fn avatar_ceiling() -> u8 {
    let status = THERMAL_STATUS.load(Ordering::Relaxed);
    let headroom = f32::from_bits(THERMAL_HEADROOM.load(Ordering::Relaxed));
    let by_headroom = if headroom >= 0.9 {
        2
    } else if headroom >= 0.75 {
        3
    } else {
        5
    };
    let by_status = match status {
        0 => 5,
        1 => 3,
        2 => 2,
        _ => 1,
    };
    let paused = if level() >= 2 { 1 } else { 5 };
    by_status.min(by_headroom).min(paused)
}

/// A game is being played (not the launcher's menus): the Snapdragon
/// 855/865 pose engine keeps its full rate then (src/platform/dsp_pace.rs).
pub static IN_GAME: AtomicBool = AtomicBool::new(false);

pub struct ThermalPlugin;

impl Plugin for ThermalPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (adapt_msaa, cool_down, note_game));
    }
}

fn note_game(mode: Option<Res<State<crate::launcher::Mode>>>) {
    let playing = mode.is_some_and(|m| *m.get() == crate::launcher::Mode::Module);
    IN_GAME.store(playing, Ordering::Relaxed);
}

fn adapt_msaa(
    mut cameras: Query<&mut Msaa, With<Camera2d>>,
    adapter: Option<Res<bevy::render::renderer::RenderAdapter>>,
    mut eased: Local<bool>,
    mut eased_to: Local<Option<Msaa>>,
    mut set_off: Local<bool>,
) {
    // Eased: 2x where the GPU has it for the game's colour format, else off.
    // 2x isn't guaranteed (WebGPU promises 1 and 4 only): the Pixel 9a's Mali
    // GPU refuses it, and asking for it crashed the game as the phone warmed.
    let eased_msaa = *eased_to.get_or_insert_with(|| {
        let two = adapter.as_ref().is_some_and(|a| {
            a.get_texture_format_features(
                bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
            )
            .flags
            .sample_count_supported(2)
        });
        if two { Msaa::Sample2 } else { Msaa::Off }
    });
    let now = level() >= 1;
    if now != *eased {
        *eased = now;
        info!(
            "thermal: anti-aliasing {}",
            if now {
                if eased_msaa == Msaa::Off {
                    "4x -> off"
                } else {
                    "4x -> 2x"
                }
            } else {
                "back to 4x"
            }
        );
    }
    let want = if now { eased_msaa } else { Msaa::Sample4 };
    for mut msaa in &mut cameras {
        // Leave other settings alone (benchmarks, comparison screenshots,
        // which may turn it off), but not an "off" this system set itself.
        let ours =
            matches!(*msaa, Msaa::Sample2 | Msaa::Sample4) || (*msaa == Msaa::Off && *set_off);
        if *msaa != want && ours {
            *msaa = want;
            *set_off = want == Msaa::Off;
        }
    }
}

/// The "cooling down" card.
#[derive(Component)]
struct CoolDownCard;

#[allow(clippy::too_many_arguments)]
fn cool_down(
    mut commands: Commands,
    mut paused: Local<bool>,
    mut time: ResMut<Time<Virtual>>,
    sinks: Query<&AudioSink>,
    cards: Query<Entity, With<CoolDownCard>>,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Option<Res<ArtMaterial>>,
    font: Option<Res<GameFont>>,
) {
    let now = level() >= 2;
    if now == *paused {
        return;
    }
    let (Some(material), Some(font)) = (material, font) else {
        return;
    };
    *paused = now;
    if now {
        info!("thermal: paused to cool down");
        time.pause();
        for sink in &sinks {
            sink.pause();
        }
        // Spoken (tts.rs), over any line the paused game left unfinished.
        crate::tts::prompt_now(&mut commands, crate::tts::lines::COOLING);
        let mut card = Shape::new();
        card.rounded_rect(
            Vec2::ZERO,
            Vec2::new(4000.0, 3000.0),
            0.0,
            Color::srgba(0.02, 0.02, 0.06, 0.8),
            Color::srgba(0.02, 0.02, 0.06, 0.8),
        );
        card.rounded_rect(Vec2::ZERO, Vec2::new(1060.0, 360.0), 40.0, INK, INK);
        card.rounded_rect(
            Vec2::ZERO,
            Vec2::new(1040.0, 340.0),
            32.0,
            Color::srgb(0.16, 0.2, 0.42),
            Color::srgb(0.08, 0.1, 0.25),
        );
        commands.spawn((
            CoolDownCard,
            Mesh2d(meshes.add(card.mesh())),
            MeshMaterial2d(material.0.clone()),
            Transform::from_xyz(0.0, 0.0, z::OVERLAY + 5.0),
        ));
        let title = spawn_label(
            &mut commands,
            &font,
            "Cooling down",
            96.0,
            GOLD,
            6.0,
            Vec3::new(0.0, 60.0, z::OVERLAY + 6.0),
        );
        let line = spawn_label(
            &mut commands,
            &font,
            "The phone is warm. Back in a minute!",
            48.0,
            Color::WHITE,
            4.0,
            Vec3::new(0.0, -70.0, z::OVERLAY + 6.0),
        );
        commands.entity(title).insert(CoolDownCard);
        commands.entity(line).insert(CoolDownCard);
    } else {
        info!("thermal: cooled down, resuming");
        time.unpause();
        for sink in &sinks {
            sink.play();
        }
        for e in &cards {
            commands.entity(e).despawn_recursive();
        }
    }
}
