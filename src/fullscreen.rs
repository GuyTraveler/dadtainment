//! The FULL SCREEN chip: when Samsung DeX opens the game in a window
//! (platform/dex_window.rs), the home screen's top-right corner offers to
//! go full screen. A tap or click on it, or the host's hand held on it,
//! starts the game again full screen. On the desktop it shows only with
//! `DAD_FULLSCREEN_CHIP` (to check it) and switches the window to
//! borderless full screen.

use bevy::prelude::*;

use crate::art::{ArtMaterial, Shape};
use crate::gesture::{ButtonPressed, HoverButton};
use crate::launcher::Mode;
use crate::pose::PlayField;
use crate::theme::{BRAND_AMBER, BRAND_CHARCOAL, BrandFont, z};

pub(crate) const SIZE: Vec2 = Vec2::new(370.0, 96.0);
const HOLD: f32 = 1.2;

#[derive(Component)]
struct FullScreenChip;

#[derive(Component)]
struct ChipHint;

pub struct FullScreenPlugin;

impl Plugin for FullScreenPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(OnEnter(Mode::Launcher), spawn_chip)
            .add_systems(
                Update,
                (show_chip, press_chip).run_if(in_state(Mode::Launcher)),
            );
    }
}

/// The chip shows in the home screen's top-right corner (the EXIT chip
/// moves over for it: leave.rs).
pub(crate) fn chip_shown() -> bool {
    wanted() && !crate::intro::running()
}

/// The game is in a window it could leave for full screen.
fn wanted() -> bool {
    #[cfg(target_os = "android")]
    return crate::platform::dex_window::windowed();
    #[cfg(not(target_os = "android"))]
    return std::env::var("DAD_FULLSCREEN_CHIP").is_ok();
}

fn spawn_chip(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<BrandFont>,
) {
    let mut chip = Shape::new();
    chip.glow(
        Vec2::ZERO,
        SIZE * 0.75,
        Color::srgba(0.0, 0.0, 0.0, 0.45),
        Color::srgba(0.0, 0.0, 0.0, 0.0),
    );
    chip.rounded_rect(
        Vec2::ZERO,
        SIZE + Vec2::splat(6.0),
        33.0,
        BRAND_AMBER.with_alpha(0.9),
        BRAND_AMBER.with_alpha(0.9),
    );
    chip.rounded_rect(
        Vec2::ZERO,
        SIZE,
        30.0,
        Color::srgba(0.17, 0.17, 0.19, 0.94),
        BRAND_CHARCOAL.with_alpha(0.94),
    );
    // Four corner marks: the full-screen sign.
    let c = Vec2::new(-SIZE.x * 0.5 + 52.0, 0.0);
    for (sx, sy) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let corner = c + Vec2::new(sx * 24.0, sy * 20.0);
        chip.line(corner, corner - Vec2::new(sx * 14.0, 0.0), 7.0, BRAND_AMBER);
        chip.line(corner, corner - Vec2::new(0.0, sy * 14.0), 7.0, BRAND_AMBER);
    }
    let text_x = -SIZE.x * 0.5 + 96.0;
    commands
        .spawn((
            FullScreenChip,
            HoverButton {
                hold_secs: HOLD,
                ..HoverButton::new(Vec2::ZERO)
            },
            Mesh2d(meshes.add(chip.mesh())),
            MeshMaterial2d(material.0.clone()),
            Transform::from_xyz(0.0, 0.0, z::HUD + 6.0),
            Visibility::Hidden,
            StateScoped(Mode::Launcher),
        ))
        .with_children(|p| {
            p.spawn((
                Text2d::new("FULL SCREEN"),
                TextFont {
                    font: font.0.clone(),
                    font_size: 33.0,
                    ..default()
                },
                TextColor(Color::srgb(0.97, 0.97, 0.98)),
                bevy::sprite::Anchor::CenterLeft,
                Transform::from_xyz(text_x, 0.0, 0.2),
            ));
            // After a relaunch that still came up in a window.
            p.spawn((
                ChipHint,
                Text2d::new("or the window's maximise button"),
                TextFont {
                    font: font.0.clone(),
                    font_size: 19.0,
                    ..default()
                },
                TextColor(BRAND_AMBER),
                bevy::sprite::Anchor::Center,
                Transform::from_xyz(0.0, -SIZE.y * 0.5 - 22.0, 0.2),
                Visibility::Hidden,
            ));
        });
}

/// Shown in the top-right corner while the game is windowed; no hit area
/// otherwise.
fn show_chip(
    field: Res<PlayField>,
    mut chips: Query<(&mut Transform, &mut HoverButton, &mut Visibility), With<FullScreenChip>>,
    mut hints: Query<&mut Visibility, (With<ChipHint>, Without<FullScreenChip>)>,
) {
    let shown = chip_shown();
    let half = field.half();
    for (mut tf, mut button, mut vis) in &mut chips {
        vis.set_if_neq(if shown {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        let size = if shown {
            SIZE + Vec2::splat(24.0)
        } else {
            Vec2::ZERO
        };
        if button.size != size {
            button.size = size;
        }
        let at = Vec2::new(half.x - SIZE.x * 0.5 - 30.0, half.y - SIZE.y * 0.5 - 24.0);
        if tf.translation.truncate() != at {
            tf.translation = at.extend(tf.translation.z);
        }
    }
    #[cfg(target_os = "android")]
    let hint = crate::platform::dex_window::relaunched();
    #[cfg(not(target_os = "android"))]
    let hint = false;
    for mut v in &mut hints {
        v.set_if_neq(if hint {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn press_chip(
    mut pressed: EventReader<ButtonPressed>,
    chips: Query<(), With<FullScreenChip>>,
    #[cfg(not(target_os = "android"))] mut windows: Query<
        &mut Window,
        With<bevy::window::PrimaryWindow>,
    >,
) {
    if !pressed.read().any(|p| chips.contains(p.0)) {
        return;
    }
    info!("full screen chip pressed");
    #[cfg(target_os = "android")]
    std::thread::spawn(crate::platform::dex_window::relaunch_full_screen);
    #[cfg(not(target_os = "android"))]
    for mut window in &mut windows {
        window.mode = match window.mode {
            bevy::window::WindowMode::Windowed => bevy::window::WindowMode::BorderlessFullscreen(
                bevy::window::MonitorSelection::Current,
            ),
            _ => bevy::window::WindowMode::Windowed,
        };
    }
}
