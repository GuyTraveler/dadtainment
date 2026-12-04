//! Debug view: the live camera image behind the skeletons, so it is easy
//! to see where MediaPipe thinks each joint is compared with the real
//! person. Toggle with the D key, or launch the Android app with
//! `--ez debug true`.
//!
//! Frames come from the camera pipeline (only while the view is on), are
//! stretched over the screen exactly like the landmarks are, and mirrored
//! to match.

use std::sync::atomic::Ordering;

use bevy::prelude::*;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

use crate::pose::{DEBUG_VIEW, PlayField, take_preview};

#[derive(Component)]
struct CameraBackdrop;

pub struct DebugViewPlugin;

impl Plugin for DebugViewPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_backdrop)
            .add_systems(Update, (toggle, update_backdrop).chain());
    }
}

fn spawn_backdrop(mut commands: Commands) {
    commands.spawn((
        CameraBackdrop,
        Sprite {
            // Mirrored like the landmarks, dimmed so the game stays readable.
            flip_x: true,
            color: Color::srgba(1.0, 1.0, 1.0, 0.6),
            ..default()
        },
        // Above the stage backdrop, below the curtains and players.
        Transform::from_xyz(0.0, 0.0, 1.0),
        Visibility::Hidden,
    ));
}

fn toggle(keys: Res<ButtonInput<KeyCode>>) {
    if keys.just_pressed(KeyCode::KeyD) {
        DEBUG_VIEW.fetch_xor(true, Ordering::Relaxed);
    }
}

fn update_backdrop(
    field: Res<PlayField>,
    mut images: ResMut<Assets<Image>>,
    mut backdrop: Query<(&mut Sprite, &mut Visibility), With<CameraBackdrop>>,
) {
    let Ok((mut sprite, mut visibility)) = backdrop.get_single_mut() else {
        return;
    };
    let on = DEBUG_VIEW.load(Ordering::Relaxed);
    if !on {
        visibility.set_if_neq(Visibility::Hidden);
        return;
    }
    sprite.custom_size = Some(field.size);

    let Some(frame) = take_preview() else {
        return;
    };
    let size = Extent3d {
        width: frame.width,
        height: frame.height,
        depth_or_array_layers: 1,
    };
    // Reuse the texture while the frame size stays the same.
    match images.get_mut(&sprite.image) {
        Some(image) if image.texture_descriptor.size == size => image.data = frame.rgba,
        _ => {
            sprite.image = images.add(Image::new(
                size,
                TextureDimension::D2,
                frame.rgba,
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::default(),
            ));
        }
    }
    visibility.set_if_neq(Visibility::Inherited);
}
