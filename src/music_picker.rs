//! Picking the players' own music in game (platform/music_library.rs says
//! why there is no system picker): when a game asks (`ctx.pick_music()`),
//! the phone's music library is listed over the game, the newest first,
//! and a hand held on a song (or a click) imports it. Shown only on the
//! phone; on the desktop a dropped file is the import.

use std::sync::Mutex;
use std::sync::atomic::Ordering;

use bevy::prelude::*;

use crate::art::{ArtMaterial, Shape};
use crate::gesture::{ButtonPressed, HoverButton};
use crate::music::UserMusic;
use crate::platform::music_library::Song;
use crate::theme::{CREAM, GameFont, spawn_label};

/// Above whatever a game shows.
const Z: f32 = 150.0;
const ROWS: usize = 6;
const ROW: Vec2 = Vec2::new(1000.0, 88.0);
const ACCENT: Color = Color::srgb(0.45, 0.8, 1.0);

static LISTED: Mutex<Option<Result<Vec<Song>, String>>> = Mutex::new(None);

#[derive(Resource, Default, PartialEq)]
enum Phase {
    #[default]
    Idle,
    Listing,
    Showing,
}

#[derive(Component)]
struct PickerUi;

#[derive(Component)]
struct SongRow {
    song: Song,
    index: usize,
}

#[derive(Component)]
struct CancelRow;

#[derive(Component)]
struct RowBar {
    width: f32,
}

pub struct MusicPickerPlugin;

impl Plugin for MusicPickerPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Phase>()
            .add_systems(Update, (begin, show, choose, fill_bars).chain());
    }
}

fn set_status(music: &mut UserMusic, status: Option<String>) {
    music.status = status;
    music.version += 1;
}

/// A game asked: list the library on a thread (it may ask for access first).
fn begin(mut phase: ResMut<Phase>, mut music: ResMut<UserMusic>) {
    if *phase != Phase::Idle || !crate::music::PICK_REQUESTED.swap(false, Ordering::Relaxed) {
        return;
    }
    *phase = Phase::Listing;
    set_status(
        &mut music,
        Some("Looking for music on this phone...".into()),
    );
    std::thread::spawn(|| {
        #[cfg(target_os = "android")]
        let listed = crate::platform::music_library::list_songs();
        #[cfg(not(target_os = "android"))]
        let listed = Err("no music library here".to_string());
        if let Ok(mut l) = LISTED.lock() {
            *l = Some(listed);
        }
    });
}

fn minutes(s: u32) -> String {
    format!("{}:{:02}", s / 60, s % 60)
}

fn show(
    mut commands: Commands,
    mut phase: ResMut<Phase>,
    mut music: ResMut<UserMusic>,
    mut meshes: ResMut<Assets<Mesh>>,
    art: Res<ArtMaterial>,
    font: Res<GameFont>,
) {
    if *phase != Phase::Listing {
        return;
    }
    let Some(listed) = LISTED.lock().ok().and_then(|mut l| l.take()) else {
        return;
    };
    match &listed {
        Ok(s) => info!("music picker: {} songs", s.len()),
        Err(e) => warn!("music picker: {e}"),
    }
    let songs = match listed {
        Ok(s) if !s.is_empty() => s,
        Ok(_) => {
            set_status(&mut music, Some("No songs on this phone yet".into()));
            *phase = Phase::Idle;
            return;
        }
        Err(e) => {
            set_status(&mut music, Some(format!("Could not use your music: {e}")));
            *phase = Phase::Idle;
            return;
        }
    };
    set_status(&mut music, None);
    *phase = Phase::Showing;

    let shown = songs.len().min(ROWS);
    let height = 200.0 + (shown + 1) as f32 * (ROW.y + 14.0);
    let mut panel = Shape::new();
    // A veil over the game, then the panel in the launcher's card style.
    panel.rounded_rect(
        Vec2::ZERO,
        Vec2::new(4000.0, 2400.0),
        0.0,
        Color::srgba(0.02, 0.02, 0.06, 0.7),
        Color::srgba(0.02, 0.02, 0.06, 0.8),
    );
    panel.glow(
        Vec2::new(0.0, -30.0),
        Vec2::new(720.0, height * 0.62),
        Color::srgba(0.0, 0.0, 0.0, 0.55),
        Color::srgba(0.0, 0.0, 0.0, 0.0),
    );
    panel.rounded_rect(
        Vec2::ZERO,
        Vec2::new(1140.0, height + 10.0),
        40.0,
        Color::srgb(0.42, 0.55, 0.85),
        Color::srgb(0.12, 0.18, 0.38),
    );
    panel.rounded_rect(
        Vec2::ZERO,
        Vec2::new(1130.0, height),
        36.0,
        Color::srgb(0.06, 0.09, 0.2),
        Color::srgb(0.03, 0.05, 0.12),
    );
    let top = height * 0.5;
    let root = commands
        .spawn((
            PickerUi,
            Mesh2d(meshes.add(panel.mesh())),
            MeshMaterial2d(art.0.clone()),
            Transform::from_xyz(0.0, 0.0, Z),
            Visibility::default(),
        ))
        .id();
    let title = spawn_label(
        &mut commands,
        &font,
        "Your music",
        64.0,
        Color::WHITE,
        6.0,
        Vec3::new(0.0, top - 70.0, 1.0),
    );
    let hint = spawn_label(
        &mut commands,
        &font,
        "Hold a hand on a song",
        30.0,
        CREAM,
        3.0,
        Vec3::new(0.0, top - 130.0, 1.0),
    );
    commands.entity(root).add_children(&[title, hint]);

    let mut spawn_row =
        |commands: &mut Commands, i: usize, text: String, marker: Option<SongRow>| {
            let y = top - 210.0 - i as f32 * (ROW.y + 14.0);
            let mut bg = Shape::new();
            bg.rounded_rect(
                Vec2::ZERO,
                ROW,
                22.0,
                Color::srgb(0.16, 0.24, 0.48),
                Color::srgb(0.1, 0.15, 0.32),
            );
            let mut bar = Shape::new();
            bar.rounded_rect(
                Vec2::new(0.5, 0.0),
                Vec2::new(1.0, 8.0),
                0.0,
                ACCENT,
                Color::WHITE,
            );
            let width = ROW.x - 60.0;
            let mut row = commands.spawn((
                HoverButton {
                    hold_secs: 1.2,
                    ..HoverButton::new(ROW)
                },
                Mesh2d(meshes.add(bg.mesh())),
                MeshMaterial2d(art.0.clone()),
                Transform::from_xyz(0.0, y, 1.0),
            ));
            match marker {
                Some(song) => row.insert(song),
                None => row.insert(CancelRow),
            };
            let row = row.id();
            let fill = commands
                .spawn((
                    RowBar { width },
                    Mesh2d(meshes.add(bar.mesh())),
                    MeshMaterial2d(art.0.clone()),
                    Transform::from_xyz(-width * 0.5, -ROW.y * 0.5 + 10.0, 0.2)
                        .with_scale(Vec3::new(0.0, 1.0, 1.0)),
                ))
                .id();
            let label = spawn_label(
                commands,
                &font,
                text,
                36.0,
                Color::WHITE,
                3.0,
                Vec3::new(0.0, 4.0, 0.3),
            );
            commands.entity(row).add_children(&[fill, label]);
            commands.entity(root).add_child(row);
        };
    for (i, song) in songs.into_iter().take(ROWS).enumerate() {
        let mut text: String = song.title.chars().take(34).collect();
        if !song.artist.is_empty() {
            text = format!(
                "{text} - {}",
                song.artist.chars().take(18).collect::<String>()
            );
        }
        let text = format!("{text}   {}", minutes(song.seconds));
        spawn_row(&mut commands, i, text, Some(SongRow { song, index: i }));
    }
    spawn_row(&mut commands, shown, "Cancel".into(), None);
}

fn choose(
    mut commands: Commands,
    mut pressed: EventReader<ButtonPressed>,
    rows: Query<&SongRow>,
    cancels: Query<(), With<CancelRow>>,
    ui: Query<Entity, With<PickerUi>>,
    mut phase: ResMut<Phase>,
    mut music: ResMut<UserMusic>,
    time: Res<Time<Real>>,
    mut shown_at: Local<Option<f32>>,
) {
    // Some(None): Cancel.
    let mut chosen: Option<Option<Song>> = None;
    for ButtonPressed(e) in pressed.read() {
        if let Ok(row) = rows.get(*e) {
            chosen = Some(Some(row.song.clone()));
        } else if cancels.get(*e).is_ok() {
            chosen = Some(None);
        }
    }
    if *phase != Phase::Showing {
        *shown_at = None;
        return;
    }
    // Tests (`--ez pickmusic true --ei picksong N`): the Nth song, 3 s
    // after the list shows.
    #[cfg(target_os = "android")]
    if chosen.is_none() {
        let pick = crate::platform::host::int_or("picksong", -1);
        let since = *shown_at.get_or_insert(time.elapsed_secs());
        if pick >= 0 && time.elapsed_secs() - since > 3.0 {
            chosen = rows
                .iter()
                .find(|r| r.index == pick as usize)
                .map(|r| Some(r.song.clone()));
        }
    }
    #[cfg(not(target_os = "android"))]
    let _ = (&time, &mut shown_at);
    let Some(song) = chosen else {
        return;
    };
    for root in &ui {
        commands.entity(root).despawn_recursive();
    }
    *phase = Phase::Idle;
    let Some(song) = song else {
        set_status(&mut music, None);
        return;
    };
    set_status(&mut music, Some(format!("Reading {}...", song.title)));
    std::thread::spawn(move || {
        #[cfg(target_os = "android")]
        if let Err(e) = crate::platform::music_library::import_song(&song) {
            bevy::log::warn!("MusicImport: {}: {e}", song.title);
            crate::music::import(String::new(), song.title.clone());
        }
        #[cfg(not(target_os = "android"))]
        let _ = song;
    });
}

/// The light bar under a row fills while a hand holds it.
fn fill_bars(rows: Query<(&HoverButton, &Children)>, mut bars: Query<(&RowBar, &mut Transform)>) {
    for (button, children) in &rows {
        for &c in children {
            if let Ok((bar, mut t)) = bars.get_mut(c) {
                let w = bar.width * button.progress;
                if (t.scale.x - w).abs() > 0.5 {
                    t.scale.x = w;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn durations() {
        assert_eq!(super::minutes(205), "3:25");
        assert_eq!(super::minutes(59), "0:59");
    }
}
