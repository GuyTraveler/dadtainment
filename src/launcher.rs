//! The launcher (pick a game by hand) and what every screen shares: the
//! camera and the debug status line. (The way back here from a game is
//! leave.rs's GAMES chip.)
//!
//! `Mode` is the top-level state: the launcher or the running game, which
//! is a game package (src/modules; docs/PLATFORM.md).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::prelude::*;
use bevy::render::camera::ScalingMode;

use crate::art::ArtMaterial;
use crate::gesture::ButtonPressed;
#[cfg(not(target_arch = "wasm32"))]
use crate::home::card_image;
use crate::home::{CardArt, CardSpec, Centered, Shelf, spawn_card, spawn_carousel};
use crate::pose::{
    DEBUG_VIEW, MAX_PLAYERS, PlayField, Players, PoseSourceKind, PoseStats, WANTED_POSES,
    WORLD_HEIGHT,
};
use crate::sfx::Loops;
use crate::theme::{BrandFont, GameFont, z};

#[derive(States, Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    #[default]
    Launcher,
    /// A game from a package (modules/), run by wasmtime.
    Module,
}

/// Card art, shelf and order for the games we make (by package id), shelf
/// by shelf (home.rs); other packages follow with a generic card, on the
/// Party shelf.
const KNOWN: &[(&str, CardArt, Shelf)] = &[
    ("skybound", CardArt::Skybound, Shelf::Active),
    ("lost-temple", CardArt::LostTemple, Shelf::Active),
    ("splat-squad", CardArt::SplatSquad, Shelf::Active),
    ("mech-city", CardArt::MechCity, Shelf::Active),
    ("lily-pond", CardArt::LilyHop, Shelf::Active),
    ("bot-arena", CardArt::Package, Shelf::Active),
    ("climb", CardArt::Package, Shelf::Active),
    ("racing", CardArt::Package, Shelf::Active),
    ("happy-camper", CardArt::Package, Shelf::Active),
    // (The original Francci is retired: Francci Redux is "Francci" now,
    // 2026-11-27, package id kept.)
    ("francci-redux", CardArt::Package, Shelf::Music),
    ("neon-knockout", CardArt::BeatDojo, Shelf::Music),
    ("sky-show", CardArt::SkyShow, Shelf::Create),
    ("pet-pals", CardArt::PetPals, Shelf::Create),
    ("kitchen", CardArt::Kitchen, Shelf::Create),
    ("play-place", CardArt::PlayPlace, Shelf::Create),
    ("number-garden", CardArt::Package, Shelf::Learn),
    ("popcorn", CardArt::Popcorn, Shelf::Party),
    ("game-room", CardArt::GameRoom, Shelf::Party),
    ("zombie-party", CardArt::SpookyParty, Shelf::Party),
];

/// A game package's key art for its launcher card (home.rs `card_image`):
/// 1088 x 512, no text (the card prints the title). Without one, the card
/// shows its art from `KNOWN`, or the generic package art.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const CARD_IMAGE: &str = "card.jpg";

/// Rounds start and restart on their own (`--ez autoplay true` on the
/// phone): for benchmarks and soak tests of the real game loop. Without a
/// requested game it plays the first one.
pub static AUTOPLAY: AtomicBool = AtomicBool::new(false);

/// Game to open straight away (a package's id: `--es game popcorn`,
/// `DAD_GAME`).
static START_GAME: Mutex<Option<String>> = Mutex::new(None);

/// Requests a game by id at start-up (launch extra or environment).
pub fn request_game(id: &str) {
    if let Ok(mut g) = START_GAME.lock() {
        *g = Some(id.to_string());
    }
}

/// A game was requested at launch, or autoplay is on: tests and benchmarks,
/// which skip the start-up screen (intro.rs).
pub fn game_requested() -> bool {
    AUTOPLAY.load(Ordering::Relaxed) || START_GAME.lock().is_ok_and(|g| g.is_some())
}

/// A launcher card: the id of the game package it opens.
#[derive(Component)]
struct GameTile(String);

#[derive(Component)]
pub(crate) struct StatusText;

pub struct LauncherPlugin;

impl Plugin for LauncherPlugin {
    fn build(&self, app: &mut App) {
        app.init_state::<Mode>()
            .enable_state_scoped_entities::<Mode>()
            .add_systems(Startup, (setup_camera, setup_status_text))
            .add_systems(Update, update_status_text)
            .add_systems(OnEnter(Mode::Launcher), spawn_launcher)
            // A game brings its own music.
            .add_systems(OnEnter(Mode::Module), |mut loops: ResMut<Loops>| {
                loops.home = 0.0
            })
            .add_systems(Update, launcher_input.run_if(in_state(Mode::Launcher)));
    }
}

fn setup_camera(mut commands: Commands) {
    commands.spawn((
        Camera2d,
        OrthographicProjection {
            scaling_mode: ScalingMode::FixedVertical {
                viewport_height: WORLD_HEIGHT,
            },
            ..OrthographicProjection::default_2d()
        },
    ));
}

fn spawn_launcher(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    material: Res<ArtMaterial>,
    font: Res<GameFont>,
    mut loops: ResMut<Loops>,
    #[allow(unused_variables)] brand: Res<BrandFont>,
    #[cfg(not(target_arch = "wasm32"))] mut library: ResMut<crate::modules::Library>,
    #[cfg(not(target_arch = "wasm32"))] mut images: ResMut<Assets<Image>>,
    // Each package's decoded card.jpg, by id (with the package it came
    // from, to redo it when the package is replaced).
    #[cfg(not(target_arch = "wasm32"))] mut card_images: Local<
        std::collections::HashMap<String, (usize, Option<Handle<Image>>)>,
    >,
) {
    // Anyone may walk up and pick a game.
    WANTED_POSES.store(MAX_PLAYERS as u32, Ordering::Relaxed);
    // The system's own theme, not a game's music (sfx.rs). Under the
    // start-up screen it waits for the reveal (intro.rs).
    loops.music = 0.0;
    loops.home = if crate::intro::running() {
        0.0
    } else {
        crate::sfx::HOME_LEVEL
    };
    // One card per game (the backdrop, wordmark and player chips are
    // home.rs's), high enough that a hand resting at the hips picks nothing.
    #[allow(unused_mut)]
    let mut cards: Vec<(
        String,
        String,
        String,
        CardArt,
        Option<Handle<Image>>,
        Shelf,
    )> = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Installed and bundled game packages: ours first, in our order
        // and with their art, then any others. A package's own key art
        // (its card.jpg, rendered from the game itself) takes the place of ours,
        // decoded once per package.
        crate::modules::rescan(&mut library);
        for p in &library.packages {
            let m = &p.manifest;
            let (art, shelf) = KNOWN
                .iter()
                .find(|k| k.0 == m.id)
                .map_or((CardArt::Package, Shelf::Party), |k| (k.1, k.2));
            let key = std::sync::Arc::as_ptr(p) as usize;
            let image = match card_images.get(&m.id) {
                Some((k, image)) if *k == key => image.clone(),
                _ => {
                    let image = p
                        .files
                        .get(CARD_IMAGE)
                        .and_then(|jpeg| card_image(jpeg))
                        .map(|i| images.add(i));
                    card_images.insert(m.id.clone(), (key, image.clone()));
                    image
                }
            };
            cards.push((
                m.id.clone(),
                m.title.clone(),
                m.subtitle.clone(),
                art,
                image,
                shelf,
            ));
        }
        cards.sort_by_key(|c| KNOWN.iter().position(|k| k.0 == c.0).unwrap_or(KNOWN.len()));
    }
    // On a carousel, shelf by shelf (home.rs).
    spawn_carousel(
        &mut commands,
        &mut meshes,
        &material,
        &brand.0,
        cards.iter().map(|c| c.5).collect(),
    );
    for (i, (id, title, subtitle, art, image, shelf)) in cards.into_iter().enumerate() {
        let spec = CardSpec {
            marker: GameTile(id),
            title,
            subtitle,
            art,
            image,
            shelf,
        };
        spawn_card(
            &mut commands,
            &mut meshes,
            &mut materials,
            &material,
            &font,
            spec,
            i,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn launcher_input(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut pressed: EventReader<ButtonPressed>,
    tiles: Query<(&GameTile, Option<&Centered>)>,
    mut since: Local<f32>,
    mut next: ResMut<NextState<Mode>>,
    #[cfg(not(target_arch = "wasm32"))] library: Res<crate::modules::Library>,
    #[cfg(not(target_arch = "wasm32"))] mut active: ResMut<crate::modules::ActiveModule>,
) {
    *since += time.delta_secs();
    // Under the start-up screen, a hand held up picks nothing.
    if crate::intro::running() {
        pressed.clear();
        return;
    }
    // Opens a game package by id (the browser build has none).
    #[allow(unused_variables, unused_mut)]
    let mut open = |id: &str, next: &mut NextState<Mode>| -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = library.packages.iter().find(|p| p.manifest.id == id) {
            // The launcher lists packages without their sounds and music
            // (modules::rescan); the whole package is read now.
            match crate::modules::full_package(p) {
                Ok(full) => {
                    active.0 = Some(full);
                    next.set(Mode::Module);
                    return true;
                }
                Err(e) => warn!("{id}: {e}"),
            }
        }
        false
    };
    // A game requested at launch (or autoplay) opens straight away, once.
    let start = START_GAME.lock().ok().and_then(|mut g| g.take());
    if let Some(id) = start {
        if open(&id, &mut next) {
            return;
        }
        warn!("no game called {id}");
    }
    // Autoplay (after a moment) plays the first game.
    // (Popcorn Party first, as before the shelves reordered the cards.)
    if AUTOPLAY.load(Ordering::Relaxed)
        && *since > 1.0
        && std::iter::once("popcorn")
            .chain(KNOWN.iter().map(|k| k.0))
            .any(|id| open(id, &mut next))
    {
        return;
    }
    // Enter plays the game in the middle of the carousel.
    if keys.just_pressed(KeyCode::Enter) && !crate::leave::open() {
        if let Some((tile, _)) = tiles.iter().find(|(_, c)| c.is_some()) {
            open(&tile.0, &mut next);
            return;
        }
    }
    // A hold on the middle card plays it (a hold on a side card turns the
    // carousel instead: home.rs).
    for p in pressed.read() {
        if let Ok((tile, Some(_))) = tiles.get(p.0) {
            *since = 0.0;
            open(&tile.0, &mut next);
        }
    }
}

/// World-space text in the bottom-left corner (not a UI node: bevy_ui's
/// ~30 systems a frame and its render pass would be for this line alone).
fn setup_status_text(mut commands: Commands) {
    commands.spawn((
        StatusText,
        Text2d::new(""),
        TextFont {
            font_size: 16.0,
            ..default()
        },
        TextColor(Color::srgba(1.0, 1.0, 1.0, 0.45)),
        bevy::sprite::Anchor::BottomLeft,
        // Wraps the desktop simulator's long help line.
        bevy::text::TextBounds::new_horizontal(WORLD_HEIGHT * 16.0 / 9.0 - 40.0),
        Transform::from_xyz(0.0, 0.0, z::OVERLAY + 5.0),
    ));
}

#[allow(clippy::too_many_arguments)]
fn update_status_text(
    time: Res<Time>,
    stats: Res<PoseStats>,
    players: Res<Players>,
    diagnostics: Res<DiagnosticsStore>,
    field: Res<PlayField>,
    mut status: Query<(&mut Text2d, &mut Transform), With<StatusText>>,
    mut last_update: Local<f32>,
    mut counted: Local<(u32, f32)>,
) {
    // Every 10 s, the frame rate to the log (benchmarks compare it with
    // the camera's 30 fps): counted, not averaged.
    let now = time.elapsed_secs();
    counted.0 += 1;
    if now - counted.1 >= 10.0 {
        // With the frame load games read (scene3d/load.rs: the share of
        // frames late against the pace), to check it on the phone.
        #[cfg(not(target_arch = "wasm32"))]
        let load = crate::scene3d::load::frame_load();
        #[cfg(target_arch = "wasm32")]
        let load = 0.0;
        #[cfg(not(target_arch = "wasm32"))]
        let timing = crate::scene3d::load::timing::take_summary();
        #[cfg(target_arch = "wasm32")]
        let timing = String::new();
        info!(
            "rendered {:.1} frames/s, frame load {:.2}; {timing}",
            counted.0 as f32 / (now - counted.1),
            load
        );
        *counted = (0, now);
    }
    // Twice a second is plenty for a readout whose numbers change every frame.
    if now - *last_update < 0.5 {
        return;
    }
    *last_update = now;
    let Ok((mut status, mut transform)) = status.get_single_mut() else {
        return;
    };
    // 12 x 8 px in from the corner, as a 1080-unit-high world sees them.
    let corner = -field.half() + Vec2::new(14.0, 10.0);
    if transform.translation.truncate() != corner {
        transform.translation = corner.extend(transform.translation.z);
    }
    // Only shown in the debug view (or the desktop simulator).
    let simulated = stats.source == Some(PoseSourceKind::Simulated);
    let line = if DEBUG_VIEW.load(Ordering::Relaxed)
        || (cfg!(not(target_os = "android")) && simulated)
    {
        let source = match stats.source {
            Some(PoseSourceKind::Camera) if stats.camera_active(now) => "camera",
            Some(PoseSourceKind::Simulated) => "simulator",
            _ => "waiting for camera",
        };
        let render_fps = diagnostics
            .get(&FrameTimeDiagnosticsPlugin::FPS)
            .and_then(|fps| fps.smoothed())
            .unwrap_or(0.0);
        let mut line = format!(
            "render {render_fps:.0} fps | pose: {source} {:.0} fps | players {} | tracking {}",
            stats.fps,
            players.count(),
            WANTED_POSES.load(Ordering::Relaxed)
        );
        if simulated {
            line.push_str(" | mouse: Red's hands, hold H: arms up (take over), 1: Red bot, 2-4: bots, Enter: start, Esc: back / exit, D: debug view");
        }
        line
    } else {
        String::new()
    };
    if status.0 != line {
        status.0 = line;
    }
}
