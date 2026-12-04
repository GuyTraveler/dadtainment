//! Leaving a game, the same way in every game: the
//! core's "GAMES" chip in the top-right corner (where the games used to
//! draw their own). Hold a hand on it, click it, or press Escape (Back on
//! the phone) and the game pauses under a panel with two choices, KEEP
//! PLAYING and BACK TO GAMES. Escape again keeps playing; Enter leaves.
//!
//! While a round plays there's no host to hold the chip (control.rs), so
//! the chip reads PAUSE, "hands on head": any player holding both hands on
//! their head for PAUSE_HOLD, still, opens the same panel. Once the pose is
//! recognised a ring over their head fills as they hold it, with "Keep
//! holding..." over it. The pose (hands_on_head) is measured in the
//! player's own torso lengths, with room for the phone's jitter and a
//! wrist lost by the hair: the hands at the head (not above it, not at the
//! chin), the elbows up and out, the pose held still. A game may also turn
//! the pose off for a while (op::PAUSE_GESTURE; on again at the start and
//! end of every game).
//!
//! The pause is the core's: the game module isn't run (its clock, music and
//! the popper's hum stop with it, src/modules), and only the panel's buttons
//! take hands (gesture.rs).
//!
//! Within a child's reach (2026-11-15: the back button in the top right
//! was out of young children's reach): between rounds the chip
//! is bigger and its hit area runs on past the screen's top and right
//! edges, so a hand thrown up and out at about the top of the head, or any
//! over-reach into the corner, holds it (`chip_place`); a fill grows
//! across it over 1.5 s. (The old chip stopped short of the edges: the
//! cursor, held at the corner by a full stretch, missed it.) The hands-on-head
//! pose now opens the panel anywhere in a game (not only in a round), and
//! the player who made it chooses on the panel at once (control.rs).
//!
//! Closing DadTainment (2026-11-22: there was no way to exit it on the PC or on
//! Android): on the home screen the same chip reads EXIT,
//! and it, Escape or Back opens the same panel asking "Close
//! DadTainment?", KEEP PLAYING or CLOSE (two deliberate holds, so a hand
//! resting in the corner never closes it). CLOSE ends the app: on Android
//! the activity finishes (and platform/host.rs ends the process), on a PC
//! the window closes. Escape again keeps playing; Enter closes.
//!
//! The end-of-game choice (op::END_CHOICE, `ctx.game_over()`): when a game
//! ends, two big buttons side by side low on the screen, KEEP PLAYING and
//! GO BACK (home), over the game's celebration, which keeps running; the
//! game's own buttons are hidden meanwhile (src/modules).

use std::sync::atomic::{AtomicBool, Ordering};

use bevy::prelude::*;
use bevy::sprite::Anchor;

use crate::art::{ArtMaterial, Shape, mix};
use crate::gesture::{ButtonPressed, HoverButton};
use crate::launcher::Mode;
use crate::pose::PlayField;
use crate::sfx::{Sounds, play};
use crate::theme::{BRAND_AMBER, BRAND_CHARCOAL, BrandFont, z};

static OPEN: AtomicBool = AtomicBool::new(false);

/// The leave panel is open: the game is paused.
pub fn open() -> bool {
    OPEN.load(Ordering::Relaxed)
}

/// Opens the panel as if the chip were held (the desktop's `DAD_PAUSE_AT`).
pub static REQUEST: AtomicBool = AtomicBool::new(false);

/// Where the back choice goes inside a game with its own menu (op::BACK_TO,
/// e.g. Play Place's modes): "BACK TO <label>"; empty: back to the games.
static BACK_LABEL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
/// The players chose that back (the game reads it once: FLAG_BACK).
static BACK_TAKEN: AtomicBool = AtomicBool::new(false);

pub fn set_back_label(label: &str) {
    if let Ok(mut l) = BACK_LABEL.lock() {
        if *l != label {
            *l = label.to_string();
        }
    }
}

fn back_label() -> String {
    BACK_LABEL.lock().map(|l| l.clone()).unwrap_or_default()
}

pub fn take_back() -> bool {
    BACK_TAKEN.swap(false, Ordering::Relaxed)
}

/// Escape, and the phone's Back: winit maps Android's KEYCODE_BACK (4) to
/// no physical key, so it arrives as an unidentified Android key code, never
/// as BrowserBack (2026-11-23: Back on the S10e did nothing anywhere).
pub(crate) const BACK_KEYS: [KeyCode; 3] = [
    KeyCode::Escape,
    KeyCode::BrowserBack,
    KeyCode::Unidentified(bevy::input::keyboard::NativeKeyCode::Android(4)),
];

/// Both hands on the head this long, held still, pauses a round.
const PAUSE_HOLD: f32 = 2.0;
/// The ring (and "Keep holding…") shows once a hold is this far along:
/// the pose is recognised (brief touches pass unseen).
const PAUSE_SHOW: f32 = 0.3;
/// A hand moving more than this (torso lengths, against the head) from
/// where it has been resting (its average over about two seconds) starts the
/// hold again: the pose is held still, never passed through while catching
/// or dancing. (The phone's wrists jitter by about 0.02-0.07 torso a frame
/// at living-room distance; their filtered positions much less.)
const PAUSE_STILL: f32 = 0.25;
/// The pose may drop out this long (a wrist the camera loses for a few
/// frames by the hair) with the time counting on, as joining's (it pauses
/// only on a frame with the pose there); longer, it drains (PAUSE_DRAIN).
const PAUSE_GRACE: f32 = 0.35;
/// After PAUSE_GRACE the hold drains at this rate (seconds a second) rather
/// than starting again, while the camera can't say (a wrist lost in the
/// hair for half a second costs half a second, not the whole hold:
/// 2026-11-22)...
const PAUSE_DRAIN: f32 = 1.0;
/// ... and at this rate, at once, when it can: the hands seen away from the
/// head (catching, dancing past it), so passing through the pose again and
/// again never adds up to a pause.
const PAUSE_DROP: f32 = 4.0;

/// A game may turn the pose off during intense play (op::PAUSE_GESTURE;
/// on again by default in every game). The chip, Escape and Back still pause.
static GESTURE_OFF: AtomicBool = AtomicBool::new(false);

pub fn set_pause_gesture(on: bool) {
    GESTURE_OFF.store(!on, Ordering::Relaxed);
}

/// The chip between rounds, when the host's cursor can hold it: bigger,
/// in the top-right corner where every game already leaves room for it
/// (control.rs maps the host's hand against their own shoulder, so that
/// corner is the hand stretched up and out: 2026-11-15, the back button in
/// the top right was out of young children's reach). Its hit area runs
/// on past the screen's right and top edges: the cursor stops at the edge,
/// so a hand thrown up into the corner, however far, lands on it (the old
/// chip stopped 20 units short of the edge, so a full stretch missed it,
/// and only a precise reach of about a whole arm hit it). (Lower down the
/// right edge it sat on games' carousel arrows: Lily Hop's title.)
const CHIP_SIZE: Vec2 = Vec2::new(310.0, 112.0);
/// How far the hit area reaches in from the chip (left, down), and on past
/// the screen's edges.
const CHIP_REACH: Vec2 = Vec2::new(30.0, 30.0);
const CHIP_PAST_EDGE: f32 = 160.0;
/// While a round plays nobody has a cursor (the pose pauses, or a click):
/// the chip is a small reminder in the corner, out of the game's way.
const PILL_SCALE: f32 = 0.78;
/// Holding the chip this long opens the panel (a visible fill across it).
const CHIP_HOLD: f32 = 1.5;
const BUTTON_SIZE: Vec2 = Vec2::new(460.0, 180.0);
/// The end-of-game choice's two buttons (side by side, low: at about the
/// shoulders in the cursor's body space).
const END_BUTTON: Vec2 = Vec2::new(540.0, 210.0);
const END_Y: f32 = -262.0;
/// Under autoplay the end choice keeps playing after this long.
const END_AUTOPLAY: f32 = 4.0;
/// The game's results show alone this long before the end choice comes up
/// (otherwise the panel covered the games' award cards).
const END_DELAY: f32 = 3.0;

/// The game has ended (op::END_CHOICE): the end-of-game choice shows.
static END_WANTED: AtomicBool = AtomicBool::new(false);
/// The players chose KEEP PLAYING (the game reads it once:
/// FLAG_KEEP_PLAYING).
static KEEP_TAKEN: AtomicBool = AtomicBool::new(false);

/// The end-of-game choice is up: the game's own buttons wait under it.
pub fn end_choice_open() -> bool {
    END_WANTED.load(Ordering::Relaxed)
}

pub fn set_end_choice(on: bool) {
    END_WANTED.store(on, Ordering::Relaxed);
    if !on {
        END_QUIET.store(false, Ordering::Relaxed);
    }
}

/// The end choice with the core's quiet time-out (op::END_CHOICE 2, the
/// Play Card): after protocol::END_QUIET_SECS with nobody choosing, the
/// band closes and the game hears of it once (FLAG_END_TIMEOUT), going
/// back to its card. No number counts down on the screen.
static END_QUIET: AtomicBool = AtomicBool::new(false);
static END_TIMED_OUT: AtomicBool = AtomicBool::new(false);

pub fn set_end_choice_quiet(on: bool, quiet: bool) {
    END_WANTED.store(on, Ordering::Relaxed);
    END_QUIET.store(on && quiet, Ordering::Relaxed);
}

pub fn take_end_timeout() -> bool {
    END_TIMED_OUT.swap(false, Ordering::Relaxed)
}

pub fn take_keep_playing() -> bool {
    KEEP_TAKEN.swap(false, Ordering::Relaxed)
}

/// Only the panel's and the end choice's buttons take hands now.
pub fn modal() -> bool {
    open() || end_choice_open()
}

/// Above the games' HUD, under the start-up screen.
const Z_CHIP: f32 = z::OVERLAY + 2.0;
const Z_PANEL: f32 = z::OVERLAY + 4.0;

/// The chip's hit area (the entity, with the HoverButton); its picture is
/// a child ([`ChipLook`]) placed within it.
#[derive(Component)]
pub(crate) struct LeaveChip;

#[derive(Component)]
struct ChipLook;

/// The fill across the chip while it's held.
#[derive(Component)]
struct ChipFill;

/// The end-of-game choice and its two buttons.
#[derive(Component)]
struct EndPanel;

#[derive(Component)]
struct EndKeep;

#[derive(Component)]
struct EndBack;

/// "Raise a hand to choose" / "Hold a hand on your choice".
#[derive(Component)]
struct EndHint;

/// The chip's words: GAMES between rounds, PAUSE (and how) in a round.
#[derive(Component)]
struct ChipText;

#[derive(Component)]
struct ChipHint;

/// The ring over a player holding their hands on their head.
#[derive(Component)]
struct PauseRing(usize);

#[derive(Component)]
struct PauseFill(usize);

/// Per player: how long their hands have been on their head, held still.
#[derive(Resource, Default)]
struct PauseHolds([PauseHold; crate::pose::MAX_PLAYERS]);

/// One player's hold: how long, where their hands rest (against the head,
/// in torso lengths: a slow average), and how long the pose has been lost.
#[derive(Clone, Copy, Default)]
struct PauseHold {
    held: f32,
    rest: Option<[Vec2; 2]>,
    missing: f32,
}

impl PauseHold {
    /// A frame of `dt` with this player (None: not in play now): how long
    /// the pose has been held still.
    fn step(&mut self, p: Option<&crate::pose::TrackedPlayer>, dt: f32) -> f32 {
        let Some(p) = p else {
            *self = Self::default();
            return 0.0;
        };
        let Some(hands) = hands_on_head(p) else {
            // Lost for a moment (a wrist by the hair) after holding it: the
            // time counts on (as joining's), then drains. Seen out of the
            // pose: drains fast.
            self.missing += dt;
            let change = if !pose_unclear(p) {
                -PAUSE_DROP
            } else if self.missing <= PAUSE_GRACE && self.held > 0.0 {
                1.0
            } else {
                -PAUSE_DRAIN
            };
            self.held += change * dt;
            if self.held <= 0.0 {
                *self = Self::default();
            }
            // (It completes only on a frame with the pose seen.)
            return self.held.clamp(0.0, PAUSE_HOLD - 1e-3);
        };
        self.missing = 0.0;
        // The hands seen now against where they've rested (a hand lost this
        // frame keeps its place).
        let mut rest = self.rest.unwrap_or([Vec2::NAN; 2]);
        let mut still = self.rest.is_some();
        for (r, h) in rest.iter_mut().zip(hands) {
            let Some(h) = h else { continue };
            if r.is_nan() {
                *r = h;
            } else if r.distance(h) > PAUSE_STILL {
                still = false;
            } else {
                *r = r.lerp(h, (dt / 2.0).min(1.0));
            }
        }
        if still {
            self.held += dt;
            self.rest = Some(rest);
        } else {
            *self = Self {
                held: 0.0,
                rest: Some(hands.map(|h| h.unwrap_or(Vec2::NAN))),
                missing: 0.0,
            };
        }
        self.held
    }
}

#[derive(Component)]
struct Panel;

#[derive(Component)]
struct KeepPlaying;

#[derive(Component)]
struct BackToGames;

/// A hold's progress bar, `width` long, under its button (the parent).
#[derive(Component)]
struct HoldBar(f32);

pub struct LeavePlugin;

impl Plugin for LeavePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PauseHolds>()
            .add_systems(Startup, spawn_pause_rings)
            .add_systems(
                Update,
                pause_pose
                    .run_if(in_state(Mode::Module))
                    .after(crate::pose::PoseSystems),
            )
            .add_systems(OnEnter(Mode::Module), spawn_chip)
            .add_systems(OnEnter(Mode::Launcher), spawn_chip)
            .add_systems(
                OnEnter(Mode::Launcher),
                |mut commands: Commands, panels: Query<Entity, With<Panel>>| {
                    close(&mut commands, &panels)
                },
            )
            .add_systems(
                OnExit(Mode::Launcher),
                |mut commands: Commands, panels: Query<Entity, With<Panel>>| {
                    close(&mut commands, &panels)
                },
            )
            .add_systems(Update, (input, place_chip, hold_bars))
            .add_systems(
                Update,
                end_choice
                    .run_if(in_state(Mode::Module))
                    .after(crate::control::HostSystems),
            )
            // Each game starts (and ends) without the end choice.
            .add_systems(OnEnter(Mode::Module), || {
                END_WANTED.store(false, Ordering::Relaxed);
                KEEP_TAKEN.store(false, Ordering::Relaxed);
            })
            .add_systems(OnExit(Mode::Module), || {
                END_WANTED.store(false, Ordering::Relaxed)
            });
    }
}

/// A rounded panel with a thin edge.
fn plate(s: &mut Shape, size: Vec2, radius: f32, edge: Color, top: Color, bottom: Color) {
    s.rounded_rect(
        Vec2::ZERO,
        size + Vec2::splat(6.0),
        radius + 3.0,
        edge,
        edge,
    );
    s.rounded_rect(Vec2::ZERO, size, radius, top, bottom);
}

/// A bar under a button that fills while a hand holds it.
fn hold_bar(meshes: &mut Assets<Mesh>, material: &ArtMaterial, width: f32, y: f32) -> impl Bundle {
    hold_bar_in(meshes, material, width, y, BRAND_AMBER, 4.0)
}

fn hold_bar_in(
    meshes: &mut Assets<Mesh>,
    material: &ArtMaterial,
    width: f32,
    y: f32,
    color: Color,
    half: f32,
) -> impl Bundle {
    let mut bar = Shape::new();
    bar.quad(
        [
            Vec2::new(0.0, half),
            Vec2::new(1.0, half),
            Vec2::new(1.0, -half),
            Vec2::new(0.0, -half),
        ],
        [color; 4],
    );
    (
        HoldBar(width),
        Mesh2d(meshes.add(bar.mesh())),
        MeshMaterial2d(material.0.clone()),
        Transform::from_xyz(-width * 0.5, y, 0.3).with_scale(Vec3::new(0.0, 1.0, 1.0)),
    )
}

/// The back chip's picture: a plate with a back arrow in the logo's
/// hexagon. Shared with the home screen's AVATARS chip's placement rule.
fn chip_plate(size: Vec2) -> Shape {
    let mut chip = Shape::new();
    chip.glow(
        Vec2::ZERO,
        size * 0.75,
        Color::srgba(0.0, 0.0, 0.0, 0.45),
        Color::srgba(0.0, 0.0, 0.0, 0.0),
    );
    plate(
        &mut chip,
        size,
        30.0,
        BRAND_AMBER.with_alpha(0.9),
        Color::srgba(0.17, 0.17, 0.19, 0.94),
        BRAND_CHARCOAL.with_alpha(0.94),
    );
    chip
}

fn spawn_chip(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<BrandFont>,
    mode: Res<State<Mode>>,
) {
    let mut chip = chip_plate(CHIP_SIZE);
    // A back arrow in a hexagon, the logo's shape.
    let hc = Vec2::new(-CHIP_SIZE.x * 0.5 + 56.0, 0.0);
    let hexagon: Vec<Vec2> = (0..6)
        .map(|k| {
            hc + Vec2::from_angle(
                std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::TAU / 6.0,
            ) * 38.0
        })
        .collect();
    chip.poly(&hexagon, BRAND_AMBER);
    chip.poly(
        &[
            hc + Vec2::new(-17.0, 0.0),
            hc + Vec2::new(6.0, 19.0),
            hc + Vec2::new(6.0, -19.0),
        ],
        BRAND_CHARCOAL,
    );
    chip.line(
        hc + Vec2::new(2.0, 0.0),
        hc + Vec2::new(19.0, 0.0),
        10.0,
        BRAND_CHARCOAL,
    );
    // The fill that grows across the chip while a hand holds it (a quad
    // 0..1 wide, scaled).
    let inner = CHIP_SIZE - Vec2::splat(14.0);
    let mut fill = Shape::new();
    let h = inner.y * 0.5;
    fill.quad(
        [
            Vec2::new(0.0, h),
            Vec2::new(1.0, h),
            Vec2::new(1.0, -h),
            Vec2::new(0.0, -h),
        ],
        [BRAND_AMBER.with_alpha(0.5); 4],
    );
    let text_x = -CHIP_SIZE.x * 0.5 + 106.0;
    commands
        .spawn((
            LeaveChip,
            HoverButton {
                hold_secs: CHIP_HOLD,
                ..HoverButton::new(CHIP_SIZE)
            },
            Transform::from_xyz(760.0, 300.0, Z_CHIP),
            Visibility::default(),
            StateScoped(*mode.get()),
        ))
        .with_children(|p| {
            p.spawn((
                ChipLook,
                Mesh2d(meshes.add(chip.mesh())),
                MeshMaterial2d(material.0.clone()),
                Transform::default(),
                Visibility::default(),
            ))
            .with_children(|p| {
                p.spawn((
                    ChipFill,
                    Mesh2d(meshes.add(fill.mesh())),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(-inner.x * 0.5, 0.0, 0.1)
                        .with_scale(Vec3::new(0.0, 1.0, 1.0)),
                ));
                p.spawn((
                    ChipText,
                    Text2d::new("GAMES"),
                    TextFont {
                        font: font.0.clone(),
                        font_size: 46.0,
                        ..default()
                    },
                    TextColor(Color::srgb(0.97, 0.97, 0.98)),
                    Anchor::CenterLeft,
                    Transform::from_xyz(text_x, 0.0, 0.2),
                ));
                p.spawn((
                    ChipHint,
                    Text2d::new("or hands on head"),
                    TextFont {
                        font: font.0.clone(),
                        font_size: 21.0,
                        ..default()
                    },
                    TextColor(BRAND_AMBER),
                    Anchor::CenterLeft,
                    Transform::from_xyz(text_x, -30.0, 0.2),
                    Visibility::Hidden,
                ));
            });
        });
}

/// Where the back chip (and the home screen's AVATARS chip) sits, and its
/// hit area: (the picture's centre, the hit area's centre and size). With
/// a cursor (between rounds), big and in reach, the hit area running on
/// past the right and top edges; in a round, the small corner pill.
pub(crate) fn chip_place(half: Vec2, size: Vec2, pill: bool) -> (Vec2, Vec2, Vec2) {
    if pill {
        let s = size * PILL_SCALE;
        let at = Vec2::new(half.x - s.x * 0.5 - 30.0, half.y - s.y * 0.5 - 18.0);
        return (at, at, s + Vec2::new(20.0, 30.0));
    }
    let at = Vec2::new(half.x - size.x * 0.5 - 24.0, half.y - size.y * 0.5 - 18.0);
    let min = at - size * 0.5 - CHIP_REACH;
    let max = half + Vec2::splat(CHIP_PAST_EDGE);
    ((at), (min + max) * 0.5, max - min)
}

/// The chip keeps to the screen's top-right corner (phones are wider than
/// 16:9), and says PAUSE while a round plays.
#[allow(clippy::type_complexity)]
fn place_chip(
    field: Res<PlayField>,
    seats: Res<crate::seats::Seats>,
    mode: Res<State<Mode>>,
    mut chips: Query<(&mut Transform, &mut HoverButton, &mut Visibility), With<LeaveChip>>,
    mut looks: Query<&mut Transform, (With<ChipLook>, Without<LeaveChip>)>,
    mut fills: Query<&mut Transform, (With<ChipFill>, Without<LeaveChip>, Without<ChipLook>)>,
    mut words: Query<
        (&mut Text2d, &mut Transform),
        (
            With<ChipText>,
            Without<LeaveChip>,
            Without<ChipLook>,
            Without<ChipFill>,
        ),
    >,
    mut hints: Query<
        (&mut Text2d, &mut Visibility),
        (With<ChipHint>, Without<LeaveChip>, Without<ChipText>),
    >,
) {
    let home = *mode.get() == Mode::Launcher;
    let round = seats.mode == crate::seats::SeatMode::Round && !home;
    let (look_at, hit_at, hit) = if home && crate::fullscreen::chip_shown() {
        // The FULL SCREEN chip has the corner (the game in a DeX window):
        // EXIT sits to its left.
        let half = field.half();
        let at = Vec2::new(
            half.x - crate::fullscreen::SIZE.x - 60.0 - CHIP_SIZE.x * 0.5 - 30.0,
            half.y - CHIP_SIZE.y * 0.5 - 18.0,
        );
        (at, at, CHIP_SIZE + CHIP_REACH)
    } else {
        chip_place(field.half(), CHIP_SIZE, round)
    };
    // Under the end-of-game choice (which has its own GO BACK) it's gone;
    // on the home screen, under the start-up screen too.
    let shown = !end_choice_open() && !(home && crate::intro::running());
    let mut progress = 0.0;
    for (mut tf, mut button, mut vis) in &mut chips {
        if tf.translation.truncate() != hit_at {
            tf.translation = hit_at.extend(Z_CHIP);
        }
        let size = if shown { hit } else { Vec2::ZERO };
        if button.size != size {
            button.size = size;
        }
        vis.set_if_neq(if shown {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        progress = button.progress;
    }
    let scale = if round { PILL_SCALE } else { 1.0 };
    for mut tf in &mut looks {
        let local = (look_at - hit_at).extend(0.0);
        if tf.translation != local || tf.scale.x != scale {
            tf.translation = local;
            tf.scale = Vec3::splat(scale);
        }
    }
    let w = (CHIP_SIZE.x - 14.0) * progress;
    for mut tf in &mut fills {
        if (tf.scale.x - w).abs() > 0.5 {
            tf.scale.x = w;
        }
    }
    let word = if home {
        "EXIT"
    } else if round {
        "PAUSE"
    } else if !back_label().is_empty() {
        "BACK"
    } else {
        "GAMES"
    };
    // The words sit higher, over "or hands on head", wherever that pose
    // opens the panel (in a game, unless the game has turned it off).
    let pose = *mode.get() == Mode::Module && !GESTURE_OFF.load(Ordering::Relaxed);
    let y = if pose { 13.0 } else { 0.0 };
    let hint = if round {
        "hands on head"
    } else {
        "or hands on head"
    };
    for (mut t, mut tf) in &mut words {
        if t.0 != word {
            t.0 = word.into();
        }
        if tf.translation.y != y {
            tf.translation.y = y;
        }
    }
    for (mut t, mut v) in &mut hints {
        if t.0 != hint {
            t.0 = hint.into();
        }
        v.set_if_neq(if pose {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

/// Both hands on the head, and where they are (against the head's centre,
/// in torso lengths; left, right). Every tolerance is in the player's own
/// torso lengths, so it reads the same for a small child far back on a
/// jittery 640x360 camera as for a grown-up near it (2026-11-09: the pause
/// was too hard to trigger in other games, as the 2026-11-02 version wanted the
/// elbows wider than the hands by a tenth of a torso, the wrists clearly
/// seen, and both under a crown estimated from the nose; real poses at
/// living-room distance rarely gave all of it). Still never a bucket held
/// overhead (wrists above the head, arms reaching up) or at the chin, nor
/// dancing (the hold must be still, `PauseHold`):
///
/// - each elbow seen, raised (over its shoulder by 0.05 torso) but not
///   above the head (0.4 torso over the nose), and out from the head's
///   middle (0.2 torso);
/// - each wrist, where the camera has it (faintly is enough), at the head:
///   within 0.6 torso of its centre, from a little under the nose (0.15)
///   to the top of the head (0.45 over the nose), within 0.32 torso of its
///   middle across, and no further out than its elbow (with 0.1 to
///   spare). (No bend test: with the elbows forward,
///   the arm looks straight in the picture);
/// - one wrist may be lost (by the hair) if its elbow is clearly up and out
///   (0.2 torso over the shoulder, 0.28 from the head's middle), its place
///   then given by the elbow;
/// - the elbows one each side of the head.
/// The camera can't say whether the hands are on the head: a wrist, an
/// elbow or a shoulder it doesn't have at all, or the head itself (neither
/// the nose nor both ears).
fn pose_unclear(p: &crate::pose::TrackedPlayer) -> bool {
    use crate::pose::landmark as lm;
    let has = |i: usize| p.faint(i).is_some();
    let head = has(lm::NOSE) || (has(7) && has(8));
    !head
        || [
            lm::LEFT_WRIST,
            lm::RIGHT_WRIST,
            lm::LEFT_ELBOW,
            lm::RIGHT_ELBOW,
            lm::LEFT_SHOULDER,
            lm::RIGHT_SHOULDER,
        ]
        .iter()
        .any(|&i| !has(i))
}

pub(crate) fn hands_on_head(p: &crate::pose::TrackedPlayer) -> Option<[Option<Vec2>; 2]> {
    use crate::pose::landmark as lm;
    // Joints the camera has at all (the hysteresis of `joint` is for
    // drawing; a wrist by the hair is often faint).
    let faint = |i: usize| (p.visibility[i] >= 0.3 || p.joint(i).is_some()).then_some(p.joints[i]);
    let torso = p.torso_length();
    // The nose and the ears faintly seen are enough (2026-11-22: with the
    // hands on the head a forearm hides the nose, and a raised arm a
    // shoulder, for a run of frames: the hold kept starting again). The
    // head's centre: between the ears, else a little over the nose; the
    // nose, if it's hidden, a little under the ears' middle.
    let ears = faint(7).zip(faint(8)).map(|(a, b)| (a + b) * 0.5);
    let nose = faint(lm::NOSE).or_else(|| ears.map(|e| e - Vec2::new(0.0, 0.05 * torso)))?;
    let head = ears.unwrap_or(nose + Vec2::new(0.0, 0.05 * torso));
    let mut lost = 0;
    // (Some(None): the arm is right, its wrist lost.)
    let mut arm = |wrist: usize, elbow: usize, shoulder: usize| -> Option<Option<Vec2>> {
        let (e, s) = (faint(elbow)?, faint(shoulder)?);
        let out = (e.x - head.x).abs();
        if e.y < s.y + 0.05 * torso || e.y > nose.y + 0.4 * torso || out < 0.2 * torso {
            return None;
        }
        match faint(wrist) {
            Some(w) => {
                let at_head = w.distance(head) < 0.6 * torso
                    && w.y > nose.y - 0.15 * torso
                    && w.y < nose.y + 0.45 * torso;
                // At the head's side or top, not beside it (a head is
                // about 0.4 torso wide), and no further out than the elbow.
                let inward = (w.x - head.x).abs() <= (out + 0.1 * torso).min(0.32 * torso);
                (at_head && inward).then_some(Some((w - head) / torso))
            }
            None => {
                lost += 1;
                (e.y > s.y + 0.2 * torso && out > 0.28 * torso).then_some(None)
            }
        }
    };
    let l = arm(lm::LEFT_WRIST, lm::LEFT_ELBOW, lm::LEFT_SHOULDER)?;
    let r = arm(lm::RIGHT_WRIST, lm::RIGHT_ELBOW, lm::RIGHT_SHOULDER)?;
    let sides =
        (p.joints[lm::LEFT_ELBOW].x - head.x) * (p.joints[lm::RIGHT_ELBOW].x - head.x) < 0.0;
    (sides && lost < 2).then_some([l, r])
}

fn spawn_pause_rings(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<crate::theme::GameFont>,
) {
    let mut ring = Shape::new();
    let (outer, inner) = (
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(46.0), 40),
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(37.0), 40),
    );
    ring.glow(
        Vec2::ZERO,
        Vec2::splat(76.0),
        BRAND_AMBER.with_alpha(0.35),
        BRAND_AMBER.with_alpha(0.0),
    );
    for i in 0..outer.len() {
        let j = (i + 1) % outer.len();
        ring.quad([outer[i], outer[j], inner[j], inner[i]], [Color::WHITE; 4]);
    }
    // Two pause bars over the fill.
    for x in [-9.0, 9.0] {
        ring.rounded_rect(
            Vec2::new(x, 0.0),
            Vec2::new(10.0, 34.0),
            3.0,
            Color::WHITE,
            Color::WHITE,
        );
    }
    let ring = meshes.add(ring.mesh());
    let mut fill = Shape::new();
    fill.circle(Vec2::ZERO, 37.0, BRAND_AMBER);
    let fill = meshes.add(fill.mesh());
    for i in 0..crate::pose::MAX_PLAYERS {
        commands
            .spawn((
                PauseRing(i),
                Mesh2d(ring.clone()),
                MeshMaterial2d(material.0.clone()),
                Transform::from_xyz(0.0, 0.0, z::HUD + 5.0),
                Visibility::Hidden,
            ))
            .with_children(|p| {
                p.spawn((
                    PauseFill(i),
                    Mesh2d(fill.clone()),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(0.0, 0.0, -0.05).with_scale(Vec3::ZERO),
                ));
            });
        // The pose is recognised: say so, so the player keeps still.
        let label = crate::theme::spawn_label(
            &mut commands,
            &font,
            "Keep holding...",
            32.0,
            Color::WHITE,
            4.0,
            Vec3::ZERO,
        );
        commands
            .entity(label)
            .insert((PauseLabel(i), Visibility::Hidden));
    }
}

/// "Keep holding…" over a pause ring.
#[derive(Component)]
struct PauseLabel(usize);

/// While a round plays: a player's hands on their head for PAUSE_HOLD
/// opens the panel (as the chip would).
#[allow(clippy::type_complexity)]
fn pause_pose(
    time: Res<Time>,
    seats: Res<crate::seats::Seats>,
    players: Res<crate::pose::Players>,
    mut holds: ResMut<PauseHolds>,
    field: Res<PlayField>,
    mut rings: Query<(&PauseRing, &mut Transform, &mut Visibility)>,
    mut fills: Query<(&PauseFill, &mut Transform), Without<PauseRing>>,
    mut labels: Query<
        (&PauseLabel, &mut Transform, &mut Visibility),
        (Without<PauseRing>, Without<PauseFill>),
    >,
) {
    // In a round, and between rounds too (the title, the results, the
    // lobby): the same pose opens the same panel anywhere in a game, so a
    // child who can't reach the chip always has a way back. (The players
    // only: the seated, or anyone before anyone has sat down is nobody.)
    let round = !modal() && !seats.zone_hold() && !GESTURE_OFF.load(Ordering::Relaxed);
    let dt = time.delta_secs();
    for i in 0..crate::pose::MAX_PLAYERS {
        let held = holds.0[i].step(players.slots[i].as_ref().filter(|_| round), dt);
        if held >= PAUSE_HOLD {
            info!("leave: player {} paused (hands on head)", i + 1);
            holds.0 = default();
            REQUEST.store(true, Ordering::Relaxed);
            // They choose on the panel at once (no hand to raise first).
            crate::control::give_to(i);
            break;
        }
    }
    // Over the head, or under the top of the screen for someone tall.
    let over = |i: usize| {
        let p = players.slots[i]
            .as_ref()
            .filter(|_| round && holds.0[i].held >= PAUSE_SHOW)?;
        let nose = p.joint(crate::pose::landmark::NOSE)?;
        Some(Vec2::new(
            nose.x,
            (nose.y + p.torso_length() * 0.9 + 80.0).min(field.half().y - 140.0),
        ))
    };
    for (r, mut tf, mut vis) in &mut rings {
        let head = over(r.0);
        vis.set_if_neq(if head.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some(h) = head {
            tf.translation = h.extend(z::HUD + 5.0);
        }
    }
    for (l, mut tf, mut vis) in &mut labels {
        let head = over(l.0);
        vis.set_if_neq(if head.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some(h) = head {
            tf.translation = (h + Vec2::new(0.0, 74.0)).extend(z::HUD + 5.1);
        }
    }
    for (f, mut tf) in &mut fills {
        let s = ((holds.0[f.0].held - PAUSE_SHOW) / (PAUSE_HOLD - PAUSE_SHOW)).clamp(0.0, 1.0);
        if tf.scale.x != s {
            tf.scale = Vec3::splat(s);
        }
    }
}

fn hold_bars(buttons: Query<&HoverButton>, mut bars: Query<(&HoldBar, &Parent, &mut Transform)>) {
    for (bar, parent, mut tf) in &mut bars {
        let x = buttons.get(parent.get()).map_or(0.0, |b| b.progress) * bar.0;
        if tf.scale.x != x {
            tf.scale.x = x;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn input(
    mut commands: Commands,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut pressed: EventReader<ButtonPressed>,
    chips: Query<(), With<LeaveChip>>,
    keep: Query<(), With<KeepPlaying>>,
    back: Query<(), With<BackToGames>>,
    panels: Query<Entity, With<Panel>>,
    mode: Res<State<Mode>>,
    mut next: ResMut<NextState<Mode>>,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<BrandFont>,
    sounds: Res<Sounds>,
    mut exit: EventWriter<AppExit>,
) {
    let home = *mode.get() == Mode::Launcher;
    // The end-of-game choice has the keys (and its own GO BACK).
    if end_choice_open() && !open() {
        pressed.clear();
        REQUEST.store(false, Ordering::Relaxed);
        return;
    }
    let escape = keys.any_just_pressed(BACK_KEYS) && !(home && crate::intro::running());
    let (mut chip, mut stay, mut leave) = (REQUEST.swap(false, Ordering::Relaxed), false, false);
    for p in pressed.read() {
        chip |= chips.contains(p.0);
        stay |= keep.contains(p.0);
        leave |= back.contains(p.0);
    }
    if open() {
        // The panel has Enter (not the home screen's carousel under it).
        let enter = keys.just_pressed(KeyCode::Enter);
        keys.clear_just_pressed(KeyCode::Enter);
        if leave || enter {
            close(&mut commands, &panels);
            if home {
                quit(&mut exit);
            } else if back_label().is_empty() || *mode.get() != Mode::Module {
                next.set(Mode::Launcher);
            } else {
                // Back to the game's own menu.
                BACK_TAKEN.store(true, Ordering::Relaxed);
                play(&mut commands, &sounds.tick, 0.5);
            }
        } else if stay || escape {
            close(&mut commands, &panels);
            play(&mut commands, &sounds.tick, 0.5);
        }
    } else if chip || escape {
        OPEN.store(true, Ordering::Relaxed);
        play(&mut commands, &sounds.tick, 0.5);
        spawn_panel(&mut commands, &mut meshes, &material, &font, *mode.get());
        if home {
            return;
        }
        // Spoken (tts.rs): back to the games, or to the game's own menu.
        let to_menu = *mode.get() == Mode::Module && !back_label().is_empty();
        crate::tts::prompt(
            &mut commands,
            if to_menu {
                crate::tts::lines::PAUSED_BACK
            } else {
                crate::tts::lines::PAUSED
            },
        );
    }
}

/// Ends the app: on Android the activity finishes (platform/host.rs then
/// ends the process); on a PC the window closes.
fn quit(exit: &mut EventWriter<AppExit>) {
    info!("leave: closing DadTainment");
    #[cfg(target_os = "android")]
    {
        let _ = exit;
        crate::platform::host::with_activity(|env, activity| {
            env.call_method(activity, "finish", "()V", &[]).map(|_| ())
        });
    }
    #[cfg(not(target_os = "android"))]
    exit.send(AppExit::Success);
}

fn close(commands: &mut Commands, panels: &Query<Entity, With<Panel>>) {
    OPEN.store(false, Ordering::Relaxed);
    for p in panels {
        commands.entity(p).despawn_recursive();
    }
}

fn spawn_panel(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &ArtMaterial,
    font: &BrandFont,
    mode: Mode,
) {
    let text = |size: f32| TextFont {
        font: font.0.clone(),
        font_size: size,
        ..default()
    };
    let label = if mode == Mode::Module {
        back_label()
    } else {
        String::new()
    };
    let (title, back_text) = if mode == Mode::Launcher {
        ("Close DadTainment?".to_string(), "CLOSE".to_string())
    } else if label.is_empty() {
        ("Leave the game?".to_string(), "BACK TO GAMES".to_string())
    } else {
        ("Go back?".to_string(), format!("BACK TO {label}"))
    };
    let mut back = Shape::new();
    // The paused game, dimmed, and a card.
    back.quad(
        [
            Vec2::new(-3000.0, 800.0),
            Vec2::new(3000.0, 800.0),
            Vec2::new(3000.0, -800.0),
            Vec2::new(-3000.0, -800.0),
        ],
        [Color::srgba(0.0, 0.0, 0.0, 0.62); 4],
    );
    let card = Vec2::new(1140.0, 560.0);
    let mut c = Shape::new();
    plate(
        &mut c,
        card,
        40.0,
        BRAND_AMBER,
        Color::srgb(0.16, 0.16, 0.18),
        BRAND_CHARCOAL,
    );
    back.extend(c);
    commands
        .spawn((
            Panel,
            Mesh2d(meshes.add(back.mesh())),
            MeshMaterial2d(material.0.clone()),
            Transform::from_xyz(0.0, 0.0, Z_PANEL),
            StateScoped(mode),
        ))
        .with_children(|p| {
            p.spawn((
                Text2d::new(title),
                text(68.0),
                TextColor(Color::srgb(0.96, 0.96, 0.97)),
                Transform::from_xyz(0.0, 180.0, 0.2),
            ));
            let note = if mode == Mode::Launcher {
                "See you next time!"
            } else {
                "The game is paused"
            };
            p.spawn((
                Text2d::new(note),
                text(28.0),
                TextColor(Color::srgb(0.64, 0.64, 0.68)),
                Transform::from_xyz(0.0, 116.0, 0.2),
            ));
            for (k, label) in ["KEEP PLAYING".to_string(), back_text.clone()]
                .into_iter()
                .enumerate()
            {
                let x = if k == 0 { -265.0 } else { 265.0 };
                let mut b = Shape::new();
                if k == 0 {
                    plate(
                        &mut b,
                        BUTTON_SIZE,
                        30.0,
                        Color::srgb(0.55, 0.55, 0.6),
                        Color::srgb(0.27, 0.27, 0.3),
                        Color::srgb(0.19, 0.19, 0.21),
                    );
                } else {
                    plate(
                        &mut b,
                        BUTTON_SIZE,
                        30.0,
                        mix(BRAND_AMBER, Color::WHITE, 0.3),
                        mix(BRAND_AMBER, Color::WHITE, 0.12),
                        mix(BRAND_AMBER, Color::BLACK, 0.2),
                    );
                }
                let ink = if k == 0 {
                    Color::srgb(0.95, 0.95, 0.96)
                } else {
                    BRAND_CHARCOAL
                };
                let mut button = p.spawn((
                    HoverButton {
                        hold_secs: 1.2,
                        modal: true,
                        ..HoverButton::new(BUTTON_SIZE)
                    },
                    Mesh2d(meshes.add(b.mesh())),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(x, -60.0, 0.2),
                ));
                if k == 0 {
                    button.insert(KeepPlaying);
                } else {
                    button.insert(BackToGames);
                }
                button.with_children(|b| {
                    // Longer back labels ("BACK TO KITCHEN CREW") on two
                    // lines, sized so the longer line fits the button.
                    let lines = match label.strip_prefix("BACK TO ") {
                        Some(rest) if label.len() > 14 => format!("BACK TO\n{rest}"),
                        _ => label.clone(),
                    };
                    let longest =
                        lines.lines().map(|l| l.chars().count()).max().unwrap_or(1) as f32;
                    // (About 0.6 em per capital in the brand font.)
                    let size = (42.0f32).min((BUTTON_SIZE.x - 50.0) / (longest * 0.6));
                    b.spawn((
                        Text2d::new(lines),
                        text(size),
                        TextLayout::new_with_justify(JustifyText::Center),
                        TextColor(ink),
                        Transform::from_xyz(0.0, 0.0, 0.2),
                    ));
                });
                let bar = hold_bar(
                    meshes,
                    material,
                    BUTTON_SIZE.x - 60.0,
                    -BUTTON_SIZE.y * 0.5 - 16.0,
                );
                button.with_children(|b| {
                    b.spawn(bar);
                });
            }
            p.spawn((
                Text2d::new("Hold a hand on your choice"),
                text(24.0),
                TextColor(Color::srgb(0.64, 0.64, 0.68)),
                Transform::from_xyz(0.0, -230.0, 0.2),
            ));
        });
}

/// The end-of-game choice (op::END_CHOICE): shown while the game wants it,
/// over its celebration (which keeps running); KEEP PLAYING tells the game
/// (FLAG_KEEP_PLAYING), GO BACK goes home. Enter keeps playing, Escape
/// goes back; under autoplay it keeps playing after END_AUTOPLAY.
#[allow(clippy::too_many_arguments)]
fn end_choice(
    mut commands: Commands,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    host: Res<crate::control::Host>,
    mut pressed: EventReader<ButtonPressed>,
    panels: Query<Entity, With<EndPanel>>,
    keep: Query<(), With<EndKeep>>,
    back: Query<(), With<EndBack>>,
    mut hints: Query<&mut Text2d, With<EndHint>>,
    mut next: ResMut<NextState<Mode>>,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<BrandFont>,
    sounds: Res<Sounds>,
    mut shown_for: Local<f32>,
    mut waited: Local<f32>,
) {
    let despawn = |commands: &mut Commands| {
        for p in &panels {
            commands.entity(p).despawn_recursive();
        }
    };
    if !end_choice_open() {
        if !panels.is_empty() {
            despawn(&mut commands);
        }
        *shown_for = 0.0;
        *waited = 0.0;
        pressed.clear();
        return;
    }
    // The game's own results and celebration show alone for END_DELAY
    // before the choice comes up over them.
    if panels.is_empty() && *waited < END_DELAY {
        *waited += time.delta_secs();
        pressed.clear();
        return;
    }
    if panels.is_empty() {
        info!("leave: the end-of-game choice");
        spawn_end_panel(&mut commands, &mut meshes, &material, &font);
        play(&mut commands, &sounds.tick, 0.5);
        crate::tts::prompt(&mut commands, crate::tts::lines::END_CHOICE);
        *shown_for = 0.0;
        pressed.clear();
        return;
    }
    *shown_for += time.delta_secs();
    let (mut stay, mut leave) = (
        keys.just_pressed(KeyCode::Enter),
        keys.any_just_pressed(BACK_KEYS),
    );
    for p in pressed.read() {
        stay |= keep.contains(p.0);
        leave |= back.contains(p.0);
    }
    if crate::launcher::AUTOPLAY.load(Ordering::Relaxed) && *shown_for >= END_AUTOPLAY {
        stay = true;
    }
    // Nobody chose for a long while (the Play Card's quiet time-out): the
    // band goes and so does the game, home (2026-11-27: the players have
    // wandered off). Nothing counts down. (FLAG_END_TIMEOUT is
    // still raised for the game's last frame.)
    if !stay
        && !leave
        && END_QUIET.load(Ordering::Relaxed)
        && *shown_for >= dadtainment_sdk::protocol::END_QUIET_SECS
    {
        info!("leave: the end-of-game choice timed out (home)");
        END_WANTED.store(false, Ordering::Relaxed);
        END_QUIET.store(false, Ordering::Relaxed);
        END_TIMED_OUT.store(true, Ordering::Relaxed);
        despawn(&mut commands);
        next.set(Mode::Launcher);
        return;
    }
    if stay {
        info!("leave: keep playing");
        END_WANTED.store(false, Ordering::Relaxed);
        KEEP_TAKEN.store(true, Ordering::Relaxed);
        despawn(&mut commands);
        play(&mut commands, &sounds.tick, 0.5);
    } else if leave {
        info!("leave: go back (end of the game)");
        END_WANTED.store(false, Ordering::Relaxed);
        despawn(&mut commands);
        next.set(Mode::Launcher);
    }
    let hint = if host.slot.is_some() {
        "Hold a hand on your choice"
    } else {
        "Raise a hand to choose"
    };
    for mut t in &mut hints {
        if t.0 != hint {
            t.0 = hint.into();
        }
    }
}

/// A loop arrow (play again).
fn again_icon(s: &mut Shape, c: Vec2, r: f32, color: Color) {
    let (a0, a1) = (0.5f32, std::f32::consts::TAU - 0.35);
    let n = 28;
    let w = r * 0.26;
    for k in 0..n {
        let (t0, t1) = (
            a0 + (a1 - a0) * k as f32 / n as f32,
            a0 + (a1 - a0) * (k + 1) as f32 / n as f32,
        );
        let p = |t: f32, rr: f32| c + Vec2::from_angle(t) * rr;
        s.quad(
            [
                p(t0, r + w * 0.5),
                p(t1, r + w * 0.5),
                p(t1, r - w * 0.5),
                p(t0, r - w * 0.5),
            ],
            [color; 4],
        );
    }
    // The head at the loop's end, pointing on round.
    let tip = c + Vec2::from_angle(a0) * r;
    let along = Vec2::from_angle(a0 + std::f32::consts::FRAC_PI_2);
    let out = Vec2::from_angle(a0);
    s.poly(
        &[
            tip + along * w * 2.2,
            tip + out * w * 1.6 - along * w * 0.4,
            tip - out * w * 1.6 - along * w * 0.4,
        ],
        color,
    );
}

/// A house (home).
fn home_icon(s: &mut Shape, c: Vec2, r: f32, color: Color, door: Color) {
    s.poly(
        &[
            c + Vec2::new(-r * 1.05, r * 0.05),
            c + Vec2::new(0.0, r * 1.0),
            c + Vec2::new(r * 1.05, r * 0.05),
        ],
        color,
    );
    s.rounded_rect(
        c + Vec2::new(0.0, -r * 0.45),
        Vec2::new(r * 1.4, r * 1.0),
        r * 0.08,
        color,
        color,
    );
    s.rounded_rect(
        c + Vec2::new(0.0, -r * 0.6),
        Vec2::new(r * 0.42, r * 0.7),
        r * 0.08,
        door,
        door,
    );
}

fn spawn_end_panel(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &ArtMaterial,
    font: &BrandFont,
) {
    let text = |size: f32| TextFont {
        font: font.0.clone(),
        font_size: size,
        ..default()
    };
    // A band low on the screen: the game's celebration stays in view above.
    let band = Vec2::new(1260.0, 420.0);
    let mut back = Shape::new();
    back.glow(
        Vec2::new(0.0, -20.0),
        band * 0.72,
        Color::srgba(0.0, 0.0, 0.0, 0.55),
        Color::srgba(0.0, 0.0, 0.0, 0.0),
    );
    plate(
        &mut back,
        band,
        44.0,
        BRAND_AMBER.with_alpha(0.95),
        Color::srgba(0.16, 0.16, 0.18, 0.97),
        BRAND_CHARCOAL.with_alpha(0.97),
    );
    commands
        .spawn((
            EndPanel,
            Mesh2d(meshes.add(back.mesh())),
            MeshMaterial2d(material.0.clone()),
            Transform::from_xyz(0.0, END_Y, Z_PANEL),
            StateScoped(Mode::Module),
        ))
        .with_children(|p| {
            p.spawn((
                Text2d::new("What next?"),
                text(52.0),
                TextColor(Color::srgb(0.97, 0.97, 0.98)),
                Transform::from_xyz(0.0, 168.0, 0.2),
            ));
            p.spawn((
                EndHint,
                Text2d::new("Raise a hand to choose"),
                text(25.0),
                TextColor(Color::srgb(0.7, 0.7, 0.74)),
                Transform::from_xyz(0.0, 124.0, 0.2),
            ));
            let green = Color::srgb(0.2, 0.72, 0.38);
            for k in 0..2 {
                let x = if k == 0 { -300.0 } else { 300.0 };
                let mut b = Shape::new();
                let (ink, label) = if k == 0 {
                    plate(
                        &mut b,
                        END_BUTTON,
                        36.0,
                        mix(green, Color::WHITE, 0.35),
                        mix(green, Color::WHITE, 0.1),
                        mix(green, Color::BLACK, 0.3),
                    );
                    again_icon(
                        &mut b,
                        Vec2::new(-END_BUTTON.x * 0.5 + 90.0, 0.0),
                        40.0,
                        Color::WHITE,
                    );
                    (Color::WHITE, "KEEP\nPLAYING")
                } else {
                    plate(
                        &mut b,
                        END_BUTTON,
                        36.0,
                        mix(BRAND_AMBER, Color::WHITE, 0.3),
                        mix(BRAND_AMBER, Color::WHITE, 0.12),
                        mix(BRAND_AMBER, Color::BLACK, 0.2),
                    );
                    home_icon(
                        &mut b,
                        Vec2::new(-END_BUTTON.x * 0.5 + 90.0, -4.0),
                        44.0,
                        BRAND_CHARCOAL,
                        mix(BRAND_AMBER, Color::WHITE, 0.12),
                    );
                    (BRAND_CHARCOAL, "GO\nBACK")
                };
                let mut button = p.spawn((
                    HoverButton {
                        hold_secs: 1.2,
                        modal: true,
                        ..HoverButton::new(END_BUTTON + Vec2::new(40.0, 40.0))
                    },
                    Mesh2d(meshes.add(b.mesh())),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(x, -40.0, 0.2),
                ));
                if k == 0 {
                    button.insert(EndKeep);
                } else {
                    button.insert(EndBack);
                }
                let bar = hold_bar_in(
                    meshes,
                    material,
                    END_BUTTON.x - 70.0,
                    -END_BUTTON.y * 0.5 + 22.0,
                    Color::WHITE,
                    7.0,
                );
                button.with_children(|b| {
                    b.spawn((
                        Text2d::new(label),
                        text(54.0),
                        TextLayout::new_with_justify(JustifyText::Center),
                        TextColor(ink),
                        Transform::from_xyz(55.0, 4.0, 0.2),
                    ));
                    b.spawn(bar);
                });
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::{TrackedPlayer, landmark as lm, sim::skeleton_reaching};

    /// The simulator's standing body (torso 250, nose at 300, ears at
    /// 306), its wrists and elbows where given (left, right; mirrored).
    fn pose(wrist: Vec2, elbow: Vec2) -> TrackedPlayer {
        let mut j = skeleton_reaching(
            0.0,
            1.0,
            false,
            [Vec2::new(-75.0, -60.0), Vec2::new(75.0, -60.0)],
        );
        j[lm::LEFT_WRIST] = Vec2::new(-wrist.x, wrist.y);
        j[lm::RIGHT_WRIST] = wrist;
        j[lm::LEFT_ELBOW] = Vec2::new(-elbow.x, elbow.y);
        j[lm::RIGHT_ELBOW] = elbow;
        TrackedPlayer::posed(j)
    }

    /// Steps a hold at 30 fps for `secs`, the pose from `at(t)`: paused?
    fn holds(secs: f32, at: impl Fn(f32) -> TrackedPlayer) -> bool {
        let mut h = PauseHold::default();
        (0..(secs * 30.0) as usize)
            .any(|k| h.step(Some(&at(k as f32 / 30.0)), 1.0 / 30.0) >= PAUSE_HOLD)
    }

    /// The back chip in the cursor's body space (control.rs): a child's
    /// right hand (screen right) up and out at about the top of the head
    /// holds it, and so does any stretch on into the corner (the cursor
    /// stops at the screen's edge, inside the hit area now); a hand at the
    /// chest, in front of the body, out at the shoulder or up over the
    /// head in the middle doesn't. In torso lengths against the shoulder, on 16:9 and on a
    /// wider phone.
    #[test]
    fn the_back_chip_is_within_a_childs_reach() {
        for field in [Vec2::new(1920.0, 1080.0), Vec2::new(2400.0, 1080.0)] {
            let (_, at, size) = chip_place(field * 0.5, CHIP_SIZE, false);
            let hit = Rect::from_center_size(at, size);
            let torso = 150.0;
            let shoulder = Vec2::new(300.0, -50.0);
            let on = |hand: Vec2| {
                hit.contains(crate::control::cursor_target(
                    shoulder,
                    torso,
                    shoulder + hand * torso,
                    field,
                ))
            };
            // Up and out to the side, about the top of the head (a bent
            // arm: 0.9 torso from the shoulder, a child's arm is about 1).
            assert!(on(Vec2::new(0.6, 0.7)), "{field}");
            assert!(on(Vec2::new(0.65, 0.9)), "{field}");
            // Thrown up into the corner, however far (the cursor stops at
            // the edges, inside the hit area).
            assert!(on(Vec2::new(1.0, 1.0)), "{field}");
            assert!(on(Vec2::new(2.0, 2.0)), "{field}");
            assert!(on(Vec2::new(0.8, 3.0)), "{field}");
            // Not: at the chest, in front, out at the shoulder (a game's
            // buttons), or overhead in the middle.
            assert!(!on(Vec2::new(0.3, -0.3)), "{field}");
            assert!(!on(Vec2::new(0.0, 0.2)), "{field}");
            assert!(!on(Vec2::new(0.7, 0.0)), "{field}");
            assert!(!on(Vec2::new(0.0, 0.9)), "{field}");
            // The old chip: its corner missed by the over-reach.
            let old = Rect::from_center_size(
                Vec2::new(field.x * 0.5 - 145.0, field.y * 0.5 - 56.0),
                Vec2::new(250.0, 106.0),
            );
            assert!(!old.contains(crate::control::cursor_target(
                shoulder,
                torso,
                shoulder + Vec2::new(2.0, 2.0) * torso,
                field
            )));
        }
    }

    /// The end choice's buttons sit at about the shoulders: a hand a little
    /// out to either side holds one.
    #[test]
    fn the_end_choice_is_within_reach() {
        let field = Vec2::new(1920.0, 1080.0);
        let torso = 150.0;
        let shoulder = Vec2::new(-100.0, 0.0);
        for (hand, keep) in [
            (Vec2::new(-0.45, 0.0), true),
            (Vec2::new(0.45, 0.0), false),
            (Vec2::new(-0.3, -0.15), true),
            (Vec2::new(0.35, -0.1), false),
        ] {
            let c = crate::control::cursor_target(shoulder, torso, shoulder + hand * torso, field);
            let x = if keep { -300.0 } else { 300.0 };
            let rect = Rect::from_center_size(
                Vec2::new(x, END_Y - 40.0),
                END_BUTTON + Vec2::new(40.0, 40.0),
            );
            assert!(rect.contains(c), "{hand} -> {c}");
        }
    }

    #[test]
    fn hands_on_head_pauses() {
        // Hands at the sides of the head, elbows out at head height.
        let sides = pose(Vec2::new(55.0, 335.0), Vec2::new(175.0, 310.0));
        assert!(hands_on_head(&sides).is_some());
        assert!(holds(2.5, |_| sides.clone()));
        // On top of the head.
        let top = pose(Vec2::new(30.0, 370.0), Vec2::new(165.0, 345.0));
        assert!(hands_on_head(&top).is_some());
        // A little sway (breathing, the tracker's jitter) still holds.
        assert!(holds(2.5, |t| pose(
            Vec2::new(55.0 + (t * 6.0).sin() * 8.0, 335.0),
            Vec2::new(175.0, 310.0)
        )));
        // Not before the full time.
        assert!(!holds(1.8, |_| sides.clone()));
    }

    #[test]
    fn a_bucket_held_up_never_pauses() {
        // Overhead, wrists together, arms reaching up.
        assert!(hands_on_head(&pose(Vec2::new(45.0, 520.0), Vec2::new(120.0, 380.0))).is_none());
        // Just over the head, elbows out: still above the crown.
        assert!(hands_on_head(&pose(Vec2::new(60.0, 420.0), Vec2::new(160.0, 330.0))).is_none());
        // At the face, elbows down.
        assert!(hands_on_head(&pose(Vec2::new(60.0, 300.0), Vec2::new(110.0, 180.0))).is_none());
        // Up high, arms nearly straight and elbows in (wider hands than elbows).
        assert!(hands_on_head(&pose(Vec2::new(90.0, 360.0), Vec2::new(80.0, 280.0))).is_none());
        // At the chin, elbows out.
        assert!(hands_on_head(&pose(Vec2::new(60.0, 250.0), Vec2::new(170.0, 230.0))).is_none());
        // Both wrists lost and the elbows up (the camera can't say).
        let mut p = pose(Vec2::new(55.0, 335.0), Vec2::new(175.0, 310.0));
        p.hide(lm::LEFT_WRIST);
        p.hide(lm::RIGHT_WRIST);
        assert!(hands_on_head(&p).is_none());
        // Arms down, as the simulator stands.
        let rest = TrackedPlayer::posed(skeleton_reaching(
            0.0,
            1.0,
            false,
            [Vec2::new(-75.0, -60.0), Vec2::new(75.0, -60.0)],
        ));
        assert!(hands_on_head(&rest).is_none());
    }

    #[test]
    fn hands_passing_the_head_while_catching_never_pause() {
        let on = pose(Vec2::new(55.0, 335.0), Vec2::new(175.0, 310.0));
        let off = pose(Vec2::new(60.0, 300.0), Vec2::new(110.0, 180.0));
        // Through the pose for half a second at a time.
        assert!(!holds(6.0, |t| if t % 1.0 < 0.5 {
            on.clone()
        } else {
            off.clone()
        }));
        // In the pose's shape, but dancing: the hands swaying about the
        // head (a third of a torso each way).
        assert!(!holds(6.0, |t| pose(
            Vec2::new(
                55.0 + (t * 4.0).sin() * 80.0,
                335.0 + (t * 5.0).cos() * 50.0
            ),
            Vec2::new(185.0, 310.0)
        )));
    }

    // ---- at phone scale, with the phone's jitter ---------------------------

    /// Gaussian noise (Box-Muller over a fixed-seed LCG).
    struct Noise(u64);
    impl Noise {
        fn uniform(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
        }
        fn gauss(&mut self, sigma: f32) -> f32 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos() * sigma
        }
    }

    /// The phone at living-room distance: a torso of about 185 world units
    /// (lt-trace logs: median 184), wrists jittering by 0.04 torso a
    /// frame and the rest by 0.012, a wrist lost one frame in six. `wrist`
    /// and `elbow` are against the head's middle, in torso lengths
    /// (right arm; the left mirrored).
    fn phone(n: &mut Noise, wrist: Vec2, elbow: Vec2) -> TrackedPlayer {
        let scale = 0.74;
        let torso = 250.0 * scale;
        let mut j = skeleton_reaching(
            -200.0,
            scale,
            false,
            [Vec2::new(-260.0, -40.0), Vec2::new(-140.0, -40.0)],
        );
        let head = (j[7] + j[8]) * 0.5;
        j[lm::RIGHT_WRIST] = head + wrist * torso;
        j[lm::LEFT_WRIST] = head + Vec2::new(-wrist.x, wrist.y) * torso;
        j[lm::RIGHT_ELBOW] = head + elbow * torso;
        j[lm::LEFT_ELBOW] = head + Vec2::new(-elbow.x, elbow.y) * torso;
        for (i, p) in j.iter_mut().enumerate() {
            let s = if i == lm::LEFT_WRIST || i == lm::RIGHT_WRIST {
                0.04
            } else {
                0.012
            } * torso;
            *p += Vec2::new(n.gauss(s), n.gauss(s));
        }
        let mut p = TrackedPlayer::posed(j);
        if n.uniform() < 1.0 / 6.0 {
            p.hide(if n.uniform() < 0.5 {
                lm::LEFT_WRIST
            } else {
                lm::RIGHT_WRIST
            });
        }
        p
    }

    /// How long (seconds) a hold at 30 fps of these poses takes to pause
    /// (None: not in `secs`).
    fn pauses_after(secs: f32, mut at: impl FnMut(f32) -> TrackedPlayer) -> Option<f32> {
        let mut h = PauseHold::default();
        (0..(secs * 30.0) as usize)
            .find(|&k| h.step(Some(&at(k as f32 / 30.0)), 1.0 / 30.0) >= PAUSE_HOLD)
            .map(|k| k as f32 / 30.0)
    }

    #[test]
    fn hands_on_head_pause_on_a_jittery_phone() {
        // Ways people put their hands on their head: palms at the sides,
        // on top, elbows forward (narrow), elbows high.
        let ways = [
            (Vec2::new(0.22, 0.0), Vec2::new(0.55, -0.05)),
            (Vec2::new(0.12, 0.3), Vec2::new(0.5, 0.15)),
            (Vec2::new(0.2, 0.05), Vec2::new(0.3, -0.15)),
            (Vec2::new(0.18, 0.2), Vec2::new(0.5, 0.25)),
        ];
        for (k, &(w, e)) in ways.iter().enumerate() {
            let mut n = Noise(11 + k as u64);
            let after = pauses_after(4.0, |_| phone(&mut n, w, e));
            assert!(after.is_some_and(|t| t < 2.6), "way {k}: {after:?}");
        }
    }

    /// Hands on the head as the camera really loses things (2026-11-22: the
    /// pause had become harder to trigger): not a frame
    /// here and there but runs of frames: a wrist in the hair (a third of
    /// a second at a time), the nose behind a forearm, a shoulder under a
    /// raised arm; and the hands settling a little as they rest.
    struct RealPause {
        n: Noise,
        lost: [u32; crate::pose::LANDMARK_COUNT],
    }

    impl RealPause {
        fn frame(&mut self, k: usize, wrist: Vec2, elbow: Vec2) -> TrackedPlayer {
            let settle = Vec2::new(0.0, -0.08) * (k as f32 / 60.0).min(1.0);
            let mut p = phone(&mut self.n, wrist + settle, elbow);
            for (i, start, len) in [
                (lm::LEFT_WRIST, 0.05, 10.0),
                (lm::RIGHT_WRIST, 0.05, 10.0),
                (lm::NOSE, 0.02, 8.0),
                (lm::LEFT_SHOULDER, 0.015, 6.0),
                (lm::RIGHT_SHOULDER, 0.015, 6.0),
            ] {
                if self.lost[i] == 0 && self.n.uniform() < start {
                    self.lost[i] = (len * (0.5 + self.n.uniform())) as u32;
                }
                if self.lost[i] > 0 {
                    p.hide(i);
                    self.lost[i] -= 1;
                }
            }
            p
        }
    }

    #[test]
    fn hands_on_head_pause_through_runs_of_lost_joints() {
        let ways = [
            (Vec2::new(0.22, 0.0), Vec2::new(0.55, -0.05)),
            (Vec2::new(0.12, 0.3), Vec2::new(0.5, 0.15)),
            (Vec2::new(0.2, 0.05), Vec2::new(0.3, -0.15)),
            (Vec2::new(0.18, 0.2), Vec2::new(0.5, 0.25)),
        ];
        let (mut paused, mut slowest, mut total) = (0, 0.0f32, 0);
        for (k, &(w, e)) in ways.iter().enumerate() {
            for seed in 0..10 {
                let mut r = RealPause {
                    n: Noise(100 + 17 * seed + k as u64),
                    lost: [0; crate::pose::LANDMARK_COUNT],
                };
                let mut frame = 0;
                let after = pauses_after(4.0, |_| {
                    frame += 1;
                    r.frame(frame, w, e)
                });
                total += 1;
                if let Some(t) = after {
                    paused += 1;
                    slowest = slowest.max(t);
                }
            }
        }
        eprintln!(
            "hands on head through dropouts: paused {paused}/{total} within 4 s, slowest {slowest:.2} s"
        );
        assert_eq!(paused, total);
        assert!(slowest < 3.2, "slowest {slowest}");
    }

    #[test]
    fn a_bucket_or_dancing_on_a_jittery_phone_never_pauses() {
        let mut n = Noise(5);
        // The bucket held overhead (wrists above the head, elbows up).
        assert!(
            pauses_after(8.0, |_| phone(
                &mut n,
                Vec2::new(0.25, 0.65),
                Vec2::new(0.4, 0.3)
            ))
            .is_none()
        );
        // The bucket held up at the chin, elbows out.
        assert!(
            pauses_after(8.0, |_| phone(
                &mut n,
                Vec2::new(0.2, -0.3),
                Vec2::new(0.5, -0.35)
            ))
            .is_none()
        );
        // Dancing with the hands about the head.
        assert!(
            pauses_after(8.0, |t| phone(
                &mut n,
                Vec2::new(0.2 + (t * 4.0).sin() * 0.35, 0.1 + (t * 3.0).cos() * 0.25),
                Vec2::new(0.5, 0.0)
            ))
            .is_none()
        );
        // Arms up waving (cheering).
        assert!(
            pauses_after(8.0, |t| phone(
                &mut n,
                Vec2::new(0.4 + (t * 6.0).sin() * 0.3, 0.7),
                Vec2::new(0.45, 0.35)
            ))
            .is_none()
        );
    }
}
