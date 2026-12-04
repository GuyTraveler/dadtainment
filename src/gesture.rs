//! Gestures and hands-free menus built on [`Players`].
//!
//! - [`GestureEvent`]s: hands up, jump and squat, per player, scaled by each
//!   person's torso length so they work near or far from the camera.
//! - [`HoverButton`]: a world-space button that activates when the host
//!   (control.rs) holds their cursor on it, or at once on a tap or a click.
//! - [`Pointer`]: the touch screen and the mouse, as an extra beside the
//!   players' hands (motion stays the main way to play). A finger on the
//!   phone, a click on the desktop, and DeX's mouse (Android reports it as
//!   touches) all press the top button under them; a press that lands on
//!   no button goes to the game (protocol `Input::tap`).

use bevy::prelude::*;
use bevy::window::PrimaryWindow;

use crate::pose::{MAX_PLAYERS, Players, PoseSystems, landmark};

/// What the camera says about a held gesture this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    /// The gesture, as it has been held.
    Held,
    /// It can't say: a joint the gesture needs is lost (a wrist against the
    /// light or in the hair, a nose behind a forearm).
    Unclear,
    /// Clearly not: the hands seen elsewhere.
    Broken,
}

/// The time a gesture has been held, kind to the camera (2026-11-22: a ring
/// that fills and then resets at the last moment is the most frustrating
/// way to fail a hold; every hold used to start again from nothing on a frame or
/// a few without the gesture). The global gestures' holds (taking control,
/// taking over, the ready check; joining and pausing work the same way in
/// seats.rs and leave.rs):
///
/// - held: the time counts;
/// - unclear: the time counts on for HOLD_GRACE (a moment's loss), then
///   drains at HOLD_DRAIN, so a longer loss costs its own length, not the
///   whole hold;
/// - broken: drains at HOLD_DROP, so passing through the gesture again and
///   again (dancing, catching) never adds up;
/// - complete only on a frame with the gesture held ([`HoldTimer::done`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HoldTimer {
    pub held: f32,
    /// How long it has been unclear or broken.
    gap: f32,
}

/// A moment's loss: the time counts on (as joining's CLAIM_GRACE)...
pub const HOLD_GRACE: f32 = 0.35;
/// ... then drains at this rate (seconds a second)...
pub const HOLD_DRAIN: f32 = 1.0;
/// ... and the gesture seen broken, at this rate.
pub const HOLD_DROP: f32 = 4.0;

impl HoldTimer {
    /// A frame of `dt`: how long it has been held now (0 when it's over).
    pub fn step(&mut self, seen: Seen, dt: f32) -> f32 {
        match seen {
            Seen::Held => {
                self.held += dt;
                self.gap = 0.0;
            }
            Seen::Unclear => {
                self.gap += dt;
                self.held += if self.gap <= HOLD_GRACE {
                    dt
                } else {
                    -HOLD_DRAIN * dt
                };
            }
            Seen::Broken => {
                self.gap += dt;
                self.held -= HOLD_DROP * dt;
            }
        }
        if self.held <= 0.0 {
            *self = Self::default();
        }
        self.held
    }

    /// Held `secs`, on a frame with the gesture there.
    pub fn done(&self, secs: f32) -> bool {
        self.held >= secs && self.gap == 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GestureKind {
    /// Both hands held above the head.
    HandsUp,
    Jump,
    Squat,
}

#[derive(Event, Clone, Copy, Debug)]
pub struct GestureEvent {
    /// Player slot; part of the API for minigames (Popcorn Party only
    /// reacts to the gesture kind).
    #[allow(dead_code)]
    pub player: usize,
    pub kind: GestureKind,
}

/// A button activated by holding a hand over it for `hold_secs`.
#[derive(Component)]
pub struct HoverButton {
    pub size: Vec2,
    pub hold_secs: f32,
    /// 0..1 while a hand holds still over the button.
    pub progress: f32,
    pub hovered: bool,
    /// Part of the leave panel (leave.rs): while the panel is open, only
    /// these take hands; the paused game's buttons wait.
    pub modal: bool,
}

impl HoverButton {
    pub fn new(size: Vec2) -> Self {
        Self {
            size,
            hold_secs: 1.2,
            progress: 0.0,
            hovered: false,
            modal: false,
        }
    }
}

#[derive(Event, Clone, Copy, Debug)]
pub struct ButtonPressed(pub Entity);

/// After a tap or click on a button, the host's hand presses nothing for
/// this long (s): the hand that happened to rest on another button (on
/// the desktop, the simulated hands follow the mouse) doesn't press it too.
const TAP_QUIET: f32 = 1.0;
/// A second press this soon (s) and this near (world units) is the same
/// one (Windows sends a touch and the mouse it stands in for).
const SAME_PRESS_SECS: f32 = 0.12;
const SAME_PRESS_DIST: f32 = 40.0;
/// Desktop: once the mouse moves this far (window pixels) from a click on a
/// button, the simulated player follows it again.
const SIM_RELEASE_PX: f32 = 48.0;

/// The touch screen and the mouse this frame, in world units (1080 high,
/// origin at the centre), as read in PreUpdate.
#[derive(Resource, Default, Debug)]
pub struct Pointer {
    /// Where the mouse is, or the finger that is down (None: no mouse over
    /// the window and no finger on the screen; DeX's mouse shows only
    /// while pressed, Android reports no hovering).
    pub at: Option<Vec2>,
    /// A press this frame (a click, a finger touching down): where.
    pub pressed: Option<Vec2>,
    /// The button that press landed on (the top one under it), if any.
    pub button: Option<Entity>,
    /// When a press last landed on a button (elapsed s).
    last_button_press: Option<f32>,
    /// The last press (elapsed s, where), to drop a repeat of it.
    last_press: Option<(f32, Vec2)>,
    /// Desktop: a click on a button holds the simulated player's hands
    /// where they were until the mouse moves away (window position).
    pub sim_hold: Option<Vec2>,
}

impl Pointer {
    /// A press this frame that no button took: the game's own (taps on
    /// its scene).
    pub fn tap(&self) -> Option<Vec2> {
        self.pressed.filter(|_| self.button.is_none())
    }

    /// A tap or click pressed a button a moment ago.
    pub fn tapped_recently(&self, now: f32) -> bool {
        self.last_button_press.is_some_and(|t| now - t < TAP_QUIET)
    }
}

const HANDS_UP_HOLD_SECS: f32 = 0.5;
const JUMP_COOLDOWN_SECS: f32 = 0.6;

#[derive(Clone, Copy, Default)]
struct BodyState {
    present: bool,
    hands_up_for: f32,
    hands_up_fired: bool,
    /// Slow-moving average of hip height while standing.
    baseline_hip_y: f32,
    jump_cooldown: f32,
    squatting: bool,
}

#[derive(Resource, Default)]
struct GestureState([BodyState; MAX_PLAYERS]);

pub struct GesturePlugin;

impl Plugin for GesturePlugin {
    fn build(&self, app: &mut App) {
        app.add_event::<GestureEvent>()
            .add_event::<ButtonPressed>()
            .init_resource::<GestureState>()
            .init_resource::<Pointer>()
            .add_systems(PreUpdate, read_pointer.after(bevy::input::InputSystem))
            .add_systems(
                Update,
                (detect_gestures, update_hover_buttons)
                    .chain()
                    .after(PoseSystems)
                    .after(crate::control::HostSystems),
            );
    }
}

fn detect_gestures(
    time: Res<Time>,
    players: Res<Players>,
    mut state: ResMut<GestureState>,
    mut events: EventWriter<GestureEvent>,
) {
    let dt = time.delta_secs();
    for (i, slot) in players.slots.iter().enumerate() {
        let body = &mut state.0[i];
        let Some(player) = slot else {
            *body = BodyState::default();
            continue;
        };
        let torso = player.torso_length();
        let mut send = |kind| {
            events.send(GestureEvent { player: i, kind });
        };

        // Hands up: both wrists above the nose, held briefly.
        let hands_up = match (
            player.joint(landmark::NOSE),
            player.joint(landmark::LEFT_WRIST),
            player.joint(landmark::RIGHT_WRIST),
        ) {
            (Some(nose), Some(l), Some(r)) => l.y > nose.y && r.y > nose.y,
            _ => false,
        };
        if hands_up {
            body.hands_up_for += dt;
            if body.hands_up_for >= HANDS_UP_HOLD_SECS && !body.hands_up_fired {
                body.hands_up_fired = true;
                send(GestureKind::HandsUp);
            }
        } else {
            body.hands_up_for = 0.0;
            body.hands_up_fired = false;
        }

        // Jump / squat: hip height relative to a slowly adapting baseline.
        let hips = [landmark::LEFT_HIP, landmark::RIGHT_HIP]
            .iter()
            .filter_map(|&j| player.joint(j))
            .map(|p| p.y)
            .reduce(|a, b| (a + b) * 0.5);
        let Some(hip_y) = hips else {
            continue;
        };
        if !body.present {
            body.present = true;
            body.baseline_hip_y = hip_y;
        }
        let rise = (hip_y - body.baseline_hip_y) / torso;
        body.jump_cooldown = (body.jump_cooldown - dt).max(0.0);
        if rise > 0.3 && body.jump_cooldown == 0.0 {
            body.jump_cooldown = JUMP_COOLDOWN_SECS;
            send(GestureKind::Jump);
        }
        if rise < -0.35 && !body.squatting {
            body.squatting = true;
            send(GestureKind::Squat);
        } else if rise > -0.15 {
            body.squatting = false;
        }
        // Only adapt while roughly standing so jumps don't drag it upward.
        if rise.abs() < 0.2 {
            body.baseline_hip_y += (hip_y - body.baseline_hip_y) * (dt * 0.5).min(1.0);
        }
    }
}

/// Hands that are doing something, and which wrist (landmark) each is: a
/// hand resting by its hip (arms down, hands on hips) is not pointing at
/// anything, so the host's cursor hides then. Any deliberate reach counts,
/// at any height.
pub(crate) fn reaching_wrists(
    p: &crate::pose::TrackedPlayer,
) -> impl Iterator<Item = (usize, Vec2)> + '_ {
    let torso = p.torso_length();
    [
        (landmark::LEFT_WRIST, landmark::LEFT_HIP),
        (landmark::RIGHT_WRIST, landmark::RIGHT_HIP),
    ]
    .into_iter()
    .filter_map(move |(wrist, hip)| {
        let w = p.joint(wrist)?;
        let resting = p
            .joint(hip)
            .is_some_and(|h| w.y < h.y + 0.15 * torso && w.distance(h) < 0.45 * torso);
        (!resting).then_some((wrist, w))
    })
}

/// Advances each button's hold `progress` (the button's own art shows it)
/// while the host's cursor rests on it (control.rs: only the host works
/// the menus, so other people's hands never press anything), or at once
/// on a tap or click ([`Pointer`]: anyone's, host or not).
fn update_hover_buttons(
    time: Res<Time>,
    host: Res<crate::control::Host>,
    pointer: Res<Pointer>,
    mut buttons: Query<(Entity, &mut HoverButton, &GlobalTransform)>,
    mut pressed: EventWriter<ButtonPressed>,
) {
    let dt = time.delta_secs();
    // Just after a tap the host's hand waits (see TAP_QUIET).
    let cursor = host
        .cursor
        .filter(|_| !pointer.tapped_recently(time.elapsed_secs()));

    // The leave panel, or the end-of-game choice: only theirs take hands.
    let modal = crate::leave::modal();
    for (entity, mut button, transform) in &mut buttons {
        if modal && !button.modal {
            continue;
        }
        let rect = Rect::from_center_size(transform.translation().truncate(), button.size);
        let hovered = cursor.is_some_and(|c| rect.contains(c));
        let clicked = pointer.button == Some(entity);

        let progress = if hovered {
            button.progress + dt / button.hold_secs
        } else {
            (button.progress - dt * 2.0 / button.hold_secs).max(0.0)
        };
        if button.hovered != hovered {
            button.hovered = hovered;
        }
        if progress >= 1.0 || clicked {
            button.progress = 0.0;
            pressed.send(ButtonPressed(entity));
        } else if progress != button.progress {
            button.progress = progress;
        }
    }
}

/// Reads the touch screen and the mouse into [`Pointer`], and finds the
/// button a press lands on: the top one (highest z) under it that takes
/// presses now (shown, not switched off, and while the leave panel or the
/// end-of-game choice is up, only theirs).
#[allow(clippy::too_many_arguments)]
fn read_pointer(
    time: Res<Time>,
    mouse: Res<ButtonInput<MouseButton>>,
    touches: Res<Touches>,
    windows: Query<&Window, With<PrimaryWindow>>,
    // The 2D camera draws the menus (3D views render into images it shows).
    cameras: Query<(&Camera, &GlobalTransform), With<Camera2d>>,
    buttons: Query<(
        Entity,
        &HoverButton,
        &GlobalTransform,
        Option<&InheritedVisibility>,
    )>,
    mut pointer: ResMut<Pointer>,
) {
    let now = time.elapsed_secs();
    let camera = cameras.iter().find(|(c, _)| c.is_active);
    let to_world = |p: Vec2| camera.and_then(|(c, t)| c.viewport_to_world_2d(t, p).ok());
    // Touches come in the window's own size; on the phone the picture is
    // drawn smaller and scaled up (render_scale.rs).
    let touch_scale = crate::platform::render_scale::touch_scale();
    let touch_down = touches
        .iter_just_pressed()
        .next()
        .map(|t| t.position() * touch_scale);
    let touch_held = touches.iter().next().map(|t| t.position() * touch_scale);
    let cursor = windows.get_single().ok().and_then(|w| w.cursor_position());
    let click = mouse.just_pressed(MouseButton::Left);

    let mut pressed = match touch_down {
        Some(p) => to_world(p),
        None if click => cursor.and_then(to_world),
        None => None,
    };
    if let (Some(p), Some((t, q))) = (pressed, pointer.last_press) {
        if now - t < SAME_PRESS_SECS && p.distance(q) < SAME_PRESS_DIST {
            pressed = None;
        }
    }
    if let Some(p) = pressed {
        pointer.last_press = Some((now, p));
    }
    pointer.pressed = pressed;
    pointer.at = touch_held
        .and_then(to_world)
        .or(pressed)
        .or_else(|| cursor.and_then(to_world));

    let modal = crate::leave::modal();
    pointer.button = pressed.and_then(|p| {
        buttons
            .iter()
            .filter(|(_, b, ..)| (!modal || b.modal) && b.size.x > 0.0 && b.size.y > 0.0)
            .filter(|(.., v)| v.is_none_or(|v| v.get()))
            .filter(|(_, b, t, _)| {
                Rect::from_center_size(t.translation().truncate(), b.size).contains(p)
            })
            .max_by(|a, b| a.2.translation().z.total_cmp(&b.2.translation().z))
            .map(|(e, ..)| e)
    });
    if let Some(p) = pressed {
        info!(
            "pointer: {} at {:.0},{:.0} on {:?}",
            if touch_down.is_some() {
                "touch"
            } else {
                "click"
            },
            p.x,
            p.y,
            pointer.button
        );
    }
    if pointer.button.is_some() {
        pointer.last_button_press = Some(now);
        // A click (not a touch) on a button: the simulated hands stay put.
        if touch_down.is_none() {
            pointer.sim_hold = cursor;
        }
    }
    if let Some(hold) = pointer.sim_hold {
        if cursor.is_none_or(|c| c.distance(hold) > SIM_RELEASE_PX) {
            pointer.sim_hold = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 30.0;

    /// Runs a hold at 30 fps through `frames` of what the camera says:
    /// the frame it completed (`secs`), if it did.
    fn completes(secs: f32, frames: impl IntoIterator<Item = Seen>) -> Option<usize> {
        let mut t = HoldTimer::default();
        frames.into_iter().enumerate().find_map(|(k, seen)| {
            t.step(seen, DT);
            t.done(secs).then_some(k + 1)
        })
    }

    fn run(seen: Seen, frames: usize) -> impl Iterator<Item = Seen> {
        std::iter::repeat_n(seen, frames)
    }

    #[test]
    fn a_hold_counts_through_a_moments_loss() {
        // 1 s held straight: 30 frames.
        assert_eq!(completes(1.0, run(Seen::Held, 60)), Some(30));
        // Lost for a quarter of a second in the middle: the time counted on.
        let frames = run(Seen::Held, 15)
            .chain(run(Seen::Unclear, 8))
            .chain(run(Seen::Held, 30));
        assert_eq!(completes(1.0, frames), Some(30));
    }

    #[test]
    fn a_longer_loss_costs_its_length_not_the_whole_hold() {
        // Nearly done (0.9 s), then lost for 0.8 s: the first 0.35 s count,
        // the rest drains; it completes soon after, not a full second later.
        let frames = run(Seen::Held, 27)
            .chain(run(Seen::Unclear, 24))
            .chain(run(Seen::Held, 60));
        let done = completes(1.0, frames).unwrap();
        assert!(done < 27 + 24 + 15, "{done}");
    }

    #[test]
    fn it_completes_only_on_a_frame_with_the_gesture() {
        let frames = run(Seen::Held, 25).chain(run(Seen::Unclear, 10));
        assert_eq!(completes(1.0, frames), None);
    }

    #[test]
    fn passing_through_the_gesture_never_adds_up() {
        // Half a second in the gesture, half a second clearly out of it.
        let frames = (0..10).flat_map(|_| run(Seen::Held, 15).chain(run(Seen::Broken, 15)));
        assert_eq!(completes(1.0, frames), None);
        // Clearly out of it ends the hold quickly.
        let mut t = HoldTimer::default();
        for _ in 0..27 {
            t.step(Seen::Held, DT);
        }
        for _ in 0..8 {
            t.step(Seen::Broken, DT);
        }
        assert_eq!(t.held, 0.0);
    }
}
