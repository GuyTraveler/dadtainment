//! Pose simulator for development without a camera.
//!
//! It produces full 33-landmark skeletons and feeds them through the same
//! inbox, tracking and smoothing as the real camera, so everything
//! downstream (gestures, bowls, menus) is exercised on a desktop or in the
//! browser. It goes quiet automatically while a real camera is streaming.
//!
//! Controls: the mouse moves player 1's hands (hold H to raise both arms
//! in a V: hands up, and the take-over pose), keys 2-4 add or remove bot
//! players, key 1 turns player 1 into a bot. Spectators (DAD_SPECTATORS)
//! sit back or stand at the side, smaller (further away), and now and then
//! raise a hand or walk across in front.

use bevy::prelude::*;
use bevy::window::PrimaryWindow;

use super::{
    LANDMARK_COUNT, Landmark, MAX_PLAYERS, PlayField, PoseFrame, PoseSourceKind, PoseStats,
    RawPose, landmark, submit_frame,
};

/// Things bots try to put their bowl under (the falling popcorn).
#[derive(Component)]
pub struct BotTarget;

/// A point a bot should touch with one hand (or both) at a given time:
/// `side` -1 left hand, 1 right hand, 0 both (mirrored about the body);
/// `due` is `Time::elapsed_secs`. The point is the entity's translation.
#[derive(Component)]
pub struct BotReach {
    pub side: i8,
    pub due: f32,
}

/// A pose a simulated body holds (dev.rs's switches), over what it would do.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum SimPose {
    #[default]
    Free,
    /// One hand raised, still (joining a seat, taking control).
    HandUp,
    /// Both arms up in a V (taking control over).
    ArmsUp,
}

#[derive(Resource)]
pub struct SimState {
    /// Which simulated bodies exist (index 0 is the mouse player).
    pub present: [bool; MAX_PLAYERS],
    /// Which simulated bodies are driven by the bot instead of the mouse.
    pub bot: [bool; MAX_PLAYERS],
    /// Player 1 ignores the mouse (identical comparison screenshots).
    pub ignore_cursor: bool,
    /// Where each bot stands when it has nothing to chase (None: its
    /// own stretch of the floor; seats.rs sends bots to their seat's spot
    /// where zones are shared).
    pub home: [Option<f32>; MAX_PLAYERS],
    /// Spectators (DAD_SPECTATORS, dev.rs): bodies that only watch, sitting
    /// back on the sofa or standing at the side, now and then raising a
    /// hand or walking across in front of the players.
    pub spectator: [bool; MAX_PLAYERS],
    /// Where each body stands (world x; dev.rs finds a seat's body by it).
    pub body_x: [f32; MAX_PLAYERS],
    /// Each body's size (1 at playing distance) and whether it sits.
    stance: [(f32, bool); MAX_PLAYERS],
    /// A pose a body holds for a while (DAD_RAISE, DAD_ARMS_UP: dev.rs).
    pub pose: [SimPose; MAX_PLAYERS],
    /// Each player's size (DAD_SMALL: a small child, 0.5).
    pub size: [f32; MAX_PLAYERS],
    hands: [[Vec2; 2]; MAX_PLAYERS],
    since_frame: f32,
}

impl Default for SimState {
    fn default() -> Self {
        Self {
            present: [true, false, false, false],
            bot: [false, true, true, true],
            ignore_cursor: false,
            home: [None; MAX_PLAYERS],
            spectator: [false; MAX_PLAYERS],
            body_x: [0.0, -600.0, 200.0, 600.0],
            stance: [(1.0, false); MAX_PLAYERS],
            pose: [SimPose::Free; MAX_PLAYERS],
            size: [1.0; MAX_PLAYERS],
            hands: [[Vec2::new(-75.0, -60.0), Vec2::new(75.0, -60.0)]; MAX_PLAYERS],
            since_frame: 0.0,
        }
    }
}

pub struct SimPlugin;

impl Plugin for SimPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SimState>();
    }
}

const SIM_FPS: f32 = 30.0;
const BOT_SPEED: f32 = 700.0;
const MOUSE_FOLLOW_SPEED: f32 = 1600.0;
const ARM_REACH: f32 = 330.0;
const SHOULDER_Y: f32 = 190.0;

#[allow(clippy::too_many_arguments)]
pub fn run_simulator(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    field: Res<PlayField>,
    stats: Res<PoseStats>,
    windows: Query<&Window, With<PrimaryWindow>>,
    // The 2D camera (a 3D game's views are cameras too, drawing into images).
    cameras: Query<(&Camera, &GlobalTransform), With<Camera2d>>,
    pointer: Option<Res<crate::gesture::Pointer>>,
    targets: Query<&Transform, With<BotTarget>>,
    reaches: Query<(&Transform, &BotReach)>,
    mut sim: ResMut<SimState>,
) {
    // Phones have no mouse; a real camera always wins, also while it starts
    // (laptop play, 2026-11-21: the simulator's player was tracked and drawn
    // for the ~2 s before the first camera frame, then vanished).
    if cfg!(target_os = "android")
        || stats.camera_active(time.elapsed_secs())
        || super::camera_expected()
    {
        return;
    }

    for (i, key) in [KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4]
        .into_iter()
        .enumerate()
    {
        if keys.just_pressed(key) {
            sim.present[i + 1] = !sim.present[i + 1];
        }
    }
    if keys.just_pressed(KeyCode::Digit1) {
        sim.bot[0] = !sim.bot[0];
    }

    let dt = time.delta_secs();
    let half = field.half();
    let cursor = windows
        .get_single()
        .ok()
        .and_then(|w| w.cursor_position())
        .zip(cameras.iter().find(|(c, _)| c.is_active))
        .and_then(|(pos, (camera, transform))| camera.viewport_to_world_2d(transform, pos).ok());
    // A click on a button (gesture.rs) leaves the mouse player where they
    // stand, hands and all, until the mouse moves away from it: clicking a
    // menu doesn't also walk them over to it.
    let held = pointer.is_some_and(|p| p.sim_hold.is_some());

    let mut walking = [false; MAX_PLAYERS];
    for i in 0..MAX_PLAYERS {
        if !sim.present[i] {
            continue;
        }
        if sim.spectator[i] {
            let k = (0..i).filter(|&j| sim.spectator[j]).count();
            let (x, scale, sitting, hand, walks) = spectator(k, time.elapsed_secs(), half.x);
            sim.body_x[i] = x;
            sim.stance[i] = (scale, sitting);
            walking[i] = walks;
            let sk = body_frame(x, scale, sitting);
            let (ls, rs) = (sk[landmark::LEFT_SHOULDER], sk[landmark::RIGHT_SHOULDER]);
            let rest = |s: Vec2, side: f32| s + Vec2::new(side * 10.0, -250.0) * scale;
            // A raised hand: up past the head, the right one.
            // Both arms up in a V (a stretch): the take-over pose, from the sofa.
            sim.hands[i] = match hand {
                1 => [rest(ls, -1.0), rs + Vec2::new(30.0, 300.0) * scale],
                2 => [
                    ls + Vec2::new(-115.0, 280.0) * scale,
                    rs + Vec2::new(115.0, 280.0) * scale,
                ],
                _ => [rest(ls, -1.0), rest(rs, 1.0)],
            };
            continue;
        }
        sim.stance[i] = (sim.size[i], false);
        let home = sim.home[i].unwrap_or(half.x * [-0.6, -0.2, 0.2, 0.6][i]);
        let (want_body_x, want_hands, speed) = if sim.bot[i] {
            let body_x = sim.body_x[i];
            // Chase the lowest popcorn that is still above bowl height and
            // within this bot's own lane; otherwise drift home.
            let target = targets
                .iter()
                .map(|t| t.translation.truncate())
                .filter(|p| {
                    p.y > -150.0
                        && (p.x - home).abs() < half.x * 0.3
                        && (p.x - body_x).abs() < half.x * 0.5
                })
                .min_by(|a, b| a.y.total_cmp(&b.y));
            let x = target.map_or(home, |p| p.x);
            let sway = (time.elapsed_secs() * 1.3 + i as f32).sin() * 25.0;
            (x, Vec2::new(x, -60.0 + sway), BOT_SPEED)
        } else if held {
            let [l, r] = sim.hands[i];
            (sim.body_x[i], (l + r) * 0.5, MOUSE_FOLLOW_SPEED)
        } else {
            let at = cursor
                .filter(|_| !sim.ignore_cursor)
                .unwrap_or(Vec2::new(sim.body_x[i], -60.0));
            (at.x, at, MOUSE_FOLLOW_SPEED)
        };

        let step = (want_body_x - sim.body_x[i]).clamp(-speed * dt, speed * dt);
        sim.body_x[i] = (sim.body_x[i] + step).clamp(-half.x + 100.0, half.x - 100.0);
        let x = sim.body_x[i];
        // Both arms up in a V (H, or DAD_ARMS_UP): the take-over pose.
        let arms_up = sim.pose[i] == SimPose::ArmsUp
            || (i == 0 && !sim.bot[0] && keys.pressed(KeyCode::KeyH));
        let mut hands = if arms_up {
            [Vec2::new(x - 200.0, 470.0), Vec2::new(x + 200.0, 470.0)]
        } else {
            [
                want_hands - Vec2::new(75.0, 0.0),
                want_hands + Vec2::new(75.0, 0.0),
            ]
        };
        if sim.pose[i] == SimPose::HandUp {
            hands = [Vec2::new(x - 85.0, -60.0), Vec2::new(x + 115.0, 490.0)];
        }
        if sim.bot[i] && sim.pose[i] == SimPose::Free {
            // Reach for touch targets near this bot that are due soon, each
            // with the hand it asks for (the soonest per hand wins).
            let now = time.elapsed_secs();
            let body = sim.body_x[i];
            let mut soonest = [f32::INFINITY; 2];
            for (t, reach) in &reaches {
                let p = t.translation.truncate();
                let due_in = reach.due - now;
                if !(-0.15..0.45).contains(&due_in) || (p.x - body).abs() > 420.0 {
                    continue;
                }
                let sides: &[(usize, Vec2)] = &match reach.side {
                    -1 => [(0, p), (0, p)],
                    1 => [(1, p), (1, p)],
                    _ => [(1, p), (0, Vec2::new(2.0 * body - p.x, p.y))],
                };
                for &(h, at) in sides {
                    if due_in < soonest[h] {
                        soonest[h] = due_in;
                        hands[h] = at;
                    }
                }
            }
        }
        sim.hands[i] = hands;
    }

    sim.since_frame += dt;
    if sim.since_frame < 1.0 / SIM_FPS {
        return;
    }
    sim.since_frame = 0.0;
    // A trace for tuning (RUST_LOG=dadtainment::pose::sim=debug), twice a
    // second: where each body is (seats.rs traces who the tracker sees).
    let now = time.elapsed_secs();
    if (now * 2.0).floor() != ((now - 1.0 / SIM_FPS) * 2.0).floor() {
        let bodies: Vec<String> = (0..MAX_PLAYERS)
            .filter(|&i| sim.present[i])
            .map(|i| {
                let (scale, sitting) = sim.stance[i];
                let role = if sim.spectator[i] {
                    if sitting {
                        " watching, sitting"
                    } else {
                        " watching"
                    }
                } else {
                    ""
                };
                format!("{i}: x {:.0} size {scale:.2}{role}", sim.body_x[i])
            })
            .collect();
        debug!("sim trace: {}", bodies.join(", "));
    }

    // Someone walking across in front of the others comes first: where two
    // bodies overlap, the tracker keeps the first (the one in front hides
    // the one behind, as on a camera).
    let mut order: Vec<usize> = (0..MAX_PLAYERS).filter(|&i| sim.present[i]).collect();
    order.sort_by_key(|&i| !walking[i]);
    let poses = order
        .into_iter()
        .map(|i| {
            let (scale, sitting) = sim.stance[i];
            let world = skeleton_reaching(sim.body_x[i], scale, sitting, sim.hands[i]);
            RawPose {
                look: Some(super::looks::sim_look(i)),
                ..normalized(&world, &field)
            }
        })
        .collect();
    submit_frame(PoseFrame {
        poses,
        mirror: false,
        source: PoseSourceKind::Simulated,
    });
}

/// What spectator `k` is doing at `t`: where they are, their size (1 at
/// playing distance), sitting or not, a hand up, walking across in front.
/// Even ones sit on the sofa at the back, behind the players' left half,
/// raising a hand now and then (to point something out, to wave); odd ones
/// stand at the back on the right, wave now and then, and every 20 s walk
/// across the floor in front of everyone and back (fetching a drink).
fn spectator(k: usize, t: f32, half_w: f32) -> (f32, f32, bool, u8, bool) {
    let t = t + k as f32 * 2.5;
    if k % 2 == 0 {
        // A hand up now and then, and every 11 s both arms up for a long
        // stretch (the take-over pose, from the sofa: it must take nothing).
        let x = half_w * (-0.35 + 0.5 * (k / 2) as f32);
        let hand = if t % 11.0 > 6.0 && t % 11.0 < 9.0 {
            2
        } else {
            (t % 7.0 > 3.0 && t % 7.0 < 4.4) as u8
        };
        return (x, 0.55, true, hand, false);
    }
    let back = half_w * 0.8;
    let walk = t % 20.0 - 10.0;
    if !(0.0..8.0).contains(&walk) {
        return (
            back,
            0.45,
            false,
            (t % 9.0 > 2.0 && t % 9.0 < 3.5) as u8,
            false,
        );
    }
    // Forward (half a second), across to the left and back, then away.
    let ease = |v: f32| v * v * (3.0 - 2.0 * v);
    let near = ease((walk / 0.5).min((8.0 - walk) / 0.5).clamp(0.0, 1.0));
    let across =
        ease(((walk - 0.5) / 3.5).clamp(0.0, 1.0)) - ease(((walk - 4.0) / 3.5).clamp(0.0, 1.0));
    (
        back - across * half_w * 1.6,
        0.45 + 0.55 * near,
        false,
        0,
        true,
    )
}

/// A body's joints without its arms solved (world space): standing at
/// `body_x`, or sitting (lower, knees forward), `scale` its size against
/// someone at playing distance, its feet higher in the image the further
/// back it is.
pub(crate) fn body_frame(body_x: f32, scale: f32, sitting: bool) -> [Vec2; LANDMARK_COUNT] {
    use landmark::*;

    let floor = -480.0 + (1.0 - scale) * 500.0;
    let lift = floor + 480.0 * scale;
    let mut world = [Vec2::new(body_x, 0.0); LANDMARK_COUNT];
    let drop = if sitting { -200.0 } else { 0.0 };
    let mut set = |i: usize, x: f32, y: f32, upper: bool| {
        world[i] = Vec2::new(
            body_x + x * scale,
            lift + (y + if upper { drop } else { 0.0 }) * scale,
        )
    };
    set(NOSE, 0.0, 300.0, true);
    // Eyes and ears (MediaPipe numbering: 2, 5 and 7, 8).
    set(2, -16.0, 314.0, true);
    set(5, 16.0, 314.0, true);
    set(7, -38.0, 306.0, true);
    set(8, 38.0, 306.0, true);
    set(LEFT_SHOULDER, -85.0, SHOULDER_Y, true);
    set(RIGHT_SHOULDER, 85.0, SHOULDER_Y, true);
    set(LEFT_HIP, -55.0, -60.0, true);
    set(RIGHT_HIP, 55.0, -60.0, true);
    if sitting {
        // Thighs towards the camera: the knees just under the hips.
        set(LEFT_KNEE, -70.0, -290.0, false);
        set(RIGHT_KNEE, 70.0, -290.0, false);
    } else {
        set(LEFT_KNEE, -60.0, -280.0, false);
        set(RIGHT_KNEE, 60.0, -280.0, false);
    }
    set(LEFT_ANKLE, -65.0, -480.0, false);
    set(RIGHT_ANKLE, 65.0, -480.0, false);
    world
}

/// A skeleton (world space) at `body_x` reaching for `hands` (left hand,
/// right hand; within arm's reach of each shoulder).
pub(crate) fn skeleton_reaching(
    body_x: f32,
    scale: f32,
    sitting: bool,
    hands: [Vec2; 2],
) -> [Vec2; LANDMARK_COUNT] {
    use landmark::*;

    let mut world = body_frame(body_x, scale, sitting);
    let arm = ARM_REACH * scale;
    for (shoulder, elbow, wrist, side, want) in [
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, -1.0, hands[0]),
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, 1.0, hands[1]),
    ] {
        let s = world[shoulder];
        let reach = (want - s).clamp_length_max(arm);
        let w = s + reach;
        world[wrist] = w;
        // Bend the elbow outward from the shoulder-wrist line.
        let mid = (s + w) * 0.5;
        let bend = (arm * arm - reach.length_squared()).max(0.0).sqrt() * 0.4;
        world[elbow] = mid + Vec2::new(side * bend, -bend * 0.5);
    }
    world
}

/// World-space joints as a camera pose (normalized, all clearly seen).
fn normalized(world: &[Vec2; LANDMARK_COUNT], field: &PlayField) -> RawPose {
    let mut landmarks = [Landmark::default(); LANDMARK_COUNT];
    for (lm, w) in landmarks.iter_mut().zip(world) {
        lm.pos = field.to_normalized(*w);
        lm.visibility = 0.99;
    }
    RawPose {
        landmarks,
        look: None,
    }
}
