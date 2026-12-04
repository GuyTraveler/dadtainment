//! How each person in view is: sitting or standing, and how involved
//! (the "active" gauge). seats.rs and control.rs read it so that people
//! watching from the sofa never join, never take a player's seat and never
//! take control, and a seat is handed on only from someone no longer
//! playing to someone clearly playing.
//!
//! People in the background must never take control from an active
//! player, least of all a small one: both measures
//! are in each person's own torso lengths, so a small child counts as much
//! as a grown-up, near or far.
//!
//! - **Sitting** ([`sitting_score`]): thighs near horizontal (the knees
//!   barely under the hips), the leg bent at the knee, the hips low against
//!   the shoulders' height above the feet; with the ankles hidden, a thigh
//!   short for the torso (pointing at the camera); with the legs hidden
//!   (behind a sofa's arm, a child in front, a table) and the hips well up
//!   in the picture, "not standing". Smoothed over about half a second, with
//!   hysteresis, so a squat to catch something doesn't flip it.
//! - **The gauge** ([`Posture::gauge`], 0..1): the motion of their limbs
//!   (torso lengths a second, smoothed, decaying over a few seconds after
//!   they stop), how squarely they face the camera, and (seats.rs adds it)
//!   how long they've been on the playing floor.

use bevy::prelude::*;

use super::{LANDMARK_COUNT, MAX_PLAYERS, Tracked, TrackedPlayer, landmark as lm};

/// Above this smoothed score someone is sitting; under SIT_OFF, not again.
const SIT_ON: f32 = 0.55;
const SIT_OFF: f32 = 0.4;
/// The score's smoothing (seconds).
const SIT_TAU: f32 = 0.35;
/// Standing survives the legs going unseen this long (seconds).
const LEGS_GRACE: f32 = 0.35;
/// Limb speed (torso lengths a second) under this is stillness and the
/// tracker's jitter...
const STILL_SPEED: f32 = 0.35;
/// ... and this much over it is full motion.
const FULL_SPEED: f32 = 1.2;
/// The motion level's rise (seconds) and its fall from full to nothing.
const MOTION_TAU: f32 = 0.3;
const MOTION_DECAY: f32 = 6.0;
/// A slot whose body jumps this far (torso lengths) in a frame, or changes
/// size this much, is someone else now: their gauge starts again.
const JUMP: f32 = 1.2;
const RESIZE: f32 = 0.35;
/// The limbs whose motion counts.
const LIMBS: [usize; 8] = [
    lm::LEFT_WRIST,
    lm::RIGHT_WRIST,
    lm::LEFT_ELBOW,
    lm::RIGHT_ELBOW,
    lm::LEFT_KNEE,
    lm::RIGHT_KNEE,
    lm::LEFT_ANKLE,
    lm::RIGHT_ANKLE,
];

/// Last frame's joints (in their own torso lengths), which were seen, the
/// torso, the body's centre and which shoulders and hips made it.
type Last = (
    [Vec2; LANDMARK_COUNT],
    [bool; LANDMARK_COUNT],
    f32,
    Vec2,
    u8,
);

/// One person's posture and involvement (by tracked slot).
#[derive(Clone, Copy, Default, Debug)]
pub struct Posture {
    /// The smoothed sitting score (0 standing .. 1 sitting).
    pub sit: f32,
    /// Sitting now (with hysteresis).
    pub sitting: bool,
    /// Standing to be seen: legs in view and straight enough, or so near
    /// the camera that they're out of the picture. (Neither sitting nor
    /// standing: their legs are hidden; they can't join either.)
    pub standing: bool,
    /// Limb motion, 0..1 (decaying).
    pub motion: f32,
    /// Facing the camera squarely, 0..1 (smoothed).
    pub facing: f32,
    /// How long the legs have been out of sight (seconds).
    legs_lost: f32,
    /// Where they were last frame (in their own torso lengths) and size.
    /// (And which shoulders and hips made its centre.)
    last: Option<Last>,
}

impl Posture {
    /// The gauge (0..1) given how much they've been on the playing floor
    /// (0..1, seats.rs): motion counts most.
    pub fn gauge(&self, in_zone: f32) -> f32 {
        (0.6 * self.motion + 0.2 * self.facing + 0.2 * in_zone).clamp(0.0, 1.0)
    }

    /// A frame of `dt` with this person (None: the slot is empty).
    pub fn step(&mut self, p: Option<&TrackedPlayer>, bottom: f32, dt: f32) {
        let Some(p) = p else {
            *self = Self::default();
            return;
        };
        let torso = p.torso_length();
        let raw = sitting_score(p, bottom);
        let fresh = self.last.is_none();
        // The body's centre: the shoulders and hips the camera has, faintly
        // or not (with none clearly seen, `anchor` falls back to the nose:
        // a small child's faint torso read as a jump, every few frames, and
        // their motion and gauge started again).
        let core: Vec<Vec2> = lm::CORE.iter().filter_map(|&i| p.faint(i)).collect();
        let anchor = if core.is_empty() {
            p.anchor()
        } else {
            core.iter().sum::<Vec2>() / core.len() as f32
        };
        let mask = lm::CORE
            .iter()
            .enumerate()
            .fold(0u8, |m, (k, &i)| m | ((p.faint(i).is_some() as u8) << k));
        // Someone else in the slot (the tracker handed it on): start again.
        let jumped = self.last.is_some_and(|(_, _, size, last, _)| {
            last.distance(anchor) > JUMP * size || (torso / size - 1.0).abs() > RESIZE
        });
        if fresh || jumped {
            *self = Self {
                sit: raw.unwrap_or(0.5),
                ..default()
            };
        }
        let k = 1.0 - (-dt / SIT_TAU).exp();
        self.sit += (raw.unwrap_or(0.5) - self.sit) * k;
        if self.sit > SIT_ON {
            self.sitting = true;
        } else if self.sit < SIT_OFF {
            self.sitting = false;
        }
        // Standing: the smoothed score low, and the legs seen lately (a
        // frame or a few without them, or one odd frame of a small child's
        // flickering knees, doesn't stop it: that reset their join).
        self.legs_lost = if raw.is_some() {
            0.0
        } else {
            self.legs_lost + dt
        };
        self.standing = !self.sitting && self.sit < SIT_OFF && self.legs_lost <= LEGS_GRACE;

        // Motion: the limbs' mean speed against the torso, relative to the
        // body (so walking across the room counts less than playing).
        let joints: [Vec2; LANDMARK_COUNT] =
            std::array::from_fn(|i| p.joint(i).map_or(Vec2::ZERO, |j| (j - anchor) / torso));
        let seen: [bool; LANDMARK_COUNT] = std::array::from_fn(|i| p.joint(i).is_some());
        // (Only between frames whose centre is made of the same joints: a
        // hip coming and going moves it, not the limbs.)
        if let Some((prev, prev_seen, _, _, _)) =
            self.last.filter(|l| dt > 0.0 && !jumped && l.4 == mask)
        {
            let mut speeds: Vec<f32> = LIMBS
                .iter()
                .filter(|&&i| seen[i] && prev_seen[i])
                .map(|&i| joints[i].distance(prev[i]) / dt)
                .collect();
            if !speeds.is_empty() {
                // The faster half: arms waving or legs jumping count alike.
                speeds.sort_by(|a, b| b.total_cmp(a));
                let top = &speeds[..speeds.len().div_ceil(2)];
                let speed = top.iter().sum::<f32>() / top.len() as f32;
                let level = ((speed - STILL_SPEED) / FULL_SPEED).clamp(0.0, 1.0);
                let rise = self.motion + (level - self.motion) * (1.0 - (-dt / MOTION_TAU).exp());
                self.motion = rise.max(self.motion - dt / MOTION_DECAY).max(0.0);
            }
        }
        // Facing: shoulders wide for the torso, the nose between them.
        let facing = match (
            p.faint(lm::LEFT_SHOULDER),
            p.faint(lm::RIGHT_SHOULDER),
            p.faint(lm::NOSE),
        ) {
            (Some(l), Some(r), Some(n)) => {
                let wide = ((l.x - r.x).abs() / torso / 0.6).clamp(0.0, 1.0);
                let between = n.x > l.x.min(r.x) && n.x < l.x.max(r.x);
                if between { wide } else { wide * 0.3 }
            }
            _ => 0.0,
        };
        self.facing += (facing - self.facing) * (1.0 - (-dt / 0.5).exp());
        self.last = Some((joints, seen, torso, anchor, mask));
    }
}

/// How much a body looks seated, 0 (standing) .. 1 (sitting), from one
/// frame; None when its legs are hidden and it can't be told (`bottom`: the
/// picture's lower edge, world y).
pub fn sitting_score(p: &TrackedPlayer, bottom: f32) -> Option<f32> {
    // Joints the camera has at all (a small child's knees and ankles often
    // score under VISIBLE: read as hidden, a standing child was "can't
    // tell", so never standing, and could not join).
    let pair = |a: usize, b: usize| -> Option<Vec2> {
        match (p.faint(a), p.faint(b)) {
            (Some(a), Some(b)) => Some((a + b) * 0.5),
            (a, b) => a.or(b),
        }
    };
    let shoulders = pair(lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER)?;
    let hips = pair(lm::LEFT_HIP, lm::RIGHT_HIP)?;
    let torso = shoulders.distance(hips).max(1.0);
    let Some(knees) = pair(lm::LEFT_KNEE, lm::RIGHT_KNEE) else {
        // Legs out of the picture: someone close enough to stand over it
        // (their hips near its bottom edge) is standing; else they're
        // hidden behind something, as on a sofa: can't tell (and can't join).
        return (hips.y < bottom + 0.75 * torso).then_some(0.0);
    };
    // Thighs near horizontal: the knees barely under the hips. Against the
    // shin when the ankles show (standing, the knees are about a shin's
    // length under the hips, whatever the build: a toddler's legs are short
    // for their torso; sitting, a fifth of it), else against the torso.
    let drop = hips.y - knees.y;
    let ankles = pair(lm::LEFT_ANKLE, lm::RIGHT_ANKLE);
    let thigh = match ankles {
        Some(a) => (0.7 - drop / knees.distance(a).max(1.0)) / 0.45,
        None => (0.6 - drop / torso) / 0.45,
    };
    let mut cues = vec![thigh.clamp(0.0, 1.0)];
    match ankles {
        Some(ankles) => {
            // The leg bent at the knee (hip-knee-ankle): straight standing,
            // a right angle or less sitting.
            let bend = (hips - knees).angle_to(ankles - knees).abs().to_degrees();
            cues.push(((150.0 - bend) / 50.0).clamp(0.0, 1.0));
            // The hips low: under half the shoulders' height over the feet
            // (standing, the hips are about halfway between).
            let height = (shoulders.y - ankles.y).max(1.0);
            let hip_up = (hips.y - ankles.y) / height;
            cues.push(((0.5 - hip_up) / 0.2).clamp(0.0, 1.0));
        }
        None => {
            // Ankles hidden: a thigh short for the torso points at the
            // camera (the knees towards it).
            let length = hips.distance(knees) / torso;
            cues.push(((0.75 - length) / 0.35).clamp(0.0, 1.0));
        }
    }
    // The thighs weigh most (seen from the front, a seated leg looks
    // nearly straight: the thigh points at the camera); the others back
    // them up.
    let others = cues[1..].iter().sum::<f32>() / (cues.len() - 1) as f32;
    Some((0.75 * cues[0] + 0.25 * others).clamp(0.0, 1.0))
}

/// Per tracked slot ([`Tracked`]): each person's posture.
#[derive(Resource, Default)]
pub struct Postures(pub [Posture; MAX_PLAYERS]);

/// Updates everyone's posture (in the pose systems, before the seats).
pub fn update_postures(
    time: Res<Time>,
    field: Res<super::PlayField>,
    tracked: Res<Tracked>,
    mut postures: ResMut<Postures>,
) {
    let dt = time.delta_secs();
    let bottom = -field.half().y;
    for s in 0..MAX_PLAYERS {
        postures.0[s].step(tracked.slots[s].as_ref(), bottom, dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::sim::skeleton_reaching;

    const BOTTOM: f32 = -540.0;

    fn body(x: f32, scale: f32, sitting: bool) -> TrackedPlayer {
        let rest = |side: f32| Vec2::new(x + side * 95.0 * scale, -60.0 * scale);
        TrackedPlayer::posed(skeleton_reaching(
            x,
            scale,
            sitting,
            [rest(-1.0), rest(1.0)],
        ))
    }

    fn settle(p: &TrackedPlayer) -> Posture {
        let mut s = Posture::default();
        for _ in 0..30 {
            s.step(Some(p), BOTTOM, 1.0 / 30.0);
        }
        s
    }

    #[test]
    fn standing_and_sitting_grown_ups_and_children() {
        // A grown-up and a small child standing (near and further back).
        for scale in [1.0, 0.55, 0.4] {
            let s = settle(&body(0.0, scale, false));
            assert!(s.standing && !s.sitting, "standing at {scale}");
        }
        // A toddler: a long torso for their short legs.
        let mut j = body(0.0, 0.5, false).joints;
        for p in &mut j[..=22] {
            p.y += 70.0;
        }
        let s = settle(&TrackedPlayer::posed(j));
        assert!(s.standing && !s.sitting, "toddler {}", s.sit);
        // On the sofa, near or behind the players.
        for scale in [1.0, 0.6, 0.45] {
            let s = settle(&body(0.0, scale, true));
            assert!(s.sitting && !s.standing, "sitting at {scale}");
        }
        // On the sofa with the ankles hidden (a table): still sitting.
        let mut p = body(0.0, 0.6, true);
        p.hide(lm::LEFT_ANKLE);
        p.hide(lm::RIGHT_ANKLE);
        assert!(settle(&p).sitting);
        // The legs hidden altogether and the hips well up in the picture:
        // can't tell, so not standing (nor joining).
        let mut p = body(0.0, 0.6, true);
        for j in [
            lm::LEFT_KNEE,
            lm::RIGHT_KNEE,
            lm::LEFT_ANKLE,
            lm::RIGHT_ANKLE,
        ] {
            p.hide(j);
        }
        let s = settle(&p);
        assert!(!s.standing);
    }

    #[test]
    fn a_quick_squat_does_not_sit() {
        let mut stand = body(0.0, 1.0, false);
        let mut squat = body(0.0, 1.0, true);
        // A squat: the upper body lowered as on a chair, for a fifth of a second.
        let mut s = Posture::default();
        for k in 0..60 {
            let p = if (20..26).contains(&k) {
                &mut squat
            } else {
                &mut stand
            };
            s.step(Some(p), BOTTOM, 1.0 / 30.0);
            assert!(!s.sitting, "frame {k}");
        }
    }

    #[test]
    fn the_gauge_counts_a_small_child_as_much_as_a_grown_up() {
        // Both wave their arms the same way, each at their own size.
        let wave = |scale: f32| {
            let mut s = Posture::default();
            for k in 0..90 {
                let t = k as f32 / 30.0;
                let up = (t * 6.0).sin() * 120.0 * scale;
                let hands = [
                    Vec2::new(-150.0 * scale, 150.0 * scale + up),
                    Vec2::new(150.0 * scale, 150.0 * scale - up),
                ];
                s.step(
                    Some(&TrackedPlayer::posed(skeleton_reaching(
                        0.0, scale, false, hands,
                    ))),
                    BOTTOM,
                    1.0 / 30.0,
                );
            }
            s
        };
        let (grown, child) = (wave(1.0), wave(0.45));
        assert!(grown.motion > 0.5 && child.motion > 0.5);
        assert!(
            (grown.motion - child.motion).abs() < 0.1,
            "{} vs {}",
            grown.motion,
            child.motion
        );
        // Standing still: no motion (and it decays after they stop).
        let still = settle(&body(0.0, 0.45, false));
        assert!(still.motion < 0.05);
        let mut s = wave(0.45);
        for _ in 0..200 {
            s.step(Some(&body(0.0, 0.45, false)), BOTTOM, 1.0 / 30.0);
        }
        assert!(s.motion < 0.1);
        // Facing the camera, standing in the zone: about half the gauge.
        assert!((still.gauge(1.0) - 0.4).abs() < 0.05);
    }
}
