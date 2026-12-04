//! Which way a player's body faces: turning on the spot, from the 2D
//! keypoints, for steering (Lost Temple, Mech City: direction comes from
//! turning the body, not from a lean).
//!
//! A camera sees the body flat, so a turn is read from what changes as the
//! torso rotates (yaw), in the player's own proportions:
//!
//! - **How much** (no sign): the shoulders (and hips) look narrower for the
//!   torso's height, which a turn doesn't change: width = neutral width x
//!   cos(yaw).
//! - **Which way** (the hard part, from asymmetric cues): the nose comes
//!   round in front of the shoulders' middle towards the side they turn to
//!   (it sits ahead of the spine); it moves off the ears' middle the same
//!   way; the far ear, and the far shoulder, elbow, wrist and hip, go
//!   behind the body and the camera sees them less.
//!
//! Positive is the player turning to their own right, which on the screen
//! (a mirror) is towards its right; negative, their left. 1 is a turn of
//! [`FULL_TURN_DEGREES`] or more.
//!
//! [`Body::turn`] reads one pose against a typical build (a first look, and
//! for tests). Games steer with a [`Turning`] per player: it learns that
//! player's neutral (their own shoulder width for their torso, where their
//! nose sits facing the camera: children and grown-ups differ), smooths,
//! and has a small dead zone, so standing still facing the TV reads 0.
//!
//! ```ignore
//! // In the game's state, one per seat:
//! turning: [dadtainment_sdk::Turning; 4],
//! // Each frame:
//! for b in ctx.players() {
//!     let steer = self.turning[b.slot].update(&b, ctx.dt()); // -1 .. 1
//!     heading += steer * TURN_RATE * ctx.dt();
//! }
//! // A player who leaves: self.turning[slot] = Turning::new() (or reset()).
//! // Facing the TV again at a natural moment (a new round): calibrate(&b).
//! ```

use crate::{Body, Vec2, landmark as lm};

/// The turn that reads as 1 (or -1).
pub const FULL_TURN_DEGREES: f32 = 50.0;
/// Shoulder width for the torso's height, facing the camera, before a
/// player's own is learned (grown-ups about 0.8, children a little less).
const TYPICAL_WIDTH: f32 = 0.75;
/// Hip width for the torso's height, facing the camera.
const TYPICAL_HIPS: f32 = 0.5;
/// How far the nose sits ahead of the spine, in neutral shoulder widths:
/// its offset off the shoulders' middle is this times sin(yaw).
const NOSE_AHEAD: f32 = 0.3;
/// The ears' half spacing, in shoulder widths (the nose leaves their middle
/// by about this times sin(yaw), being ahead of them).
const NOSE_FROM_EARS: f32 = 0.25;
/// A joint counts in the visibility cues from this visibility.
const FAINT: f32 = 0.15;

/// One pose's evidence for a turn (for tuning and debug overlays). Each is
/// an estimate of sin(yaw), positive to the player's right, or None when
/// its joints aren't there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TurnCues {
    /// |sin(yaw)| from the shoulders' (and hips') width for the torso.
    pub narrowing: Option<f32>,
    /// From the nose against the shoulders' middle.
    pub nose: Option<f32>,
    /// From the nose against the ears' middle.
    pub ears: Option<f32>,
    /// From how much less the far side is seen (ears, shoulders, elbows,
    /// wrists, hips): -1 .. 1.
    pub hidden_side: f32,
    /// The torso's height (shoulders' middle to hips' middle, world units).
    pub torso: f32,
}

impl TurnCues {
    /// The cues of a pose against a neutral: shoulder width for the torso
    /// (`width`) and the nose's offsets facing the camera (`nose0`,
    /// `ears0`, in shoulder widths). None without shoulders and hips.
    pub fn read(body: &Body, width: f32, nose0: f32, ears0: f32) -> Option<TurnCues> {
        let raw = |i: usize| body.joint_raw(i);
        let seen = |i: usize| body.joint(i);
        // The shoulders where the camera puts them, one of them at least
        // clearly seen (turned well round, the far one is behind the body,
        // its place still about right).
        let ((ls, lv), (rs, rv)) = (raw(lm::LEFT_SHOULDER), raw(lm::RIGHT_SHOULDER));
        if lv.max(rv) < crate::VISIBLE || lv.min(rv) <= 0.0 {
            return None;
        }
        let (lh, rh) = (raw(lm::LEFT_HIP), raw(lm::RIGHT_HIP));
        let hips = (lh.1 >= FAINT && rh.1 >= FAINT).then(|| (lh.0 + rh.0) * 0.5)?;
        let mid = (ls + rs) * 0.5;
        // The torso's height: upright, a turn doesn't change it.
        let torso = (mid.y - hips.y).abs().max(1.0);
        let neutral = width * torso;
        // Narrowing: the shoulders, and the hips where both are seen.
        let cos_sh = ((rs.x - ls.x).abs() / neutral).min(1.0);
        let cos_hips = (lh.1 >= crate::VISIBLE && rh.1 >= crate::VISIBLE)
            .then(|| ((rh.0.x - lh.0.x).abs() / (TYPICAL_HIPS / TYPICAL_WIDTH * neutral)).min(1.0));
        let cos = cos_hips.map_or(cos_sh, |h| 0.65 * cos_sh + 0.35 * h);
        // Crossed shoulders (the left one right of the right one): turned
        // past side-on; the narrowing alone is then near its full.
        let crossed = rs.x < ls.x;
        let narrowing = Some(if crossed {
            1.0
        } else {
            (1.0 - cos * cos).max(0.0).sqrt()
        });
        // The nose against the shoulders' middle, and the ears' middle.
        let nose_pos =
            seen(lm::NOSE).or_else(|| (raw(lm::NOSE).1 >= FAINT).then(|| raw(lm::NOSE).0));
        let nose =
            nose_pos.map(|n| (((n.x - mid.x) / neutral - nose0) / NOSE_AHEAD).clamp(-1.0, 1.0));
        let (le, re) = (raw(lm::LEFT_EAR), raw(lm::RIGHT_EAR));
        let ears = nose_pos
            .filter(|_| le.1 >= FAINT && re.1 >= FAINT)
            .map(|n| {
                (((n.x - (le.0.x + re.0.x) * 0.5) / neutral - ears0) / NOSE_FROM_EARS)
                    .clamp(-1.0, 1.0)
            });
        // The far side hidden: turning right, the right side goes behind.
        let pairs = [
            (lm::LEFT_EAR, lm::RIGHT_EAR, 1.5),
            (lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, 1.0),
            (lm::LEFT_ELBOW, lm::RIGHT_ELBOW, 1.0),
            (lm::LEFT_WRIST, lm::RIGHT_WRIST, 0.5),
            (lm::LEFT_HIP, lm::RIGHT_HIP, 1.0),
        ];
        let (mut sum, mut weight) = (0.0, 0.0);
        for (l, r, w) in pairs {
            let (vl, vr) = (raw(l).1.clamp(0.0, 1.0), raw(r).1.clamp(0.0, 1.0));
            if vl.max(vr) >= FAINT {
                sum += w * (vl - vr);
                weight += w;
            }
        }
        let hidden_side = if weight > 0.0 {
            (sum / weight * 2.0).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        Some(TurnCues {
            narrowing,
            nose,
            ears,
            hidden_side,
            torso,
        })
    }

    /// The turn these cues say, sin(yaw) (-1 .. 1, not yet scaled to
    /// FULL_TURN_DEGREES): its sign from the asymmetric cues (the nose,
    /// most; the ears; the hidden side), its size from the narrowing and
    /// the nose together.
    pub fn sin_yaw(&self) -> f32 {
        let mut sign = 0.0;
        let mut weight = 0.0;
        for (cue, w) in [(self.nose, 0.5), (self.ears, 0.3)] {
            if let Some(c) = cue {
                sign += w * c;
                weight += w;
            }
        }
        sign += 0.25 * self.hidden_side;
        weight += 0.25;
        let sign = sign / weight;
        // The size: the narrowing knows it but not its way; the nose knows
        // both but jitters. Together, and only as far as the way is clear
        // (an unsure way reads small rather than wrong).
        let size = match (self.narrowing, self.nose) {
            (Some(n), Some(v)) => 0.55 * n + 0.45 * v.abs(),
            (Some(n), None) => n,
            (None, Some(v)) => v.abs(),
            (None, None) => 0.0,
        };
        let sure = (sign.abs() / 0.25).min(1.0);
        sign.signum() * size * sure
    }
}

impl Body {
    /// Which way this pose faces, -1 (turned to the player's left, the
    /// screen's left) .. 1 (their right), 1 at [`FULL_TURN_DEGREES`],
    /// against a typical build and unsmoothed: one look. Games steer with
    /// a [`Turning`] per player instead (their own neutral, smoothed).
    pub fn turn(&self) -> f32 {
        TurnCues::read(self, TYPICAL_WIDTH, 0.0, 0.0).map_or(0.0, |c| scale(c.sin_yaw()))
    }

    /// The cues [`Body::turn`] reads (for tuning and overlays).
    pub fn turn_cues(&self) -> Option<TurnCues> {
        TurnCues::read(self, TYPICAL_WIDTH, 0.0, 0.0)
    }
}

/// sin(yaw) to -1 .. 1 at FULL_TURN_DEGREES.
fn scale(sin_yaw: f32) -> f32 {
    (sin_yaw / FULL_TURN_DEGREES.to_radians().sin()).clamp(-1.0, 1.0)
}

/// One player's turn, steady enough to steer by: their own neutral learned
/// as they face the TV, smoothed, with a small dead zone.
#[derive(Clone, Copy, Debug)]
pub struct Turning {
    /// Their shoulder width for their torso, facing the camera.
    width: f32,
    /// Their nose's offsets facing the camera (shoulder widths).
    nose0: f32,
    ears0: f32,
    /// Poses seen (the first second sets the neutral quickly).
    seen: u32,
    value: f32,
}

impl Default for Turning {
    fn default() -> Self {
        Self::new()
    }
}

/// The turn's smoothing (seconds): steady, still quick to steer.
const SMOOTH: f32 = 0.15;
/// Under this (after smoothing) it reads 0: standing facing the TV.
const DEAD_ZONE: f32 = 0.1;
/// The neutral learns this fast (per second) while they face the TV, and
/// for the first FIRST_POSES poses much faster (assumed facing it).
const LEARN: f32 = 0.2;
const FIRST_POSES: u32 = 20;

impl Turning {
    pub fn new() -> Self {
        Self {
            width: TYPICAL_WIDTH,
            nose0: 0.0,
            ears0: 0.0,
            seen: 0,
            value: 0.0,
        }
    }

    /// Forget the player (they left, or someone else has the seat).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// The player faces the TV now (a natural moment: a round about to
    /// start): take this pose as their neutral.
    pub fn calibrate(&mut self, body: &Body) {
        if let Some(c) = TurnCues::read(body, TYPICAL_WIDTH, 0.0, 0.0) {
            self.set_neutral(body, c.torso, 1.0);
            self.value = 0.0;
        }
    }

    /// A new pose, `dt` after the last: the turn, -1 .. 1 (0 within the
    /// dead zone).
    pub fn update(&mut self, body: &Body, dt: f32) -> f32 {
        let Some(cues) = TurnCues::read(body, self.width, self.nose0, self.ears0) else {
            return self.value();
        };
        let raw = scale(cues.sin_yaw());
        self.seen += 1;
        // Learn the neutral while they face the TV: at first quickly, then
        // only while the turn reads small (a wider pose than the neutral
        // is facing more squarely: learned at once).
        let first = self.seen <= FIRST_POSES;
        if first || raw.abs() < 0.25 {
            self.set_neutral(
                body,
                cues.torso,
                if first { 0.3 } else { (LEARN * dt).min(1.0) },
            );
        }
        self.value += (raw - self.value) * (dt / SMOOTH).min(1.0);
        self.value()
    }

    /// The current turn (smoothed, dead zone applied).
    pub fn value(&self) -> f32 {
        if self.value.abs() < DEAD_ZONE {
            0.0
        } else {
            (self.value - DEAD_ZONE * self.value.signum()) / (1.0 - DEAD_ZONE)
        }
    }

    fn set_neutral(&mut self, body: &Body, torso: f32, k: f32) {
        let (Some(ls), Some(rs)) = (
            body.joint(lm::LEFT_SHOULDER),
            body.joint(lm::RIGHT_SHOULDER),
        ) else {
            return;
        };
        let width = (rs.x - ls.x).abs() / torso;
        // The widest is the squarest: a wider reading wins at once.
        self.width = if width > self.width {
            width
        } else {
            self.width + (width - self.width) * k
        };
        let neutral = self.width * torso;
        let mid = (ls + rs) * 0.5;
        if let Some(n) = body.joint(lm::NOSE) {
            self.nose0 += ((n.x - mid.x) / neutral - self.nose0) * k;
            let (le, re) = (body.joint_raw(lm::LEFT_EAR), body.joint_raw(lm::RIGHT_EAR));
            if le.1 >= FAINT && re.1 >= FAINT {
                let ears = Vec2::new((le.0.x + re.0.x) * 0.5, 0.0);
                self.ears0 += ((n.x - ears.x) / neutral - self.ears0) * k;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::LANDMARKS;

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

    /// A body (metres, facing the camera along +z, the player's left at -x
    /// as in the mirrored picture) turned `degrees` to its own right,
    /// projected flat at `scale` world units a metre: the camera sees less
    /// of what goes behind the body. `wide`: shoulder half width (a child
    /// is narrower). `noise`: jitter (torso lengths) and visibility noise.
    fn turned(degrees: f32, scale: f32, wide: f32, noise: Option<&mut Noise>) -> Body {
        let a = degrees.to_radians();
        let mut points: Vec<(usize, [f32; 3])> = vec![
            (lm::NOSE, [0.0, 1.62, 0.11]),
            (lm::LEFT_EAR, [-0.075, 1.64, 0.0]),
            (lm::RIGHT_EAR, [0.075, 1.64, 0.0]),
            (lm::LEFT_SHOULDER, [-wide, 1.42, 0.0]),
            (lm::RIGHT_SHOULDER, [wide, 1.42, 0.0]),
            (lm::LEFT_ELBOW, [-wide - 0.05, 1.15, 0.0]),
            (lm::RIGHT_ELBOW, [wide + 0.05, 1.15, 0.0]),
            (lm::LEFT_WRIST, [-wide - 0.03, 0.9, 0.05]),
            (lm::RIGHT_WRIST, [wide + 0.03, 0.9, 0.05]),
            (lm::LEFT_HIP, [-wide * 0.65, 0.92, 0.0]),
            (lm::RIGHT_HIP, [wide * 0.65, 0.92, 0.0]),
            (lm::LEFT_KNEE, [-wide * 0.6, 0.5, 0.02]),
            (lm::RIGHT_KNEE, [wide * 0.6, 0.5, 0.02]),
            (lm::LEFT_ANKLE, [-wide * 0.6, 0.08, 0.0]),
            (lm::RIGHT_ANKLE, [wide * 0.6, 0.08, 0.0]),
        ];
        let mut joints = [[0.0, 0.0, 0.0]; LANDMARKS];
        let mut n = noise;
        let torso = 0.5 * scale;
        for (i, [x, y, z]) in points.drain(..) {
            // Turning to their right: the nose comes round to +x, the
            // right side goes back (-z).
            let (xr, zr) = (x * a.cos() + z * a.sin(), -x * a.sin() + z * a.cos());
            // Behind the body's middle, the camera sees it less.
            let mut vis = (0.95 + zr.min(0.0) * 6.0).clamp(0.05, 0.95);
            let mut p = [xr * scale, (y - 1.2) * scale];
            if let Some(n) = n.as_deref_mut() {
                p[0] += n.gauss(0.03 * torso);
                p[1] += n.gauss(0.03 * torso);
                vis = (vis + n.gauss(0.12)).clamp(0.0, 1.0);
            }
            joints[i] = [p[0], p[1], vis];
        }
        Body::from_joints(0, joints)
    }

    #[test]
    fn one_look_reads_the_way_and_the_size() {
        assert!(turned(0.0, 400.0, 0.2, None).turn().abs() < 0.05);
        let mut last = 0.0;
        for d in [10.0, 20.0, 30.0, 45.0, 60.0] {
            let (r, l) = (
                turned(d, 400.0, 0.2, None).turn(),
                turned(-d, 400.0, 0.2, None).turn(),
            );
            assert!(r > last, "{d}: {r} after {last}");
            assert!((r + l).abs() < 0.05, "symmetric at {d}: {r} {l}");
            last = r;
        }
        assert!(turned(30.0, 400.0, 0.2, None).turn() > 0.5);
        assert!(turned(60.0, 400.0, 0.2, None).turn() > 0.9);
    }

    #[test]
    fn the_way_is_never_mistaken_on_a_noisy_camera() {
        // A grown-up near and a small child far (torso 200 and 90 world
        // units, the child narrower), jittering by 0.03 torso a frame and
        // their visibility by 0.12: steering with a Turning, 30 frames a
        // second, a second at each turn.
        for (scale, wide) in [(400.0, 0.2), (180.0, 0.15)] {
            let mut n = Noise(3);
            let mut t = Turning::new();
            for _ in 0..30 {
                t.update(&turned(0.0, scale, wide, Some(&mut n)), 1.0 / 30.0);
            }
            let mut facing = 0;
            for _ in 0..60 {
                facing += (t
                    .update(&turned(0.0, scale, wide, Some(&mut n)), 1.0 / 30.0)
                    .abs()
                    > 0.15) as u32;
            }
            assert!(
                facing <= 3,
                "{scale}: facing the TV read as a turn {facing} times in 60"
            );
            for d in [20.0f32, 35.0, 50.0, -20.0, -35.0, -50.0] {
                let (mut right, mut wrong, mut sum) = (0, 0, 0.0);
                for k in 0..30 {
                    let v = t.update(&turned(d, scale, wide, Some(&mut n)), 1.0 / 30.0);
                    if k >= 10 {
                        right += (v.signum() == d.signum() && v != 0.0) as u32;
                        wrong += (v != 0.0 && v.signum() != d.signum()) as u32;
                        sum += v;
                    }
                }
                assert_eq!(wrong, 0, "{scale} at {d}: the wrong way");
                assert!(
                    right >= 18,
                    "{scale} at {d}: only {right} of 20 read the way"
                );
                if d.abs() >= 50.0 {
                    assert!((sum / 20.0).abs() > 0.6, "{scale} at {d}: {}", sum / 20.0);
                }
            }
        }
    }

    #[test]
    fn a_players_own_neutral_is_learned() {
        // Someone whose nose sits off their shoulders' middle facing the TV
        // (a tilt, a camera to one side), narrow for the typical build.
        let shifted = |d: f32| {
            let mut b = turned(d, 300.0, 0.15, None);
            b.joints[lm::NOSE][0] += 15.0;
            b.joints[lm::LEFT_EAR][0] += 15.0;
            b.joints[lm::RIGHT_EAR][0] += 15.0;
            b
        };
        assert!(shifted(0.0).turn() > 0.1, "one look misreads them");
        let mut t = Turning::new();
        for _ in 0..30 {
            t.update(&shifted(0.0), 1.0 / 30.0);
        }
        assert_eq!(t.update(&shifted(0.0), 1.0 / 30.0), 0.0);
        let mut v = 0.0;
        for _ in 0..20 {
            v = t.update(&shifted(-35.0), 1.0 / 30.0);
        }
        assert!(v < -0.4, "{v}");
        // calibrate() takes a pose as neutral at once.
        let mut t = Turning::new();
        t.calibrate(&shifted(0.0));
        assert!(t.update(&shifted(0.0), 1.0 / 30.0).abs() < 0.05);
    }
}
