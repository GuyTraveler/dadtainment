//! The body's own frame: every joint in torso lengths (TL, the middle of
//! the shoulders to the middle of the hips) from the middle of the
//! shoulders, y up, mirrored like a mirror (the player's left hand on the
//! screen's left). A small child far away and a grown-up near the camera
//! then move by the same numbers.
//!
//! Per player, learnt as they play (no calibration pose needed):
//! - **their scale**: the torso when the hips are seen; else their
//!   shoulder width times their own torso-to-shoulders ratio (learnt while
//!   both are seen; a typical one until then), so a child at the bottom of
//!   the picture with the hips cut off still reads right. It follows
//!   slowly (stepping nearer), holds through a squat (which folds the
//!   torso), and a turn (which narrows the shoulders) doesn't shrink it;
//! - **where they stand**: the shoulders' and hips' standing heights, for
//!   jumps and squats, following slowly when they're standing;
//! - **their reach**: the arm's length (shoulder to wrist, in the
//!   picture), for telling a hand held out towards the camera.
//!
//! Joints that are out of the picture (or too faint) are None, except the
//! "faint" wrists and elbows: the pose model still places them, beyond the
//! edge, at low visibility, which is enough to tell "both hands went up
//! out of the top of the picture".

use crate::{Body, VISIBLE, Vec2, landmark as lm};

use super::track::ema;

/// A joint's place counts as a faint hint from this visibility.
pub const FAINT: f32 = 0.1;
/// Torso height for shoulder width, facing the camera, before a player's
/// own is learnt (grown-ups ~1.35, children ~1.45).
const RATIO0: f32 = 1.4;
/// Shoulder to wrist (TL) before a player's own is learnt.
const ARM0: f32 = 1.05;

/// One pose, in the body's frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    /// World units per torso length.
    pub scale: f32,
    /// The middle of the shoulders (world units), lightly smoothed.
    pub origin: Vec2,
    /// Wrists (0 the player's left, 1 their right).
    pub hand: [Option<Vec2>; 2],
    /// Wrists seen faintly or beyond the picture's edge.
    pub hand_faint: [Option<Vec2>; 2],
    pub elbow: [Option<Vec2>; 2],
    pub elbow_faint: [Option<Vec2>; 2],
    pub shoulder: [Vec2; 2],
    /// The middle of the hips, if seen.
    pub hips: Option<Vec2>,
    pub nose: Option<Vec2>,
    pub knees: [Option<Vec2>; 2],
    /// The shoulders' rise over where they stand (TL; negative: lower).
    pub rise: f32,
    /// The hips' rise, if seen.
    pub hip_rise: Option<f32>,
    /// Shoulder width now (TL).
    pub width: f32,
    /// The arm's learnt length (TL).
    pub arm: f32,
    /// The shoulders' place in the world (TL units, for sway and steps).
    pub at_world: Vec2,
    /// How fast the scale changes (per second: walking in or away).
    pub scale_rate: f32,
    /// How much narrower the shoulders look than square on (0..1: a turn
    /// of the body; a turn of the head alone doesn't narrow them).
    pub narrow: f32,
    /// The camera's jitter on one shoulder (variance, TL squared), learnt
    /// from the shoulders' width (which only a turn changes): a first
    /// guess at the hands' before they have been seen still.
    pub jitter2: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Framer {
    started: bool,
    scale: f32,
    ratio: f32,
    origin: Vec2,
    base_sh: f32,
    base_hip: Option<f32>,
    /// How long the shoulders have been off their standing height.
    off: f32,
    arm: f32,
    scale_rate: f32,
    /// The squarest shoulder width seen lately (TL).
    square: f32,
    width_mean: f32,
    width_var: f32,
    jitter2: Option<f32>,
}

fn mid(a: Vec2, b: Vec2) -> Vec2 {
    (a + b) * 0.5
}

impl Framer {
    pub fn reset(&mut self) {
        *self = Framer::default();
    }

    /// The learnt scale (0 before the first pose).
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Takes a fresh pose (`dt`: seconds since the last fresh pose). None
    /// without both shoulders.
    pub fn update(&mut self, b: &Body, dt: f32) -> Option<Frame> {
        let (ls, rs) = (b.joint(lm::LEFT_SHOULDER)?, b.joint(lm::RIGHT_SHOULDER)?);
        let sh = mid(ls, rs);
        let width_w = ls.distance(rs).max(1.0);
        let hips_w = b
            .joint(lm::LEFT_HIP)
            .zip(b.joint(lm::RIGHT_HIP))
            .map(|(l, r)| mid(l, r));
        if !self.started {
            self.ratio = RATIO0;
            self.arm = ARM0;
        }
        let torso_seen = hips_w
            .map(|h| sh.distance(h))
            .filter(|t| *t > width_w * 0.6 && *t < width_w * 2.6);
        let squatting = self.started && (self.base_sh - sh.y) / self.scale > 0.15;
        let target = match torso_seen {
            Some(t) => {
                // Learn their own proportions while square on (a turn
                // narrows the shoulders: the widest is the squarest).
                let r = t / width_w;
                if self.started && !squatting && r < self.ratio * 1.08 {
                    self.ratio = ema(self.ratio, r, dt, 3.0).clamp(1.1, 1.9);
                }
                t
            }
            None => width_w * self.ratio,
        };
        if !self.started {
            self.started = true;
            self.scale = target;
            self.origin = sh;
            self.base_sh = sh.y;
            self.base_hip = hips_w.map(|h| h.y);
        }
        let old = self.scale;
        if !squatting {
            // Slow to shrink without the hips (a turn narrows the shoulders).
            let tau = if torso_seen.is_none() && target < self.scale {
                4.0
            } else {
                0.8
            };
            self.scale = ema(self.scale, target, dt, tau);
        }
        self.scale_rate = ema(
            self.scale_rate,
            (self.scale - old) / old.max(1.0) / dt.max(1e-3),
            dt,
            0.3,
        );
        let s = self.scale;
        // The shoulders, lightly smoothed (they carry the hands' frame);
        // a big jump (a new person, a jump of the tracker) snaps.
        self.origin = if self.origin.distance(sh) > 0.5 * s {
            sh
        } else {
            self.origin + (sh - self.origin) * (1.0 - (-dt / 0.05).exp())
        };
        let o = self.origin;
        let rel = |p: Vec2| (p - o) / s;

        // Standing heights: follow while near them; after a long while off
        // them (a squat held, a step onto something) follow anyway.
        let rise = (sh.y - self.base_sh) / s;
        self.off = if rise.abs() < 0.1 { 0.0 } else { self.off + dt };
        let tau = if rise.abs() < 0.1 {
            1.5
        } else if self.off > 4.0 {
            5.0
        } else {
            f32::MAX
        };
        if tau < f32::MAX {
            self.base_sh = ema(self.base_sh, sh.y, dt, tau);
        }
        let hip_rise = match (hips_w, self.base_hip) {
            (Some(h), Some(b0)) => {
                let r = (h.y - b0) / s;
                if tau < f32::MAX {
                    self.base_hip = Some(ema(b0, h.y, dt, tau));
                }
                Some(r)
            }
            (Some(h), None) => {
                self.base_hip = Some(h.y);
                Some(0.0)
            }
            _ => None,
        };

        let seen = |i: usize| b.joint(i);
        let faint = |i: usize| {
            let (p, v) = b.joint_raw(i);
            (v >= FAINT && p.is_finite()).then_some(p)
        };
        // Each hand: the wrist with the hand's own points (pinky, index and
        // thumb knuckles) averaged in: four looks at one hand jitter less
        // than one, and a hand whose wrist drops out for a frame is still
        // there.
        // (Only points near the wrist: a stray knuckle, or a source that
        // leaves them behind, mustn't drag the hand.)
        let hand_of = |w: usize, pts: [usize; 3]| {
            let wrist = seen(w);
            let mut sum = Vec2::ZERO;
            let mut n = 0.0;
            for i in std::iter::once(w).chain(pts) {
                if let Some(p) = seen(i)
                    && wrist.is_none_or(|w| w.distance(p) < 0.3 * s)
                {
                    sum += p;
                    n += 1.0;
                }
            }
            (n >= 2.0 || (n >= 1.0 && wrist.is_some())).then(|| rel(sum / n))
        };
        let hand = [
            hand_of(lm::LEFT_WRIST, [17, 19, 21]),
            hand_of(lm::RIGHT_WRIST, [18, 20, 22]),
        ];
        let shoulder = [rel(ls), rel(rs)];
        // Their reach: the longest the arm looks (straight down at rest),
        // forgotten very slowly.
        for k in 0..2 {
            if let Some(w) = hand[k] {
                let d = w.distance(shoulder[k]);
                if d > self.arm && d < 1.5 {
                    self.arm = ema(self.arm, d, dt, 0.3);
                } else {
                    self.arm = ema(self.arm, d.max(0.85), dt, 60.0);
                }
                self.arm = self.arm.clamp(0.85, 1.4);
            }
        }
        let width = width_w / s;
        if self.square <= 0.0 {
            self.square = width;
            self.width_mean = width;
        }
        // The width's wobble is two shoulders' jitter (minimum statistics,
        // as for the hands).
        let dev = width - self.width_mean;
        self.width_mean = ema(self.width_mean, width, dt, 0.4);
        self.width_var = ema(self.width_var, dev * dev, dt, 0.6);
        let j = self.width_var * 0.5 * 1.6;
        self.jitter2 = Some(match self.jitter2 {
            None => j,
            Some(old) if j < old => old + (j - old) * 0.3,
            Some(old) => (old * (1.0 + 0.12 * dt)).min(j),
        });
        self.square = if width > self.square {
            ema(self.square, width, dt, 0.3)
        } else {
            ema(self.square, width, dt, 20.0)
        };
        Some(Frame {
            narrow: (1.0 - width / self.square.max(1e-3)).max(0.0),
            jitter2: self.jitter2.unwrap_or(0.0),
            scale: s,
            origin: o,
            hand,
            hand_faint: [
                faint(lm::LEFT_WRIST).map(rel),
                faint(lm::RIGHT_WRIST).map(rel),
            ],
            elbow: [
                seen(lm::LEFT_ELBOW).map(rel),
                seen(lm::RIGHT_ELBOW).map(rel),
            ],
            elbow_faint: [
                faint(lm::LEFT_ELBOW).map(rel),
                faint(lm::RIGHT_ELBOW).map(rel),
            ],
            shoulder,
            hips: hips_w.map(rel),
            nose: seen(lm::NOSE).map(rel),
            knees: [seen(lm::LEFT_KNEE).map(rel), seen(lm::RIGHT_KNEE).map(rel)],
            rise,
            hip_rise,
            width: width_w / s,
            arm: self.arm,
            at_world: sh / s,
            scale_rate: self.scale_rate,
        })
    }
}

/// Is a joint seen (the SDK's visibility)?
pub fn seen(b: &Body, i: usize) -> bool {
    b.joint_raw(i).1 >= VISIBLE
}
