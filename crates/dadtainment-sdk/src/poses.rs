//! Named poses for the engine's 3D avatar (op::AVATAR3D_POSE,
//! `Ctx::avatar3d_pose`): stills, demos, attract screens and sketches,
//! where nobody stands in front of the camera.
//!
//! A pose is 15 body keypoints in metres ([`KEYPOINTS`] order), y up, z
//! toward where the figure faces, "left" joints on screen left (-x) as the
//! tracker reports them: from behind (AV3_BEHIND) that is the figure's own
//! left. Only the bones' directions matter; the core fits them to the
//! body's own proportions and keeps the lower foot on the floor.
//!
//! Poses are built from limb directions ([`Limbs`]): each as (out, up,
//! forward), "out" away from the body's middle, so one direction serves
//! both sides. None of them raises a single straight arm forward and up.

use glam::{Quat, Vec3};

/// How many keypoints a pose has.
pub const KEYPOINTS: usize = 15;
pub const NOSE: usize = 0;
pub const LEFT_EAR: usize = 1;
pub const RIGHT_EAR: usize = 2;
pub const LEFT_SHOULDER: usize = 3;
pub const RIGHT_SHOULDER: usize = 4;
pub const LEFT_ELBOW: usize = 5;
pub const RIGHT_ELBOW: usize = 6;
pub const LEFT_WRIST: usize = 7;
pub const RIGHT_WRIST: usize = 8;
pub const LEFT_HIP: usize = 9;
pub const RIGHT_HIP: usize = 10;
pub const LEFT_KNEE: usize = 11;
pub const RIGHT_KNEE: usize = 12;
pub const LEFT_ANKLE: usize = 13;
pub const RIGHT_ANKLE: usize = 14;

/// A pose's keypoints.
pub type Pose = [Vec3; KEYPOINTS];

/// One limb: the upper and lower segment's directions, (out, up, forward).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limb {
    pub upper: Vec3,
    pub lower: Vec3,
}

const fn limb(u: [f32; 3], l: [f32; 3]) -> Limb {
    Limb {
        upper: Vec3::from_array(u),
        lower: Vec3::from_array(l),
    }
}

/// A pose as limb directions and the trunk's turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limbs {
    pub left_arm: Limb,
    pub right_arm: Limb,
    pub left_leg: Limb,
    pub right_leg: Limb,
    /// The trunk pitched forward (radians).
    pub lean: f32,
    /// The trunk bent toward screen right (radians).
    pub tilt: f32,
    /// The shoulders (and the arms) turned about the vertical, toward
    /// screen right's side coming forward (radians).
    pub twist: f32,
}

const ARM_HANG: Limb = limb([0.18, -1.0, 0.02], [0.12, -1.0, 0.12]);
const LEG_STAND: Limb = limb([0.02, -1.0, 0.0], [0.0, -1.0, 0.0]);

impl Default for Limbs {
    fn default() -> Self {
        Limbs {
            left_arm: ARM_HANG,
            right_arm: ARM_HANG,
            left_leg: LEG_STAND,
            right_leg: LEG_STAND,
            lean: 0.0,
            tilt: 0.0,
            twist: 0.0,
        }
    }
}

impl Limbs {
    /// Both arms the same.
    pub fn arms(self, a: Limb) -> Limbs {
        Limbs {
            left_arm: a,
            right_arm: a,
            ..self
        }
    }
    /// Both legs the same.
    pub fn legs(self, l: Limb) -> Limbs {
        Limbs {
            left_leg: l,
            right_leg: l,
            ..self
        }
    }
    /// Left and right swapped (reach-left from reach-right).
    pub fn mirrored(self) -> Limbs {
        Limbs {
            left_arm: self.right_arm,
            right_arm: self.left_arm,
            left_leg: self.right_leg,
            right_leg: self.left_leg,
            lean: self.lean,
            tilt: -self.tilt,
            twist: -self.twist,
        }
    }

    /// The keypoints (a typical adult's proportions, 1.75 m).
    pub fn pose(&self) -> Pose {
        let mut p = [Vec3::ZERO; KEYPOINTS];
        let hip = Vec3::new(0.0, 0.93, 0.0);
        let yaw = Quat::from_rotation_y(-self.twist);
        let trunk = yaw * Quat::from_rotation_x(self.lean) * Quat::from_rotation_z(-self.tilt);
        let sh = hip + trunk * Vec3::new(0.0, 0.5, 0.0);
        let hips_yaw = Quat::from_rotation_y(-self.twist * 0.3);
        for (side, s) in [(0usize, -1.0f32), (1, 1.0)] {
            let mir = |d: Vec3| Vec3::new(d.x * s, d.y, d.z).normalize_or(Vec3::NEG_Y);
            let (arm, leg) = if side == 0 {
                (self.left_arm, self.left_leg)
            } else {
                (self.right_arm, self.right_leg)
            };
            let shoulder = sh + trunk * Vec3::new(0.19 * s, 0.0, 0.0);
            let elbow = shoulder + yaw * mir(arm.upper) * 0.29;
            let wrist = elbow + yaw * mir(arm.lower) * 0.26;
            let h = hip + hips_yaw * Vec3::new(0.11 * s, 0.0, 0.0);
            let knee = h + mir(leg.upper) * 0.43;
            let ankle = knee + mir(leg.lower) * 0.42;
            p[LEFT_SHOULDER + side] = shoulder;
            p[LEFT_ELBOW + side] = elbow;
            p[LEFT_WRIST + side] = wrist;
            p[LEFT_HIP + side] = h;
            p[LEFT_KNEE + side] = knee;
            p[LEFT_ANKLE + side] = ankle;
            p[LEFT_EAR + side] = sh + trunk * Vec3::new(0.075 * s, 0.19, 0.0);
        }
        p[NOSE] = sh + trunk * Vec3::new(0.0, 0.17, 0.0);
        p
    }
}

/// Every named pose, for menus and the sketch kit's reference.
pub const NAMES: &[&str] = &[
    "stand",
    "arms-up",
    "cheer",
    "t-pose",
    "wings",
    "hips",
    "wave",
    "reach-left",
    "reach-right",
    "climb-hang",
    "climb-step",
    "squat",
    "jump",
    "throw",
    "throw-release",
    "guard",
    "punch-left",
    "punch-right",
    "kick",
    "run-a",
    "run-b",
    "dance-a",
    "dance-b",
    "dance-c",
    "lean-left",
    "lean-right",
    "balance",
    "push",
    "carry",
    "sit",
    "paint",
    "point-left",
    "point-right",
];

/// A named pose's limbs ([`NAMES`]; "-left"/"-right" variants mirror).
pub fn limbs(name: &str) -> Option<Limbs> {
    let d = Limbs::default();
    let n = name.trim().to_ascii_lowercase().replace('_', "-");
    Some(match n.as_str() {
        "stand" | "idle" | "rest" => d,
        "arms-up" | "v" => d.arms(limb([0.55, 1.0, 0.05], [0.45, 1.0, 0.05])),
        "cheer" | "hands-up" => d.arms(limb([1.0, 0.35, 0.1], [0.15, 1.0, 0.0])),
        "t-pose" | "tpose" => d.arms(limb([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])),
        "wings" | "flap" | "fly" => d.arms(limb([1.0, 0.18, -0.12], [1.0, -0.12, -0.1])),
        "hips" => d.arms(limb([0.7, -0.75, -0.05], [-0.75, -0.25, 0.05])),
        "wave" => Limbs {
            right_arm: limb([1.0, 0.2, 0.1], [0.15, 1.0, 0.1]),
            ..d
        },
        "reach-right" | "reach" => Limbs {
            right_arm: limb([0.35, 1.0, 0.15], [0.25, 1.0, 0.1]),
            left_arm: limb([0.6, -0.35, 0.35], [0.05, 1.0, 0.25]),
            left_leg: limb([0.2, -1.0, 0.15], [0.0, -1.0, -0.1]),
            right_leg: limb([0.3, -0.45, 0.5], [0.05, -1.0, -0.05]),
            lean: 0.08,
            tilt: -0.08,
            ..d
        },
        "reach-left" => limbs("reach-right")?.mirrored(),
        "climb-hang" => d
            .arms(limb([0.3, 1.0, 0.12], [0.15, 1.0, 0.15]))
            .legs(limb([0.35, -0.6, 0.45], [0.05, -1.0, -0.3])),
        "climb-step" => Limbs {
            left_leg: limb([0.25, -0.2, 0.7], [0.05, -1.0, -0.15]),
            lean: 0.12,
            ..d.arms(limb([0.4, 1.0, 0.15], [0.1, 1.0, 0.2]))
        },
        "squat" => Limbs {
            lean: 0.35,
            ..d.arms(limb([0.15, 0.0, 1.0], [0.0, 0.05, 1.0]))
                .legs(limb([0.3, -0.35, 1.0], [0.05, -1.0, -0.35]))
        },
        "jump" => d
            .arms(limb([0.6, 1.0, 0.1], [0.4, 1.0, 0.0]))
            .legs(limb([0.12, -0.7, 0.5], [0.0, -1.0, -0.45])),
        "throw" | "throw-windup" => Limbs {
            right_arm: limb([1.0, 0.25, -0.5], [0.1, 1.0, -0.4]),
            left_arm: limb([0.5, 0.05, 0.8], [0.4, 0.0, 1.0]),
            left_leg: limb([0.1, -1.0, 0.45], [0.0, -1.0, 0.1]),
            right_leg: limb([0.1, -1.0, -0.3], [0.0, -1.0, -0.2]),
            twist: -0.45,
            ..d
        },
        "throw-release" => Limbs {
            right_arm: limb([0.1, -0.2, 1.0], [0.0, -0.6, 1.0]),
            left_arm: limb([0.4, -1.0, -0.4], [0.2, -1.0, -0.2]),
            left_leg: limb([0.1, -1.0, 0.45], [0.0, -1.0, 0.1]),
            right_leg: limb([0.1, -1.0, -0.4], [0.0, -0.8, -0.6]),
            twist: 0.4,
            lean: 0.2,
            ..d
        },
        "guard" | "box" => d
            .arms(limb([0.3, -0.9, 0.45], [-0.25, 0.9, 0.5]))
            .legs(limb([0.12, -1.0, 0.05], [0.0, -1.0, 0.0])),
        "punch-right" | "punch" => Limbs {
            right_arm: limb([0.05, 0.0, 1.0], [0.0, 0.0, 1.0]),
            twist: 0.3,
            ..limbs("guard")?
        },
        "punch-left" => limbs("punch-right")?.mirrored(),
        "kick" | "kick-right" => Limbs {
            right_leg: limb([0.05, -0.2, 1.0], [0.0, -0.3, 1.0]),
            lean: -0.1,
            ..d.arms(limb([0.9, -0.3, 0.0], [0.8, 0.1, 0.0]))
        },
        "kick-left" => limbs("kick")?.mirrored(),
        "run-a" | "run" => Limbs {
            left_arm: limb([0.1, -0.6, 0.8], [0.0, 0.7, 0.7]),
            right_arm: limb([0.1, -0.8, -0.6], [0.0, -0.2, 1.0]),
            left_leg: limb([0.0, -1.0, -0.35], [0.0, -0.7, -0.7]),
            right_leg: limb([0.0, -0.6, 0.8], [0.0, -1.0, 0.0]),
            lean: 0.15,
            ..d
        },
        "run-b" => limbs("run-a")?.mirrored(),
        "dance-a" | "dance" => Limbs {
            left_arm: limb([0.8, 0.6, 0.2], [0.2, 1.0, 0.0]),
            right_arm: limb([0.5, -0.8, 0.3], [-0.4, 0.3, 1.0]),
            right_leg: limb([0.25, -1.0, 0.1], [0.1, -1.0, 0.0]),
            tilt: 0.14,
            ..d
        },
        "dance-b" | "groove" => Limbs {
            tilt: -0.08,
            ..d.arms(limb([0.6, -0.6, 0.4], [-0.4, 0.5, 0.8]))
                .legs(limb([0.15, -1.0, 0.25], [0.0, -1.0, -0.2]))
        },
        "dance-c" => Limbs {
            left_arm: limb([1.0, 0.5, 0.0], [1.0, 0.7, 0.0]),
            right_arm: limb([1.0, -0.5, 0.0], [1.0, -0.7, 0.0]),
            right_leg: limb([0.35, -1.0, 0.0], [0.15, -1.0, 0.0]),
            tilt: -0.12,
            ..d
        },
        "lean-left" => Limbs {
            tilt: -0.28,
            left_arm: limb([0.5, -1.0, 0.0], [0.4, -1.0, 0.1]),
            right_arm: limb([0.9, 0.1, 0.0], [0.9, 0.2, 0.0]),
            ..d
        },
        "lean-right" => limbs("lean-left")?.mirrored(),
        "balance" => Limbs {
            right_leg: limb([0.3, -0.4, -0.6], [0.1, -0.2, -1.0]),
            lean: 0.15,
            ..d.arms(limb([1.0, 0.05, 0.0], [1.0, 0.1, 0.0]))
        },
        "push" => Limbs {
            lean: 0.25,
            left_leg: limb([0.05, -1.0, 0.4], [0.0, -1.0, 0.1]),
            right_leg: limb([0.05, -1.0, -0.45], [0.0, -1.0, -0.4]),
            ..d.arms(limb([0.25, -0.1, 1.0], [0.05, 0.15, 1.0]))
        },
        "carry" => d.arms(limb([0.2, -0.8, 0.5], [0.1, 0.3, 1.0])),
        "sit" => d
            .legs(limb([0.1, 0.0, 1.0], [0.0, -1.0, 0.0]))
            .arms(limb([0.2, -1.0, 0.3], [0.05, -0.3, 1.0])),
        "paint" | "spray" => Limbs {
            right_arm: limb([0.2, -0.05, 1.0], [0.0, 0.1, 1.0]),
            left_arm: limb([0.5, -0.9, 0.2], [0.2, -0.4, 1.0]),
            twist: 0.2,
            ..d
        },
        "point-right" | "point" => Limbs {
            right_arm: limb([1.0, 0.05, 0.4], [1.0, 0.05, 0.4]),
            left_arm: limb([0.6, -0.75, -0.05], [-0.7, -0.3, 0.05]),
            ..d
        },
        "point-left" => limbs("point-right")?.mirrored(),
        _ => return None,
    })
}

/// A named pose's keypoints (None: no such pose).
pub fn named(name: &str) -> Option<Pose> {
    limbs(name).map(|l| l.pose())
}

/// Between two poses (0: `a`, 1: `b`): a simple in-between for clips.
pub fn blend(a: &Pose, b: &Pose, t: f32) -> Pose {
    let mut p = *a;
    for (o, q) in p.iter_mut().zip(b) {
        *o = o.lerp(*q, t);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_name_is_a_pose_with_whole_bones() {
        for n in NAMES {
            let p = named(n).unwrap_or_else(|| panic!("{n}"));
            assert!(
                (p[LEFT_SHOULDER].distance(p[LEFT_ELBOW]) - 0.29).abs() < 1e-4,
                "{n}"
            );
            assert!(
                (p[RIGHT_KNEE].distance(p[RIGHT_ANKLE]) - 0.42).abs() < 1e-4,
                "{n}"
            );
            assert!(p.iter().all(|v| v.is_finite()), "{n}");
        }
        assert!(named("nope").is_none());
    }

    #[test]
    fn left_mirrors_right() {
        let (l, r) = (named("reach-left").unwrap(), named("reach-right").unwrap());
        assert!(l[LEFT_WRIST].y > 1.8 && r[RIGHT_WRIST].y > 1.8);
        assert!((l[LEFT_WRIST].x + r[RIGHT_WRIST].x).abs() < 1e-4);
    }
}
