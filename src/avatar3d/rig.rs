//! Image-plane retargeting: the tracked 2D skeleton drives the model's
//! bones.
//!
//! Every tracked joint lands exactly where the tracker put it (world
//! pixels), so hands, feet and head line up with the games' hit zones as
//! with the 2D avatars. The model is scaled so its torso matches the
//! player's; limbs point from joint to joint, their depth (toward the
//! camera for arms and thighs, back for shins) from how short they look
//! against their length; the trunk turns with the shoulders and hips;
//! fingers, toes and the jaw follow their parents' rest pose. The joints
//! come from the tracker smoothed and predicted, so the avatar adds no
//! latency.
//!
//! Output: one matrix per joint, world (pixel) space from model space
//! (`global * inverse_bind`), for the skinning shader. Depth is in pixels;
//! the shader squashes it into the player's avatar layer.

use bevy::prelude::*;

use super::asset::Skeleton;
use crate::pose::{TrackedPlayer, landmark as lm};

/// The eyes (MediaPipe numbering; MoveNet's eyes map to them).
/// The biggest torso drawn (shoulders to hips, world units; the screen is
/// 1080 tall): a whole body then still fits the screen.
const MAX_TORSO: f32 = 360.0;
const LEFT_EYE: usize = 2;
const RIGHT_EYE: usize = 5;

/// The joints the retargeting drives, looked up once per skeleton.
pub struct Rig {
    pelvis: usize,
    spine: Vec<usize>,
    neck: usize,
    head: usize,
    /// Per model side (0: the model's +x side, 1: its -x side):
    /// clavicle, upper arm, forearm, hand, thigh, calf, foot.
    arm: [[usize; 4]; 2],
    leg: [[usize; 3]; 2],
    /// Rest values: the torso (hip centre to shoulder centre, model
    /// units), the hip centre, the eyes' centre.
    torso: f32,
    hip_centre: Vec3,
    eyes: Vec3,
    /// Rest bone lengths (model units): upper arm, forearm, thigh, shin.
    lengths: [[f32; 4]; 2],
    /// Rest rotations (model space) of every joint.
    rest_rot: Vec<Quat>,
    /// Joints with parents before children.
    order: Vec<usize>,
}

/// What the retargeting carries between frames (per player).
#[derive(Default, Clone, Copy)]
pub struct RigState {
    yaw: f32,
    /// Frames where a tracked joint was out of reach and left out (logged
    /// by the caller), and which kinds last time (1 arm, 2 leg, 4 face,
    /// 8 hips).
    pub held_in: u32,
    pub held_kinds: u8,
    /// The torso's last believable length and the hips' offsets from the
    /// shoulders' centre then; how long a jump in it has lasted.
    torso: f32,
    hip_off: [Vec2; 2],
    odd_for: f32,
}

/// The torso growing this many times in one frame is the hips jumping
/// (people don't); a change that lasts HIP_SETTLE (s) is believed.
const HIP_JUMP: f32 = 1.6;
const HIP_SETTLE: f32 = 0.6;

/// A bone stretches to at most this many times its rest length; a joint
/// further away is held at that reach. (Real bodies differ from the model
/// a lot, children's especially; a point on someone else is far further.)
const MAX_STRETCH: f32 = 2.0;

/// Desktop test of a tracker glitch (`DAD_GLITCH=wrist|eyes`): player 1's
/// right wrist, or eyes, put on "someone else" across the room;
/// `DAD_NO_REACH` draws it without the reach limit (as it was).
fn glitch() -> (Option<&'static str>, bool) {
    static G: std::sync::OnceLock<(Option<&'static str>, bool)> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        let kind = std::env::var("DAD_GLITCH")
            .ok()
            .map(|s| &*Box::leak(s.into_boxed_str()));
        (kind, std::env::var("DAD_NO_REACH").is_ok())
    })
}

fn find(s: &Skeleton, names: &[&str]) -> usize {
    names
        .iter()
        .find_map(|n| s.find(n))
        .unwrap_or_else(|| panic!("avatar skeleton: no {names:?}"))
}

impl Rig {
    pub fn new(s: &Skeleton, eyes: Vec3) -> Rig {
        // Which of the model's sides is +x (a character facing +z has its
        // left at +x; check rather than assume).
        let (a, b) = if s.rest_pos(find(s, &["upperarm_l"])).x >= 0.0 {
            ("l", "r")
        } else {
            ("r", "l")
        };
        let arm = [a, b].map(|x| {
            [
                format!("clavicle_{x}"),
                format!("upperarm_{x}"),
                format!("lowerarm_{x}"),
                format!("hand_{x}"),
            ]
            .map(|n| find(s, &[&n]))
        });
        let leg = [a, b].map(|x| {
            [
                format!("thigh_{x}"),
                format!("calf_{x}"),
                format!("foot_{x}"),
            ]
            .map(|n| find(s, &[&n]))
        });
        let p = |i: usize| s.rest_pos(i);
        let shoulders = (p(arm[0][1]) + p(arm[1][1])) * 0.5;
        let hips = (p(leg[0][0]) + p(leg[1][0])) * 0.5;
        let lengths = [0, 1].map(|k| {
            [
                p(arm[k][1]).distance(p(arm[k][2])),
                p(arm[k][2]).distance(p(arm[k][3])),
                p(leg[k][0]).distance(p(leg[k][1])),
                p(leg[k][1]).distance(p(leg[k][2])),
            ]
        });
        let spine: Vec<usize> = ["spine_01", "spine_02", "spine_03"]
            .iter()
            .filter_map(|n| s.find(n))
            .collect();
        // Parents before children.
        let mut order = Vec::with_capacity(s.joints.len());
        let mut placed = vec![false; s.joints.len()];
        while order.len() < s.joints.len() {
            for (i, j) in s.joints.iter().enumerate() {
                if !placed[i] && j.parent.is_none_or(|p| placed[p]) {
                    placed[i] = true;
                    order.push(i);
                }
            }
        }
        Rig {
            pelvis: find(s, &["pelvis"]),
            spine,
            neck: find(s, &["neck_01"]),
            head: find(s, &["Head"]),
            arm,
            leg,
            torso: shoulders.distance(hips).max(0.1),
            hip_centre: hips,
            eyes,
            lengths,
            rest_rot: s
                .rest_global
                .iter()
                .map(|m| m.to_scale_rotation_translation().1)
                .collect(),
            order,
        }
    }

    /// The joint matrices for a tracked player; None while the core joints
    /// (shoulders and hips) are not seen. `head_scale` grows the head (for
    /// stylised looks); `back` shows the player from behind (the avatar
    /// turned around, its left and right swapped to match).
    pub fn pose(
        &self,
        s: &Skeleton,
        p: &TrackedPlayer,
        state: &mut RigState,
        dt: f32,
        back: bool,
        out: &mut [Mat4],
    ) -> Option<f32> {
        // Someone very close to the camera (a child walking up to the
        // screen) is drawn no bigger than MAX_TORSO allows: the pose is
        // shrunk about the middle of their torso. Unbounded, their head and
        // hair grew to cover the whole screen (the 2D avatars cap it too).
        let (glitch, no_reach) = glitch();
        let tracked = |i: usize| {
            let off = match glitch {
                Some("wrist") if i == lm::RIGHT_WRIST => Vec2::new(-1100.0, 150.0),
                Some("eyes") if i == LEFT_EYE || i == RIGHT_EYE || i == lm::NOSE => {
                    Vec2::new(700.0, 250.0)
                }
                Some("hips")
                    if [
                        lm::LEFT_HIP,
                        lm::RIGHT_HIP,
                        lm::LEFT_KNEE,
                        lm::RIGHT_KNEE,
                        lm::LEFT_ANKLE,
                        lm::RIGHT_ANKLE,
                    ]
                    .contains(&i) =>
                {
                    Vec2::new(250.0, -900.0)
                }
                _ => Vec2::ZERO,
            };
            p.joint(i).map(|v| v + off)
        };
        let mut held_in = 0u8;
        // The hips jumping away from the shoulders in a frame (the tracker
        // put them on someone else, e.g. a parent behind): the torso
        // measured several times too long and the whole avatar was drawn
        // that much bigger; from behind (Slash), a wall of hair over the
        // screen. Such hips are held where they were, relative to the
        // shoulders, until the new length lasts HIP_SETTLE.
        let (ls, rs) = (tracked(lm::LEFT_SHOULDER)?, tracked(lm::RIGHT_SHOULDER)?);
        let sh_raw = (ls + rs) * 0.5;
        let (mut lh, mut rh) = (tracked(lm::LEFT_HIP)?, tracked(lm::RIGHT_HIP)?);
        let measured = sh_raw.distance((lh + rh) * 0.5);
        let jumped = !no_reach
            && state.torso > 0.0
            && measured > state.torso * HIP_JUMP
            && state.odd_for < HIP_SETTLE;
        if jumped {
            state.odd_for += dt;
            (lh, rh) = (sh_raw + state.hip_off[0], sh_raw + state.hip_off[1]);
            held_in |= 8;
        } else {
            state.odd_for = 0.0;
            state.torso = measured;
            state.hip_off = [lh - sh_raw, rh - sh_raw];
        }
        let raw = |i: usize| match i {
            _ if i == lm::LEFT_HIP => Some(lh),
            _ if i == lm::RIGHT_HIP => Some(rh),
            _ => tracked(i),
        };
        let (mid, size) = ((ls + rs + lh + rh) * 0.25, sh_raw.distance((lh + rh) * 0.5));
        let shrink = if size > MAX_TORSO && !no_reach {
            MAX_TORSO / size
        } else {
            1.0
        };
        let j = |i: usize| raw(i).map(|v| mid + (v - mid) * shrink);
        let (ls, rs, lh, rh) = (
            j(lm::LEFT_SHOULDER)?,
            j(lm::RIGHT_SHOULDER)?,
            j(lm::LEFT_HIP)?,
            j(lm::RIGHT_HIP)?,
        );
        let (sh_c, hip_c) = ((ls + rs) * 0.5, (lh + rh) * 0.5);
        let torso_px = sh_c.distance(hip_c).max(20.0);
        let scale = torso_px / self.torso;
        let up = (sh_c - hip_c).normalize_or(Vec2::Y);
        let right = Vec2::new(up.y, -up.x);
        let mut basis = Mat3::from_cols(
            right.extend(0.0),
            up.extend(0.0),
            right.extend(0.0).cross(up.extend(0.0)),
        );
        if back {
            // Seen from behind: the body turned half round (+z away).
            basis = basis * Mat3::from_rotation_y(std::f32::consts::PI);
        }
        let torso_rot = Quat::from_mat3(&basis);
        // Model side k drives from the tracked limb on its screen side
        // (front: the model's +x side on screen +x; back: swapped).
        let side_x = |k: usize| if (k == 0) != back { 1.0 } else { -1.0 };
        let pick = |a: Option<Vec2>, b: Option<Vec2>, k: usize| -> Option<Vec2> {
            match (a, b) {
                (Some(a), Some(b)) => Some(if (a.x - b.x) * side_x(k) >= 0.0 { a } else { b }),
                _ => None,
            }
        };
        let mut global: Vec<Option<Mat4>> = vec![None; s.joints.len()];
        let place = |pos: Vec3, rot: Quat, i: usize| {
            Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot * self.rest_rot[i], pos)
        };
        let at_rest =
            |i: usize, hip3: Vec3| hip3 + torso_rot * ((s.rest_pos(i) - self.hip_centre) * scale);
        let hip3 = hip_c.extend(0.0);

        // The trunk turns with the torso.
        global[self.pelvis] = Some(place(at_rest(self.pelvis, hip3), torso_rot, self.pelvis));
        for &b in &self.spine {
            global[b] = Some(place(at_rest(b, hip3), torso_rot, b));
        }
        // Limbs: joints where they were tracked, depth from foreshortening.
        let arm_idx = [
            (lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER),
            (lm::LEFT_ELBOW, lm::RIGHT_ELBOW),
            (lm::LEFT_WRIST, lm::RIGHT_WRIST),
        ];
        let leg_idx = [
            (lm::LEFT_HIP, lm::RIGHT_HIP),
            (lm::LEFT_KNEE, lm::RIGHT_KNEE),
            (lm::LEFT_ANKLE, lm::RIGHT_ANKLE),
        ];
        let aim = |from: Vec3, to: Vec3, i: usize, child: usize| {
            let rest_dir =
                torso_rot * (s.rest_pos(child) - s.rest_pos(i)).normalize_or(Vec3::NEG_Y);
            Quat::from_rotation_arc(rest_dir, (to - from).normalize_or(rest_dir)) * torso_rot
        };
        let depth = |a: Vec2, b: Vec2, len: f32, sign: f32| {
            ((len * scale).powi(2) - a.distance_squared(b))
                .max(0.0)
                .sqrt()
                * sign
        };
        // A joint only where its bone can reach from its parent. With
        // several people in view, the tracker can put one point (a wrist, an
        // eye) on someone else for a moment; the skin between the bones
        // then stretched into a sheet across the screen. Out of reach, the
        // point is left out (that limb, or the head, rests as untracked).
        let mut reach = |from: Vec2, to: Vec2, len: f32, kind: u8| {
            let ok = no_reach || to.distance(from) <= len * scale * MAX_STRETCH;
            if !ok {
                held_in |= kind;
            }
            ok.then_some(to)
        };
        for k in 0..2 {
            let [clav, upper, fore, hand] = self.arm[k];
            let tracked: Vec<Option<Vec2>> =
                arm_idx.iter().map(|&(a, b)| pick(j(a), j(b), k)).collect();
            let clav_pos = at_rest(clav, hip3);
            if let Some(sh) = tracked[0] {
                // Arms a little in front of the trunk (3 cm).
                let sh3 = sh.extend(0.03 * scale);
                global[clav] = Some(place(clav_pos, aim(clav_pos, sh3, clav, upper), clav));
                if let Some(el) = tracked[1].and_then(|el| reach(sh, el, self.lengths[k][0], 1)) {
                    let el3 = el.extend(sh3.z + depth(sh, el, self.lengths[k][0], 1.0));
                    global[upper] = Some(place(sh3, aim(sh3, el3, upper, fore), upper));
                    if let Some(wr) = tracked[2].and_then(|wr| reach(el, wr, self.lengths[k][1], 1))
                    {
                        let wr3 = wr.extend(el3.z + depth(el, wr, self.lengths[k][1], 1.0));
                        let rot = aim(el3, wr3, fore, hand);
                        global[fore] = Some(place(el3, rot, fore));
                        global[hand] = Some(place(wr3, rot, hand));
                    }
                }
            }
            let [thigh, calf, foot] = self.leg[k];
            let tracked: Vec<Option<Vec2>> =
                leg_idx.iter().map(|&(a, b)| pick(j(a), j(b), k)).collect();
            if let Some(hp) = tracked[0] {
                let hp3 = hp.extend(0.0);
                if let Some(kn) = tracked[1].and_then(|kn| reach(hp, kn, self.lengths[k][2], 2)) {
                    let kn3 = kn.extend(depth(hp, kn, self.lengths[k][2], 1.0) * 0.5);
                    global[thigh] = Some(place(hp3, aim(hp3, kn3, thigh, calf), thigh));
                    if let Some(an) = tracked[2].and_then(|an| reach(kn, an, self.lengths[k][3], 2))
                    {
                        let an3 = an.extend(kn3.z - depth(kn, an, self.lengths[k][3], 1.0) * 0.5);
                        global[calf] = Some(place(kn3, aim(kn3, an3, calf, foot), calf));
                        global[foot] = Some(place(an3, torso_rot, foot));
                    }
                }
            }
        }
        // Head: the eyes where they were tracked (or above the nose), rolled
        // with them, turned by where the nose sits between them.
        // (Only a face within the neck's reach of the hips: 1.5x the rest
        // distance to the eyes.)
        let face_reach = (self.eyes - self.hip_centre).truncate().length() * 1.5 / MAX_STRETCH;
        let mut face = |i: usize| j(i).and_then(|v| reach(hip_c, v, face_reach, 4));
        let (left_eye, right_eye) = (face(LEFT_EYE), face(RIGHT_EYE));
        let eyes2 = left_eye
            .zip(right_eye)
            .filter(|(a, b)| a.distance(*b) > 2.0);
        let nose = face(lm::NOSE);
        let head_up = eyes2.map_or(up, |(a, b)| {
            let across = if a.x <= b.x { b - a } else { a - b };
            Vec2::new(-across.y, across.x).normalize_or(up)
        });
        let yaw_now = match (eyes2, nose) {
            (Some((a, b)), Some(nose)) => {
                let off = (nose - (a + b) * 0.5).dot(Vec2::new(head_up.y, -head_up.x));
                (off / a.distance(b).max(1.0) * 1.6).clamp(-0.9, 0.9)
            }
            _ => 0.0,
        };
        state.yaw += (yaw_now - state.yaw) * (dt * 12.0).min(1.0);
        let yaw = if back { -state.yaw } else { state.yaw };
        let head_basis = Mat3::from_cols(
            Vec3::new(head_up.y, -head_up.x, 0.0),
            head_up.extend(0.0),
            Vec3::Z,
        );
        let mut head_rot = Quat::from_mat3(&head_basis) * Quat::from_rotation_y(yaw);
        if back {
            head_rot *= Quat::from_rotation_y(std::f32::consts::PI);
        }
        let eye_target = match (eyes2, nose) {
            (Some((a, b)), _) => Some((a + b) * 0.5),
            (None, Some(nose)) => Some(nose + head_up * torso_px * 0.06),
            _ => None,
        };
        let head_pos = match eye_target {
            Some(e) => e.extend(0.0) - head_rot * ((self.eyes - s.rest_pos(self.head)) * scale),
            None => at_rest(self.head, hip3),
        };
        let neck_pos = at_rest(self.neck, hip3);
        global[self.neck] = Some(place(
            neck_pos,
            aim(neck_pos, head_pos, self.neck, self.head),
            self.neck,
        ));
        global[self.head] = Some(Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            head_rot * self.rest_rot[self.head],
            head_pos,
        ));

        // Everything else follows its parent at rest.
        for &i in &self.order {
            let m = match global[i] {
                Some(m) => m,
                None => match s.joints[i].parent.and_then(|p| global[p]) {
                    Some(parent) => parent * s.joints[i].rest.compute_matrix(),
                    // The root (above the pelvis): with the trunk.
                    None => place(at_rest(i, hip3), torso_rot, i),
                },
            };
            global[i] = Some(m);
            out[i] = m * s.joints[i].inverse_bind;
        }
        if held_in != 0 {
            state.held_kinds = held_in;
            state.held_in += 1;
        }
        Some(scale)
    }
}

/// Left / right (pose/symmetry.rs has the tracker's stages): a player and
/// their mirror image (x flipped, left and right swapped) give mirror-image
/// avatars: each of the model's arms follows the tracked arm on its screen
/// side, a raised left hand lands where it was tracked as a right one does.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::sim::skeleton_reaching;

    fn twin(i: usize) -> usize {
        match i {
            0 => 0,
            1..=3 => i + 3,
            4..=6 => i - 3,
            _ if i % 2 == 1 => i + 1,
            _ => i - 1,
        }
    }

    fn joint_positions(rig: &Rig, s: &Skeleton, p: &TrackedPlayer) -> Vec<Vec3> {
        let mut out = vec![Mat4::IDENTITY; s.joints.len()];
        let mut state = RigState::default();
        rig.pose(s, p, &mut state, 1.0 / 30.0, false, &mut out)
            .expect("posed");
        // global = out * bind.
        out.iter()
            .zip(&s.joints)
            .map(|(m, j)| (*m * j.inverse_bind.inverse()).w_axis.truncate())
            .collect()
    }

    #[test]
    fn mirrored_players_drive_mirrored_avatars() {
        let (s, verts) =
            super::super::asset::read(include_bytes!("../../bundled/avatar/male.dxav"));
        let rig = Rig::new(&s, verts.centre_of(8).unwrap_or(Vec3::new(0.0, 1.65, 0.08)));
        // Each joint's mirror twin by name (_l <-> _r).
        let names: Vec<&str> = s.joints.iter().map(|j| j.name.as_str()).collect();
        let twin_joint = |i: usize| {
            let n = names[i];
            let other = if let Some(b) = n.strip_suffix("_l") {
                format!("{b}_r")
            } else if let Some(b) = n.strip_suffix("_r") {
                format!("{b}_l")
            } else {
                n.to_string()
            };
            s.find(&other).unwrap_or(i)
        };
        for x in [-500.0f32, 0.0, 400.0] {
            // The left hand up and out, the right one resting.
            let j = skeleton_reaching(
                x,
                1.0,
                false,
                [Vec2::new(x - 230.0, 330.0), Vec2::new(x + 95.0, -60.0)],
            );
            let m: [Vec2; crate::pose::LANDMARK_COUNT] =
                std::array::from_fn(|i| Vec2::new(-j[twin(i)].x, j[twin(i)].y));
            let (a, b) = (
                joint_positions(&rig, &s, &TrackedPlayer::posed(j)),
                joint_positions(&rig, &s, &TrackedPlayer::posed(m)),
            );
            for k in 0..2 {
                for &i in rig.arm[k].iter().chain(&rig.leg[k]) {
                    let (pa, pb) = (a[i], b[twin_joint(i)]);
                    assert!(
                        pa.distance(Vec3::new(-pb.x, pb.y, pb.z)) < 0.05,
                        "at {x}: {} {pa} vs mirrored {pb}",
                        names[i]
                    );
                }
            }
            // The tracked hands: where the avatar's hands are, either side.
            let hand = |p: &Vec<Vec3>, k: usize| p[rig.arm[k][3]].truncate();
            let (l, r) = (j[lm::LEFT_WRIST], m[lm::RIGHT_WRIST]);
            // Model side 1 is its -x side: screen left from the front.
            let (ea, eb) = (hand(&a, 1).distance(l), hand(&b, 0).distance(r));
            assert!(
                ea < 0.5 && (ea - eb).abs() < 0.05,
                "at {x}: left hand {ea} px off, mirrored right {eb}"
            );
        }
    }
}
