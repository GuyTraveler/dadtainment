//! Pinned limbs and the body's shape (op::AVATAR3D_LIMB, op::AVATAR3D_BODY):
//! a hand or foot held to a point in the world (a climbing hold, a handle,
//! a seat's side) and the body bent to suit: what climbing, holding and
//! pressing look like.
//!
//! The tracked body still drives everything a game doesn't pin; a pinned
//! limb is solved onto its point with a two-bone reach whose middle joint
//! bends the way a person's does (elbows down and out, away from the
//! surface; knees out and a little forward), the shoulder rising and coming
//! forward on a long reach, the hand turned to the surface and curled round
//! the hold. A new point is reached in an arc (lift off the surface, travel,
//! place) over the game's blend time, never a straight lerp. The body can
//! bend forward at the hips (lean) and move its hips (into a wall, over the
//! foot that just stepped). Everything is analytic and per frame: a few
//! dozen vector operations per avatar.

use bevy::prelude::*;
use dadtainment_sdk::protocol::op;

use crate::scene3d::avatar::{
    KP, L_AN, L_EAR, L_EL, L_HIP, L_KN, L_SH, L_WR, NOSE, R_AN, R_EAR, R_EL, R_HIP, R_KN, R_SH,
    R_WR, head_centre,
};

/// The tightest a pinned arm's elbow folds (radians between the upper
/// arm and the forearm).
pub const MIN_ELBOW: f32 = 0.45;

/// A game's pin for one limb (world space).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pin {
    pub target: Vec3,
    pub normal: Vec3,
    pub weight: f32,
    pub grip: u8,
    pub blend: f32,
}

/// One limb's live state: the pin, the move to it, how firmly it holds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limb {
    pub pin: Option<Pin>,
    /// The drawn weight (eases to the pin's).
    pub weight: f32,
    /// The arc: from, to (world), the surface normal, time in, duration.
    from: Vec3,
    to: Vec3,
    normal: Vec3,
    t: f32,
    dur: f32,
    /// Where the effector is (world): the arc's point, or the free limb's.
    pub at: Vec3,
    /// The hand's curl (0 open .. 1 round a hold).
    pub curl: f32,
    pub pinch: bool,
    started: bool,
}

/// The arc's lift off the surface for a move of `dist` metres.
pub fn arc_lift(dist: f32) -> f32 {
    (dist * 0.22).clamp(0.02, 0.12)
}

/// Ease in and out (a reach starts and lands gently).
fn ease(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

impl Limb {
    /// Seconds since this limb's last move began.
    pub fn since(&self) -> f32 {
        self.t
    }

    /// The game's pin (None: let go).
    pub fn set(&mut self, pin: Option<Pin>) {
        match (self.pin, pin) {
            (_, Some(p)) => {
                let moved = self
                    .pin
                    .map_or(true, |old| old.target.distance(p.target) > 0.02);
                if moved {
                    // A new place: an arc from wherever the limb is now.
                    self.from = self.at;
                    self.to = p.target;
                    self.normal = p.normal.normalize_or_zero();
                    self.t = 0.0;
                    self.dur = if self.started { p.blend } else { 0.0 };
                }
                self.pin = Some(p);
            }
            (_, None) => self.pin = None,
        }
    }

    /// One frame: `free` is where the player's own limb is (world). Returns
    /// the point to solve to and its weight, or None when it isn't pinned.
    pub fn step(&mut self, dt: f32, free: Vec3) -> Option<(Vec3, Vec3, f32)> {
        if !self.started {
            self.at = free;
            self.from = free;
            self.started = true;
        }
        let want = self.pin.map_or(0.0, |p| p.weight);
        let k = 1.0 - (-dt / 0.1).exp();
        self.weight += (want - self.weight) * k;
        let grip = self
            .pin
            .map_or(0.0, |p| if p.grip == op::GRIP_OPEN { 0.0 } else { 1.0 });
        self.pinch = self.pin.is_some_and(|p| p.grip == op::GRIP_PINCH);
        let Some(_) = self.pin.filter(|_| self.weight > 1e-3) else {
            self.at = free;
            self.curl += (0.0 - self.curl) * k;
            return None;
        };
        // A move just let go of a free limb starts from the free limb.
        if self.weight < 0.05 && self.t == 0.0 {
            self.from = free;
        }
        self.t += dt;
        let u = if self.dur > 1e-3 {
            (self.t / self.dur).min(1.0)
        } else {
            1.0
        };
        let e = ease(u);
        let d = self.from.distance(self.to);
        let lift = arc_lift(d) * (std::f32::consts::PI * u).sin();
        self.at = self.from.lerp(self.to, e) + self.normal * lift;
        // The hand closes as it arrives.
        let closing = ((u - 0.6) / 0.4).clamp(0.0, 1.0);
        let target_curl = grip * closing;
        self.curl += (target_curl - self.curl) * (1.0 - (-dt / 0.08).exp());
        Some((self.at, self.normal, self.weight))
    }
}

/// The body's shape from the game: lean and hips, eased.
#[derive(Clone, Copy, Debug, Default)]
pub struct Body {
    pub goal_lean: f32,
    pub goal_hips: Vec3,
    pub shift: f32,
    pub blend: f32,
    pub lean: f32,
    pub hips: Vec3,
    /// The hips' own shift over the last foot to move (model x).
    pub over: f32,
}

impl Body {
    pub fn step(&mut self, dt: f32) {
        let k = if self.blend > 1e-3 {
            1.0 - (-dt / (self.blend * 0.4)).exp()
        } else {
            1.0
        };
        self.lean += (self.goal_lean - self.lean) * k;
        self.hips += (self.goal_hips - self.hips) * k;
    }
    pub fn active(&self) -> bool {
        self.lean.abs() > 1e-4 || self.hips.length_squared() > 1e-8 || self.over.abs() > 1e-4
    }
}

/// The two-bone reach (avatar2::two_bone's): from `a` toward `target`, the
/// middle joint bent toward `pole`; the end on the target or as near as the
/// bones reach.
pub fn two_bone(a: Vec3, target: Vec3, l1: f32, l2: f32, pole: Vec3) -> (Vec3, Vec3) {
    let to = target - a;
    let dir = to.normalize_or(Vec3::NEG_Y);
    let d = to.length().clamp((l1 - l2).abs() + 1e-3, l1 + l2 - 1e-4);
    let along = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d);
    let up = (l1 * l1 - along * along).max(0.0).sqrt();
    let bend = (pole - dir * pole.dot(dir)).normalize_or(Vec3::X);
    let mid = a + dir * along + bend * up;
    (mid, a + dir * d)
}

/// What the solve did to each hand, for its joints: the palm's normal to
/// face (model space; zero: the forearm's own) and the curl.
#[derive(Clone, Copy, Debug, Default)]
pub struct HandShape {
    pub press: Vec3,
    pub curl: f32,
    pub pinch: bool,
}

/// Model-space pins: (target, normal, weight) per limb (LIMB_* order).
pub type Pins = [Option<(Vec3, Vec3, f32)>; 4];

/// Bends the body and solves the pinned limbs onto their points (model
/// space: metres, feet near y = 0, the figure's front toward z·facing).
/// `rest` gives the bone lengths.
pub fn solve(kp: &mut [Vec3; KP], rest: &[Vec3; KP], pins: &Pins, body: &Body, facing: f32) {
    let front = Vec3::new(0.0, 0.0, facing);
    // The body: the hips moved, then the upper body bent at them.
    if body.active() {
        let shift = Vec3::new(body.hips.x + body.over, body.hips.y, body.hips.z * facing);
        for p in kp.iter_mut() {
            *p += shift;
        }
        let hc = (kp[L_HIP] + kp[R_HIP]) * 0.5;
        let side = (kp[R_HIP] - kp[L_HIP]).normalize_or(Vec3::X);
        // (The hips' side is +x in the pose: up turns toward z·facing.)
        let q = Quat::from_axis_angle(side, body.lean * facing);
        for i in [NOSE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR] {
            kp[i] = hc + q * (kp[i] - hc);
        }
    }
    // The arms: the shoulder rises and comes forward on a long reach; the
    // elbow bends down and out, away from the surface.
    for (k, sh, el, wr, s) in [
        (0usize, L_SH, L_EL, L_WR, -1.0f32),
        (1, R_SH, R_EL, R_WR, 1.0),
    ] {
        let Some((target, normal, w)) = pins[k] else {
            continue;
        };
        let (l1, l2) = (rest[sh].distance(rest[el]), rest[el].distance(rest[wr]));
        let palm = l2 * op::HAND_OF_FOREARM;
        let reach = l1 + l2 + palm;
        let ext = ((target - kp[sh]).length() / reach).clamp(0.0, 1.5);
        let toward = (target - kp[sh]).normalize_or(Vec3::Y);
        let shrug = ((ext - 0.75) / 0.35).clamp(0.0, 1.0);
        let sh_moved = kp[sh] + (Vec3::Y * 0.045 * toward.y.max(0.0) + toward * 0.035) * shrug;
        let up = ((target.y - sh_moved.y) / reach).clamp(-1.0, 1.0);
        let away = if normal.length_squared() > 0.1 {
            normal
        } else {
            -front
        };
        // Elbows: down and back from the surface, only a little out to the
        // side (less still overhead: a hanging climber's elbows drop, they
        // don't wing out).
        let pole =
            (Vec3::new(s * (0.3 - 0.15 * up.max(0.0)), -0.5, 0.0) + away).normalize_or(Vec3::NEG_Y);
        // The hand keeps clear of the head (a pin by the face is moved out
        // of it, round the head), and the elbow never folds shut.
        let head = head_centre(kp);
        let head_r = 0.18;
        let mut target = target;
        let from_head = target - head;
        if from_head.length() < head_r {
            let out = Vec3::new(from_head.x, from_head.y.max(0.0), from_head.z)
                .normalize_or(Vec3::new(s, 0.0, 0.0));
            target = head + out * head_r;
        }
        let min_reach = (l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * MIN_ELBOW.cos()).sqrt() + palm;
        let rel = target - sh_moved;
        if rel.length() < min_reach {
            target = sh_moved + rel.normalize_or(Vec3::Y) * min_reach;
        }
        let mut dir = (target - sh_moved).normalize_or(Vec3::NEG_Y);
        let (mut e, mut wv) = (kp[el], kp[wr]);
        for _ in 0..4 {
            let (ne, nw) = two_bone(sh_moved, target - dir * palm, l1, l2, pole);
            e = ne;
            wv = nw;
            dir = (nw - ne).normalize_or(dir);
        }
        // Blend with the player's own arm, then keep the lengths.
        let w = w.clamp(0.0, 1.0);
        let shp = kp[sh].lerp(sh_moved, w);
        let wb = kp[wr].lerp(wv, w);
        let eb = kp[el].lerp(e, w);
        let (e2, w2) = two_bone(shp, wb, l1, l2, eb - shp);
        let dsh = shp - kp[sh];
        kp[sh] = shp;
        kp[el] = e2;
        kp[wr] = w2;
        // (The other shoulder stays; the head follows half the shrug.)
        let _ = dsh;
    }
    // The legs: the knee out and a little forward; the toe on the point.
    for (k, hip, kn, an, s) in [
        (2usize, L_HIP, L_KN, L_AN, -1.0f32),
        (3, R_HIP, R_KN, R_AN, 1.0),
    ] {
        let Some((target, normal, w)) = pins[k] else {
            continue;
        };
        let (l1, l2) = (rest[hip].distance(rest[kn]), rest[kn].distance(rest[an]));
        let into = if normal.length_squared() > 0.1 {
            -normal
        } else {
            front
        };
        // The ankle behind the toe, a little above it.
        let ankle = target - into * 0.09 + Vec3::Y * 0.045;
        let pole = (Vec3::new(s * 0.8, 0.15, 0.0) + into * 0.5).normalize_or(Vec3::X * s);
        let (e, wv) = two_bone(kp[hip], ankle, l1, l2, pole);
        let w = w.clamp(0.0, 1.0);
        let wb = kp[an].lerp(wv, w);
        let eb = kp[kn].lerp(e, w);
        let (e2, w2) = two_bone(kp[hip], wb, l1, l2, eb - kp[hip]);
        kp[kn] = e2;
        kp[an] = w2;
    }
}

/// The hand and finger joints for a posed body: at the wrists and the
/// knuckles, turned with the forearms, the palm turned to press against
/// its surface, the fingers curled round a hold.
pub fn hand_bones(
    kp: &[Vec3; KP],
    rest: &[Vec3; KP],
    fore_q: [Quat; 2],
    shapes: [HandShape; 2],
) -> [(Vec3, Quat); 4] {
    let mut out = [(Vec3::ZERO, Quat::IDENTITY); 4];
    for (k, el, wr) in [(0usize, L_EL, L_WR), (1, R_EL, R_WR)] {
        let d_rest = (rest[wr] - rest[el]).normalize_or(Vec3::NEG_Y);
        let palm_rest = palm_dir(rest, wr, d_rest);
        let mut q = fore_q[k];
        let sh = shapes[k];
        if sh.press.length_squared() > 0.1 {
            // Roll the hand about the forearm so the palm faces the
            // surface, and bend the wrist a little toward it.
            let d = (kp[wr] - kp[el]).normalize_or(q * d_rest);
            let palm_now = q * palm_rest;
            let want = -sh.press;
            let a = (palm_now - d * palm_now.dot(d)).normalize_or_zero();
            let b = (want - d * want.dot(d)).normalize_or_zero();
            if a.length_squared() > 0.5 && b.length_squared() > 0.5 {
                q = (Quat::from_rotation_arc(a, b) * q).normalize();
            }
            let flex_axis = d.cross(want).normalize_or_zero();
            if flex_axis.length_squared() > 0.5 {
                q = (Quat::from_axis_angle(flex_axis, 0.3 * sh.curl.max(0.4)) * q).normalize();
            }
        }
        out[k] = (kp[wr], q);
        let knuckle = rest_knuckle(rest, el, wr) - rest[wr];
        let curl_axis = (q * d_rest.cross(palm_rest)).normalize_or(Vec3::X);
        let angle = sh.curl * if sh.pinch { 0.8 } else { 1.35 };
        let fq = (Quat::from_axis_angle(curl_axis, angle) * q).normalize();
        out[2 + k] = (kp[wr] + q * knuckle, fq);
    }
    out
}

/// The palm's direction at rest: toward the body's middle, square to the
/// forearm.
fn palm_dir(rest: &[Vec3; KP], wr: usize, d: Vec3) -> Vec3 {
    let inward = Vec3::new(-rest[wr].x.signum(), 0.0, 0.0);
    (inward - d * inward.dot(d)).normalize_or(Vec3::X)
}

/// The knuckles at rest: past the wrist along the forearm (the mitten's
/// middle; the fingers bend there).
pub fn rest_knuckle(rest: &[Vec3; KP], el: usize, wr: usize) -> Vec3 {
    let d = (rest[wr] - rest[el]).normalize_or(Vec3::NEG_Y);
    rest[wr] + d * 0.066
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene3d::avatar::rest_pose;

    fn pins_hand(t: Vec3) -> Pins {
        // Facing +z, a wall ahead: its outward normal is -z.
        [Some((t, Vec3::NEG_Z, 1.0)), None, None, None]
    }

    #[test]
    fn a_pinned_hand_lands_on_its_point_with_the_arm_its_own_length() {
        let rest = rest_pose(0.4);
        for t in [
            Vec3::new(-0.35, 1.9, 0.25),
            Vec3::new(-0.6, 1.5, 0.2),
            Vec3::new(-0.2, 1.2, 0.3),
            Vec3::new(-0.4, 2.0, 0.1),
        ] {
            let mut kp = rest;
            solve(&mut kp, &rest, &pins_hand(t), &Body::default(), 1.0);
            let palm = kp[L_WR]
                + (kp[L_WR] - kp[L_EL]).normalize()
                    * rest[L_EL].distance(rest[L_WR])
                    * op::HAND_OF_FOREARM;
            assert!(palm.distance(t) < 0.01, "{t:?}: the palm {palm:?}");
            assert!((kp[L_SH].distance(kp[L_EL]) - rest[L_SH].distance(rest[L_EL])).abs() < 1e-3);
            assert!((kp[L_EL].distance(kp[L_WR]) - rest[L_EL].distance(rest[L_WR])).abs() < 1e-3);
            // The elbow bends out (to the figure's side) and away from the
            // surface it holds, never into it.
            let mid = (kp[L_SH] + kp[L_WR]) * 0.5;
            assert!(kp[L_EL].x <= mid.x + 0.01, "{t:?}: the elbow inward");
            assert!(kp[L_EL].z <= mid.z + 0.02, "{t:?}: the elbow into the wall");
        }
    }

    #[test]
    fn an_overhead_hold_hangs_the_elbow_down_and_back_not_winged_out() {
        let rest = rest_pose(0.4);
        // A hold above the shoulder on a wall ahead (+z), a bit short of a
        // straight arm: the elbow comes back off the wall more than it goes
        // out to the side.
        let t = Vec3::new(-0.22, 1.85, 0.2);
        let mut kp = rest;
        solve(&mut kp, &rest, &pins_hand(t), &Body::default(), 1.0);
        let mid = (kp[L_SH] + kp[L_WR]) * 0.5;
        let off = kp[L_EL] - mid;
        assert!(-off.z > -off.x * 0.8, "the elbow wings out: {off:?}");
        assert!(
            kp[L_EL].y < kp[L_WR].y - 0.1,
            "the elbow above the hand: {off:?}"
        );
    }

    #[test]
    fn a_hand_pinned_at_the_face_stays_clear_of_the_head_and_the_elbow_open() {
        let rest = rest_pose(0.4);
        let head = head_centre(&rest);
        let mut kp = rest;
        solve(
            &mut kp,
            &rest,
            &pins_hand(head + Vec3::new(-0.03, 0.02, 0.05)),
            &Body::default(),
            1.0,
        );
        let h = head_centre(&kp);
        assert!(
            kp[L_WR].distance(h) > 0.1,
            "the wrist {:.3} from the head",
            kp[L_WR].distance(h)
        );
        let (a, b) = (kp[L_SH] - kp[L_EL], kp[L_WR] - kp[L_EL]);
        assert!(
            a.angle_between(b) >= MIN_ELBOW - 0.02,
            "the elbow folded to {}",
            a.angle_between(b)
        );
    }

    #[test]
    fn an_out_of_reach_point_stretches_the_arm_but_never_the_bones() {
        let rest = rest_pose(0.4);
        let mut kp = rest;
        let far = Vec3::new(-0.3, 3.0, 0.2);
        solve(&mut kp, &rest, &pins_hand(far), &Body::default(), 1.0);
        assert!((kp[L_SH].distance(kp[L_EL]) - rest[L_SH].distance(rest[L_EL])).abs() < 1e-3);
        assert!((kp[L_EL].distance(kp[L_WR]) - rest[L_EL].distance(rest[L_WR])).abs() < 1e-3);
        // The shoulder rose for it.
        assert!(kp[L_SH].y > rest[L_SH].y + 0.02);
    }

    #[test]
    fn a_pinned_foot_puts_its_toe_on_the_point_with_the_knee_out() {
        let rest = rest_pose(0.4);
        let mut kp = rest;
        let t = Vec3::new(-0.25, 0.55, 0.3);
        let pins: Pins = [None, None, Some((t, Vec3::NEG_Z, 1.0)), None];
        solve(&mut kp, &rest, &pins, &Body::default(), 1.0);
        let ankle = t - Vec3::Z * 0.09 + Vec3::Y * 0.045;
        assert!(kp[L_AN].distance(ankle) < 0.01);
        assert!(
            kp[L_KN].x < (kp[L_HIP].x + kp[L_AN].x) * 0.5 + 0.01,
            "the knee out"
        );
    }

    #[test]
    fn half_a_weight_is_between_the_players_arm_and_the_pin() {
        let rest = rest_pose(0.4);
        let t = Vec3::new(-0.35, 1.9, 0.25);
        let (mut a, mut b) = (rest, rest);
        solve(
            &mut a,
            &rest,
            &[Some((t, Vec3::NEG_Z, 0.5)), None, None, None],
            &Body::default(),
            1.0,
        );
        solve(&mut b, &rest, &pins_hand(t), &Body::default(), 1.0);
        assert!(a[L_WR].distance(rest[L_WR]) > 0.05 && a[L_WR].distance(b[L_WR]) > 0.05);
    }

    #[test]
    fn a_lean_bends_the_upper_body_forward_and_hips_move() {
        let rest = rest_pose(0.4);
        let mut kp = rest;
        let body = Body {
            lean: 0.3,
            hips: Vec3::new(0.1, 0.0, 0.05),
            ..Body::default()
        };
        solve(&mut kp, &rest, &[None; 4], &body, -1.0);
        // Facing -z: the shoulders come toward -z, the hips moved +x and
        // 0.05 toward the front (-z).
        assert!(kp[L_SH].z < -0.1);
        let hc = (kp[L_HIP] + kp[R_HIP]) * 0.5;
        assert!((hc.x - 0.1).abs() < 1e-3 && (hc.z + 0.05).abs() < 1e-3);
    }

    #[test]
    fn a_move_arcs_off_the_surface_and_lands() {
        let mut l = Limb::default();
        let start = Vec3::new(0.0, 1.0, 0.3);
        l.step(1.0 / 30.0, start);
        l.set(Some(Pin {
            target: start,
            normal: Vec3::Z,
            weight: 1.0,
            grip: op::GRIP_HOLD,
            blend: 0.5,
        }));
        for _ in 0..30 {
            l.step(1.0 / 30.0, start);
        }
        let goal = Vec3::new(0.3, 1.5, 0.3);
        l.set(Some(Pin {
            target: goal,
            normal: Vec3::Z,
            weight: 1.0,
            grip: op::GRIP_HOLD,
            blend: 0.5,
        }));
        let mut most_out: f32 = 0.0;
        let mut at = Vec3::ZERO;
        for _ in 0..20 {
            at = l.step(1.0 / 30.0, start).unwrap().0;
            most_out = most_out.max(at.z - 0.3);
        }
        assert!(most_out > 0.04, "lifted off by {most_out}");
        assert!(at.distance(goal) < 1e-3, "landed at {at:?}");
        assert!(l.curl > 0.8, "and holds");
    }

    #[test]
    fn a_hold_curls_the_fingers_toward_the_palm_and_turns_the_palm_to_the_wall() {
        let rest = rest_pose(0.4);
        let kp = rest;
        let open = hand_bones(&kp, &rest, [Quat::IDENTITY; 2], [HandShape::default(); 2]);
        let held = hand_bones(
            &kp,
            &rest,
            [Quat::IDENTITY; 2],
            [HandShape {
                press: Vec3::Z,
                curl: 1.0,
                pinch: false,
            }; 2],
        );
        let d = (rest[L_WR] - rest[L_EL]).normalize();
        let tip = |q: Quat, k: Vec3| k + q * d * 0.06;
        let (o, h) = (tip(open[2].1, open[2].0), tip(held[2].1, held[2].0));
        // The open fingertip is further along the forearm than the curled.
        assert!((o - rest[L_WR]).dot(d) > (h - rest[L_WR]).dot(d) + 0.02);
        // The palm faces the surface (-z: pressing against +z's normal).
        let palm = held[0].1 * palm_dir(&rest, L_WR, d);
        assert!(palm.z < -0.5, "{palm:?}");
    }
}
