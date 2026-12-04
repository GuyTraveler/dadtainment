//! The 3D avatar's body. The default everywhere is
//! design 4, **Cartoon** (chosen 2026-11-17, for now); the switch keeps
//! two others for a later revisit: `DAD_AV3_NEXT=<n>` on the desktop, the
//! launch option `--ei av3next <n>` on Android. (The old sculpted SDF body
//! was deleted the same day: it was unsettling to look at.)
//!
//! 1. **Toy**: a chunky toy figure, big round head, a simple drawn-on face,
//!    mitten hands; rigid segments meeting in ball joints;
//! 2. **Mannequin**: a sleek sporty artist's mannequin, faceless, smooth
//!    segments with visible ball joints (the most robust under noise);
//! 4. **Cartoon**: a clean stylised person modelled in code (continuous
//!    limbs skinned across the elbows and knees), a friendly cartoon face.
//!
//! (3, a retargeted CC0 Quaternius base mesh, was tried and dropped: back
//! in the uncanny valley at 2.5x the triangles.)
//!
//! Every design is modelled from clean analytic surfaces (kit.rs), not
//! meshed from a distance field. avatar.rs runs the service (the lift, the
//! bones, the materials, the bake cache); this module adds:
//!
//! - the pose is **conformed** to the design's own proportions (each bone
//!   keeps its direction, at the design's length), so segments meet in
//!   their joints at any pose and a stylised body (a big head, short legs)
//!   is driven by anyone's skeleton; lengths no longer breathe with noise;
//! - two **foot bones** keep the shoes flat on the floor (yaw only);
//! - the outline hull skips the face's details (uv.x: the outline's scale).
//!
//! Desktop helpers for the comparison sheets: `DAD_AV3_POSE=stand,up,squat,
//! throw` (per slot, cycling) holds test poses; `DAD_AV3_CLOSE=<metres>[,
//! <slot>[,<degrees>]]` brings the game's camera that close to the avatar's chest
//! (turned that far round it).

use bevy::prelude::*;
use dadtainment_sdk::protocol::op;

use super::avatar::{
    Dress, KP, L_AN, L_EAR, L_EL, L_HIP, L_KN, L_SH, L_WR, NB, NOSE, Palette, R_AN, R_EAR, R_EL,
    R_HIP, R_KN, R_SH, R_WR, head_centre,
};

mod cartoon;
mod face;
pub mod finish;
mod gear;
pub mod kit;
pub mod life;
pub mod limbs;
mod mannequin;
mod toy;

/// The default design: Cartoon.
pub const DEFAULT: u8 = 4;

/// The design drawn (1 Toy, 2 Mannequin, 4 Cartoon; anything else the
/// default). Read once (NextPlugin reads it at start up, on the main
/// thread, where Android's launch options are at hand).
pub fn next() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
        let n = std::env::var("DAD_AV3_NEXT")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(DEFAULT as i32);
        #[cfg(target_os = "android")]
        let n = crate::platform::host::int_or("av3next", DEFAULT as i32);
        #[cfg(target_arch = "wasm32")]
        let n = DEFAULT as i32;
        match n {
            1 | 2 | 4 => n as u8,
            _ => DEFAULT,
        }
    })
}

/// The designs' names by number (0 and 3: none).
pub const NAMES: [&str; 5] = ["-", "Toy", "Mannequin", "-", "Cartoon"];

/// Whether the body is built feminine. `body` is the hook for a way to
/// choose (Dress::body: 0 unset, 1 masculine, 2 feminine); unset is
/// masculine. Never inferred from the camera. `DAD_AV3_BODY=m|f` on the
/// desktop overrides it.
pub fn feminine(body: u8) -> bool {
    #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
    if let Ok(v) = std::env::var("DAD_AV3_BODY") {
        return v.starts_with('f');
    }
    body == 2
}

/// The face holds still: no blinks or eye darts (`DAD_AV3_FACE=still` on
/// the desktop, for comparison sheets of the moods).
pub fn face_still() -> bool {
    #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
    {
        std::env::var("DAD_AV3_FACE").is_ok_and(|v| v == "still")
    }
    #[cfg(any(target_os = "android", target_arch = "wasm32"))]
    {
        false
    }
}

/// What every design is given to build from.
pub struct Spec<'a> {
    pub style: u8,
    pub variant: u8,
    pub colors: &'a Palette,
    pub feminine: bool,
    /// Dress::long_hair (a hook: nothing sets it in play now).
    pub long_hair: bool,
    /// Dress's build (shoulders, hips, depth; 1 typical).
    pub scales: Vec3,
    pub finish: u8,
    pub tess: kit::Tess,
}

impl Spec<'_> {
    /// The build's scales (shoulders, hips, depth; 1 typical), kept within
    /// what the designs' shapes allow.
    pub fn build(&self) -> Vec3 {
        self.scales
            .clamp(Vec3::new(0.9, 0.9, 0.9), Vec3::new(1.12, 1.15, 1.15))
    }
}

/// A design's proportions (metres; the rest pose stands on y = 0).
#[derive(Clone, Copy, Debug)]
pub struct Proportions {
    pub ankle: f32,
    pub knee: f32,
    pub hip: f32,
    pub shoulder: f32,
    /// The head's centre (the head bone's end).
    pub head: f32,
    /// Half the shoulders' and the hips' widths (joint centres).
    pub sh_half: f32,
    pub hip_half: f32,
    pub upper: f32,
    pub fore: f32,
    /// The knees and ankles' half spread.
    pub leg_half: f32,
}

/// How far the rest pose holds the arms out (radians from hanging; as
/// avatar.rs's bind pose).
pub const ARM_OUT: f32 = 0.95;

impl Proportions {
    pub fn rest(&self) -> [Vec3; KP] {
        let mut p = [Vec3::ZERO; KP];
        for (s, (sh, el, wr, hip, kn, an)) in [
            (-1.0f32, (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN)),
            (1.0, (R_SH, R_EL, R_WR, R_HIP, R_KN, R_AN)),
        ] {
            p[an] = Vec3::new(self.leg_half * s, self.ankle, 0.0);
            p[kn] = Vec3::new(self.leg_half * s, self.knee, 0.0);
            p[hip] = Vec3::new(self.hip_half * s, self.hip, 0.0);
            p[sh] = Vec3::new(self.sh_half * s, self.shoulder, 0.0);
            let d = Vec3::new(ARM_OUT.sin() * s, -ARM_OUT.cos(), 0.0);
            p[el] = p[sh] + d * self.upper;
            p[wr] = p[el] + d * self.fore;
        }
        // Ears and nose such that avatar::head_centre is the head.
        let ears = self.head - 0.05;
        p[L_EAR] = Vec3::new(-0.07, ears, 0.0);
        p[R_EAR] = Vec3::new(0.07, ears, 0.0);
        p[NOSE] = Vec3::new(0.0, ears, 0.0);
        p
    }
}

/// The design's mesh and rest pose.
pub fn bake(
    style: u8,
    view: u8,
    variant: u8,
    colors: &Palette,
    dress: &Dress,
    finish: u8,
) -> (Mesh, [Vec3; KP]) {
    let n = next();
    let t0 = std::time::Instant::now();
    let spec = Spec {
        style,
        variant,
        colors,
        feminine: feminine(dress.body),
        long_hair: dress.long_hair,
        scales: dress.scales(),
        finish,
        tess: kit::Tess::for_finish(finish),
    };
    let (mut b, rest) = match n {
        1 => toy::build(&spec),
        2 => mannequin::build(&spec),
        _ => cartoon::build(&spec),
    };
    if view != op::AV3_FRONT {
        b.turn_around();
    }
    let tris = b.tris();
    let mesh = b.mesh();
    info!(
        "avatar next {} ({}): {} triangles, {} vertices, {} body, style {} ({}), finish {}, baked in {:.1} ms",
        n,
        NAMES[(n as usize).min(4)],
        tris,
        mesh.count_vertices(),
        if spec.feminine {
            "feminine"
        } else {
            "masculine"
        },
        style,
        ["plain", "hiker", "flyer", "boxer", "painter"]
            .get(style as usize)
            .copied()
            .unwrap_or("?"),
        spec.finish,
        t0.elapsed().as_secs_f32() * 1000.0
    );
    (mesh, rest)
}

/// The skin's joints' rest heads: the engine's ten bones, then the feet,
/// the hands (at the wrists) and the fingers (at the knuckles).
pub fn joint_heads(rest_bones: &[(Vec3, Vec3); NB], rest: &[Vec3; KP]) -> Vec<Vec3> {
    let mut v: Vec<Vec3> = rest_bones.iter().map(|(a, _)| *a).collect();
    v.extend([
        rest[L_AN],
        rest[R_AN],
        rest[L_WR],
        rest[R_WR],
        limbs::rest_knuckle(rest, L_EL, L_WR),
        limbs::rest_knuckle(rest, R_EL, R_WR),
    ]);
    v
}

/// Joints past the engine's ten bones (feet, hands, fingers).
pub const EXTRA_JOINTS: usize = 6;

/// The feet's joints for a posed body: at the ankles, turned with the
/// body (yaw only), flat on the floor; seated (`sit`, facing `facing`),
/// the toes tipped up, soles forward along the seat.
pub fn extra_bones(kp: &[Vec3; KP], sit: Option<f32>) -> [(Vec3, Quat); 2] {
    let side = kp[R_SH] - kp[L_SH] + (kp[R_HIP] - kp[L_HIP]) * 0.5;
    let flat = Vec3::new(side.x, 0.0, side.z).normalize_or(Vec3::X);
    let mut q = Quat::from_rotation_arc(Vec3::X, flat);
    if let Some(facing) = sit {
        q *= Quat::from_rotation_x(-facing * SIT_TOES);
    }
    [(kp[L_AN], q), (kp[R_AN], q)]
}

/// Seated (op::AV3F_SIT): the hips' centre this high over the seat (about
/// the thighs' thickness), the toes tipped up this far (radians).
const SIT_HIPS: f32 = 0.08;
const SIT_TOES: f32 = 1.2;
/// The thighs and shins' directions (x out from the body's middle, y up,
/// z forward): the knees a little up, the heels down on the seat.
const SIT_THIGH: Vec3 = Vec3::new(0.08, 0.16, 1.0);
const SIT_SHIN: Vec3 = Vec3::new(0.02, -0.2, 1.0);
/// The hands on the seat's sides (op::AV3F_SIT_HOLD): out from the
/// middle, over the seat, forward of the hips.
const SIT_HAND: Vec3 = Vec3::new(0.3, 0.05, 0.12);

/// The pose seated (op::AV3F_SIT): the hips on the seat (the origin), square
/// to it; the legs forward; the upper body as tracked (its turn shows);
/// with `hold`, the hands on the seat's sides, each arm bent outward to
/// reach. The body's front is +z times `facing`.
pub fn seat(rest: &[Vec3; KP], kp: &[Vec3; KP], facing: f32, hold: bool) -> [Vec3; KP] {
    let hip_c = (kp[L_HIP] + kp[R_HIP]) * 0.5;
    let shift = Vec3::new(0.0, SIT_HIPS, 0.0) - hip_c;
    let mut p = kp.map(|q| q + shift);
    let z = Vec3::new(1.0, 1.0, facing);
    let hip_half = rest[L_HIP].distance(rest[R_HIP]) * 0.5;
    for (s, hip, kn, an) in [(-1.0f32, L_HIP, L_KN, L_AN), (1.0, R_HIP, R_KN, R_AN)] {
        let side = Vec3::new(s, 1.0, 1.0);
        p[hip] = Vec3::new(s * hip_half, SIT_HIPS, 0.0);
        p[kn] = p[hip] + (SIT_THIGH * side * z).normalize() * rest[hip].distance(rest[kn]);
        p[an] = p[kn] + (SIT_SHIN * side * z).normalize() * rest[kn].distance(rest[an]);
    }
    if hold {
        for (s, sh, el, wr) in [(-1.0f32, L_SH, L_EL, L_WR), (1.0, R_SH, R_EL, R_WR)] {
            let (upper, fore) = (rest[sh].distance(rest[el]), rest[el].distance(rest[wr]));
            let hand = SIT_HAND * Vec3::new(s, 1.0, facing);
            // The wrist short of the hand's centre by the palm, along the
            // forearm (a few rounds settle it); the elbows bend out to the
            // side and a little back.
            let mut dir = (hand - p[sh]).normalize_or(Vec3::NEG_Y);
            for _ in 0..4 {
                let (e, w) = two_bone(
                    p[sh],
                    hand - dir * fore * op::HAND_OF_FOREARM,
                    upper,
                    fore,
                    Vec3::new(s, 0.0, -0.4 * facing),
                );
                p[el] = e;
                p[wr] = w;
                dir = (w - e).normalize_or(dir);
            }
        }
    }
    p
}

/// A two-bone reach from `a` toward `target` (lengths `l1`, `l2`): the
/// middle joint bent toward `pole`; the end at the target, or as near as
/// the bones reach.
fn two_bone(a: Vec3, target: Vec3, l1: f32, l2: f32, pole: Vec3) -> (Vec3, Vec3) {
    let to = target - a;
    let dir = to.normalize_or(Vec3::NEG_Y);
    let d = to.length().clamp((l1 - l2).abs() + 1e-3, l1 + l2 - 1e-4);
    let along = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d);
    let up = (l1 * l1 - along * along).max(0.0).sqrt();
    let bend = (pole - dir * pole.dot(dir)).normalize_or(Vec3::X);
    let mid = a + dir * along + bend * up;
    (mid, a + dir * d)
}

/// The pose the body is drawn in: a test pose (DAD_AV3_POSE) over the
/// tracked one, conformed to the design's proportions.
pub fn conform(slot: usize, rest: &[Vec3; KP], kp: [Vec3; KP], facing: f32) -> [Vec3; KP] {
    let kp = match test_pose(slot) {
        Some(name) => pose_kp(&name, rest, facing),
        None => kp,
    };
    fix_lengths(rest, &kp)
}

/// Each bone keeps its posed direction at its rest length, the hips
/// staying where they were; the feet back on the floor.
pub fn fix_lengths(rest: &[Vec3; KP], kp: &[Vec3; KP]) -> [Vec3; KP] {
    let mid = |p: &[Vec3; KP], a: usize, b: usize| (p[a] + p[b]) * 0.5;
    let (hip_r, sh_r) = (mid(rest, L_HIP, R_HIP), mid(rest, L_SH, R_SH));
    let (hip_p, sh_p) = (mid(kp, L_HIP, R_HIP), mid(kp, L_SH, R_SH));
    let mut out = *kp;
    let spine = (sh_p - hip_p).normalize_or(Vec3::Y);
    let hip_dir = (kp[R_HIP] - kp[L_HIP]).normalize_or(Vec3::X);
    let sh_dir = (kp[R_SH] - kp[L_SH]).normalize_or(Vec3::X);
    let hh = rest[L_HIP].distance(rest[R_HIP]) * 0.5;
    let shh = rest[L_SH].distance(rest[R_SH]) * 0.5;
    out[L_HIP] = hip_p - hip_dir * hh;
    out[R_HIP] = hip_p + hip_dir * hh;
    let shc = hip_p + spine * hip_r.distance(sh_r);
    out[L_SH] = shc - sh_dir * shh;
    out[R_SH] = shc + sh_dir * shh;
    // The head: its direction from the shoulders, at the rest neck length.
    let head_len = head_centre(rest).distance(sh_r);
    let hd = (head_centre(kp) - sh_p).normalize_or(Vec3::Y);
    let delta = shc + hd * head_len - head_centre(kp);
    for i in [NOSE, L_EAR, R_EAR] {
        out[i] = kp[i] + delta;
    }
    for (a, c) in [
        (L_SH, L_EL),
        (L_EL, L_WR),
        (R_SH, R_EL),
        (R_EL, R_WR),
        (L_HIP, L_KN),
        (L_KN, L_AN),
        (R_HIP, R_KN),
        (R_KN, R_AN),
    ] {
        let d = kp[c] - kp[a];
        let rest_d = rest[c] - rest[a];
        let dir = if d.length_squared() > 1e-8 {
            d.normalize()
        } else {
            rest_d.normalize_or(Vec3::NEG_Y)
        };
        out[c] = out[a] + dir * rest_d.length();
    }
    let ground = out[L_AN].y.min(out[R_AN].y);
    let lift = rest[L_AN].y - ground;
    for p in out.iter_mut() {
        p.y += lift;
    }
    out
}

/// DAD_AV3_POSE's pose for a slot (comma separated, cycling).
fn test_pose(slot: usize) -> Option<String> {
    #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
    {
        static P: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
        let list = P.get_or_init(|| {
            std::env::var("DAD_AV3_POSE")
                .ok()
                .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
        });
        list.as_ref()
            .filter(|l| !l.is_empty())
            .map(|l| l[slot % l.len()].clone())
    }
    #[cfg(any(target_os = "android", target_arch = "wasm32"))]
    {
        let _ = slot;
        None
    }
}

/// A named test pose built on the rest skeleton: each bone's direction in
/// the body's frame (x to screen right, y up, z the body's front), the
/// depth toward the camera when it faces it (`facing` 1).
pub fn pose_kp(name: &str, rest: &[Vec3; KP], facing: f32) -> [Vec3; KP] {
    let f = |x: f32, y: f32, z: f32| Vec3::new(x, y, z * facing).normalize();
    // (spine, [l upper, l fore, r upper, r fore], [l thigh, l shin, r thigh, r shin])
    let (spine, arms, legs) = match name {
        "up" => (
            f(0.0, 1.0, 0.0),
            [
                f(-0.42, 0.9, 0.05),
                f(-0.22, 0.97, 0.05),
                f(0.42, 0.9, 0.05),
                f(0.22, 0.97, 0.05),
            ],
            [
                f(-0.08, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
                f(0.08, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
            ],
        ),
        "squat" => (
            f(0.0, 0.93, 0.36),
            [
                f(-0.25, -0.15, 0.95),
                f(-0.12, 0.05, 1.0),
                f(0.25, -0.15, 0.95),
                f(0.12, 0.05, 1.0),
            ],
            [
                f(-0.35, -0.38, 0.85),
                f(-0.05, -0.93, -0.35),
                f(0.35, -0.38, 0.85),
                f(0.05, -0.93, -0.35),
            ],
        ),
        "throw" => (
            f(0.06, 1.0, -0.06),
            [
                f(-0.55, 0.15, 0.85),
                f(-0.35, 0.05, 0.95),
                f(0.95, 0.3, -0.2),
                f(0.05, 0.98, -0.35),
            ],
            [
                f(-0.12, -0.9, 0.42),
                f(0.0, -1.0, -0.1),
                f(0.12, -0.96, -0.25),
                f(0.0, -1.0, 0.0),
            ],
        ),
        "wave" => (
            f(0.0, 1.0, 0.0),
            [
                f(-0.3, -0.95, 0.0),
                f(-0.15, -1.0, 0.1),
                f(0.98, 0.15, 0.1),
                f(0.1, 1.0, 0.1),
            ],
            [
                f(-0.08, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
                f(0.08, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
            ],
        ),
        "t" => (
            f(0.0, 1.0, 0.0),
            [
                f(-1.0, 0.0, 0.0),
                f(-1.0, 0.0, 0.0),
                f(1.0, 0.0, 0.0),
                f(1.0, 0.0, 0.0),
            ],
            [
                f(-0.06, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
                f(0.06, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
            ],
        ),
        // stand: relaxed.
        _ => (
            f(0.0, 1.0, 0.0),
            [
                f(-0.3, -0.95, 0.02),
                f(-0.12, -1.0, 0.12),
                f(0.3, -0.95, 0.02),
                f(0.12, -1.0, 0.12),
            ],
            [
                f(-0.05, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
                f(0.05, -1.0, 0.0),
                f(0.0, -1.0, 0.0),
            ],
        ),
    };
    let mid = |a: usize, b: usize| (rest[a] + rest[b]) * 0.5;
    let hip = mid(L_HIP, R_HIP);
    let mut p = *rest;
    let sh = hip + spine * hip.distance(mid(L_SH, R_SH));
    // The shoulders square to the spine.
    let x = Vec3::X - spine * spine.x;
    for (s, i) in [(-1.0, L_SH), (1.0, R_SH)] {
        p[i] = sh + x.normalize() * s * rest[R_SH].distance(rest[L_SH]) * 0.5;
    }
    let hc = head_centre(rest);
    let delta = sh + spine * hc.distance(mid(L_SH, R_SH)) - hc;
    for i in [NOSE, L_EAR, R_EAR] {
        p[i] = rest[i] + delta;
    }
    let chains = [
        (L_SH, L_EL, L_WR, arms[0], arms[1]),
        (R_SH, R_EL, R_WR, arms[2], arms[3]),
        (L_HIP, L_KN, L_AN, legs[0], legs[1]),
        (R_HIP, R_KN, R_AN, legs[2], legs[3]),
    ];
    for (a, b, c, d1, d2) in chains {
        p[b] = p[a] + d1 * rest[a].distance(rest[b]);
        p[c] = p[b] + d2 * rest[b].distance(rest[c]);
    }
    let ground = p[L_AN].y.min(p[R_AN].y);
    let lift = rest[L_AN].y - ground;
    for q in p.iter_mut() {
        q.y += lift;
    }
    p
}

/// Reads the switch at start up (main thread) and logs the design; on the
/// desktop, the comparison sheets' close-up camera.
pub struct NextPlugin;

impl Plugin for NextPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, || {
            info!(
                "avatar: design {} ({})",
                next(),
                NAMES[(next() as usize).min(4)]
            )
        });
        #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
        if let Ok(v) = std::env::var("DAD_AV3_CLOSE") {
            let mut it = v.split(',');
            let dist: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(1.6);
            let slot: usize = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            // (Turned this many degrees round the avatar: a side view.)
            let turn: f32 = it
                .next()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0)
                .to_radians();
            let mut game_cam: Option<(super::CameraCfg, Vec3)> = None;
            app.add_systems(
                Update,
                (move |mut w: ResMut<super::World3d>| {
                    let Some(j) = w.avatars.joints_out.get(slot).copied().flatten() else {
                        return;
                    };
                    let target = j[op::JOINT_HEAD as usize]
                        .translation
                        .lerp(j[op::JOINT_CHEST as usize].translation, 0.55);
                    // The game's own camera (it may move it): look from its
                    // side, nearer.
                    let changed = game_cam.is_none_or(|(_, mine)| w.camera.pos != mine);
                    if changed {
                        game_cam = Some((w.camera, Vec3::ZERO));
                    }
                    let Some((game, _)) = game_cam else { return };
                    let mut dir = game.pos - target;
                    dir.y = dir.y.max(0.0) * 0.3;
                    let dir = Quat::from_rotation_y(turn) * dir;
                    let pos = target
                        + dir.normalize_or(Vec3::Z)
                            * dist
                            * j[op::JOINT_HEAD as usize].scale.x.max(0.1);
                    w.camera.pos = pos;
                    w.camera.rot = Transform::from_translation(pos)
                        .looking_at(target, Vec3::Y)
                        .rotation;
                    w.camera.fov_y = 40f32.to_radians();
                    game_cam = Some((game, pos));
                })
                .in_set(super::Scene3dSystems)
                .before(super::sync_scene)
                .after(crate::modules::ModuleFrame),
            );
        }
        let _ = app;
    }
}

/// A player's colours by region, shared by the designs.
pub struct Colours {
    pub shirt: Vec3,
    pub pants: Vec3,
    pub shoe: Vec3,
    pub sole: Vec3,
    pub skin: Vec3,
    pub hair: Vec3,
    pub ink: Vec3,
    pub white: Vec3,
}

impl Colours {
    pub fn of(c: &Palette) -> Colours {
        Colours {
            shirt: c.player * 0.9 + Vec3::splat(0.01),
            pants: Vec3::new(0.035, 0.05, 0.11),
            shoe: Vec3::splat(0.78),
            sole: c.player * 0.75,
            skin: c.skin,
            hair: c.hair,
            ink: Vec3::new(0.018, 0.012, 0.012),
            white: Vec3::splat(0.92),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::render::mesh::{Indices, VertexAttributeValues};

    fn designs() -> Vec<(u8, &'static str, fn(&Spec) -> (kit::Builder, [Vec3; KP]))> {
        vec![
            (1, "toy", toy::build),
            (2, "mannequin", mannequin::build),
            (4, "cartoon", cartoon::build),
        ]
    }

    #[test]
    fn every_design_builds_a_clean_skinned_mesh() {
        let palette = Palette {
            player: Vec3::new(0.9, 0.1, 0.1),
            skin: Vec3::splat(0.6),
            hair: Vec3::splat(0.1),
        };
        for (n, name, build) in designs() {
            for fem in [false, true] {
                for finish in [0u8, 1, 2, 4, 5] {
                    for style in [
                        op::AV3_PLAIN,
                        op::AV3_EXPLORER,
                        op::AV3_FLYER,
                        op::AV3_BOXER,
                        op::AV3_PAINTER,
                    ] {
                        let spec = Spec {
                            style,
                            variant: 1,
                            colors: &palette,
                            feminine: fem,
                            long_hair: false,
                            scales: Vec3::ONE,
                            finish,
                            tess: kit::Tess::for_finish(finish),
                        };
                        let (b, rest) = build(&spec);
                        let tris = b.tris();
                        let mesh = b.mesh();
                        let nv = mesh.count_vertices();
                        let Some(Indices::U32(idx)) = mesh.indices() else {
                            panic!()
                        };
                        assert!(
                            idx.iter().all(|&i| (i as usize) < nv),
                            "{name}: index out of range"
                        );
                        let Some(VertexAttributeValues::Uint16x4(ji)) =
                            mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX)
                        else {
                            panic!()
                        };
                        let Some(VertexAttributeValues::Float32x4(jw)) =
                            mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)
                        else {
                            panic!()
                        };
                        for (j, w) in ji.iter().zip(jw) {
                            assert!(
                                j.iter().all(|&b| (b as usize) < NB + EXTRA_JOINTS),
                                "{name}: bone out of range"
                            );
                            assert!(
                                (w.iter().sum::<f32>() - 1.0).abs() < 1e-3,
                                "{name}: weights"
                            );
                        }
                        let Some(VertexAttributeValues::Float32x3(pos)) =
                            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
                        else {
                            panic!()
                        };
                        assert!(pos.iter().all(|p| p.iter().all(|x| x.is_finite())));
                        // Standing on the floor, about a person tall.
                        let top = pos.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
                        let bottom = pos.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
                        assert!(bottom > -0.03 && bottom < 0.03, "{name}: feet at {bottom}");
                        assert!((1.45..2.2).contains(&top), "{name}: top at {top}");
                        assert!(rest[L_AN].y > 0.0);
                        if style == op::AV3_PLAIN && finish != 1 {
                            println!(
                                "design {n} {name} {} finish {finish}: {tris} triangles",
                                if fem { "fem" } else { "masc" }
                            );
                        }
                    }
                }
            }
        }
    }

    /// The engine's bake (avatar.rs) is the default design, Cartoon, for
    /// every build, view and the dress's hooks; masculine unless chosen.
    #[test]
    fn the_engine_bakes_the_cartoon_by_default() {
        assert_eq!(next(), DEFAULT);
        assert_eq!(NAMES[DEFAULT as usize], "Cartoon");
        assert!(!feminine(0) || std::env::var("DAD_AV3_BODY").is_ok());
        let palette = Palette {
            player: Vec3::new(0.2, 0.4, 0.9),
            skin: Vec3::splat(0.5),
            hair: Vec3::splat(0.2),
        };
        let mut sizes = Vec::new();
        for dress in [
            Dress::default(),
            Dress {
                body: 2,
                ..Default::default()
            },
            Dress {
                long_hair: true,
                build: [110, 95, 105],
                body: 1,
            },
        ] {
            for view in [op::AV3_FRONT, op::AV3_BEHIND] {
                let baked =
                    crate::scene3d::avatar::bake(op::AV3_PLAIN, view, 0, &palette, dress, 0);
                sizes.push(baked.mesh_tris());
            }
        }
        // A real body (not a fallback), the same either way round, and the
        // builds differ.
        assert!(
            sizes.iter().all(|&t| (3000..9000).contains(&t)),
            "{sizes:?}"
        );
        assert_eq!(sizes[0], sizes[1]);
        assert_ne!(sizes[0], sizes[2]);
    }

    /// Twelve joints: the ten bones' heads, then the ankles (the feet);
    /// the feet stay level whatever the shins do.
    #[test]
    fn feet_are_their_own_level_joints() {
        let rest = crate::scene3d::avatar::rest_pose(0.4);
        let heads = joint_heads(&crate::scene3d::avatar::bones(&rest), &rest);
        assert_eq!(heads.len(), 12 + 4);
        assert_eq!(heads[10], rest[L_AN]);
        assert_eq!(heads[11], rest[R_AN]);
        for name in ["squat", "throw", "up"] {
            let kp = pose_kp(name, &rest, 1.0);
            for (p, q) in extra_bones(&kp, None) {
                // Level: the foot's up stays up.
                assert!((q * Vec3::Y).dot(Vec3::Y) > 0.999, "{name}");
                assert!(p.y >= rest[L_AN].y - 1e-4);
            }
        }
    }

    /// The finishes: only low-poly and blocky change the bake; comic draws
    /// black ink, starlight is see-through.
    #[test]
    fn finishes_bake_and_shade() {
        for f in 0..6u8 {
            assert_eq!(
                finish::baked(f),
                if f == finish::LOWPOLY || f == finish::BLOCKY {
                    f
                } else {
                    0
                }
            );
        }
        assert!(finish::shading(finish::COMIC, 1.0, 0.01).4);
        assert!(finish::shading(finish::STARLIGHT, 1.0, 0.01).2 < 0.5);
        assert_eq!(finish::shading(finish::REALISTIC, 1.0, 0.0).2, 1.0);
    }

    #[test]
    fn conform_keeps_the_designs_bone_lengths() {
        let palette = Palette {
            player: Vec3::ONE,
            skin: Vec3::ONE,
            hair: Vec3::ONE,
        };
        let spec = Spec {
            style: 0,
            variant: 0,
            colors: &palette,
            feminine: false,
            long_hair: false,
            scales: Vec3::ONE,
            finish: 0,
            tess: kit::Tess::for_finish(0),
        };
        let (_, rest) = toy::build(&spec);
        // A grown-up's long-limbed, noisy pose onto the toy's proportions.
        let mut kp = pose_kp("throw", &crate::scene3d::avatar::rest_pose(0.4), 1.0);
        kp[L_WR] += Vec3::new(0.03, -0.02, 0.01);
        let out = fix_lengths(&rest, &kp);
        for (a, c) in [(L_SH, L_EL), (L_EL, L_WR), (R_HIP, R_KN), (R_KN, R_AN)] {
            assert!((out[a].distance(out[c]) - rest[a].distance(rest[c])).abs() < 1e-4);
        }
        assert!((out[L_AN].y.min(out[R_AN].y) - rest[L_AN].y).abs() < 1e-4);
    }

    #[test]
    fn seated_the_legs_lie_forward_and_the_hands_hold_the_sides() {
        let palette = Palette {
            player: Vec3::ONE,
            skin: Vec3::ONE,
            hair: Vec3::ONE,
        };
        let spec = Spec {
            style: 0,
            variant: 0,
            colors: &palette,
            feminine: false,
            long_hair: false,
            scales: Vec3::ONE,
            finish: 0,
            tess: kit::Tess::for_finish(0),
        };
        let (_, rest) = cartoon::build(&spec);
        for facing in [1.0f32, -1.0] {
            // Whatever the legs do (standing; squatting), seated is the same.
            for pose in ["stand", "squat"] {
                let kp = fix_lengths(&rest, &pose_kp(pose, &rest, facing));
                let p = seat(&rest, &kp, facing, true);
                let hips = (p[L_HIP] + p[R_HIP]) * 0.5;
                assert!(
                    (hips - Vec3::new(0.0, SIT_HIPS, 0.0)).length() < 1e-4,
                    "{pose}: the hips on the seat"
                );
                for (hip, kn, an, wr, s) in [
                    (L_HIP, L_KN, L_AN, L_WR, -1.0),
                    (R_HIP, R_KN, R_AN, R_WR, 1.0),
                ] {
                    // Forward along the seat, never into it, the bones their length.
                    assert!(
                        p[an].z * facing > 0.55 && p[kn].y > p[hip].y && p[an].y > 0.0,
                        "{pose}: {:?}",
                        (p[kn], p[an])
                    );
                    assert!((p[hip].distance(p[kn]) - rest[hip].distance(rest[kn])).abs() < 1e-4);
                    assert!((p[kn].distance(p[an]) - rest[kn].distance(rest[an])).abs() < 1e-4);
                    // The palm on its side of the seat.
                    let el = p[wr - 2];
                    let palm = p[wr] + (p[wr] - el) * op::HAND_OF_FOREARM;
                    assert!(
                        palm.distance(SIT_HAND * Vec3::new(s, 1.0, facing)) < 0.03,
                        "{pose}: hand at {palm}"
                    );
                }
            }
        }
    }
}
