//! Left / right symmetry battery (the report: the player on the right was
//! tracked well and the left one poorly, on both the S21 FE and the S10e).
//! A pose and its exact mirror image (x flipped, the person's left and
//! right landmarks swapped: what a mirror does to a real person) go
//! through each shared stage; the outputs must be mirror images too. A
//! stage that treats one side differently fails here.
//!
//! (The 3D avatars have the same check in avatar3d/rig.rs and
//! scene3d/avatar.rs. The model itself, run on the stock recordings and
//! their mirror images on the PC, 2026-11-16: within ~5 px of 512 per
//! joint of its mirror, left- and right-labelled joints alike.)

use bevy::math::Vec2;

use super::filter::OneEuro2;
use super::movenet::{self, Decoder, Heads, KEYPOINTS, POSE_FLOATS, Quant};
use super::movenet_float::{FloatDecoder, FloatHeads};
use super::{LANDMARK_COUNT, PlayField, TrackedPlayer, landmark as lm, posture};

/// BlazePose landmark -> its other-side twin (the centre line maps to itself).
pub(crate) fn twin(i: usize) -> usize {
    match i {
        0 => 0,
        1..=6 => {
            if i <= 3 {
                i + 3
            } else {
                i - 3
            }
        }
        7..=32 => {
            if i % 2 == 1 {
                i + 1
            } else {
                i - 1
            }
        }
        _ => i,
    }
}

/// COCO keypoint -> its other-side twin.
const COCO_TWIN: [usize; KEYPOINTS] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15];

/// World-space joints mirrored about x = 0, sides swapped.
pub(crate) fn mirror_world(j: &[Vec2; LANDMARK_COUNT]) -> [Vec2; LANDMARK_COUNT] {
    std::array::from_fn(|i| {
        let v = j[twin(i)];
        Vec2::new(-v.x, v.y)
    })
}

/// A flat pose (image-normalised x, y, score) mirrored by `x -> c - x`, sides swapped.
fn mirror_flat(p: &[f32; POSE_FLOATS], c: f32) -> [f32; POSE_FLOATS] {
    let mut out = [0.0; POSE_FLOATS];
    for i in 0..33 {
        let t = twin(i) * 3;
        out[i * 3] = c - p[t];
        out[i * 3 + 1] = p[t + 1];
        out[i * 3 + 2] = p[t + 2];
    }
    out
}

/// Joints of someone at `x` reaching up and out with the left hand (their
/// own left: screen left, as the tracker reports them) and resting the
/// right one: deliberately one-sided.
fn one_sided(x: f32) -> [Vec2; LANDMARK_COUNT] {
    super::sim::skeleton_reaching(
        x,
        1.0,
        false,
        [Vec2::new(x - 260.0, 330.0), Vec2::new(x + 95.0, -60.0)],
    )
}

// ---- the decoders -------------------------------------------------------

/// Synthetic quantized heads for one person (cell units: keypoint `k` at
/// `kp[k]` = (x, y)), and the same heads mirrored (x -> gw - 1 - x, COCO
/// left and right swapped, x offsets and regressions negated).
struct Synth {
    gw: usize,
    gh: usize,
    rw: usize,
    rh: usize,
    center: Vec<u8>,
    heatmap: Vec<u8>,
    offset: Vec<u8>,
    regress: Vec<u8>,
}

const Q: Quant = Quant {
    scale: 0.05,
    zero: 128,
};
/// The regression reaches further (whole cells from the centre); its range
/// is kept clear of saturation here (see the_regression_range_reaches_*).
const QR: Quant = Quant {
    scale: 0.2,
    zero: 128,
};

fn q(v: f32) -> u8 {
    qq(v, Q)
}

fn qq(v: f32, q: Quant) -> u8 {
    ((v / q.scale).round() as i32 + q.zero).clamp(0, 255) as u8
}

impl Synth {
    fn person(gw: usize, gh: usize, centre: (usize, usize), kp: &[(f32, f32); KEYPOINTS]) -> Synth {
        let (rw, rh) = (gw / 2, gh / 2);
        let mut s = Synth {
            gw,
            gh,
            rw,
            rh,
            center: vec![0; gw * gh],
            heatmap: vec![0; KEYPOINTS * gw * gh],
            offset: vec![Q.zero as u8; 2 * KEYPOINTS * gw * gh],
            regress: vec![Q.zero as u8; 2 * KEYPOINTS * rw * rh],
        };
        let (cx, cy) = centre;
        s.center[cy * gw + cx] = 255;
        let (rx0, ry0) = (cx / 2, cy / 2);
        let (bx, by) = (2.0 * rx0 as f32 + 0.5, 2.0 * ry0 as f32 + 0.5);
        for (k, &(x, y)) in kp.iter().enumerate() {
            // The regression a little off (the heatmap snaps it back).
            s.regress[((2 * k) * rh + ry0) * rw + rx0] = qq(y - by + 0.6, QR);
            s.regress[((2 * k + 1) * rh + ry0) * rw + rx0] = qq(x - bx + 0.7, QR);
            let (ix, iy) = (x.round() as i32, y.round() as i32);
            // A symmetric blob on the heatmap, the sub-cell rest in the offsets.
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let (xx, yy) = (ix + dx, iy + dy);
                    if xx < 0 || yy < 0 || xx >= gw as i32 || yy >= gh as i32 {
                        continue;
                    }
                    let v = 240 - 25 * (dx * dx + dy * dy) as i32;
                    let at = (k * gh + yy as usize) * gw + xx as usize;
                    s.heatmap[at] = s.heatmap[at].max(v.max(0) as u8);
                    s.offset[((2 * k) * gh + yy as usize) * gw + xx as usize] = q(y - yy as f32);
                    s.offset[((2 * k + 1) * gh + yy as usize) * gw + xx as usize] =
                        q(x - xx as f32);
                }
            }
        }
        s
    }

    fn mirrored(&self) -> Synth {
        let (gw, gh, rw, rh) = (self.gw, self.gh, self.rw, self.rh);
        let z = Q.zero as u8;
        let neg = |v: u8| (2 * z as i32 - v as i32).clamp(0, 255) as u8;
        let mut m = Synth {
            gw,
            gh,
            rw,
            rh,
            center: vec![0; gw * gh],
            heatmap: vec![0; self.heatmap.len()],
            offset: vec![z; self.offset.len()],
            regress: vec![z; self.regress.len()],
        };
        for y in 0..gh {
            for x in 0..gw {
                let fx = gw - 1 - x;
                m.center[y * gw + x] = self.center[y * gw + fx];
                for k in 0..KEYPOINTS {
                    let t = COCO_TWIN[k];
                    m.heatmap[(k * gh + y) * gw + x] = self.heatmap[(t * gh + y) * gw + fx];
                    m.offset[((2 * k) * gh + y) * gw + x] =
                        self.offset[((2 * t) * gh + y) * gw + fx];
                    m.offset[((2 * k + 1) * gh + y) * gw + x] =
                        neg(self.offset[((2 * t + 1) * gh + y) * gw + fx]);
                }
            }
        }
        for y in 0..rh {
            for x in 0..rw {
                let fx = rw - 1 - x;
                for k in 0..KEYPOINTS {
                    let t = COCO_TWIN[k];
                    m.regress[((2 * k) * rh + y) * rw + x] =
                        self.regress[((2 * t) * rh + y) * rw + fx];
                    m.regress[((2 * k + 1) * rh + y) * rw + x] =
                        neg(self.regress[((2 * t + 1) * rh + y) * rw + fx]);
                }
            }
        }
        m
    }

    fn heads(&self) -> Heads<'_> {
        Heads {
            center: &self.center,
            heatmap: &self.heatmap,
            offset: &self.offset,
            regress: &self.regress,
        }
    }

    /// The float decoder's NHWC logits from the same bytes.
    fn float(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (gw, gh, rw, rh) = (self.gw, self.gh, self.rw, self.rh);
        let nhwc = |src: &[u8], ch: usize, h: usize, w: usize, q: Quant| {
            let mut out = vec![0.0; src.len()];
            for c in 0..ch {
                for y in 0..h {
                    for x in 0..w {
                        out[(y * w + x) * ch + c] =
                            (src[(c * h + y) * w + x] as i32 - q.zero) as f32 * q.scale;
                    }
                }
            }
            out
        };
        (
            nhwc(&self.center, 1, gh, gw, Q),
            nhwc(&self.heatmap, KEYPOINTS, gh, gw, Q),
            nhwc(&self.offset, 2 * KEYPOINTS, gh, gw, Q),
            nhwc(&self.regress, 2 * KEYPOINTS, rh, rw, QR),
        )
    }
}

/// An upright person on a 32x18 grid (cells), left arm up and out, right
/// arm down, the left knee lifted: one-sided on purpose.
fn synthetic_keypoints() -> [(f32, f32); KEYPOINTS] {
    [
        (11.3, 3.2),  // nose
        (11.7, 2.9),  // left eye
        (10.9, 2.9),  // right eye
        (12.2, 3.1),  // left ear
        (10.4, 3.1),  // right ear
        (12.8, 5.3),  // left shoulder
        (9.7, 5.4),   // right shoulder
        (14.6, 4.2),  // left elbow (raised)
        (9.2, 7.6),   // right elbow
        (15.8, 2.4),  // left wrist (high)
        (9.4, 9.7),   // right wrist
        (12.2, 9.8),  // left hip
        (10.3, 9.9),  // right hip
        (13.1, 12.1), // left knee (lifted)
        (10.2, 13.3), // right knee
        (12.6, 14.4), // left ankle
        (10.1, 16.6), // right ankle
    ]
}

/// The joint offsets (movenet::apply_joint_offsets) taken back off, so
/// the decoding proper is compared on its own.
fn without_offsets(p: &[f32; POSE_FLOATS], aspect: f32) -> [f32; POSE_FLOATS] {
    let mut raw = *p;
    let mut again = *p;
    movenet::apply_joint_offsets(&mut again, aspect);
    for i in 0..POSE_FLOATS {
        // apply(p) - p is the shift (to well under 1e-5 for a shift of a few % of the torso).
        raw[i] = p[i] - (again[i] - p[i]);
    }
    raw
}

/// Largest x/y difference between two flat poses over the 17 landmarks MoveNet fills.
fn max_diff(a: &[f32; POSE_FLOATS], b: &[f32; POSE_FLOATS]) -> f32 {
    movenet::TO_BLAZEPOSE
        .iter()
        .map(|&i| {
            (a[i * 3] - b[i * 3])
                .abs()
                .max((a[i * 3 + 1] - b[i * 3 + 1]).abs())
                .max((a[i * 3 + 2] - b[i * 3 + 2]).abs())
        })
        .fold(0.0, f32::max)
}

#[test]
fn the_quantized_decoder_is_mirror_symmetric() {
    let aspect = 16.0 / 9.0;
    let d = Decoder::new((32, 18), (16, 9), Q, Q, Q, QR).unwrap();
    // Centres on even and odd cells (the regression is pooled 2x).
    for centre in [(11, 8), (12, 9), (20, 8)] {
        let s = Synth::person(32, 18, centre, &synthetic_keypoints());
        let m = s.mirrored();
        let a = d.decode(&s.heads(), 4, aspect);
        let b = d.decode(&m.heads(), 4, aspect);
        assert_eq!((a.len(), b.len()), (1, 1));
        // In cell units the mirror is x -> gw - 1 - x: normalised, x -> 1 - 1/gw - x.
        let back = mirror_flat(&without_offsets(&b[0], aspect), 1.0 - 1.0 / 32.0);
        let diff = max_diff(&without_offsets(&a[0], aspect), &back);
        assert!(
            diff < 1e-4,
            "centre {centre:?}: the decoding differs from its mirror by {diff}"
        );
        // And the person is found where they are.
        assert!(
            (a[0][15 * 3] - 15.8 / 32.0).abs() < 0.01,
            "left wrist x {}",
            a[0][15 * 3]
        );
    }
}

#[test]
fn the_float_decoder_is_mirror_symmetric() {
    let aspect = 16.0 / 9.0;
    let d = FloatDecoder::new((32, 18), (16, 9)).unwrap();
    let s = Synth::person(32, 18, (11, 8), &synthetic_keypoints());
    let m = s.mirrored();
    let (c, h, o, r) = s.float();
    let (mc, mh, mo, mr) = m.float();
    let a = d.decode(
        &FloatHeads {
            center: &c,
            heatmap: &h,
            offset: &o,
            regress: &r,
        },
        4,
        aspect,
    );
    let b = d.decode(
        &FloatHeads {
            center: &mc,
            heatmap: &mh,
            offset: &mo,
            regress: &mr,
        },
        4,
        aspect,
    );
    assert_eq!((a.len(), b.len()), (1, 1));
    let back = mirror_flat(&without_offsets(&b[0], aspect), 1.0 - 1.0 / 32.0);
    let diff = max_diff(&without_offsets(&a[0], aspect), &back);
    assert!(
        diff < 1e-4,
        "the float decoding differs from its mirror by {diff}"
    );
}

/// The fitted COCO -> BlazePose joint offsets are applied in camera-image
/// coordinates, before the mirror, as they were fitted (pose-eval fit-offsets:
/// MoveNet minus BlazePose on the same un-mirrored frames), so no sign
/// flip is owed. They are not exactly mirror-symmetric (a fit): this
/// bounds what that can do. It scales with the person (torso lengths), so
/// a small, far player is moved by the same share of their body: ~4% of a
/// torso at most (3.5 px of a 640-wide frame for a 90 px torso).
#[test]
fn the_joint_offsets_are_nearly_mirror_symmetric() {
    let aspect = 16.0 / 9.0;
    // The test person's torso, in 640-frame pixels (0.25 of 360).
    let torso_px = 90.0;
    let mut worst: f32 = 0.0;
    for x in [0.2f32, 0.5, 0.8] {
        // A person at x (normalised), torso a quarter of the frame tall.
        let mut p = [0.0f32; POSE_FLOATS];
        for (i, (dx, y)) in [
            (0usize, (0.0f32, 0.30f32)),
            (11, (0.035, 0.40)),
            (12, (-0.035, 0.40)),
            (13, (0.07, 0.30)),
            (14, (-0.05, 0.52)),
            (15, (0.09, 0.20)),
            (16, (-0.04, 0.62)),
            (23, (0.022, 0.65)),
            (24, (-0.022, 0.65)),
            (25, (0.03, 0.80)),
            (26, (-0.025, 0.80)),
            (27, (0.025, 0.95)),
            (28, (-0.025, 0.95)),
        ] {
            p[i * 3] = x + dx;
            p[i * 3 + 1] = y;
            p[i * 3 + 2] = 0.9;
        }
        let mut a = p;
        movenet::apply_joint_offsets(&mut a, aspect);
        let mut b = mirror_flat(&p, 1.0);
        movenet::apply_joint_offsets(&mut b, aspect);
        let b = mirror_flat(&b, 1.0);
        worst = worst.max(max_diff(&a, &b) * 640.0);
    }
    let share = worst / torso_px;
    eprintln!(
        "joint offsets: at most {worst:.2} px of a 640-wide frame ({:.1}% of the torso) from their mirror",
        share * 100.0
    );
    assert!(
        share < 0.05,
        "the joint offsets break the mirror by {:.1}% of a torso",
        share * 100.0
    );
}

/// The NPU model's regression head is quantized (8 bits, one range for x
/// and y): with the shipped model's zero point 143 and scale 0.306 it
/// reaches -43.7 cells but only +34.2. Image +x is screen left (the
/// mirror): for a player close to the camera, a hand or foot reaching far
/// to the screen-left side of their centre saturates first. The window
/// (8 cells) around it still finds keypoints up to 42 cells out on that
/// side against 51 on the other: about 1.5 torso lengths of a player whose
/// torso is 137 px of the 360 (27 cells), as close as the S10e saw (only
/// the S21 FE runs this model; the S10e's heads are float). Recorded here
/// so a rebuilt model (tools/onnx-quant) keeps the range wide and checked.
#[test]
fn the_regression_range_reaches_less_far_to_screen_left() {
    let q = Quant {
        scale: 0.305_664_84,
        zero: 143,
    };
    let (lo, hi) = (
        (0 - q.zero) as f32 * q.scale,
        (255 - q.zero) as f32 * q.scale,
    );
    let window = movenet::WINDOW as f32;
    eprintln!(
        "regression reach: {:.1} cells to image left (screen right), {:.1} to image right (screen left)",
        -lo + window,
        hi + window
    );
    // Grid 128 x 72: a torso of 137 px in 360 is 27.4 cells; arms out wide
    // (shoulder half-width + arm, ~1.4 torso) is ~38 cells: inside both.
    assert!(hi + window > 1.4 * 27.4 && -lo + window > 1.4 * 27.4);
}

// ---- the mapping and the filters ----------------------------------------

#[test]
fn the_mirror_and_world_mapping_are_exact() {
    let field = PlayField::default();
    for x in [0.0f32, 0.13, 0.5, 0.71, 1.0] {
        let a = field.to_world(Vec2::new(1.0 - x, 0.4));
        let b = field.to_world(Vec2::new(1.0 - (1.0 - x), 0.4));
        assert_eq!(a.x, -b.x, "x {x}");
        assert_eq!(a.y, b.y);
    }
    // The frame's flag flips x only, and every landmark keeps its label.
    let flat: Vec<f32> = (0..99).map(|i| i as f32 / 99.0).collect();
    let f = super::PoseFrame::from_flat(&flat, 1, true, super::PoseSourceKind::Camera);
    assert_eq!(
        f.poses[0].landmarks[lm::LEFT_WRIST].pos,
        Vec2::new(flat[45], flat[46])
    );
}

#[test]
fn the_filters_treat_both_sides_alike() {
    for p in [
        super::filter_for(lm::LEFT_WRIST),
        super::filter_for(lm::RIGHT_WRIST),
    ] {
        assert!(std::ptr::eq(p, super::filter_for(lm::LEFT_WRIST)));
    }
    for (l, r) in [
        (lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER),
        (lm::LEFT_ELBOW, lm::RIGHT_ELBOW),
        (lm::LEFT_HIP, lm::RIGHT_HIP),
        (lm::LEFT_ANKLE, lm::RIGHT_ANKLE),
    ] {
        assert!(
            std::ptr::eq(super::filter_for(l), super::filter_for(r)),
            "{l} vs {r}"
        );
    }
    // A wrist's path and its mirror: mirrored outputs, exactly.
    let (mut a, mut b) = (OneEuro2::default(), OneEuro2::default());
    let p = super::filter_for(lm::LEFT_WRIST);
    for i in 0..90 {
        let t = i as f32 / 30.0;
        let v = Vec2::new(
            300.0 + 120.0 * (t * 4.0).sin() + if i % 2 == 0 { 3.0 } else { -3.0 },
            200.0 * (t * 2.5).cos(),
        );
        let (fa, fb) = (
            a.filter(v, 1.0 / 30.0, p),
            b.filter(Vec2::new(-v.x, v.y), 1.0 / 30.0, p),
        );
        assert_eq!(fa.x, -fb.x);
        assert_eq!(fa.y, fb.y);
    }
}

// ---- posture, gestures, seats -------------------------------------------

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-3 * (1.0 + a.abs().max(b.abs()))
}

#[test]
fn posture_and_gestures_are_mirror_symmetric() {
    let field = PlayField::default();
    for x in [-600.0f32, 0.0, 450.0] {
        let j = one_sided(x);
        let (p, m) = (
            TrackedPlayer::posed(j),
            TrackedPlayer::posed(mirror_world(&j)),
        );
        assert!(close(p.torso_length(), m.torso_length()));
        let (a, b) = (
            posture::sitting_score(&p, -540.0),
            posture::sitting_score(&m, -540.0),
        );
        assert!(
            a.zip(b).is_none_or(|(a, b)| close(a, b)) && a.is_some() == b.is_some(),
            "sitting {a:?} vs {b:?}"
        );
        assert_eq!(
            crate::seats::hand_up(&p),
            crate::seats::hand_up(&m),
            "hand up at {x}"
        );
        assert_eq!(
            crate::seats::standing_to_play(&p, &[], &field),
            crate::seats::standing_to_play(&m, &[], &field)
        );
        // Hands reaching: the same hands, sides swapped.
        let reach = |q: &TrackedPlayer| {
            let mut v: Vec<(usize, Vec2)> = crate::gesture::reaching_wrists(q).collect();
            v.sort_by_key(|w| w.0);
            v
        };
        let (ra, rb) = (reach(&p), reach(&m));
        assert_eq!(ra.len(), rb.len());
        for (w, v) in &ra {
            let (_, u) = rb.iter().find(|o| o.0 == twin(*w)).expect("the twin hand");
            assert!(close(v.x, -u.x) && close(v.y, u.y));
        }
        // The cursor follows either hand alike.
        let s = p.joint(lm::LEFT_SHOULDER).unwrap();
        let w = p.joint(lm::LEFT_WRIST).unwrap();
        let ca = crate::control::cursor_target(s, p.torso_length(), w, field.size);
        let cb = crate::control::cursor_target(
            Vec2::new(-s.x, s.y),
            m.torso_length(),
            Vec2::new(-w.x, w.y),
            field.size,
        );
        assert!(close(ca.x, -cb.x) && close(ca.y, cb.y));
    }
    // Both arms up in a V, one higher: the take-over pose either way round.
    let mut j = super::sim::skeleton_reaching(
        0.0,
        1.0,
        false,
        [Vec2::new(-200.0, 560.0), Vec2::new(150.0, 500.0)],
    );
    j[lm::NOSE].y = 280.0;
    let (p, m) = (
        TrackedPlayer::posed(j),
        TrackedPlayer::posed(mirror_world(&j)),
    );
    let (a, b) = (crate::control::arms_up(&p), crate::control::arms_up(&m));
    assert_eq!(a.is_some(), b.is_some());
    if let (Some([al, ar]), Some([bl, br])) = (a, b) {
        assert!(close(al.x, -br.x) && close(ar.x, -bl.x) && close(al.y, br.y));
    }
}

/// A recorded guided left / right test through the tracker and the 3D
/// avatar's lift, per side: `DAD_SIDES_REPLAY=<recording>/poses.csv cargo
/// test --lib sides_replay -- --ignored --nocapture`. Recordings stay on
/// the machine (personal data): this prints aggregates only. The phases
/// (seconds from the start) are the 2026-11-16 test's: still, the
/// player's own left arm out and down, the right, both, left knee, right knee.
#[test]
#[ignore]
fn sides_replay() {
    use bevy::ecs::system::RunSystemOnce;
    use bevy::prelude::*;
    let Ok(path) = std::env::var("DAD_SIDES_REPLAY") else {
        return;
    };
    let text = std::fs::read_to_string(&path).expect("poses.csv");
    let field = PlayField {
        size: Vec2::new(1920.0, 1080.0),
    };
    let mut world = World::new();
    world.insert_resource(Time::<()>::default());
    world.insert_resource(field);
    world.init_resource::<super::PoseStats>();
    world.init_resource::<super::Tracked>();
    world.init_resource::<super::Players>();
    world.init_resource::<super::looks::TrackedLooks>();
    world.init_resource::<super::looks::PlayerLooks>();
    world.init_resource::<posture::Postures>();
    let phases: [(&str, f32, f32); 6] = [
        ("still", 0.5, 5.5),
        ("left arm", 6.0, 21.0),
        ("right arm", 21.5, 33.0),
        ("both arms", 33.5, 45.0),
        ("left knee", 46.0, 56.0),
        ("right knee", 56.5, 64.0),
    ];
    use crate::scene3d::avatar::{self as av, KP};
    let rest = av::rest_pose(0.42);
    let mut lift = av::Lift::default();
    // Per phase: [left, right] of: frames, wrist seen, knee seen, highest
    // wrist over the shoulders (torso lengths), highest knee over the hips
    // (torso lengths), the same from the raw (mirrored) input, and the
    // lifted 3D body's wrist and knee heights (metres).
    #[derive(Default, Clone, Copy)]
    struct S {
        n: u32,
        wrist_seen: [u32; 2],
        knee_seen: [u32; 2],
        wrist_up: [f32; 2],
        knee_up: [f32; 2],
        raw_wrist_up: [f32; 2],
        lift_wrist: [f32; 2],
        lift_knee: [f32; 2],
        jitter: [f32; 2],
        jumps: u32,
    }
    let mut st = [S {
        wrist_up: [-9.0; 2],
        knee_up: [-9.0; 2],
        raw_wrist_up: [-9.0; 2],
        lift_wrist: [-9.0; 2],
        lift_knee: [-9.0; 2],
        ..Default::default()
    }; 6];
    let (mut t0, mut last_t) = (None, 0.0f32);
    let mut last_wrists: Option<[Vec2; 2]> = None;
    let mut last_anchor: Option<Vec2> = None;
    for line in text.lines() {
        let v: Vec<f32> = line
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if v.len() < 2 {
            continue;
        }
        let t = v[0] / 1000.0 - *t0.get_or_insert(v[0] / 1000.0);
        let count = v[1] as usize;
        let frame =
            super::PoseFrame::from_flat(&v[2..], count, true, super::PoseSourceKind::Camera);
        // The raw input's main pose (best shoulders), mirrored as the tracker has it.
        let raw_main = frame.poses.iter().max_by(|a, b| {
            let s = |p: &super::RawPose| p.landmarks[11].visibility + p.landmarks[12].visibility;
            s(a).total_cmp(&s(b))
        });
        let raw_up = raw_main.map(|p| {
            let w = |i: usize| {
                field.to_world(Vec2::new(1.0 - p.landmarks[i].pos.x, p.landmarks[i].pos.y))
            };
            let sh = (w(11) + w(12)) * 0.5;
            let torso = sh.distance((w(23) + w(24)) * 0.5).max(1.0);
            [(w(15).y - sh.y) / torso, (w(16).y - sh.y) / torso]
        });
        super::submit_frame(frame);
        world
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(
                (t - last_t).clamp(1e-3, 0.5),
            ));
        last_t = t;
        world.run_system_once(super::ingest_frames).unwrap();
        world.run_system_once(super::expire_players).unwrap();
        world.run_system_once(posture::update_postures).unwrap();
        let Some(k) = phases.iter().position(|p| t >= p.1 && t < p.2) else {
            continue;
        };
        let tracked = world.resource::<super::Tracked>();
        // The main player: the biggest torso.
        let Some((_, p)) = tracked
            .iter()
            .max_by(|a, b| a.1.torso_length().total_cmp(&b.1.torso_length()))
        else {
            continue;
        };
        let s = &mut st[k];
        s.n += 1;
        let torso = p.torso_length();
        let anchor = p.anchor();
        if last_anchor.is_some_and(|a| a.distance(anchor) > 0.3 * torso) {
            s.jumps += 1;
        }
        last_anchor = Some(anchor);
        let sh = (p.joints[lm::LEFT_SHOULDER] + p.joints[lm::RIGHT_SHOULDER]) * 0.5;
        let hips = (p.joints[lm::LEFT_HIP] + p.joints[lm::RIGHT_HIP]) * 0.5;
        let wrists = [lm::LEFT_WRIST, lm::RIGHT_WRIST].map(|i| p.joints[i]);
        for side in 0..2 {
            let (w, kn) = (
                [lm::LEFT_WRIST, lm::RIGHT_WRIST][side],
                [lm::LEFT_KNEE, lm::RIGHT_KNEE][side],
            );
            if let Some(v) = p.joint(w) {
                s.wrist_seen[side] += 1;
                s.wrist_up[side] = s.wrist_up[side].max((v.y - sh.y) / torso);
            }
            if let Some(v) = p.joint(kn) {
                s.knee_seen[side] += 1;
                s.knee_up[side] = s.knee_up[side].max((v.y - hips.y) / torso);
            }
            if let Some(r) = raw_up {
                s.raw_wrist_up[side] = s.raw_wrist_up[side].max(r[side]);
            }
            if let Some(lw) = last_wrists {
                s.jitter[side] += lw[side].distance(wrists[side]) / torso;
            }
        }
        last_wrists = Some(wrists);
        let joints: [Option<Vec2>; KP] = av::LANDMARKS.map(|i| p.joint(i));
        if let Some((kp, _, _)) = lift.update(&joints, field.size, &rest, 1.0, 1.0, 1.0 / 30.0) {
            let shy = (kp[av::L_SH].y + kp[av::R_SH].y) * 0.5;
            let hipy = (kp[av::L_HIP].y + kp[av::R_HIP].y) * 0.5;
            for (side, (w, kn)) in [(av::L_WR, av::L_KN), (av::R_WR, av::R_KN)]
                .into_iter()
                .enumerate()
            {
                s.lift_wrist[side] = s.lift_wrist[side].max(kp[w].y - shy);
                s.lift_knee[side] = s.lift_knee[side].max(kp[kn].y - hipy);
            }
        }
    }
    eprintln!(
        "phase       frames  wrist seen L/R  knee seen L/R  wrist up L/R (torso; raw)        knee up L/R   3D wrist L/R m  3D knee L/R m  wrist motion L/R  jumps"
    );
    for (k, s) in st.iter().enumerate() {
        let n = s.n.max(1) as f32;
        eprintln!(
            "{:10} {:6}  {:5.0}%/{:3.0}%    {:5.0}%/{:3.0}%   {:+.2}/{:+.2} ({:+.2}/{:+.2})   {:+.2}/{:+.2}   {:+.2}/{:+.2}    {:+.2}/{:+.2}    {:.3}/{:.3}   {}",
            phases[k].0,
            s.n,
            100.0 * s.wrist_seen[0] as f32 / n,
            100.0 * s.wrist_seen[1] as f32 / n,
            100.0 * s.knee_seen[0] as f32 / n,
            100.0 * s.knee_seen[1] as f32 / n,
            s.wrist_up[0],
            s.wrist_up[1],
            s.raw_wrist_up[0],
            s.raw_wrist_up[1],
            s.knee_up[0],
            s.knee_up[1],
            s.lift_wrist[0],
            s.lift_wrist[1],
            s.lift_knee[0],
            s.lift_knee[1],
            s.jitter[0] / n,
            s.jitter[1] / n,
            s.jumps
        );
    }
}

#[test]
fn posture_over_time_is_mirror_symmetric() {
    let (mut a, mut b) = (posture::Posture::default(), posture::Posture::default());
    for i in 0..90 {
        let t = i as f32 / 30.0;
        // Waving the left hand, stepping a little.
        let x = 120.0 * (t * 0.7).sin();
        let j = super::sim::skeleton_reaching(
            x,
            1.0,
            false,
            [
                Vec2::new(x - 250.0 + 80.0 * (t * 6.0).sin(), 300.0),
                Vec2::new(x + 95.0, -60.0),
            ],
        );
        let (p, m) = (
            TrackedPlayer::posed(j),
            TrackedPlayer::posed(mirror_world(&j)),
        );
        a.step(Some(&p), -540.0, 1.0 / 30.0);
        b.step(Some(&m), -540.0, 1.0 / 30.0);
        assert!(
            close(a.motion, b.motion) && close(a.facing, b.facing) && close(a.sit, b.sit),
            "frame {i}: {a:?} vs {b:?}"
        );
        assert_eq!((a.sitting, a.standing), (b.sitting, b.standing));
    }
}
