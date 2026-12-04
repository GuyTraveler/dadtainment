//! Design 4, Cartoon: a clean stylised person about five and a half heads
//! tall, modelled in code like a hand-built low-poly game character: a
//! T-shirt over a shaped torso, trousers, sneakers, mitten hands with a
//! thumb, and a friendly face (big eyes with whites, iris and catch-light,
//! brows, a small nose, a smile: drawn live, life.rs). Arms and legs are single continuous
//! limbs skinned across the elbow and knee (a smooth bend), the shirt's
//! sleeves riding the upper arm.

use bevy::prelude::*;

use super::face::{self, Face, Hair};
use super::gear::{self, Fit};
use super::kit::{self, Bind, Builder, Frame, Paint};
use super::toy::{interp, rows};
use super::{Colours, Proportions, Spec};
use crate::scene3d::avatar::{
    KP, L_AN, L_EL, L_HIP, L_KN, L_SH, L_WR, R_AN, R_EL, R_HIP, R_KN, R_SH, R_WR,
};

/// The head (1.1x the first proportion, for sofa distance).
const HEAD_R: Vec3 = Vec3::new(0.143, 0.163, 0.151);

fn head_shape(fem: bool) -> impl Fn(Vec3) -> f32 + Copy {
    move |d: Vec3| {
        // A rounded skull; the jaw narrowing to a soft chin (squarer on the
        // masculine head), the back of the skull a little fuller.
        let jaw = (-d.y - 0.15).max(0.0);
        let narrow = 1.0 - jaw * if fem { 0.42 } else { 0.3 };
        let back = 1.0 + 0.06 * (-d.z).max(0.0) * d.y.max(0.0);
        kit::superellipse(
            d,
            Vec3::new(
                HEAD_R.x * narrow,
                HEAD_R.y,
                HEAD_R.z * (0.75 + 0.25 * narrow) * back,
            ),
            2.15,
        )
    }
}

pub fn build(spec: &Spec) -> (Builder, [Vec3; KP]) {
    let fem = spec.feminine;
    let bs = spec.build();
    let t = &spec.tess;
    let c = Colours::of(spec.colors);
    let pr = Proportions {
        ankle: 0.09,
        knee: 0.435,
        hip: 0.8,
        shoulder: 1.215,
        // (The chin where it was: the bigger head grows upward.)
        head: 1.445,
        sh_half: if fem { 0.14 } else { 0.176 } * bs.x,
        hip_half: if fem { 0.098 } else { 0.09 } * bs.y,
        upper: 0.245,
        fore: 0.215,
        leg_half: if fem { 0.092 } else { 0.095 } * bs.y,
    };
    let rest = pr.rest();
    let mut b = Builder::default();
    // Trousers below, the T-shirt over them.
    let base = pr.hip - 0.08;
    let keys: Vec<(f32, f32, f32)> = if fem {
        vec![
            (0.0, 0.0, 0.0),
            (0.02, 0.09, 0.07),
            (0.07, 0.155, 0.1),
            (0.13, 0.166, 0.108),
            (0.26, 0.124, 0.09),
            (0.35, 0.142, 0.112),
            (0.42, 0.15, 0.1),
            (0.47, 0.15, 0.09),
            (0.505, 0.11, 0.07),
            (0.52, 0.0, 0.0),
        ]
    } else {
        vec![
            (0.0, 0.0, 0.0),
            (0.02, 0.09, 0.07),
            (0.07, 0.148, 0.098),
            (0.13, 0.155, 0.102),
            (0.26, 0.148, 0.098),
            (0.37, 0.172, 0.11),
            (0.44, 0.18, 0.105),
            (0.48, 0.165, 0.09),
            (0.51, 0.11, 0.07),
            (0.525, 0.0, 0.0),
        ]
    };
    let top = keys[keys.len() - 1].0;
    let torso = Frame::at(Vec3::new(0.0, base, 0.0));
    let mut pants = rows(&keys, 0.0, 0.2, 10, bs.y, bs.z);
    pants[0] = (0.0, 0.0, 0.0);
    b.lathe(
        torso,
        &pants,
        t,
        Paint::cloth(c.pants),
        Bind::Rigid(kit::SPINE),
    );
    let hem = 0.135;
    let (hx, hz) = interp(&keys, hem);
    let mut shirt = vec![
        (hem - 0.004, hx * bs.y * 0.97, hz * bs.z * 0.97),
        (hem, hx * bs.y * 1.05, hz * bs.z * 1.05),
    ];
    for (h, rx, rz) in rows(&keys, hem + 0.025, top, 16, 1.0, bs.z) {
        let k = kit::sstep(0.18, 0.32, h);
        shirt.push((h, rx * (bs.y + (bs.x - bs.y) * k) * 1.03, rz * 1.03));
    }
    if let Some(l) = shirt.last_mut() {
        *l = (l.0, 0.0, 0.0);
    }
    b.lathe(
        torso,
        &shirt,
        t,
        Paint::cloth(c.shirt),
        Bind::Rigid(kit::SPINE),
    );
    // A ribbed collar in a lighter tone.
    b.lathe(
        Frame::at(Vec3::new(0.0, base + top - 0.03, 0.0)),
        &[
            (0.0, 0.064, 0.058),
            (0.01, 0.068, 0.062),
            (0.022, 0.054, 0.05),
        ],
        t,
        Paint::cloth(c.shirt.lerp(Vec3::ONE, 0.45)),
        Bind::Rigid(kit::SPINE),
    );

    // Neck, head and face.
    let sh_c = (rest[L_SH] + rest[R_SH]) * 0.5;
    let hc = Vec3::new(0.0, pr.head, 0.0);
    b.capsule(
        sh_c - Vec3::Y * 0.02,
        hc - Vec3::Y * 0.1,
        0.044,
        0.042,
        Vec3::Z,
        (1.0, 0.95),
        t,
        Paint::skin(c.skin),
        Bind::Rigid(kit::HEAD),
    );
    let hf = Frame::at(hc);
    let hr = head_shape(fem);
    let canvas = b.verts();
    b.star(hf, &hr, t, Paint::skin(c.skin), Bind::Rigid(kit::HEAD));
    // The face is drawn live on the head (face::add_live_face).
    b.face_canvas(canvas, hc);
    let face = Face {
        eye: Vec2::new(0.32, -0.05),
        eye_size: Vec2::new(0.13, 0.15),
        whites: true,
        brow_y: 0.21,
        brow_w: 0.05,
        mouth_y: -0.43,
        mouth_w: 0.15,
        nose: 0.015,
        cheeks: true,
        ears: Vec3::new(0.016, 0.032, 0.024),
    };
    face::add_live_face(&mut b, hf, &hr, &face, &c, t);
    let hat = spec.style == dadtainment_sdk::protocol::op::AV3_PAINTER;
    let hair = Hair::pick(fem, spec.long_hair, spec.variant);
    face::add_hair(&mut b, hf, &hr, hair, &c, t, hat, 0.8);

    // Arms: one limb from shoulder to wrist, bent at the elbow; a sleeve.
    for (sh, el, wr, up, fore, hand, fing) in [
        (
            L_SH,
            L_EL,
            L_WR,
            kit::L_UPPER,
            kit::L_FORE,
            kit::L_HAND,
            kit::L_FING,
        ),
        (
            R_SH,
            R_EL,
            R_WR,
            kit::R_UPPER,
            kit::R_FORE,
            kit::R_HAND,
            kit::R_FING,
        ),
    ] {
        let d = (rest[el] - rest[sh]).normalize();
        let at = pr.upper / (pr.upper + pr.fore);
        let arm = Bind::Blend {
            a: up,
            b: fore,
            p0: rest[sh],
            p1: rest[wr],
            at,
            w: 0.1,
        };
        let fr = Frame::along(rest[sh], rest[wr], Vec3::Z);
        let len = rest[sh].distance(rest[wr]);
        let n = ((len * t.per_m) as usize).max(4);
        let mut prof = vec![
            (-0.045, 0.0, 0.0),
            (-0.032, 0.032, 0.03),
            (-0.012, 0.043, 0.041),
        ];
        for i in 0..=n {
            let k = i as f32 / n as f32;
            // Upper arm, a slight elbow, the forearm tapering to the wrist.
            let r = 0.044 - 0.008 * k - 0.004 * (1.0 - ((k - at).abs() * 8.0).min(1.0))
                + 0.003 * (1.0 - ((k - 0.72).abs() * 5.0).min(1.0));
            prof.push((k * len, r, r * 0.92));
        }
        prof.push((len + 0.012, 0.026, 0.024));
        prof.push((len + 0.02, 0.0, 0.0));
        b.lathe(fr, &prof, t, Paint::skin(c.skin), arm);
        // The T-shirt's sleeve: a rounded cap over the shoulder, open at the
        // end with a hem turned in.
        let sl = 0.12;
        let sleeve = [
            (-0.056, 0.0, 0.0),
            (-0.048, 0.03, 0.028),
            (-0.03, 0.048, 0.045),
            (0.0, 0.055, 0.052),
            (sl, 0.053, 0.05),
            (sl + 0.004, 0.05, 0.047),
            (sl - 0.008, 0.041, 0.039),
        ];
        b.lathe(fr, &sleeve, t, Paint::cloth(c.shirt), Bind::Rigid(up));
        if gear::gloves(spec) {
            gear::glove(&mut b, rest[wr], d, Vec3::Z, 0.95, t, &c, fore);
        } else {
            let hfr = Frame::along(rest[wr], rest[wr] + d, Vec3::Z);
            // The mitten: the palm on the hand's joint, the fingers' half
            // on the knuckles' (they curl round a hold: limbs.rs).
            let mitten = Bind::Blend {
                a: hand,
                b: fing,
                p0: rest[wr],
                p1: rest[wr] + d * 0.128,
                at: 0.52,
                w: 0.1,
            };
            b.blob(
                Frame {
                    o: rest[wr] + d * 0.065,
                    m: hfr.m,
                },
                Vec3::new(0.027, 0.063, 0.048),
                2.6,
                t,
                Paint::skin(c.skin),
                mitten,
            );
            let th0 = rest[wr] + d * 0.03 + hfr.m * Vec3::new(0.0, 0.0, 0.03);
            b.capsule(
                th0,
                th0 + hfr.m * Vec3::new(0.0, 0.035, 0.03),
                0.015,
                0.013,
                Vec3::Z,
                (1.0, 1.0),
                t,
                Paint::skin(c.skin),
                Bind::Rigid(hand),
            );
        }
    }
    // Legs: one limb from hip to ankle, bent at the knee; sneakers.
    for (hip, kn, an, thigh, shin, foot) in [
        (L_HIP, L_KN, L_AN, kit::L_THIGH, kit::L_SHIN, kit::L_FOOT),
        (R_HIP, R_KN, R_AN, kit::R_THIGH, kit::R_SHIN, kit::R_FOOT),
    ] {
        let len = rest[hip].distance(rest[an]);
        let at = rest[hip].distance(rest[kn]) / len;
        let leg = Bind::Blend {
            a: thigh,
            b: shin,
            p0: rest[hip],
            p1: rest[an],
            at,
            w: 0.08,
        };
        let fr = Frame::along(rest[hip], rest[an], Vec3::Z);
        let n = ((len * t.per_m) as usize).max(4);
        let mut prof = vec![
            (-0.07, 0.0, 0.0),
            (-0.055, 0.05, 0.05),
            (-0.03, 0.072, 0.07),
        ];
        for i in 0..=n {
            let k = i as f32 / n as f32;
            let r = 0.076 - 0.02 * k - 0.006 * (1.0 - ((k - at).abs() * 7.0).min(1.0))
                + if fem {
                    0.004 * (1.0 - k * 3.0).max(0.0)
                } else {
                    0.0
                };
            prof.push((k * len * 0.97, r, r * 0.95));
        }
        // The trousers' hem, open over the shoe.
        prof.push((len * 0.97 + 0.004, 0.05, 0.048));
        prof.push((len * 0.97 - 0.006, 0.042, 0.04));
        b.lathe(fr, &prof, t, Paint::cloth(c.pants), leg);
        let a = rest[an];
        b.blob(
            Frame::at(a + Vec3::new(0.0, -0.035, 0.04)),
            Vec3::new(0.058, 0.05, 0.122),
            3.0,
            t,
            Paint::skin(c.shoe),
            Bind::Rigid(foot),
        );
        b.blob(
            Frame::at(a + Vec3::new(0.0, -0.072, 0.04)),
            Vec3::new(0.062, 0.02, 0.126),
            4.0,
            t,
            Paint::skin(c.sole),
            Bind::Rigid(foot),
        );
        b.capsule(
            a + Vec3::new(0.0, -0.06, 0.0),
            a + Vec3::new(0.0, 0.0, 0.0),
            0.04,
            0.04,
            Vec3::Z,
            (1.0, 1.0),
            t,
            Paint::skin(c.shoe),
            Bind::Rigid(foot),
        );
    }
    let fit = Fit {
        rest,
        head: hc,
        head_r: HEAD_R,
        chest: Vec3::new(0.0, pr.shoulder - 0.13, 0.0),
        back: 0.105 * bs.z,
        hand: 0.12,
    };
    gear::add(&mut b, spec, &c, &fit);
    (b, rest)
}
