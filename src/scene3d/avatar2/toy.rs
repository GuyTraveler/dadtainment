//! Design 1, Toy: a chunky toy figure about four heads tall. A big round
//! head with a simple drawn-on face (dark oval eyes with a catch-light, a
//! smile, brows, cheeks), a bean of a body, mitten hands and chunky
//! shoes. Every limb segment is a capsule whose end is a ball on its
//! joint, wholly on its own bone: the segments turn in their sockets and
//! never stretch or crease, whatever the tracker does.

use bevy::prelude::*;

use super::face::{self, Face, Hair};
use super::gear::{self, Fit};
use super::kit::{self, Bind, Builder, Frame, Paint};
use super::{Colours, Proportions, Spec};
use crate::scene3d::avatar::{
    KP, L_AN, L_EL, L_HIP, L_KN, L_SH, L_WR, R_AN, R_EL, R_HIP, R_KN, R_SH, R_WR,
};

/// The head's half-extents.
const HEAD_R: Vec3 = Vec3::new(0.205, 0.192, 0.188);

pub fn head_r(d: Vec3) -> f32 {
    // A rounded ball, a touch fuller at the cheeks.
    let r = kit::superellipse(d, HEAD_R, 2.25);
    r * (1.0 + 0.04 * (1.0 - (d.y + 0.25).abs() * 2.0).max(0.0) * d.z.max(0.0))
}

/// Interpolates a (height, half-width, half-depth) profile.
pub fn interp(keys: &[(f32, f32, f32)], h: f32) -> (f32, f32) {
    if h <= keys[0].0 {
        return (keys[0].1, keys[0].2);
    }
    for w in keys.windows(2) {
        if h <= w[1].0 {
            let k = (h - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
            let k = k * k * (3.0 - 2.0 * k);
            return (
                w[0].1 + (w[1].1 - w[0].1) * k,
                w[0].2 + (w[1].2 - w[0].2) * k,
            );
        }
    }
    let l = keys[keys.len() - 1];
    (l.1, l.2)
}

/// A torso's profile rows between two heights (`n` rows), scaled.
pub fn rows(
    keys: &[(f32, f32, f32)],
    from: f32,
    to: f32,
    n: usize,
    sx: f32,
    sz: f32,
) -> Vec<(f32, f32, f32)> {
    (0..=n)
        .map(|i| {
            let h = from + (to - from) * i as f32 / n as f32;
            let (rx, rz) = interp(keys, h);
            (h, rx * sx, rz * sz)
        })
        .collect()
}

pub fn build(spec: &Spec) -> (Builder, [Vec3; KP]) {
    let fem = spec.feminine;
    let bs = spec.build();
    let t = &spec.tess;
    let c = Colours::of(spec.colors);
    let pr = Proportions {
        ankle: 0.1,
        knee: 0.33,
        hip: 0.585,
        shoulder: 0.99,
        head: 1.255,
        sh_half: if fem { 0.142 } else { 0.176 } * bs.x,
        hip_half: if fem { 0.098 } else { 0.092 } * bs.y,
        upper: 0.21,
        fore: 0.185,
        leg_half: if fem { 0.09 } else { 0.092 } * bs.y,
    };
    let rest = pr.rest();
    let mut b = Builder::default();

    // The body: shorts below, the shirt (its hem a lip over them) above.
    let base = pr.hip - 0.085;
    let keys: Vec<(f32, f32, f32)> = if fem {
        vec![
            (0.0, 0.0, 0.0),
            (0.02, 0.1, 0.075),
            (0.065, 0.16, 0.11),
            (0.13, 0.172, 0.118),
            (0.25, 0.145, 0.105),
            (0.36, 0.158, 0.118),
            (0.44, 0.172, 0.112),
            (0.49, 0.15, 0.1),
            (0.52, 0.09, 0.068),
            (0.53, 0.0, 0.0),
        ]
    } else {
        vec![
            (0.0, 0.0, 0.0),
            (0.02, 0.1, 0.075),
            (0.065, 0.155, 0.108),
            (0.13, 0.165, 0.114),
            (0.25, 0.163, 0.11),
            (0.37, 0.188, 0.12),
            (0.45, 0.198, 0.118),
            (0.5, 0.165, 0.1),
            (0.525, 0.09, 0.068),
            (0.535, 0.0, 0.0),
        ]
    };
    let (sx_lo, sx_hi, sz) = (bs.y, bs.x, bs.z);
    let torso = Frame::at(Vec3::new(0.0, base, 0.0));
    let mut pants = rows(&keys, 0.0, 0.2, 10, sx_lo, sz);
    pants[0] = (0.0, 0.0, 0.0);
    b.lathe(
        torso,
        &pants,
        t,
        Paint::cloth(c.pants),
        Bind::Rigid(kit::SPINE),
    );
    let mut shirt = vec![];
    let hem = 0.135;
    let (hx, hz) = interp(&keys, hem);
    shirt.push((hem - 0.004, hx * sx_lo * 0.97, hz * sz * 0.97));
    shirt.push((hem, hx * sx_lo * 1.06, hz * sz * 1.06));
    let upper_rows = rows(&keys, hem + 0.03, 0.535, 14, 1.0, sz);
    for (h, rx, rz) in upper_rows {
        let k = kit::sstep(0.18, 0.3, h);
        shirt.push((h, rx * (sx_lo + (sx_hi - sx_lo) * k) * 1.03, rz * 1.03));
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
    // A collar ring in white.
    let collar = Frame::at(Vec3::new(0.0, base + 0.505, 0.0));
    b.lathe(
        collar,
        &[
            (0.0, 0.082, 0.07),
            (0.012, 0.086, 0.074),
            (0.026, 0.066, 0.058),
        ],
        t,
        Paint::cloth(c.white),
        Bind::Rigid(kit::SPINE),
    );

    // Neck and head.
    let sh_c = (rest[L_SH] + rest[R_SH]) * 0.5;
    let hc = Vec3::new(0.0, pr.head, 0.0);
    b.capsule(
        sh_c,
        hc - Vec3::Y * 0.1,
        0.06,
        0.058,
        Vec3::Z,
        (1.0, 1.0),
        t,
        Paint::skin(c.skin),
        Bind::Rigid(kit::HEAD),
    );
    let hf = Frame::at(hc);
    b.star(hf, &head_r, t, Paint::skin(c.skin), Bind::Rigid(kit::HEAD));
    let face = Face {
        eye: Vec2::new(0.31, -0.04),
        eye_size: Vec2::new(0.078, 0.112),
        whites: false,
        brow_y: 0.2,
        brow_w: 0.045,
        mouth_y: -0.3,
        mouth_w: 0.13,
        nose: 0.012,
        cheeks: true,
        ears: Vec3::new(0.022, 0.042, 0.032),
    };
    face::add_face(&mut b, hf, &head_r, &face, &c, fem, t);
    let hat = spec.style == dadtainment_sdk::protocol::op::AV3_PAINTER;
    let hair = Hair::pick(fem, spec.long_hair, spec.variant);
    face::add_hair(&mut b, hf, &head_r, hair, &c, t, hat, 1.0);

    // Arms: a puffed sleeve, then skin; mitten hands with a thumb.
    for (sh, el, wr, up, fore) in [
        (L_SH, L_EL, L_WR, kit::L_UPPER, kit::L_FORE),
        (R_SH, R_EL, R_WR, kit::R_UPPER, kit::R_FORE),
    ] {
        let d = (rest[el] - rest[sh]).normalize();
        // A T-shirt sleeve: a rounded cap on the shoulder, open with a hem.
        let sleeve = [
            (-0.066, 0.0, 0.0),
            (-0.056, 0.036, 0.034),
            (-0.034, 0.058, 0.056),
            (0.0, 0.066, 0.063),
            (0.1, 0.064, 0.061),
            (0.104, 0.06, 0.057),
            (0.094, 0.05, 0.047),
        ];
        b.lathe(
            Frame::along(rest[sh], rest[el], Vec3::Z),
            &sleeve,
            t,
            Paint::cloth(c.shirt),
            Bind::Rigid(up),
        );
        b.capsule(
            rest[sh],
            rest[el],
            0.05,
            0.047,
            Vec3::Z,
            (1.0, 1.0),
            t,
            Paint::skin(c.skin),
            Bind::Rigid(up),
        );
        b.capsule(
            rest[el],
            rest[wr],
            0.047,
            0.043,
            Vec3::Z,
            (1.0, 1.0),
            t,
            Paint::skin(c.skin),
            Bind::Rigid(fore),
        );
        if gear::gloves(spec) {
            gear::glove(&mut b, rest[wr], d, Vec3::Z, 1.05, t, &c, fore);
        } else {
            let fr = Frame::along(rest[wr], rest[wr] + d, Vec3::Z);
            let palm = Frame {
                o: rest[wr] + d * 0.06,
                m: fr.m,
            };
            b.blob(
                palm,
                Vec3::new(0.036, 0.068, 0.056),
                2.5,
                t,
                Paint::skin(c.skin),
                Bind::Rigid(fore),
            );
            let th0 = rest[wr] + d * 0.035 + fr.m * Vec3::new(0.0, 0.0, 0.035);
            b.capsule(
                th0,
                th0 + fr.m * Vec3::new(0.0, 0.035, 0.03),
                0.019,
                0.017,
                Vec3::Z,
                (1.0, 1.0),
                t,
                Paint::skin(c.skin),
                Bind::Rigid(fore),
            );
        }
    }
    // Legs: trousers to the ankle; chunky shoes on the feet's bones.
    for (hip, kn, an, thigh, shin, foot) in [
        (L_HIP, L_KN, L_AN, kit::L_THIGH, kit::L_SHIN, kit::L_FOOT),
        (R_HIP, R_KN, R_AN, kit::R_THIGH, kit::R_SHIN, kit::R_FOOT),
    ] {
        b.capsule(
            rest[hip],
            rest[kn],
            0.084,
            0.072,
            Vec3::Z,
            (1.0, 1.0),
            t,
            Paint::cloth(c.pants),
            Bind::Rigid(thigh),
        );
        b.capsule(
            rest[kn],
            rest[an] + Vec3::Y * 0.01,
            0.07,
            0.063,
            Vec3::Z,
            (1.0, 1.0),
            t,
            Paint::cloth(c.pants),
            Bind::Rigid(shin),
        );
        let a = rest[an];
        b.blob(
            Frame::at(a + Vec3::new(0.0, -0.04, 0.035)),
            Vec3::new(0.07, 0.055, 0.118),
            3.0,
            t,
            Paint::skin(c.shoe),
            Bind::Rigid(foot),
        );
        b.blob(
            Frame::at(a + Vec3::new(0.0, -0.077, 0.035)),
            Vec3::new(0.074, 0.024, 0.122),
            4.0,
            t,
            Paint::skin(c.sole),
            Bind::Rigid(foot),
        );
    }
    let fit = Fit {
        rest,
        head: hc,
        head_r: HEAD_R,
        chest: Vec3::new(0.0, pr.shoulder - 0.15, 0.0),
        back: 0.12 * bs.z,
        hand: 0.11,
    };
    gear::add(&mut b, spec, &c, &fit);
    (b, rest)
}
