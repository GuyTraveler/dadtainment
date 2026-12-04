//! Design 2, Mannequin: a sleek, sporty artist's mannequin about seven
//! heads tall. A faceless egg of a head with sculpted hair, a satin suit
//! in the player's colour, every segment a smooth separate form with a
//! dark ball joint showing between them. Nothing on it is meant to look
//! like skin stretching, so no pose (however noisy) can look broken; the
//! figure reads as a designed object, not a near-miss of a person.

use bevy::prelude::*;

use super::face::{self, Hair};
use super::gear::{self, Fit};
use super::kit::{self, Bind, Builder, Frame, Paint};
use super::toy::rows;
use super::{Colours, Proportions, Spec};
use crate::scene3d::avatar::{
    KP, L_AN, L_EL, L_HIP, L_KN, L_SH, L_WR, R_AN, R_EL, R_HIP, R_KN, R_SH, R_WR,
};

const HEAD_R: Vec3 = Vec3::new(0.09, 0.118, 0.1);

fn head_r(d: Vec3) -> f32 {
    // An egg: narrower toward the chin.
    let taper = 1.0 - 0.16 * (-d.y).max(0.0).powf(1.4);
    kit::superellipse(
        d,
        Vec3::new(HEAD_R.x * taper, HEAD_R.y, HEAD_R.z * (taper * 0.5 + 0.5)),
        2.0,
    )
}

pub fn build(spec: &Spec) -> (Builder, [Vec3; KP]) {
    let fem = spec.feminine;
    let bs = spec.build();
    let t = &spec.tess;
    let c = Colours::of(spec.colors);
    let joint = Paint::skin(Vec3::new(0.05, 0.05, 0.06));
    let suit = Paint::skin(c.shirt);
    let pr = Proportions {
        ankle: 0.09,
        knee: 0.485,
        hip: 0.9,
        shoulder: 1.4,
        head: 1.615,
        sh_half: if fem { 0.148 } else { 0.19 } * bs.x,
        hip_half: if fem { 0.1 } else { 0.092 } * bs.y,
        upper: 0.27,
        fore: 0.245,
        leg_half: if fem { 0.095 } else { 0.098 } * bs.y,
    };
    let rest = pr.rest();
    let mut b = Builder::default();
    // Chest piece (waist to shoulders) and pelvis piece, a ball between.
    let waist_y = 1.07;
    let chest: Vec<(f32, f32, f32)> = if fem {
        vec![
            (0.0, 0.0, 0.0),
            (0.012, 0.09, 0.07),
            (0.05, 0.118, 0.088),
            (0.16, 0.14, 0.112),
            (0.24, 0.152, 0.11),
            (0.3, 0.162, 0.095),
            (0.345, 0.135, 0.08),
            (0.37, 0.07, 0.05),
            (0.375, 0.0, 0.0),
        ]
    } else {
        vec![
            (0.0, 0.0, 0.0),
            (0.012, 0.1, 0.075),
            (0.05, 0.13, 0.09),
            (0.16, 0.168, 0.11),
            (0.25, 0.195, 0.112),
            (0.3, 0.198, 0.1),
            (0.345, 0.155, 0.085),
            (0.37, 0.07, 0.05),
            (0.375, 0.0, 0.0),
        ]
    };
    let mut ch = rows(&chest, 0.0, 0.375, 16, bs.x, bs.z);
    ch[0] = (0.0, 0.0, 0.0);
    b.lathe(
        Frame::at(Vec3::new(0.0, waist_y + 0.025, 0.0)),
        &ch,
        t,
        suit,
        Bind::Rigid(kit::SPINE),
    );
    b.blob(
        Frame::at(Vec3::new(0.0, waist_y, 0.0)),
        Vec3::new(0.085, 0.05, 0.068) * Vec3::new(bs.x, 1.0, bs.z),
        2.0,
        t,
        joint,
        Bind::Rigid(kit::SPINE),
    );
    let pelvis: Vec<(f32, f32, f32)> = if fem {
        vec![
            (0.0, 0.0, 0.0),
            (0.02, 0.09, 0.075),
            (0.07, 0.165, 0.11),
            (0.13, 0.17, 0.112),
            (0.19, 0.13, 0.095),
            (0.215, 0.07, 0.06),
            (0.22, 0.0, 0.0),
        ]
    } else {
        vec![
            (0.0, 0.0, 0.0),
            (0.02, 0.09, 0.075),
            (0.07, 0.15, 0.105),
            (0.13, 0.155, 0.108),
            (0.19, 0.13, 0.095),
            (0.215, 0.07, 0.06),
            (0.22, 0.0, 0.0),
        ]
    };
    let mut pv = rows(&pelvis, 0.0, 0.22, 12, bs.y, bs.z);
    pv[0] = (0.0, 0.0, 0.0);
    b.lathe(
        Frame::at(Vec3::new(0.0, pr.hip - 0.085, 0.0)),
        &pv,
        t,
        suit,
        Bind::Rigid(kit::SPINE),
    );
    // Neck (a joint), the head in the player's skin tone, sculpted hair.
    let sh_c = (rest[L_SH] + rest[R_SH]) * 0.5;
    let hc = Vec3::new(0.0, pr.head, 0.0);
    b.capsule(
        sh_c - Vec3::Y * 0.02,
        hc - Vec3::Y * 0.09,
        0.042,
        0.038,
        Vec3::Z,
        (1.0, 1.0),
        t,
        joint,
        Bind::Rigid(kit::HEAD),
    );
    let hf = Frame::at(hc);
    b.star(hf, &head_r, t, Paint::skin(c.skin), Bind::Rigid(kit::HEAD));
    let hat = spec.style == dadtainment_sdk::protocol::op::AV3_PAINTER;
    let hair = Hair::pick(fem, spec.long_hair, spec.variant);
    face::add_hair(&mut b, hf, &head_r, hair, &c, t, hat, 0.55);
    // Limbs: tapered forms between ball joints.
    for (sh, el, wr, up, fore) in [
        (L_SH, L_EL, L_WR, kit::L_UPPER, kit::L_FORE),
        (R_SH, R_EL, R_WR, kit::R_UPPER, kit::R_FORE),
    ] {
        let d = (rest[el] - rest[sh]).normalize();
        b.blob(
            Frame::at(rest[sh]),
            Vec3::splat(0.058),
            2.0,
            t,
            joint,
            Bind::Rigid(up),
        );
        b.capsule(
            rest[sh] + d * 0.05,
            rest[el] - d * 0.035,
            0.05,
            0.036,
            Vec3::Z,
            (1.0, 0.95),
            t,
            suit,
            Bind::Rigid(up),
        );
        b.blob(
            Frame::at(rest[el]),
            Vec3::splat(0.036),
            2.0,
            t,
            joint,
            Bind::Rigid(fore),
        );
        b.capsule(
            rest[el] + d * 0.03,
            rest[wr] - d * 0.03,
            0.038,
            0.027,
            Vec3::Z,
            (1.0, 0.95),
            t,
            suit,
            Bind::Rigid(fore),
        );
        if gear::gloves(spec) {
            gear::glove(&mut b, rest[wr], d, Vec3::Z, 0.85, t, &c, fore);
        } else {
            b.blob(
                Frame::at(rest[wr]),
                Vec3::splat(0.027),
                2.0,
                t,
                joint,
                Bind::Rigid(fore),
            );
            let fr = Frame::along(rest[wr], rest[wr] + d, Vec3::Z);
            b.blob(
                Frame {
                    o: rest[wr] + d * 0.075,
                    m: fr.m,
                },
                Vec3::new(0.022, 0.06, 0.042),
                2.6,
                t,
                Paint::skin(c.skin),
                Bind::Rigid(fore),
            );
            let th0 = rest[wr] + d * 0.035 + fr.m * Vec3::new(0.0, 0.0, 0.028);
            b.capsule(
                th0,
                th0 + fr.m * Vec3::new(0.0, 0.04, 0.022),
                0.013,
                0.011,
                Vec3::Z,
                (1.0, 1.0),
                t,
                Paint::skin(c.skin),
                Bind::Rigid(fore),
            );
        }
    }
    for (hip, kn, an, thigh, shin, foot) in [
        (L_HIP, L_KN, L_AN, kit::L_THIGH, kit::L_SHIN, kit::L_FOOT),
        (R_HIP, R_KN, R_AN, kit::R_THIGH, kit::R_SHIN, kit::R_FOOT),
    ] {
        let d = (rest[kn] - rest[hip]).normalize();
        b.blob(
            Frame::at(rest[hip]),
            Vec3::splat(0.07),
            2.0,
            t,
            joint,
            Bind::Rigid(thigh),
        );
        b.capsule(
            rest[hip] + d * 0.06,
            rest[kn] - d * 0.045,
            0.075,
            0.05,
            Vec3::Z,
            (1.0, 0.95),
            t,
            suit,
            Bind::Rigid(thigh),
        );
        b.blob(
            Frame::at(rest[kn]),
            Vec3::splat(0.05),
            2.0,
            t,
            joint,
            Bind::Rigid(shin),
        );
        b.capsule(
            rest[kn] + d * 0.045,
            rest[an] + Vec3::Y * 0.035,
            0.052,
            0.034,
            Vec3::Z,
            (1.0, 0.95),
            t,
            suit,
            Bind::Rigid(shin),
        );
        b.blob(
            Frame::at(rest[an]),
            Vec3::splat(0.034),
            2.0,
            t,
            joint,
            Bind::Rigid(foot),
        );
        let a = rest[an];
        b.blob(
            Frame::at(a + Vec3::new(0.0, -0.045, 0.045)),
            Vec3::new(0.048, 0.04, 0.118),
            3.0,
            t,
            Paint::skin(c.shoe),
            Bind::Rigid(foot),
        );
        b.blob(
            Frame::at(a + Vec3::new(0.0, -0.078, 0.045)),
            Vec3::new(0.05, 0.014, 0.12),
            4.0,
            t,
            joint,
            Bind::Rigid(foot),
        );
    }
    let fit = Fit {
        rest,
        head: hc,
        head_r: HEAD_R,
        chest: Vec3::new(0.0, 1.25, 0.0),
        back: 0.11 * bs.z,
        hand: 0.13,
    };
    gear::add(&mut b, spec, &c, &fit);
    (b, rest)
}
