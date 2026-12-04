//! The games' functional gear on any design (not costumes): the hiker's
//! pack, the flyer's wings, the painter's cap and bucket, the boxer's
//! gloves.

use bevy::prelude::*;
use dadtainment_sdk::protocol::op;

use super::kit::{self, Bind, Builder, Frame, Paint, Tess};
use super::{Colours, Spec};
use crate::scene3d::avatar::{KP, L_EL, L_SH, L_WR, R_EL, R_SH, R_WR};

/// Where a design's gear goes.
pub struct Fit {
    pub rest: [Vec3; KP],
    /// The head's centre and half-extents (x wide, y tall, z deep).
    pub head: Vec3,
    pub head_r: Vec3,
    /// The chest's centre and its depth to the back.
    pub chest: Vec3,
    pub back: f32,
    /// The hands' length past the wrist.
    pub hand: f32,
}

/// Whether the hands are gloves (the boxer).
pub fn gloves(spec: &Spec) -> bool {
    spec.style == op::AV3_BOXER
}

pub fn add(b: &mut Builder, spec: &Spec, c: &Colours, fit: &Fit) {
    let t = &spec.tess;
    let h = fit.head;
    let r = fit.head_r;
    let band = Vec3::new(0.12, 0.07, 0.04);
    match spec.style {
        op::AV3_EXPLORER => {
            // A pack on the back, straps over the shoulders.
            let pack = fit.chest - Vec3::Z * (fit.back + 0.07) - Vec3::Y * 0.04;
            b.blob(
                Frame::at(pack),
                Vec3::new(0.15, 0.18, 0.08),
                3.5,
                t,
                Paint::cloth(Vec3::new(0.35, 0.22, 0.11)),
                Bind::Rigid(kit::SPINE),
            );
            b.blob(
                Frame::at(pack + Vec3::new(0.0, -0.06, -0.075)),
                Vec3::new(0.11, 0.07, 0.035),
                3.0,
                t,
                Paint::cloth(band * 1.6),
                Bind::Rigid(kit::SPINE),
            );
        }
        op::AV3_PAINTER => {
            // A cap in the player's colour, its visor to the front.
            let base = h + Vec3::Y * r.y * 0.2;
            let cap = [
                (0.0, r.x * 1.04, r.z * 1.04),
                (r.y * 0.45, r.x * 0.95, r.z * 0.97),
                (r.y * 0.8, r.x * 0.6, r.z * 0.65),
                (r.y * 0.9, 0.0, 0.0),
            ];
            b.lathe(
                Frame::at(base),
                &cap,
                t,
                Paint::cloth(c.shirt),
                Bind::Rigid(kit::HEAD),
            );
            b.blob(
                Frame::at(base + Vec3::new(0.0, 0.005, r.z * 1.05)),
                Vec3::new(r.x * 0.75, 0.012, r.z * 0.55),
                2.5,
                t,
                Paint::cloth(c.shirt * 0.8),
                Bind::Rigid(kit::HEAD),
            );
            b.blob(
                Frame::at(base + Vec3::Y * r.y * 0.9),
                Vec3::splat(0.022),
                2.0,
                t,
                Paint::cloth(c.white),
                Bind::Rigid(kit::HEAD),
            );
            // A paint bucket hanging from the right hand.
            let d = (fit.rest[R_WR] - fit.rest[R_EL]).normalize();
            let grip = fit.rest[R_WR] + d * fit.hand * 0.6;
            let top = grip + Vec3::NEG_Y * 0.04;
            let bucket = [
                (-0.17, 0.0, 0.0),
                (-0.17, 0.07, 0.07),
                (-0.02, 0.085, 0.085),
                (0.0, 0.088, 0.088),
                (0.0, 0.07, 0.07),
                (-0.012, 0.0, 0.0),
            ];
            b.lathe(
                Frame::at(top),
                &bucket,
                t,
                Paint::skin(Vec3::splat(0.7)),
                Bind::Rigid(kit::R_FORE),
            );
            b.blob(
                Frame::at(top + Vec3::NEG_Y * 0.004),
                Vec3::new(0.07, 0.01, 0.07),
                2.0,
                t,
                Paint::skin(c.shirt),
                Bind::Rigid(kit::R_FORE),
            );
        }
        op::AV3_BOXER => {
            // A headband in the player's colour (the gloves are the hands).
            let base = h + Vec3::Y * r.y * 0.25;
            let ring = [
                (0.0, r.x * 1.03, r.z * 1.03),
                (r.y * 0.22, r.x * 1.0, r.z * 1.0),
            ];
            b.lathe(
                Frame::at(base),
                &ring,
                t,
                Paint::cloth(c.shirt),
                Bind::Rigid(kit::HEAD),
            );
        }
        op::AV3_FLYER => {
            // Wings: light membranes along the arms' undersides.
            for (sh, el, wr, up, fore) in [
                (L_SH, L_EL, L_WR, kit::L_UPPER, kit::L_FORE),
                (R_SH, R_EL, R_WR, kit::R_UPPER, kit::R_FORE),
            ] {
                let rr = &fit.rest;
                let out = (rr[wr] - rr[sh]).normalize();
                let mut below = Vec3::Z.cross(out).normalize_or(Vec3::NEG_Y);
                if below.y > 0.0 {
                    below = -below;
                }
                let rot = Quat::from_mat3(&Mat3::from_cols(out, below, out.cross(below)));
                let wing = Paint::cloth(Vec3::new(0.9, 0.9, 0.95));
                let a_len = rr[sh].distance(rr[el]);
                let f_len = rr[el].distance(rr[wr]);
                b.blob(
                    Frame::rotated((rr[sh] + rr[el]) * 0.5 + below * 0.13 - Vec3::Z * 0.03, rot),
                    Vec3::new(a_len * 0.55, 0.13, 0.012),
                    3.0,
                    t,
                    wing,
                    Bind::Rigid(up),
                );
                b.blob(
                    Frame::rotated((rr[el] + rr[wr]) * 0.5 + below * 0.1 - Vec3::Z * 0.03, rot),
                    Vec3::new(f_len * 0.6, 0.09, 0.01),
                    3.0,
                    t,
                    wing,
                    Bind::Rigid(fore),
                );
            }
        }
        _ => {}
    }
}

/// The boxer's glove on a wrist (`d` along the forearm).
pub fn glove(
    b: &mut Builder,
    wr: Vec3,
    d: Vec3,
    front: Vec3,
    scale: f32,
    t: &Tess,
    c: &Colours,
    bone: u16,
) {
    let fr = Frame::along(wr, wr + d, front);
    let fist = Frame {
        o: wr + d * 0.08 * scale,
        m: fr.m,
    };
    b.blob(
        fist,
        Vec3::new(0.075, 0.09, 0.075) * scale,
        2.4,
        t,
        Paint::skin(c.shirt),
        Bind::Rigid(bone),
    );
    b.blob(
        Frame {
            o: wr + d * 0.005,
            m: fr.m,
        },
        Vec3::new(0.06, 0.035, 0.06) * scale,
        2.0,
        t,
        Paint::cloth(c.white),
        Bind::Rigid(bone),
    );
}
