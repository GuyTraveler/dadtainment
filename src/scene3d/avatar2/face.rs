//! Drawn-on faces and sculpted hair for the designs with a face (Toy,
//! Cartoon): every feature a decal or stroke hugging the head's own
//! surface (no floating discs, no z-fighting), in angles from the front.

use bevy::prelude::*;

use super::Colours;
use super::kit::{self, Bind, Builder, Frame, Paint, Tess, sstep};

/// A face's design (angles in radians from the head's front: yaw right,
/// pitch up).
#[derive(Clone, Copy)]
pub struct Face {
    pub eye: Vec2,
    pub eye_size: Vec2,
    /// Whites with a coloured iris (Cartoon) or a single dark oval (Toy).
    pub whites: bool,
    pub brow_y: f32,
    pub brow_w: f32,
    pub mouth_y: f32,
    pub mouth_w: f32,
    pub nose: f32,
    pub cheeks: bool,
    pub ears: Vec3,
}

pub fn add_face(
    b: &mut Builder,
    fr: Frame,
    r: &dyn Fn(Vec3) -> f32,
    face: &Face,
    c: &Colours,
    fem: bool,
    t: &Tess,
) {
    let head = Bind::Rigid(kit::HEAD);
    let lo = t.boxy || t.around < 10;
    for s in [-1.0f32, 1.0] {
        let at = Vec2::new(face.eye.x * s, face.eye.y);
        let es = face.eye_size * if fem { 1.06 } else { 1.0 };
        if face.whites {
            b.decal(fr, r, at, es, 0.0, 0.0015, Paint::gloss(c.white), head);
            let iris = Vec2::new(at.x - s * es.x * 0.08, at.y - es.y * 0.08);
            b.decal(
                fr,
                r,
                iris,
                es * Vec2::new(0.68, 0.7),
                0.0,
                0.0028,
                Paint::gloss(Vec3::new(0.09, 0.05, 0.025)),
                head,
            );
            b.decal(
                fr,
                r,
                iris,
                es * Vec2::new(0.36, 0.38),
                0.0,
                0.0038,
                Paint::gloss(c.ink),
                head,
            );
            b.decal(
                fr,
                r,
                iris + Vec2::new(-es.x * 0.25, es.y * 0.28),
                es * 0.17,
                0.0,
                0.0048,
                Paint::detail(Vec3::ONE),
                head,
            );
            // The upper lid line.
            let lid = [
                at + Vec2::new(-es.x * 1.05, es.y * 0.25),
                at + Vec2::new(0.0, es.y * 1.25),
                at + Vec2::new(es.x * 1.05, es.y * 0.25),
            ];
            b.stroke(
                fr,
                r,
                &lid,
                if fem { 0.03 } else { 0.022 },
                0.0042,
                Paint::detail(c.ink),
                head,
            );
        } else {
            b.decal(fr, r, at, es, 0.0, 0.0015, Paint::gloss(c.ink), head);
            b.decal(
                fr,
                r,
                at + Vec2::new(-es.x * 0.3, es.y * 0.38),
                es * 0.3,
                0.0,
                0.003,
                Paint::detail(Vec3::ONE),
                head,
            );
            if !lo {
                b.decal(
                    fr,
                    r,
                    at + Vec2::new(es.x * 0.3, -es.y * 0.4),
                    es * 0.13,
                    0.0,
                    0.003,
                    Paint::detail(Vec3::splat(0.7)),
                    head,
                );
            }
        }
        if fem {
            // Lashes: two flicks at the outer corner.
            let o = at + Vec2::new(s * es.x * 0.85, es.y * 0.5);
            b.stroke(
                fr,
                r,
                &[
                    o,
                    o + Vec2::new(s * 0.035, 0.03),
                    o + Vec2::new(s * 0.08, 0.05),
                ],
                0.034,
                0.0045,
                Paint::detail(c.ink),
                head,
            );
            let o2 = at + Vec2::new(s * es.x * 0.4, es.y * 0.92);
            b.stroke(
                fr,
                r,
                &[
                    o2,
                    o2 + Vec2::new(s * 0.03, 0.04),
                    o2 + Vec2::new(s * 0.06, 0.06),
                ],
                0.03,
                0.0045,
                Paint::detail(c.ink),
                head,
            );
        }
        // Brows (the hair's colour, a little darker).
        let bw = face.brow_w * if fem { 0.7 } else { 1.0 };
        let brow = [
            Vec2::new(s * (face.eye.x - es.x * 1.1), face.brow_y - 0.01),
            Vec2::new(s * face.eye.x, face.brow_y + 0.04),
            Vec2::new(s * (face.eye.x + es.x * 1.25), face.brow_y - 0.005),
        ];
        b.stroke(fr, r, &brow, bw, 0.002, Paint::detail(c.hair * 0.7), head);
        if face.cheeks {
            let blush = c.skin.lerp(Vec3::new(0.85, 0.25, 0.28), 0.3);
            b.decal(
                fr,
                r,
                Vec2::new(s * (face.eye.x + 0.16), face.eye.y - es.y - 0.09),
                Vec2::new(0.1, 0.06),
                0.0,
                0.0008,
                Paint::detail(blush),
                head,
            );
        }
        if face.ears.x > 0.0 {
            let d = Vec3::new(s, -0.05, -0.1).normalize();
            let p = d * r(d);
            b.blob(
                Frame {
                    o: fr.o + fr.m * p,
                    m: fr.m,
                },
                face.ears,
                2.2,
                t,
                Paint::skin(c.skin),
                head,
            );
        }
    }
    // The mouth: a smile.
    let w = face.mouth_w * if fem { 0.82 } else { 1.0 };
    let smile = [
        Vec2::new(-w, face.mouth_y + 0.03),
        Vec2::new(0.0, face.mouth_y - 0.06),
        Vec2::new(w, face.mouth_y + 0.03),
    ];
    let lip = if fem {
        Vec3::new(0.55, 0.1, 0.14)
    } else {
        Vec3::new(0.32, 0.06, 0.06)
    };
    b.stroke(
        fr,
        r,
        &smile,
        if fem { 0.045 } else { 0.038 },
        0.0015,
        Paint::detail(lip),
        head,
    );
    if face.nose > 0.0 {
        let d = Vec3::new(0.0, (face.eye.y + face.mouth_y) * 0.5 - 0.02, 1.0).normalize();
        let p = d * (r(d) - face.nose * 0.3);
        b.blob(
            Frame {
                o: fr.o + fr.m * p,
                m: fr.m,
            },
            Vec3::new(face.nose, face.nose * 0.85, face.nose * 0.9),
            2.0,
            t,
            Paint::skin(c.skin),
            head,
        );
    }
}

/// The Cartoon's live face: the eyes, brows, mouth and cheeks are drawn by
/// the shader on the head's canvas (kit::Builder::face_canvas; their
/// layout and moods in avatar_rim.wgsl, their life in life.rs); only the
/// ears and the nose are modelled. The nose is a soft bump: its normals
/// lean toward the head's, and it gets no rim (a small sphere's edge
/// would catch a bright ring under the neon finish's rim).
pub fn add_live_face(
    b: &mut Builder,
    fr: Frame,
    r: &dyn Fn(Vec3) -> f32,
    face: &Face,
    c: &Colours,
    t: &Tess,
) {
    let head = Bind::Rigid(kit::HEAD);
    if face.ears.x > 0.0 {
        for s in [-1.0f32, 1.0] {
            let d = Vec3::new(s, -0.05, -0.1).normalize();
            let p = d * r(d);
            b.blob(
                Frame {
                    o: fr.o + fr.m * p,
                    m: fr.m,
                },
                face.ears,
                2.2,
                t,
                Paint::skin(c.skin),
                head,
            );
        }
    }
    if face.nose > 0.0 {
        let d = Vec3::new(0.0, (face.eye.y + face.mouth_y) * 0.5 - 0.02, 1.0).normalize();
        let p = d * (r(d) - face.nose * 0.3);
        let from = b.verts();
        // (No outline either: the hull would ring it in the player's colour.)
        b.blob(
            Frame {
                o: fr.o + fr.m * p,
                m: fr.m,
            },
            Vec3::new(face.nose, face.nose * 0.85, face.nose * 0.9),
            2.0,
            t,
            Paint {
                line: 0.0,
                ..Paint::skin(c.skin)
            },
            head,
        );
        b.lean_normals(from, fr.m * d, 0.55);
        b.no_rim(from);
    }
}

/// Hairstyles.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Hair {
    /// Short, swept up at the front.
    Swoop,
    /// A short crop with a side fringe.
    Crop,
    /// Pulled back into a ponytail.
    Ponytail,
    /// A chin-length bob.
    Bob,
    /// Long, past the shoulders.
    Long,
    /// Nothing (a hat or a helmet covers it).
    None,
}

impl Hair {
    pub fn pick(fem: bool, long: bool, variant: u8) -> Hair {
        match (fem, long, variant % 2) {
            (true, true, _) => Hair::Long,
            (true, false, 0) => Hair::Ponytail,
            (true, false, _) => Hair::Long,
            (false, true, _) => Hair::Bob,
            (false, false, 0) => Hair::Swoop,
            (false, false, _) => Hair::Crop,
        }
    }
}

/// Hair as a shell over the head `r` (its centre `fr`), `scale` the head's
/// size (1: about 0.2 m across).
pub fn add_hair(
    b: &mut Builder,
    fr: Frame,
    r: &dyn Fn(Vec3) -> f32,
    style: Hair,
    c: &Colours,
    t: &Tess,
    flat: bool,
    scale: f32,
) {
    if style == Hair::None {
        return;
    }
    let head = Bind::Rigid(kit::HEAD);
    let paint = Paint::cloth(c.hair);
    // Hairline: (front, ears, back) pitches, blended by the yaw's cosine.
    let (front, side, back) = match style {
        Hair::Swoop => (0.42, 0.26, -0.7),
        Hair::Crop => (0.5, 0.3, -0.62),
        Hair::Ponytail => (0.42, -0.02, -0.72),
        Hair::Bob => (0.36, -0.7, -0.85),
        Hair::Long => (0.38, -0.55, -0.9),
        Hair::None => (0.0, 0.0, 0.0),
    };
    let side_part = matches!(style, Hair::Bob | Hair::Long);
    let hairline = move |yaw: f32| -> f32 {
        let c = yaw.cos();
        let mut h = if c >= 0.0 {
            side + (front - side) * c * c
        } else {
            side + (back - side) * c * c
        };
        if side_part && c > 0.0 {
            // A fringe swept to one side: lower on the left.
            h -= 0.14 * sstep(0.2, -0.5, yaw.sin()) * c;
        }
        h
    };
    let k = if flat { 0.45 } else { 1.0 } * scale;
    let thick = move |d: Vec3| -> f32 {
        let pitch = d.y.asin();
        let base = match style {
            Hair::Swoop => {
                0.016
                    + 0.04
                        * d.dot(Vec3::new(0.2, 0.75, 0.62).normalize())
                            .max(0.0)
                            .powi(6)
            }
            Hair::Crop => {
                0.012
                    + 0.016 * d.y.max(0.0)
                    + 0.012
                        * d.dot(Vec3::new(-0.3, 0.7, 0.65).normalize())
                            .max(0.0)
                            .powi(4)
            }
            Hair::Ponytail => 0.014 + 0.008 * d.y.max(0.0),
            Hair::Bob => 0.022 + 0.022 * sstep(-0.1, -0.7, pitch) + 0.01 * d.y.max(0.0),
            Hair::Long => 0.02 + 0.015 * sstep(0.0, -0.6, pitch),
            Hair::None => 0.0,
        };
        base * k
    };
    b.shell(fr, r, &hairline, &thick, t, paint, head);
    let at = |d: Vec3| {
        let d = d.normalize();
        fr.o + fr.m * (d * r(d))
    };
    let rr = r(Vec3::Z);
    match style {
        Hair::Ponytail if !flat => {
            let root = at(Vec3::new(0.0, 0.45, -1.0));
            let tip = root + fr.m * Vec3::new(0.0, -0.42, -0.2) * rr * 1.35;
            b.capsule(
                root,
                tip,
                0.27 * rr,
                0.12 * rr,
                -Vec3::Z,
                (1.0, 0.8),
                t,
                paint,
                head,
            );
            b.capsule(
                root,
                root + fr.m * Vec3::new(0.0, -0.06, -0.03) * rr,
                0.2 * rr,
                0.2 * rr,
                -Vec3::Z,
                (1.0, 1.0),
                t,
                Paint::cloth(c.shirt),
                head,
            );
        }
        Hair::Long if !flat => {
            // A curtain down the back to the shoulders.
            let top = at(Vec3::new(0.0, -0.1, -1.0));
            let fr2 = Frame {
                o: top + fr.m * Vec3::new(0.0, -0.32, 0.05) * rr,
                m: fr.m,
            };
            b.blob(fr2, Vec3::new(0.82, 0.62, 0.32) * rr, 2.6, t, paint, head);
            // Locks falling past the cheeks to the shoulders, in front.
            for s in [-1.0f32, 1.0] {
                let root = at(Vec3::new(s * 0.95, -0.1, 0.25));
                let tip = root + fr.m * Vec3::new(s * 0.08, -1.15, -0.05) * rr;
                b.capsule(
                    root,
                    tip,
                    0.3 * rr,
                    0.2 * rr,
                    Vec3::Z,
                    (0.8, 1.0),
                    t,
                    paint,
                    head,
                );
            }
        }
        _ => {}
    }
}
