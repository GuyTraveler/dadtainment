//! A synthetic corpus: players of different sizes doing each gesture (and
//! standing about, fidgeting, swaying...) as the phone sees them, for the
//! test battery, the games' own tests and their desktop bots.
//!
//! Built from the real numbers (docs/GESTURES.md, LOST-TEMPLE.md "Reading
//! the steps"): a 640x360 ultra-wide picture; a torso 40-120 px tall
//! (about 60 at sofa distance); keypoint jitter of 1-3 px; the core's own
//! One-Euro smoothing; a camera at 30 Hz in good light, 18 Hz with a
//! longer exposure (motion blur) in low light, frames dropped now and
//! then, and about 70 ms from the camera to the game.
//!
//! The body is a little 3D skeleton (torso lengths, its proportions by
//! size: a small child's head is bigger and its limbs shorter), posed by a
//! script, turned, projected with perspective and a mild barrel distortion
//! (the ultra-wide), cut by the picture's edges (joints beyond them are
//! still placed, faintly, as the pose model does), then given jitter and
//! visibility: lower in low light, with wrists dropping out for a few
//! frames, and the far side fading as the body turns.
//!
//! Every gesture's script varies each take (size, place, rate, which hand,
//! a little irregularity from swing to swing) within what children
//! actually do; `tempo` makes a slow or a fast child.

use std::f32::consts::{PI, TAU};

use glam::Vec3;

use super::Gesture;
use crate::protocol::LANDMARKS;
use crate::{Body, Vec2, landmark as lm};

/// A small seeded random source (no dependencies).
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut r = Rng(seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x632B_E59B_D9B4_E019));
        r.f();
        r
    }
    /// Uniform in [0, 1).
    pub fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    pub fn gauss(&mut self, sigma: f32) -> f32 {
        let (u, v) = (self.f(), self.f());
        (-2.0 * u.ln()).sqrt() * (TAU * v).cos() * sigma
    }
    pub fn chance(&mut self, p: f32) -> bool {
        self.f() < p
    }
    pub fn sign(&mut self) -> f32 {
        if self.chance(0.5) { 1.0 } else { -1.0 }
    }
}

/// A smooth random wander (three incommensurate sines), about +-1.
#[derive(Clone, Copy, Debug, Default)]
struct Wander {
    f: [f32; 3],
    ph: [f32; 3],
}

impl Wander {
    fn new(rng: &mut Rng, freq: f32) -> Wander {
        Wander {
            f: [freq, freq * 1.73, freq * 2.61],
            ph: [
                rng.range(0.0, TAU),
                rng.range(0.0, TAU),
                rng.range(0.0, TAU),
            ],
        }
    }
    fn at(&self, t: f32) -> f32 {
        0.6 * (TAU * self.f[0] * t + self.ph[0]).sin()
            + 0.3 * (TAU * self.f[1] * t + self.ph[1]).sin()
            + 0.15 * (TAU * self.f[2] * t + self.ph[2]).sin()
    }
}

fn ease(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Who plays.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Size {
    /// About 1 m tall.
    SmallChild,
    /// About 1.3 m.
    Child,
    Adult,
}

impl Size {
    pub const ALL: [Size; 3] = [Size::SmallChild, Size::Child, Size::Adult];
    pub fn name(self) -> &'static str {
        match self {
            Size::SmallChild => "small child",
            Size::Child => "child",
            Size::Adult => "adult",
        }
    }
    /// Proportions in torso lengths.
    pub fn build(self) -> Build {
        match self {
            Size::SmallChild => Build {
                sw: 0.32,
                hw: 0.18,
                nose: 0.6,
                upper: 0.56,
                fore: 0.46,
                thigh: 0.72,
                shin: 0.68,
            },
            Size::Child => Build {
                sw: 0.34,
                hw: 0.19,
                nose: 0.55,
                upper: 0.58,
                fore: 0.48,
                thigh: 0.8,
                shin: 0.75,
            },
            Size::Adult => Build {
                sw: 0.37,
                hw: 0.2,
                nose: 0.5,
                upper: 0.6,
                fore: 0.5,
                thigh: 0.86,
                shin: 0.8,
            },
        }
    }
}

/// A body's proportions (torso lengths): shoulder and hip half widths,
/// the nose over the shoulders, the arm's and leg's bones.
#[derive(Clone, Copy, Debug)]
pub struct Build {
    pub sw: f32,
    pub hw: f32,
    pub nose: f32,
    pub upper: f32,
    pub fore: f32,
    pub thigh: f32,
    pub shin: f32,
}

/// Where in the picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Spot {
    Left,
    Centre,
    Right,
    /// At the picture's edge: a child at the bottom (the legs and hips cut
    /// off), a grown-up's head cut off at the top.
    Edge,
}

impl Spot {
    pub const ALL: [Spot; 4] = [Spot::Left, Spot::Centre, Spot::Right, Spot::Edge];
    pub fn name(self) -> &'static str {
        match self {
            Spot::Left => "left",
            Spot::Centre => "centre",
            Spot::Right => "right",
            Spot::Edge => "edge cut",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Light {
    Bright,
    /// Low light: more jitter, lower visibility and dropouts, an 18 Hz
    /// camera with motion blur.
    Dim,
}

/// One recording condition.
#[derive(Clone, Copy, Debug)]
pub struct Condition {
    pub size: Size,
    /// Near the camera (else far, at the back of the sofa).
    pub near: bool,
    pub spot: Spot,
    /// Keypoint jitter (px in the 640x360 picture, one sigma).
    pub jitter: f32,
    pub light: Light,
    /// 1 typical; 0.8 a slow child, 1.3 a fast one.
    pub tempo: f32,
    /// Barrel distortion (the ultra-wide's, mild).
    pub distortion: f32,
}

impl Default for Condition {
    fn default() -> Self {
        Condition {
            size: Size::Child,
            near: false,
            spot: Spot::Centre,
            jitter: 2.0,
            light: Light::Bright,
            tempo: 1.0,
            distortion: -0.07,
        }
    }
}

impl Condition {
    /// The torso's height in the picture (px): 40-120.
    pub fn torso_px(&self) -> f32 {
        match (self.size, self.near) {
            (Size::SmallChild, true) => 70.0,
            (Size::SmallChild, false) => 40.0,
            (Size::Child, true) => 90.0,
            (Size::Child, false) => 50.0,
            (Size::Adult, true) => 120.0,
            (Size::Adult, false) => 60.0,
        }
    }

    pub fn camera_hz(&self) -> f32 {
        if self.light == Light::Dim { 18.0 } else { 30.0 }
    }

    /// Every combination: 3 sizes x near/far x 4 spots x 3 jitters x 2
    /// lights x 2 tempos (288).
    pub fn grid() -> Vec<Condition> {
        let mut v = Vec::new();
        for size in Size::ALL {
            for near in [true, false] {
                for spot in Spot::ALL {
                    for jitter in [1.0, 2.0, 3.0] {
                        for light in [Light::Bright, Light::Dim] {
                            for tempo in [0.8, 1.3] {
                                v.push(Condition {
                                    size,
                                    near,
                                    spot,
                                    jitter,
                                    light,
                                    tempo,
                                    distortion: -0.07,
                                });
                            }
                        }
                    }
                }
            }
        }
        v
    }

    pub fn label(&self) -> String {
        format!(
            "{} {} ({:.0} px) {} {:.0}px {} x{:.1}",
            self.size.name(),
            if self.near { "near" } else { "far" },
            self.torso_px(),
            self.spot.name(),
            self.jitter,
            if self.light == Light::Dim {
                "dim"
            } else {
                "bright"
            },
            self.tempo
        )
    }
}

/// Not a gesture: what people do standing about (the false-positive set).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Idle {
    Still,
    Sway,
    Fidget,
    Clasped,
    FoldArms,
    HandsOnHips,
    Talking,
    StepAside,
    Lean,
    LookAround,
    TouchFace,
    WalkIn,
    Tug,
}

impl Idle {
    pub const ALL: [Idle; 13] = [
        Idle::Still,
        Idle::Sway,
        Idle::Fidget,
        Idle::Clasped,
        Idle::FoldArms,
        Idle::HandsOnHips,
        Idle::Talking,
        Idle::StepAside,
        Idle::Lean,
        Idle::LookAround,
        Idle::TouchFace,
        Idle::WalkIn,
        Idle::Tug,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Idle::Still => "standing still",
            Idle::Sway => "swaying",
            Idle::Fidget => "fidgeting",
            Idle::Clasped => "hands clasped",
            Idle::FoldArms => "folding arms",
            Idle::HandsOnHips => "hands on hips",
            Idle::Talking => "talking with hands",
            Idle::StepAside => "stepping aside",
            Idle::Lean => "leaning",
            Idle::LookAround => "looking around",
            Idle::TouchFace => "touching face",
            Idle::WalkIn => "walking in",
            Idle::Tug => "tugging clothes",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    Gesture(Gesture),
    Idle(Idle),
}

/// A pose's script output: the wrists (torso lengths from the middle of
/// the shoulders: x right on screen, y up, z towards the camera) and the
/// body's own moves.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rig {
    pub wrist: [Vec3; 2],
    /// Turned to the player's right (+, radians).
    pub yaw: f32,
    pub head_yaw: f32,
    /// Leaning forward (radians).
    pub lean: f32,
    /// The whole body up (a jump), TL.
    pub lift: f32,
    /// The hips down (a squat), TL.
    pub drop: f32,
    /// Knee lifts (radians).
    pub knee: [f32; 2],
    pub shrug: f32,
    /// The body's place (x across, TL).
    pub shift: f32,
    /// Walking in: how much bigger.
    pub grow: f32,
}

impl Rig {
    fn blend(a: &Rig, b: &Rig, k: f32) -> Rig {
        let l = |x: f32, y: f32| x + (y - x) * k;
        Rig {
            wrist: [
                a.wrist[0].lerp(b.wrist[0], k),
                a.wrist[1].lerp(b.wrist[1], k),
            ],
            yaw: l(a.yaw, b.yaw),
            head_yaw: l(a.head_yaw, b.head_yaw),
            lean: l(a.lean, b.lean),
            lift: l(a.lift, b.lift),
            drop: l(a.drop, b.drop),
            knee: [l(a.knee[0], b.knee[0]), l(a.knee[1], b.knee[1])],
            shrug: l(a.shrug, b.shrug),
            shift: l(a.shift, b.shift),
            grow: l(a.grow, b.grow),
        }
    }
}

/// One take of an act: its random choices and timing.
#[derive(Clone, Debug)]
pub struct Script {
    pub act: Act,
    /// The hand that does a one-handed gesture (0 left, 1 right).
    pub hand: usize,
    /// Where a gesture over the body acts (TL from the shoulders).
    pub at: Vec2,
    /// When the gesture proper starts (s), how long it goes on, and the
    /// take's whole length.
    pub t0: f32,
    pub dur: f32,
    pub len: f32,
    /// Getting into place before `t0` (s).
    pub approach: f32,
    tempo: f32,
    build: Build,
    p: [f32; 16],
    w: [Wander; 6],
}

fn side(k: usize) -> f32 {
    if k == 0 { -1.0 } else { 1.0 }
}

impl Script {
    /// A take of `act` (`at`, `hand`: pin where and which hand; else random).
    pub fn new(
        act: Act,
        build: Build,
        tempo: f32,
        rng: &mut Rng,
        at: Option<Vec2>,
        hand: Option<usize>,
    ) -> Script {
        let hand = hand.unwrap_or(if rng.chance(0.5) { 0 } else { 1 });
        let s = side(hand);
        let mut p = [0.0f32; 16];
        for x in &mut p {
            *x = rng.f();
        }
        let w = [0.4, 0.45, 0.9, 1.0, 0.3, 0.25].map(|f| Wander::new(rng, f));
        let g = match act {
            Act::Gesture(g) => Some(g),
            _ => None,
        };
        // Where over the body (the work space: hips to shoulders).
        let (yl, yh) = match g {
            Some(Gesture::Pat) => (-0.8, -0.2),
            Some(Gesture::Stroke) => (-0.65, -0.25),
            Some(Gesture::Scrub) => (-0.75, -0.1),
            Some(Gesture::Stir) => (-0.6, -0.35),
            Some(Gesture::Tickle) => (-0.85, -0.45),
            _ => (-0.7, -0.2),
        };
        let at = at.unwrap_or_else(|| Vec2::new(s * rng.range(0.0, 0.32), rng.range(yl, yh)));
        let approach = match g {
            Some(Gesture::Wave | Gesture::Stir | Gesture::Wiggle | Gesture::Towel) => 0.35,
            Some(Gesture::Rock) => 0.45,
            Some(
                Gesture::Pat | Gesture::Stroke | Gesture::Scrub | Gesture::Tickle | Gesture::Clap,
            ) => 0.3,
            _ => 0.0,
        } / tempo;
        // Standing a moment first (as through a game's countdown).
        let lead = rng.range(1.5, 2.5);
        let (t0, dur, len) = match act {
            Act::Gesture(_) => {
                let t0 = lead + approach;
                (t0, 2.6, t0 + 2.6 + 1.0 + 0.5)
            }
            Act::Idle(_) => (0.0, 6.0, 6.0),
        };
        Script {
            act,
            hand,
            at,
            t0,
            dur,
            len,
            approach,
            tempo,
            build,
            p,
            w,
        }
    }

    /// A fixed, typical take (for bots and pictures): no lead-in, starting
    /// at `t` = 0, about `at`.
    pub fn typical(g: Gesture, at: Vec2, hand: usize) -> Script {
        let mut rng = Rng::new(7 + g as u64);
        let mut s = Script::new(
            Act::Gesture(g),
            Size::Child.build(),
            1.0,
            &mut rng,
            Some(at),
            Some(hand),
        );
        s.p = [0.5; 16];
        s.t0 = s.approach;
        s.len = s.t0 + 1e6;
        s.dur = 1e6;
        s
    }

    fn rest(&self, k: usize, t: f32) -> Vec3 {
        let b = &self.build;
        Vec3::new(
            side(k) * (b.sw + 0.08) + 0.012 * self.w[k].at(t),
            -0.98 + 0.012 * self.w[k + 2].at(t),
            0.06,
        )
    }

    /// The idle layer under everything: breathing, a little sway, hands
    /// at the sides drifting.
    fn base(&self, t: f32) -> Rig {
        Rig {
            wrist: [self.rest(0, t), self.rest(1, t)],
            shrug: 0.006 * (TAU * 0.25 * t).sin(),
            shift: 0.015 * self.w[4].at(t),
            head_yaw: 0.05 * self.w[5].at(t),
            grow: 1.0,
            ..Rig::default()
        }
    }

    /// The pose at `t` (s from the take's start).
    pub fn rig(&self, t: f32) -> Rig {
        let base = self.base(t);
        match self.act {
            Act::Idle(i) => self.idle(i, t, base),
            Act::Gesture(g) => {
                let tau = t - self.t0;
                if tau < -self.approach {
                    base
                } else if tau < 0.0 {
                    let to = self.gesture(g, 0.0, &base);
                    Rig::blend(
                        &base,
                        &to,
                        ease((tau + self.approach) / self.approach.max(1e-3)),
                    )
                } else if tau <= self.dur {
                    self.gesture(g, tau, &base)
                } else {
                    // Back to rest, relaxed (not flung down).
                    let from = self.gesture(g, self.dur, &base);
                    Rig::blend(&from, &base, ease((tau - self.dur) / 0.9))
                }
            }
        }
    }

    fn r(&self, i: usize, a: f32, b: f32) -> f32 {
        a + (b - a) * self.p[i]
    }

    fn gesture(&self, g: Gesture, tau: f32, base: &Rig) -> Rig {
        let b = self.build;
        let k = self.hand;
        let s = side(k);
        let tp = self.tempo;
        let at = Vec3::new(self.at.x, self.at.y, 0.45);
        let mut rig = *base;
        let rest = base.wrist;
        let mut set = |kk: usize, v: Vec3| rig.wrist[kk] = v;
        // Hold moves: from rest to a pose over `secs`.
        let into = |secs: f32| ease(tau * tp / secs);
        match g {
            Gesture::Wave => {
                let c = Vec3::new(s * self.r(0, 0.55, 0.8), self.r(1, 0.3, 0.55), 0.1);
                let a = self.r(2, 0.35, 0.6) * 0.5;
                let f = self.r(3, 1.4, 2.2) * tp;
                let ph = TAU * f * tau;
                set(
                    k,
                    c + Vec3::new(
                        a * ph.sin(),
                        -0.12 * a * (1.0 - (2.0 * ph).cos()) * 0.5,
                        0.0,
                    ),
                );
            }
            Gesture::Pat => {
                let a = self.r(0, 0.14, 0.3) * (1.0 + 0.15 * (TAU * 0.37 * tau).sin());
                // (Children pat quickly: about two pats a second.)
                let f = self.r(1, 1.7, 2.6) * tp;
                let ph = (f * tau).fract();
                let down = if ph < 0.35 {
                    ease(ph / 0.35)
                } else {
                    1.0 - ease((ph - 0.35) / 0.65)
                };
                set(
                    k,
                    at + Vec3::new(0.02 * (TAU * 0.5 * tau).sin(), a * 0.5 - a * down, 0.0),
                );
            }
            Gesture::Stroke => {
                let kind = self.p[0];
                let ang = if kind < 0.55 {
                    self.r(1, -0.44, 0.44)
                } else if kind < 0.8 {
                    self.r(1, 0.44, 0.96) * if self.p[2] < 0.5 { 1.0 } else { -1.0 }
                } else {
                    self.r(1, 1.13, 1.57)
                };
                let dir = Vec2::from_angle(ang) * if self.p[3] < 0.5 { 1.0 } else { -1.0 };
                let len = self.r(4, 0.42, 0.65);
                let f = self.r(5, 1.1, 1.7) * tp;
                let ph = (f * tau).fract();
                let (d, lift) = if ph < 0.55 {
                    (-len * 0.5 + len * ease(ph / 0.55), 0.0)
                } else {
                    (
                        len * 0.5 - len * ease((ph - 0.55) / 0.45),
                        0.03 * (PI * (ph - 0.55) / 0.45).sin(),
                    )
                };
                let off = dir * d + dir.perp() * lift;
                set(k, at + Vec3::new(off.x, off.y, 0.0));
            }
            Gesture::Scrub | Gesture::Stir => {
                let (rad, f, c) = if g == Gesture::Scrub {
                    (self.r(0, 0.14, 0.28) * 0.5, self.r(1, 2.0, 3.0) * tp, at)
                } else {
                    (
                        self.r(0, 0.45, 0.75) * 0.5,
                        self.r(1, 0.95, 1.4) * tp,
                        Vec3::new(at.x * 0.6, at.y, 0.5),
                    )
                };
                let e = if g == Gesture::Scrub {
                    self.r(2, 0.65, 1.0)
                } else {
                    self.r(2, 0.55, 1.0)
                };
                let rot = self.r(3, 0.0, PI);
                let spin = if self.p[4] < 0.5 { 1.0 } else { -1.0 };
                let a = spin * TAU * f * tau;
                let v = Vec2::new(rad * a.cos(), rad * e * a.sin()).rotate(Vec2::from_angle(rot));
                set(k, c + Vec3::new(v.x, v.y, 0.0));
            }
            Gesture::Wiggle => {
                let c = Vec3::new(s * self.r(0, 0.1, 0.45), self.r(1, -0.05, 0.35), 0.4);
                let pp = self.r(2, 0.14, 0.26);
                let f = (self.r(3, 4.2, 5.5) * tp).min(6.0);
                let axis = Vec2::from_angle(self.r(4, 0.0, PI));
                let ph = TAU * f * tau;
                let v = axis * (pp * 0.5 * ph.sin())
                    + axis.perp() * (0.1 * pp * (2.0 * ph + self.p[5] * TAU).sin());
                let drift = 0.04 * self.w[0].at(tau);
                set(k, c + Vec3::new(v.x + drift, v.y, 0.0));
            }
            Gesture::Tickle => {
                let f = (self.r(0, 4.2, 5.5) * tp).min(6.0);
                let (ax, ay) = (self.r(1, 0.12, 0.22) * 0.5, self.r(2, 0.12, 0.22) * 0.5);
                let fl = |ph1: f32, ph2: f32| {
                    Vec3::new(
                        ax * (TAU * f * tau + ph1).sin(),
                        ay * (TAU * 1.37 * f * tau + ph2).sin(),
                        0.0,
                    )
                };
                set(k, at + fl(self.p[3] * TAU, self.p[4] * TAU));
                if self.p[5] < 0.4 {
                    let o = at + Vec3::new(-s * self.r(6, 0.2, 0.35), self.r(7, -0.05, 0.05), 0.0);
                    set(1 - k, o + fl(self.p[8] * TAU, self.p[9] * TAU));
                }
            }
            Gesture::Towel => {
                let c = Vec3::new(self.r(0, -0.1, 0.1), self.r(1, -0.55, -0.15), 0.45);
                let sep = self.r(2, 0.35, 0.6);
                let a = self.r(3, 0.25, 0.5) * 0.5;
                let f = self.r(4, 1.5, 2.5) * tp;
                let x = a * (TAU * f * tau).sin();
                let wob = 0.03 * (TAU * 2.0 * f * tau).sin();
                set(0, c + Vec3::new(-sep * 0.5 + x, wob, 0.0));
                set(1, c + Vec3::new(sep * 0.5 + x, -wob, 0.0));
            }
            Gesture::Rock => {
                let y0 = self.r(0, -0.6, -0.4);
                let a = self.r(1, 0.22, 0.45) * 0.5;
                let f = self.r(2, 0.55, 0.9) * tp;
                let x = a * (TAU * f * tau).sin();
                set(0, Vec3::new(-self.r(3, 0.08, 0.16) + x, y0, 0.35));
                set(
                    1,
                    Vec3::new(self.r(4, 0.08, 0.16) + x, y0 - self.r(5, 0.0, 0.06), 0.35),
                );
                rig.yaw = 0.6 * x;
                rig.shift += 0.15 * x;
            }
            Gesture::Clap => {
                let c = Vec3::new(self.r(0, -0.1, 0.1), self.r(1, -0.35, 0.05), 0.4);
                let open = self.r(2, 0.55, 0.85);
                let f = self.r(3, 1.8, 2.6) * tp;
                let sep = 0.1 + (open - 0.1) * (0.5 + 0.5 * (TAU * f * tau).cos());
                set(0, c - Vec3::X * sep * 0.5);
                set(1, c + Vec3::X * sep * 0.5);
            }
            Gesture::Throw => {
                let period = 1.8 / tp;
                let u = (tau % period) * tp;
                let w1 = Vec3::new(s * self.r(0, 0.3, 0.5), self.r(1, 0.3, 0.55), -0.25);
                let w2 = Vec3::new(s * self.r(2, -0.05, 0.15), self.r(3, -0.5, -0.2), 0.6);
                let t2 = self.r(4, 0.16, 0.22);
                let r0 = rest[k];
                let p = if u < 0.45 {
                    r0.lerp(w1, ease(u / 0.45))
                } else if u < 0.53 {
                    w1
                } else if u < 0.53 + t2 {
                    w1.lerp(w2, ease((u - 0.53) / t2))
                } else {
                    w2.lerp(r0, ease((u - 0.53 - t2) / 0.7))
                };
                set(k, p);
            }
            Gesture::Scoop => {
                let period = 1.9 / tp;
                let u = (tau % period) * tp;
                let cx = self.r(0, -0.1, 0.1);
                let lo = [
                    Vec3::new(cx - self.r(1, 0.1, 0.22), self.r(2, -1.05, -0.9), 0.35),
                    Vec3::new(cx + self.r(1, 0.1, 0.22), self.r(2, -1.05, -0.9), 0.35),
                ];
                let hi_y = self.r(3, -0.3, 0.0);
                let hi = [
                    Vec3::new(cx - 0.18, hi_y, 0.5),
                    Vec3::new(cx + 0.18, hi_y, 0.5),
                ];
                let t2 = self.r(4, 0.25, 0.35);
                for kk in 0..2 {
                    let p = if u < 0.35 {
                        rest[kk].lerp(lo[kk], ease(u / 0.35))
                    } else if u < 0.35 + t2 {
                        lo[kk].lerp(hi[kk], ease((u - 0.35) / t2))
                    } else if u < 0.55 + t2 {
                        hi[kk]
                    } else {
                        hi[kk].lerp(rest[kk], ease((u - 0.55 - t2) / 0.7))
                    };
                    set(kk, p);
                }
            }
            Gesture::Offer => {
                let target = Vec3::new(
                    s * self.r(0, 0.05, 0.3),
                    self.r(1, -0.45, 0.0),
                    self.r(2, 0.65, 0.85),
                );
                let shake = Vec3::new(
                    0.01 * (TAU * 3.1 * tau).sin() + 0.02 * self.w[0].at(tau),
                    0.02 * self.w[1].at(tau),
                    0.0,
                );
                let k2 = into(0.35);
                set(k, rest[k].lerp(target + shake, k2));
                if self.p[3] < 0.3 {
                    let other = Vec3::new(-target.x, target.y, target.z);
                    set(1 - k, rest[1 - k].lerp(other + shake, k2));
                }
            }
            Gesture::Hug => {
                let u = tau * tp;
                let yl = self.r(4, -0.35, -0.05);
                let open = [
                    Vec3::new(-self.r(0, 1.05, 1.3), self.r(1, -0.15, 0.15), 0.2),
                    Vec3::new(self.r(0, 1.05, 1.3), self.r(1, -0.15, 0.15), 0.2),
                ];
                let squeeze = 0.02 * (TAU * 0.6 * tau).sin();
                let shut = [
                    Vec3::new(self.r(2, 0.1, 0.3) + squeeze, yl, 0.3),
                    Vec3::new(
                        -self.r(3, 0.1, 0.3) + squeeze,
                        yl + self.r(5, -0.08, 0.08),
                        0.3,
                    ),
                ];
                for kk in 0..2 {
                    let p = if u < 0.3 {
                        rest[kk].lerp(open[kk], ease(u / 0.3))
                    } else {
                        open[kk].lerp(shut[kk], ease((u - 0.3) / 0.3))
                    };
                    set(kk, p);
                }
                rig.yaw = if u > 0.6 {
                    0.12 * (TAU * 0.6 * tau).sin()
                } else {
                    0.0
                };
            }
            Gesture::ArmsUp => {
                let k2 = into(0.35);
                for kk in 0..2 {
                    set(
                        kk,
                        rest[kk].lerp(
                            Vec3::new(
                                side(kk) * self.r(kk, 0.3, 0.6),
                                self.r(2 + kk, 0.95, 1.2),
                                0.05,
                            ),
                            k2,
                        ),
                    );
                }
                rig.shrug += 0.05 * k2;
            }
            Gesture::ArmsWide => {
                let k2 = into(0.35);
                for kk in 0..2 {
                    set(
                        kk,
                        rest[kk].lerp(
                            Vec3::new(
                                side(kk) * self.r(kk, 1.15, 1.4),
                                self.r(2 + kk, -0.15, 0.15),
                                0.05,
                            ),
                            k2,
                        ),
                    );
                }
            }
            Gesture::Point => {
                set(
                    k,
                    rest[k].lerp(
                        Vec3::new(s * self.r(0, 1.2, 1.4), self.r(1, -0.1, 0.2), 0.1),
                        into(0.35),
                    ),
                );
            }
            Gesture::Jump => {
                let period = self.r(0, 0.8, 1.0) / tp;
                let u = tau % period;
                let h = if b.nose > 0.58 {
                    self.r(1, 0.16, 0.26)
                } else {
                    self.r(1, 0.16, 0.35)
                };
                let crouch = 0.15 / tp;
                let flight = 0.3;
                let (drop, lift) = if u < crouch {
                    (0.1 * ease(u / crouch), 0.0)
                } else if u < crouch + flight {
                    let v = (u - crouch) / flight;
                    (0.0, 4.0 * h * v * (1.0 - v))
                } else if u < crouch + flight + 0.25 {
                    (0.08 * (PI * (u - crouch - flight) / 0.25).sin(), 0.0)
                } else {
                    (0.0, 0.0)
                };
                rig.drop = drop;
                rig.lift = lift;
                for kk in 0..2 {
                    set(kk, rest[kk] + Vec3::new(0.0, lift * 1.2, 0.1 * lift));
                }
            }
            Gesture::Squat => {
                let k2 = into(0.45);
                rig.drop = self.r(0, 0.45, 0.75) * k2;
                for kk in 0..2 {
                    set(
                        kk,
                        rest[kk].lerp(Vec3::new(side(kk) * 0.25, -0.45, 0.6), k2),
                    );
                }
            }
            Gesture::March => {
                let jog = self.p[0] < 0.4;
                let f = self.r(1, 0.9, 1.2) * tp * if jog { 1.25 } else { 1.0 };
                // (Lost Temple's S21 FE trace: marching knees ~0.9 TL apart
                // at the top, an easy jog ~0.15 with bigger arm pumps.)
                let lift = if jog {
                    self.r(2, 0.45, 0.75)
                } else {
                    self.r(2, 1.0, 1.45)
                };
                let pump = if jog {
                    self.r(3, 0.3, 0.5)
                } else {
                    self.r(3, 0.2, 0.4)
                };
                let bob = self.r(4, 0.09, 0.15);
                let ph = TAU * f * tau;
                for kk in 0..2 {
                    let o = kk as f32 * PI;
                    rig.knee[kk] = lift * (ph + o).sin().max(0.0);
                    set(
                        kk,
                        rest[kk]
                            + Vec3::new(
                                0.0,
                                pump * 0.5 * (ph + o + PI).sin(),
                                0.12 * (ph + o + PI).sin(),
                            ),
                    );
                }
                rig.lift = bob * 0.5 * (2.0 * ph).cos();
            }
            Gesture::Turn => {
                let k2 = into(0.35);
                rig.yaw = s * self.r(0, 0.61, 1.05) * k2;
                rig.head_yaw += s * 0.1 * k2;
            }
        }
        rig
    }

    fn idle(&self, i: Idle, t: f32, base: Rig) -> Rig {
        let b = self.build;
        let k = self.hand;
        let s = side(k);
        let mut rig = base;
        let rest = base.wrist;
        // From rest to `to` over `secs` starting at `from`, then held.
        let step = |from: f32, secs: f32| ease((t - from) / secs);
        match i {
            Idle::Still => {}
            Idle::Sway => {
                let a = self.r(0, 0.08, 0.2);
                let f = self.r(1, 0.25, 0.5);
                rig.shift += a * (TAU * f * t).sin();
                for kk in 0..2 {
                    rig.wrist[kk].x -= 0.25 * a * (TAU * f * t - 0.5).sin();
                }
            }
            Idle::Fidget => {
                for kk in 0..2 {
                    let belly = Vec3::new(side(kk) * 0.2, -0.7, 0.3);
                    let mix = 0.5 + 0.5 * self.w[kk + 4].at(t * 0.6);
                    let c = rest[kk].lerp(belly, mix * 0.6);
                    rig.wrist[kk] =
                        c + Vec3::new(0.12 * self.w[kk].at(t), 0.12 * self.w[kk + 2].at(t), 0.0);
                }
            }
            Idle::Clasped => {
                let k2 = step(0.5, 0.8);
                for kk in 0..2 {
                    rig.wrist[kk] = rest[kk].lerp(
                        Vec3::new(
                            side(kk) * 0.04 + 0.02 * self.w[0].at(t),
                            -0.78 + 0.02 * self.w[1].at(t),
                            0.25,
                        ),
                        k2,
                    );
                }
                rig.shift += 0.05 * (TAU * 0.3 * t).sin();
            }
            Idle::FoldArms => {
                let k2 = step(1.0, 0.9);
                rig.wrist[0] = rest[0].lerp(Vec3::new(self.r(0, 0.12, 0.22), -0.42, 0.3), k2);
                rig.wrist[1] = rest[1].lerp(Vec3::new(-self.r(1, 0.12, 0.22), -0.38, 0.32), k2);
            }
            Idle::HandsOnHips => {
                let k2 = step(0.8, 0.8);
                for kk in 0..2 {
                    rig.wrist[kk] =
                        rest[kk].lerp(Vec3::new(side(kk) * (b.hw + 0.14), -0.92, 0.0), k2);
                }
            }
            Idle::Talking => {
                let k2 = step(0.6, 0.6);
                for kk in 0..2 {
                    // (Conversational gestures: about one a second.)
                    let c = Vec3::new(side(kk) * 0.22, -0.45, 0.35)
                        + Vec3::new(
                            0.14 * self.w[2 + kk].at(t * 1.1 + 3.0),
                            0.14 * self.w[3 - kk].at(t),
                            0.0,
                        );
                    rig.wrist[kk] = rest[kk].lerp(c, k2);
                }
            }
            Idle::StepAside => {
                let out = step(1.5, 0.6) - step(3.5, 0.6);
                rig.shift += s * 0.6 * out;
                let walking = ((t > 1.5 && t < 2.1) || (t > 3.5 && t < 4.1)) as i32 as f32;
                rig.lift = walking * 0.02 * (TAU * 3.0 * t).sin().abs();
            }
            Idle::Lean => {
                rig.lean = self.r(0, 0.17, 0.3) * (step(1.5, 0.8) - step(3.6, 0.8));
            }
            Idle::LookAround => {
                rig.head_yaw = 0.7 * (TAU * 0.3 * t + self.p[0] * TAU).sin();
                rig.yaw = 0.15 * (TAU * 0.2 * t).sin();
            }
            Idle::TouchFace => {
                let k2 = step(1.5, 0.6) - step(3.1, 0.7);
                rig.wrist[k] = rest[k].lerp(Vec3::new(s * 0.06, b.nose - 0.12, 0.3), k2);
            }
            Idle::WalkIn => {
                let k2 = step(0.5, 1.6);
                rig.grow = 0.85 + 0.15 * k2;
                rig.shift += s * 0.5 * (1.0 - k2);
                let walking = (t > 0.5 && t < 2.1) as i32 as f32;
                rig.lift = walking * 0.04 * (TAU * 2.0 * t).cos();
                for kk in 0..2 {
                    let o = kk as f32 * PI;
                    rig.wrist[kk] += walking
                        * Vec3::new(
                            0.0,
                            0.04 * (TAU * 1.0 * t + o).sin(),
                            0.15 * (TAU * 1.0 * t + o).sin(),
                        );
                }
            }
            Idle::Tug => {
                for kk in 0..2 {
                    let waist = Vec3::new(side(kk) * 0.15, -0.88, 0.3);
                    let low = Vec3::new(side(kk) * 0.15, -1.0, 0.25);
                    let p = if t < 1.5 {
                        rest[kk]
                    } else if t < 2.0 {
                        rest[kk].lerp(waist, ease((t - 1.5) / 0.5))
                    } else if t < 2.3 {
                        waist.lerp(low, ease((t - 2.0) / 0.3))
                    } else {
                        low.lerp(rest[kk], ease((t - 2.3) / 0.6))
                    };
                    rig.wrist[kk] = p;
                }
            }
        }
        rig
    }
}

/// The two-bone arm: the elbow for a shoulder and a wrist target (the
/// elbow drops down, out and back, as arms do).
fn elbow(sh: Vec3, wrist: Vec3, a: f32, b: f32, s: f32) -> (Vec3, Vec3) {
    let d = wrist - sh;
    let len = d.length().clamp((a - b).abs() + 0.01, a + b - 0.002);
    let dir = d.normalize_or(Vec3::NEG_Y);
    let w = sh + dir * len;
    let ca = ((a * a + len * len - b * b) / (2.0 * a * len)).clamp(-1.0, 1.0);
    let pole = Vec3::new(s * 0.4, -1.0, -0.3);
    let n = (pole - dir * pole.dot(dir)).normalize_or(Vec3::NEG_Y);
    (sh + dir * (a * ca) + n * (a * (1.0 - ca * ca).sqrt()), w)
}

/// The core's One-Euro filter (src/pose/filter.rs), per joint.
#[derive(Clone, Copy, Debug, Default)]
struct Euro {
    prev: Option<(Vec2, Vec2)>,
}

impl Euro {
    fn filter(&mut self, x: Vec2, dt: f32, min_cutoff: f32, beta: f32, d_cutoff: f32) -> Vec2 {
        let alpha = |cut: f32| {
            let tau = 1.0 / (TAU * cut);
            1.0 / (1.0 + tau / dt)
        };
        let Some((px, pdx)) = self.prev else {
            self.prev = Some((x, Vec2::ZERO));
            return x;
        };
        let dx = (x - px) / dt;
        let edx = pdx.lerp(dx, alpha(d_cutoff));
        let cut = min_cutoff + beta * edx.length();
        let ex = px.lerp(x, alpha(cut));
        self.prev = Some((ex, edx));
        ex
    }
}

/// The pipeline from the camera to the game (s).
pub const LATENCY: f32 = 0.07;
const W: f32 = 640.0;
const H: f32 = 360.0;

/// A player performing one take, as the game receives it: call
/// [`Performer::pose`] every game frame.
#[derive(Clone)]
pub struct Performer {
    pub cond: Condition,
    pub script: Script,
    build: Build,
    rng: Rng,
    euro: [Euro; LANDMARKS],
    next_cam: f32,
    last_cam: f32,
    last: Option<Body>,
    burst: [u32; 2],
    cx: f32,
    cy: f32,
}

impl Performer {
    pub fn new(cond: Condition, act: Act, seed: u64) -> Performer {
        Self::with(cond, act, seed, None, None)
    }

    /// `at`, `hand`: pin where a gesture acts and which hand does it.
    pub fn with(
        cond: Condition,
        act: Act,
        seed: u64,
        at: Option<Vec2>,
        hand: Option<usize>,
    ) -> Performer {
        let mut rng = Rng::new(seed);
        let build = cond.size.build();
        let script = Script::new(act, build, cond.tempo, &mut rng, at, hand);
        let tp = cond.torso_px();
        let cx = match cond.spot {
            Spot::Left => 0.25 * W,
            Spot::Right => 0.75 * W,
            _ => 0.5 * W,
        } + rng.range(-12.0, 12.0);
        let legs = 1.0 + build.thigh + build.shin + 0.05;
        let head = build.nose + 0.3;
        let cy = match (cond.spot, cond.size) {
            (Spot::Edge, Size::Adult) => 0.3 * tp,
            (Spot::Edge, _) => H - 0.95 * tp,
            _ => {
                if (head + legs) * tp <= H - 15.0 {
                    H - 6.0 - legs * tp
                } else {
                    8.0 + head * tp
                }
            }
        };
        Performer {
            cond,
            script,
            build,
            rng,
            euro: [Euro::default(); LANDMARKS],
            next_cam: 0.0,
            last_cam: 0.0,
            last: None,
            burst: [0; 2],
            cx,
            cy,
        }
    }

    /// When the gesture proper starts, and the take's length (s).
    pub fn start(&self) -> f32 {
        self.script.t0
    }
    pub fn length(&self) -> f32 {
        self.script.len
    }

    /// The 33 joints (picture px, 3D depth in TL) of the script at `t`.
    fn joints(&self, t: f32) -> [(Vec2, f32); LANDMARKS] {
        let r = self.script.rig(t);
        let b = self.build;
        let tp = self.cond.torso_px() * r.grow;
        let dist = 330.0 / self.cond.torso_px();
        let mut pts = [Vec3::ZERO; LANDMARKS];
        // The torso from the hips up, folding forward in a squat.
        let fold = r.lean + 0.5 * r.drop;
        let hip = Vec3::new(0.0, -1.0 - r.drop, -0.1 * r.drop);
        let sh = hip + Vec3::new(0.0, fold.cos(), fold.sin());
        let up = Vec3::new(0.0, fold.cos(), fold.sin());
        let fwd = Vec3::new(0.0, -fold.sin(), fold.cos());
        let set_sh = |pts: &mut [Vec3; LANDMARKS]| {
            pts[lm::LEFT_SHOULDER] = sh + Vec3::new(-b.sw, r.shrug, 0.0);
            pts[lm::RIGHT_SHOULDER] = sh + Vec3::new(b.sw, r.shrug, 0.0);
        };
        set_sh(&mut pts);
        // The head, turning on the neck.
        let neck = sh + up * (b.nose * 0.5);
        let hy = r.head_yaw;
        let head = |p: Vec3| {
            let d = p - neck;
            neck + Vec3::new(
                d.x * hy.cos() + d.z * hy.sin(),
                d.y,
                -d.x * hy.sin() + d.z * hy.cos(),
            )
        };
        let nose = sh + up * b.nose + fwd * 0.18;
        pts[lm::NOSE] = head(nose);
        for (i, dx, dy, dz) in [
            (1, -0.04, 0.06, 0.15),
            (2, -0.065, 0.06, 0.14),
            (3, -0.09, 0.06, 0.12),
            (4, 0.04, 0.06, 0.15),
            (5, 0.065, 0.06, 0.14),
            (6, 0.09, 0.06, 0.12),
            (7, -0.15, 0.02, 0.0),
            (8, 0.15, 0.02, 0.0),
            (9, -0.04, -0.09, 0.15),
            (10, 0.04, -0.09, 0.15),
        ] {
            pts[i] = head(sh + up * (b.nose + dy) + fwd * dz + Vec3::new(dx, 0.0, 0.0));
        }
        // Arms.
        for k in 0..2 {
            let s = side(k);
            let shp = pts[[lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER][k]];
            let target = sh + r.wrist[k];
            let (e, w) = elbow(shp, target, b.upper, b.fore, s);
            pts[[lm::LEFT_ELBOW, lm::RIGHT_ELBOW][k]] = e;
            pts[[lm::LEFT_WRIST, lm::RIGHT_WRIST][k]] = w;
            let fdir = (w - e).normalize_or(Vec3::NEG_Y);
            let across = fdir.cross(Vec3::Z).normalize_or(Vec3::X);
            // Pinky, index, thumb.
            pts[17 + k] = w + fdir * 0.1 - across * 0.03 * s;
            pts[19 + k] = w + fdir * 0.12 + across * 0.02 * s;
            pts[21 + k] = w + fdir * 0.05 + across * 0.05 * s;
        }
        // Legs.
        let ground = -1.0 - b.thigh - b.shin;
        for k in 0..2 {
            let s = side(k);
            let h = Vec3::new(s * b.hw, hip.y, hip.z);
            pts[[lm::LEFT_HIP, lm::RIGHT_HIP][k]] = h;
            let (knee, ankle) = if r.knee[k] > 0.01 {
                let a = r.knee[k];
                let kn = h + Vec3::new(0.0, -a.cos(), a.sin()) * b.thigh;
                (kn, kn + Vec3::new(0.0, -b.shin, -0.05))
            } else {
                let c = (1.0 - r.drop / (b.thigh + b.shin)).clamp(0.2, 1.0);
                let sn = (1.0 - c * c).sqrt();
                (
                    Vec3::new(h.x, ground + b.shin * c, b.shin * sn + 0.02),
                    Vec3::new(h.x, ground, 0.0),
                )
            };
            pts[[lm::LEFT_KNEE, lm::RIGHT_KNEE][k]] = knee;
            pts[[lm::LEFT_ANKLE, lm::RIGHT_ANKLE][k]] = ankle;
            pts[29 + k] = ankle + Vec3::new(0.0, -0.04, -0.06);
            pts[31 + k] = ankle + Vec3::new(0.0, -0.06, 0.15);
        }
        // Turn, lift, place; then project.
        let (sy, cyw) = r.yaw.sin_cos();
        let mut out = [(Vec2::ZERO, 0.0f32); LANDMARKS];
        for (i, p) in pts.iter().enumerate() {
            let x = p.x * cyw + p.z * sy;
            let z = -p.x * sy + p.z * cyw;
            // How far behind the body's middle the turn takes it.
            let behind = (p.x * sy).max(0.0);
            let y = p.y + r.lift;
            let k = dist / (dist - z).max(0.5);
            let px = Vec2::new(self.cx + (x + r.shift) * tp * k, self.cy - y * tp * k);
            out[i] = (px, behind);
        }
        out
    }

    /// The pose the game receives at `t` (a new one when the camera has
    /// one, else the last; None before the first).
    pub fn pose(&mut self, t: f32) -> Option<Body> {
        if t < self.next_cam {
            return self.last;
        }
        let hz = self.cond.camera_hz();
        let dim = self.cond.light == Light::Dim;
        let cam_dt = (t - self.last_cam).max(1.0 / 120.0);
        self.last_cam = t;
        // The camera's own clock (a little uneven), not the game's.
        self.next_cam =
            (self.next_cam + (1.0 / hz) * (1.0 + self.rng.gauss(0.04))).max(t + 0.25 / hz);
        if self.last.is_some() && self.rng.chance(0.02) {
            return self.last;
        }
        // What the camera saw a moment ago (blurred over the exposure).
        let seen_at = t - LATENCY;
        let exposures: &[f32] = if dim { &[0.0, 0.02, 0.04] } else { &[0.0] };
        let mut acc = [(Vec2::ZERO, 0.0f32); LANDMARKS];
        for e in exposures {
            let j = self.joints(seen_at - e);
            for i in 0..LANDMARKS {
                acc[i].0 += j[i].0 / exposures.len() as f32;
                acc[i].1 = acc[i].1.max(j[i].1);
            }
        }
        let k_dist = self.cond.distortion;
        let c = Vec2::new(W * 0.5, H * 0.5);
        let rmax = c.length();
        for k in 0..2 {
            if self.burst[k] > 0 {
                self.burst[k] -= 1;
            } else if self.rng.chance(if dim { 0.025 } else { 0.004 }) {
                self.burst[k] = 3 + (self.rng.f() * 5.0) as u32;
            }
        }
        let mut joints = [[0.0f32; 3]; LANDMARKS];
        for (i, (p, behind)) in acc.iter().enumerate() {
            let q = *p - c;
            let p = c + q * (1.0 + k_dist * q.length_squared() / (rmax * rmax));
            let hand = (15..=22).contains(&i);
            let base = match i {
                0..=12 => 0.93,
                13 | 14 => 0.88,
                15 | 16 => 0.85,
                17..=22 => 0.8,
                23..=26 => 0.88,
                _ => 0.78,
            };
            let mut vis = base + self.rng.gauss(0.04)
                - if dim {
                    0.1 + if hand { self.rng.gauss(0.1).abs() } else { 0.0 }
                } else {
                    0.0
                };
            vis -= behind * 1.2;
            let mut sigma =
                self.cond.jitter * if dim { 1.4 } else { 1.0 } * if hand { 1.2 } else { 1.0 };
            let inside = p.x >= 0.0 && p.x <= W && p.y >= 0.0 && p.y <= H;
            if !inside {
                vis = self.rng.range(0.05, 0.3);
                sigma *= 2.0;
            } else if p.x < 6.0 || p.x > W - 6.0 || p.y < 6.0 || p.y > H - 6.0 {
                vis *= 0.75;
            }
            let drop = if hand {
                if dim { 0.08 } else { 0.015 }
            } else if dim {
                0.03
            } else {
                0.005
            };
            if self.rng.chance(drop) {
                vis = self.rng.range(0.1, 0.45);
            }
            let wrist_of = match i {
                15 | 17 | 19 | 21 => Some(0),
                16 | 18 | 20 | 22 => Some(1),
                _ => None,
            };
            if wrist_of.is_some_and(|k| self.burst[k] > 0) {
                vis = self.rng.range(0.05, 0.4);
            }
            let p = p + Vec2::new(self.rng.gauss(sigma), self.rng.gauss(sigma));
            // To the play field's world units (1080 high, y up), then the
            // core's smoothing.
            let wp = Vec2::new((p.x / W - 0.5) * 1920.0, (0.5 - p.y / H) * 1080.0);
            let f = if hand {
                self.euro[i].filter(wp, cam_dt, 3.0, 0.015, 1.5)
            } else {
                self.euro[i].filter(wp, cam_dt, 1.5, 0.004, 1.0)
            };
            joints[i] = [f.x, f.y, vis.clamp(0.0, 1.0)];
        }
        let body = Body::from_joints(0, joints);
        self.last = Some(body);
        self.last
    }
}

/// The wrists of a typical take of `g` at `t` s into it, about `at`
/// (torso lengths from the middle of the shoulders, y up, as the camera
/// sees them flat): for bots (`bot_reach`) and pictures.
pub fn wrists(g: Gesture, t: f32, at: Vec2, hand: usize) -> [Vec2; 2] {
    let s = Script::typical(g, at, hand);
    let r = s.rig(t);
    // (The jump and the squat move the body, not the hands.)
    let lift = r.lift - r.drop;
    [
        Vec2::new(r.wrist[0].x, r.wrist[0].y + lift),
        Vec2::new(r.wrist[1].x, r.wrist[1].y + lift),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_standing_body_is_in_the_picture_and_the_right_size() {
        for size in Size::ALL {
            for near in [true, false] {
                let cond = Condition {
                    size,
                    near,
                    ..Condition::default()
                };
                let mut p = Performer::new(cond, Act::Idle(Idle::Still), 3);
                let b = p.pose(0.5).unwrap();
                let (ls, rs) = (
                    b.joint(lm::LEFT_SHOULDER).unwrap(),
                    b.joint(lm::RIGHT_SHOULDER).unwrap(),
                );
                let hip = b
                    .joint_raw(lm::LEFT_HIP)
                    .0
                    .lerp(b.joint_raw(lm::RIGHT_HIP).0, 0.5);
                let torso_px = ((ls + rs) * 0.5).distance(hip) / 3.0;
                assert!(
                    (torso_px - cond.torso_px()).abs() < cond.torso_px() * 0.15,
                    "{size:?} {near}: {torso_px}"
                );
                assert!(ls.x < rs.x, "mirrored: the left shoulder on the left");
            }
        }
    }

    #[test]
    fn edges_cut_what_they_should() {
        let child = Condition {
            size: Size::SmallChild,
            near: true,
            spot: Spot::Edge,
            ..Condition::default()
        };
        let b = Performer::new(child, Act::Idle(Idle::Still), 1)
            .pose(0.5)
            .unwrap();
        assert!(
            b.joint(lm::LEFT_HIP).is_none()
                && b.joint(lm::LEFT_SHOULDER).is_some()
                && b.joint(lm::NOSE).is_some()
        );
        let adult = Condition {
            size: Size::Adult,
            near: true,
            spot: Spot::Edge,
            ..Condition::default()
        };
        let b = Performer::new(adult, Act::Idle(Idle::Still), 1)
            .pose(0.5)
            .unwrap();
        assert!(b.joint(lm::NOSE).is_none() && b.joint(lm::LEFT_SHOULDER).is_some());
    }
}
