//! The Cartoon face's life: blinks, eye darts and the expression (the
//! mood), as a handful of numbers the avatar shader draws the face from
//! (avatar_rim.wgsl `face_paint`). Nothing here touches the mesh: per
//! frame the face is five vec4s in the body's material, and they change
//! only while something moves (a blink, a dart, a blend), so the material
//! is re-uploaded a few frames a second at most.
//!
//! - **Blinks** every 2-6 s (uniformly random), now and then a double
//!   blink; about 0.18 s each.
//! - **Eye darts**: every 0.7-3 s the eyes jump a little (a saccade, 60
//!   ms) and hold; often back to the front.
//! - **The mood** (op::MOOD_*): a game's (op::AVATAR3D_MOOD, blended over
//!   its seconds), else from the body (`Body`): arms up or a jump is joy,
//!   a fast move effort, standing still calm, otherwise a gentle smile.
//!   Auto changes hold at least `AUTO_HOLD` so the face never flickers.
//!
//! The gender build and the colours are the bake's (never the camera's);
//! there is no copying of the player's face.

use bevy::prelude::*;
use dadtainment_sdk::protocol::op;

/// Blink intervals (s), and the chance a blink is doubled.
pub const BLINK_MIN: f32 = 2.0;
pub const BLINK_MAX: f32 = 6.0;
pub const DOUBLE_CHANCE: f32 = 0.18;
/// A blink: closing, held, opening (s).
const BLINK_CLOSE: f32 = 0.06;
const BLINK_HOLD: f32 = 0.03;
const BLINK_OPEN: f32 = 0.1;
pub const BLINK_LEN: f32 = BLINK_CLOSE + BLINK_HOLD + BLINK_OPEN;
/// A double blink's second starts this long after the first.
pub const DOUBLE_GAP: (f32, f32) = (0.24, 0.34);
/// Eye darts: the hold between (s) and the jump's length.
const DART_EVERY: (f32, f32) = (0.7, 3.0);
const DART_LEN: f32 = 0.06;
/// An auto mood is held at least this long (s), joy lingers after the
/// arms come down, and the body's blends.
pub const AUTO_HOLD: f32 = 0.6;
const JOY_LINGER: f32 = 1.2;
const AUTO_BLEND: f32 = 0.4;
const JOY_BLEND: f32 = 0.22;
/// Standing still (hands and feet slower than STILL_SPEED m/s) this long
/// is calm; faster than FAST_SPEED for FAST_FOR is effort, until slower
/// than FAST_OFF.
const STILL_SPEED: f32 = 0.3;
pub const STILL_FOR: f32 = 2.0;
const FAST_SPEED: f32 = 2.2;
const FAST_FOR: f32 = 0.25;
const FAST_OFF: f32 = 1.4;
/// A jump: the hips rising this many torso lengths a second.
const JUMP_RISE: f32 = 1.6;

/// An expression: what the face's parts do (avatar_rim.wgsl's units).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Expr {
    /// Mouth: curve (-1 frown .. 1 big smile), how open (0..1), the share
    /// of the opening above the line (0 a D-shaped grin .. 0.5 an O), its
    /// width (1 typical), teeth showing from the top (0..1; 1 gritted).
    pub smile: f32,
    pub open: f32,
    pub upper: f32,
    pub width: f32,
    pub teeth: f32,
    /// Brows: raised (-1..1) and tilted (inner end up +, down -).
    pub raise: f32,
    pub tilt: f32,
    /// Eyes: happy squint (the lower lid up; 1 closed in arcs), squeezed
    /// shut (effort's chevrons), a flat upper lid (focus), relaxed upper
    /// lids (calm), wide open (surprise).
    pub squint: f32,
    pub strain: f32,
    pub flat: f32,
    pub droop: f32,
    pub widen: f32,
    /// The cheeks' blush (0..1).
    pub blush: f32,
}

impl Expr {
    pub fn of(mood: u8) -> Expr {
        let e = Expr {
            width: 1.0,
            upper: 0.15,
            blush: 0.35,
            ..Expr::default()
        };
        match mood {
            op::MOOD_CALM => Expr {
                smile: 0.5,
                raise: 0.0,
                tilt: 0.15,
                squint: 0.22,
                droop: 0.32,
                blush: 0.3,
                width: 0.92,
                ..e
            },
            op::MOOD_JOY => Expr {
                smile: 1.0,
                open: 0.9,
                upper: 0.08,
                width: 1.22,
                teeth: 0.26,
                raise: 0.75,
                tilt: 0.3,
                squint: 1.0,
                blush: 0.85,
                ..e
            },
            op::MOOD_FOCUS => Expr {
                smile: 0.12,
                width: 0.78,
                raise: -0.35,
                tilt: -0.75,
                flat: 0.62,
                squint: 0.12,
                blush: 0.2,
                ..e
            },
            op::MOOD_SURPRISE => Expr {
                smile: 0.0,
                open: 0.8,
                upper: 0.48,
                width: 0.42,
                raise: 1.0,
                tilt: 0.35,
                widen: 1.0,
                blush: 0.3,
                ..e
            },
            op::MOOD_EFFORT => Expr {
                smile: -0.12,
                open: 0.62,
                upper: 0.42,
                width: 1.25,
                teeth: 1.0,
                raise: -0.45,
                tilt: -0.95,
                strain: 1.0,
                blush: 0.75,
                ..e
            },
            // Happy (and auto's default): the gentle smile.
            _ => Expr {
                smile: 0.85,
                open: 0.26,
                upper: 0.05,
                raise: 0.12,
                tilt: 0.15,
                squint: 0.3,
                blush: 0.42,
                ..e
            },
        }
    }

    pub fn lerp(&self, o: &Expr, k: f32) -> Expr {
        let l = |a: f32, b: f32| a + (b - a) * k;
        Expr {
            smile: l(self.smile, o.smile),
            open: l(self.open, o.open),
            upper: l(self.upper, o.upper),
            width: l(self.width, o.width),
            teeth: l(self.teeth, o.teeth),
            raise: l(self.raise, o.raise),
            tilt: l(self.tilt, o.tilt),
            squint: l(self.squint, o.squint),
            strain: l(self.strain, o.strain),
            flat: l(self.flat, o.flat),
            droop: l(self.droop, o.droop),
            widen: l(self.widen, o.widen),
            blush: l(self.blush, o.blush),
        }
    }
}

/// What the body is doing (avatar.rs reads it from the pose).
#[derive(Clone, Copy, Debug, Default)]
pub struct Body {
    /// Both hands up over the head.
    pub arms_up: bool,
    /// The hips rising (torso lengths a second; a jump).
    pub rise: f32,
    /// How fast the hands and feet move (m/s, this frame).
    pub speed: f32,
}

/// The face's numbers for the shader (avatar.rs packs them).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct FaceOut {
    pub gaze: Vec2,
    /// The upper lids' blink (0 open .. 1 shut).
    pub blink: f32,
    pub expr: Expr,
}

/// One player's face, stepped each frame.
#[derive(Clone, Debug)]
pub struct FaceLife {
    rng: u32,
    pub time: f32,
    next_blink: f32,
    /// The current blink's start, and a second one to come.
    blink_at: Option<f32>,
    double_at: Option<f32>,
    /// Gaze: from, to, the jump's start; the next jump.
    gaze_from: Vec2,
    gaze_to: Vec2,
    gaze_at: f32,
    next_dart: f32,
    /// The expression's blend: from, to, start, length; the mood it is to.
    from: Expr,
    to: Expr,
    blend_at: f32,
    blend_len: f32,
    mood: u8,
    /// The game's mood as last seen (to blend on a change).
    game: (u8, f32),
    /// Auto: the mood, since when, and the body's state.
    auto: u8,
    auto_since: f32,
    speed: f32,
    still_for: f32,
    fast_for: f32,
    effort: bool,
    joy_left: f32,
    /// No blinks or darts (comparison sheets: DAD_AV3_FACE=still).
    pub idle: bool,
}

impl FaceLife {
    pub fn new(seed: u32) -> FaceLife {
        let mut f = FaceLife {
            rng: seed.wrapping_mul(2_654_435_761).max(1),
            time: 0.0,
            next_blink: 0.0,
            blink_at: None,
            double_at: None,
            gaze_from: Vec2::ZERO,
            gaze_to: Vec2::ZERO,
            gaze_at: -1.0,
            next_dart: 0.0,
            from: Expr::of(op::MOOD_HAPPY),
            to: Expr::of(op::MOOD_HAPPY),
            blend_at: 0.0,
            blend_len: 0.01,
            mood: op::MOOD_HAPPY,
            game: (op::MOOD_AUTO, 0.0),
            auto: op::MOOD_HAPPY,
            auto_since: 0.0,
            speed: 0.0,
            still_for: 0.0,
            fast_for: 0.0,
            effort: false,
            joy_left: 0.0,
            idle: false,
        };
        // (The first blink soon, but not at once; four players never in step.)
        f.next_blink = f.range(0.6, 3.0);
        f.next_dart = f.range(DART_EVERY.0, DART_EVERY.1);
        f
    }

    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng >> 8) as f32 / (1u32 << 24) as f32
    }

    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.rand()
    }

    /// The mood being shown (or blended to).
    pub fn mood(&self) -> u8 {
        self.mood
    }

    fn blend_to(&mut self, mood: u8, secs: f32) {
        if mood == self.mood {
            return;
        }
        self.from = self.expr();
        self.to = Expr::of(mood);
        self.blend_at = self.time;
        self.blend_len = secs;
        if secs <= 0.02 {
            // At once.
            self.from = self.to;
        }
        self.mood = mood;
    }

    /// The expression now.
    pub fn expr(&self) -> Expr {
        let k = (self.time - self.blend_at) / self.blend_len.max(0.01);
        if k >= 1.0 {
            return self.to;
        }
        let k = k.max(0.0);
        self.from.lerp(&self.to, k * k * (3.0 - 2.0 * k))
    }

    /// The body's mood (MOOD_AUTO's), from what it does.
    fn auto_mood(&mut self, dt: f32, body: &Body) -> u8 {
        self.speed += (body.speed - self.speed) * (1.0 - (-dt / 0.3).exp());
        self.joy_left = if body.arms_up || body.rise > JUMP_RISE {
            JOY_LINGER
        } else {
            (self.joy_left - dt).max(0.0)
        };
        self.still_for = if self.speed < STILL_SPEED {
            self.still_for + dt
        } else {
            0.0
        };
        if self.speed > FAST_SPEED {
            self.fast_for += dt;
        } else if self.speed < FAST_OFF {
            self.fast_for = 0.0;
            self.effort = false;
        }
        if self.fast_for > FAST_FOR {
            self.effort = true;
        }
        let want = if self.joy_left > 0.0 {
            op::MOOD_JOY
        } else if self.effort {
            op::MOOD_EFFORT
        } else if self.still_for > STILL_FOR {
            op::MOOD_CALM
        } else {
            op::MOOD_HAPPY
        };
        // Joy at once; anything else only once the last has held a while.
        if want != self.auto && (want == op::MOOD_JOY || self.time - self.auto_since >= AUTO_HOLD) {
            self.auto = want;
            self.auto_since = self.time;
        }
        self.auto
    }

    /// One frame: `game` the game's mood and blend (op::AVATAR3D_MOOD;
    /// MOOD_AUTO: the body's).
    pub fn step(&mut self, dt: f32, game: (u8, f32), body: &Body) -> FaceOut {
        let dt = dt.clamp(0.0, 0.1);
        self.time += dt;
        let t = self.time;
        let auto = self.auto_mood(dt, body);
        if game.0 != op::MOOD_AUTO {
            if game != self.game || game.0 != self.mood {
                self.blend_to(game.0, game.1);
            }
        } else {
            let secs = if self.game.0 != op::MOOD_AUTO {
                // Handed back to the body: over the game's blend.
                game.1
            } else if auto == op::MOOD_JOY {
                JOY_BLEND
            } else {
                AUTO_BLEND
            };
            self.blend_to(auto, secs);
        }
        self.game = game;
        let expr = self.expr();
        // Blinks.
        if !self.idle {
            if self.blink_at.is_none() && t >= self.next_blink {
                self.blink_at = Some(t);
                self.double_at = (self.rand() < DOUBLE_CHANCE)
                    .then(|| t + self.range(DOUBLE_GAP.0, DOUBLE_GAP.1));
                self.next_blink = t + self.range(BLINK_MIN, BLINK_MAX);
            }
            if let Some(d) = self.double_at.filter(|d| t >= *d) {
                self.blink_at = Some(d);
                self.double_at = None;
            }
        }
        let blink = self.blink_at.map_or(0.0, |s| blink_curve(t - s));
        if self.blink_at.is_some_and(|s| t - s >= BLINK_LEN) {
            self.blink_at = None;
        }
        // Eye darts: smaller and rarer when focused or wide-eyed.
        if !self.idle && t >= self.next_dart {
            let calm = 1.0 - 0.6 * expr.flat.max(expr.widen);
            self.gaze_from = self.gaze(t);
            self.gaze_to = if self.rand() < 0.4 {
                Vec2::ZERO
            } else {
                Vec2::new(self.range(-0.32, 0.32), self.range(-0.14, 0.2)) * calm
            };
            self.gaze_at = t;
            self.next_dart = t + self.range(DART_EVERY.0, DART_EVERY.1);
        }
        FaceOut {
            gaze: self.gaze(t),
            blink,
            expr,
        }
    }

    fn gaze(&self, t: f32) -> Vec2 {
        let k = ((t - self.gaze_at) / DART_LEN).clamp(0.0, 1.0);
        self.gaze_from.lerp(self.gaze_to, k * k * (3.0 - 2.0 * k))
    }
}

/// How shut the lids are `s` seconds into a blink.
pub fn blink_curve(s: f32) -> f32 {
    if s < 0.0 || s >= BLINK_LEN {
        0.0
    } else if s < BLINK_CLOSE {
        let k = s / BLINK_CLOSE;
        k * k * (3.0 - 2.0 * k)
    } else if s < BLINK_CLOSE + BLINK_HOLD {
        1.0
    } else {
        let k = (s - BLINK_CLOSE - BLINK_HOLD) / BLINK_OPEN;
        1.0 - k * k * (3.0 - 2.0 * k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn live(seed: u32) -> FaceLife {
        FaceLife::new(seed)
    }

    /// Blinks start 2-6 s apart, except a double blink's second, which
    /// follows within a third of a second; each is short and shuts fully.
    #[test]
    fn blinks_come_every_two_to_six_seconds_some_doubled() {
        for seed in [1u32, 7, 42, 999] {
            let mut f = live(seed);
            let mut starts = Vec::new();
            let (mut last, mut shut_for, mut max_shut) = (0.0f32, 0.0f32, 0.0f32);
            let mut longest_shut = 0.0f32;
            for _ in 0..(60.0 * 600.0) as usize {
                let o = f.step(
                    DT,
                    (op::MOOD_AUTO, 0.0),
                    &Body {
                        speed: 0.5,
                        ..Body::default()
                    },
                );
                if o.blink > 0.0 && last == 0.0 {
                    starts.push(f.time);
                }
                shut_for = if o.blink > 0.0 { shut_for + DT } else { 0.0 };
                longest_shut = longest_shut.max(shut_for);
                max_shut = max_shut.max(o.blink);
                last = o.blink;
            }
            assert!(max_shut > 0.95, "a blink shuts the eyes");
            assert!(
                longest_shut <= BLINK_LEN + 2.0 * DT,
                "blinks are short: {longest_shut}"
            );
            let gaps: Vec<f32> = starts.windows(2).map(|w| w[1] - w[0]).collect();
            let doubles = gaps.iter().filter(|g| **g < 1.0).count();
            assert!(doubles > 3, "some double blinks ({doubles})");
            assert!(
                (doubles as f32) < gaps.len() as f32 * 0.4,
                "doubles are occasional"
            );
            // A gap is a double's (0.24-0.34 s, one frame either way), or
            // runs from one blink's start to the next: 2-6 s, less the
            // double's lead when the one before was doubled.
            for g in &gaps {
                let double = (DOUBLE_GAP.0 - DT..=DOUBLE_GAP.1 + DT).contains(g);
                let single = (BLINK_MIN - DOUBLE_GAP.1 - DT..=BLINK_MAX + DT).contains(g);
                assert!(double || single, "seed {seed}: a gap of {g} s");
            }
            let mean = gaps.iter().filter(|g| **g > 1.0).sum::<f32>()
                / gaps.iter().filter(|g| **g > 1.0).count() as f32;
            assert!((3.2..4.8).contains(&mean), "mean interval {mean}");
        }
    }

    #[test]
    fn players_blink_out_of_step_and_sheets_stay_still() {
        let mut a = live(1);
        let mut b = live(2);
        let mut together = 0;
        for _ in 0..3600 {
            let (x, y) = (
                a.step(DT, (0, 0.0), &Body::default()),
                b.step(DT, (0, 0.0), &Body::default()),
            );
            if x.blink > 0.5 && y.blink > 0.5 {
                together += 1;
            }
        }
        assert!(together < 12);
        let mut s = FaceLife::new(3);
        s.idle = true;
        for _ in 0..3600 {
            let o = s.step(DT, (op::MOOD_JOY, 0.2), &Body::default());
            assert_eq!((o.blink, o.gaze), (0.0, Vec2::ZERO));
        }
    }

    /// A game's mood blends in over its seconds (smoothly, monotonically)
    /// and holds; Auto hands it back to the body.
    #[test]
    fn a_games_mood_blends_over_its_seconds() {
        let mut f = FaceLife::new(5);
        let happy = Expr::of(op::MOOD_HAPPY);
        let joy = Expr::of(op::MOOD_JOY);
        let mut last = f.step(DT, (op::MOOD_AUTO, 0.0), &Body::default()).expr.open;
        assert_eq!(last, happy.open);
        let mut at_half = None;
        for i in 1..=90 {
            let o = f.step(DT, (op::MOOD_JOY, 1.0), &Body::default());
            assert!(o.expr.open >= last - 1e-6, "monotonic");
            last = o.expr.open;
            if i == 30 {
                at_half = Some(o.expr);
            }
        }
        let half = at_half.unwrap();
        assert!(
            half.open > happy.open + 0.2 * (joy.open - happy.open)
                && half.open < joy.open - 0.2 * (joy.open - happy.open),
            "{half:?}"
        );
        let held = f.step(DT, (op::MOOD_JOY, 1.0), &Body::default()).expr;
        assert_eq!(held, joy);
        // Instant (0 s): the next frame.
        let e = f.step(DT, (op::MOOD_SURPRISE, 0.0), &Body::default()).expr;
        assert_eq!(e, Expr::of(op::MOOD_SURPRISE));
        // Back to the body (still: happy, then calm after a while).
        for _ in 0..(60.0 * (STILL_FOR + 1.5)) as usize {
            f.step(DT, (op::MOOD_AUTO, 0.3), &Body::default());
        }
        assert_eq!(f.mood(), op::MOOD_CALM);
        assert_eq!(f.expr(), Expr::of(op::MOOD_CALM));
    }

    /// Auto: arms up is joy at once (and lingers), a fast move effort
    /// (not one quick flick), standing still calm.
    #[test]
    fn the_body_drives_the_mood() {
        let mut f = FaceLife::new(9);
        let run = |f: &mut FaceLife, secs: f32, b: Body| {
            for _ in 0..(secs * 60.0) as usize {
                f.step(DT, (op::MOOD_AUTO, 0.0), &b);
            }
        };
        run(
            &mut f,
            1.0,
            Body {
                speed: 0.8,
                ..Body::default()
            },
        );
        assert_eq!(f.mood(), op::MOOD_HAPPY);
        run(
            &mut f,
            0.1,
            Body {
                arms_up: true,
                speed: 0.8,
                ..Body::default()
            },
        );
        assert_eq!(f.mood(), op::MOOD_JOY);
        run(
            &mut f,
            0.8,
            Body {
                speed: 0.8,
                ..Body::default()
            },
        );
        assert_eq!(f.mood(), op::MOOD_JOY, "joy lingers");
        run(
            &mut f,
            1.5,
            Body {
                speed: 0.8,
                ..Body::default()
            },
        );
        assert_eq!(f.mood(), op::MOOD_HAPPY);
        run(
            &mut f,
            0.1,
            Body {
                rise: 2.5,
                speed: 0.8,
                ..Body::default()
            },
        );
        assert_eq!(f.mood(), op::MOOD_JOY, "a jump");
        run(
            &mut f,
            2.5,
            Body {
                speed: 0.8,
                ..Body::default()
            },
        );
        // One quick flick is not effort; a sustained fast move is.
        run(
            &mut f,
            0.08,
            Body {
                speed: 6.0,
                ..Body::default()
            },
        );
        run(
            &mut f,
            0.5,
            Body {
                speed: 0.8,
                ..Body::default()
            },
        );
        assert_eq!(f.mood(), op::MOOD_HAPPY);
        run(
            &mut f,
            1.0,
            Body {
                speed: 3.5,
                ..Body::default()
            },
        );
        assert_eq!(f.mood(), op::MOOD_EFFORT);
        run(&mut f, 3.5, Body::default());
        assert_eq!(f.mood(), op::MOOD_CALM);
    }

    #[test]
    fn every_mood_is_distinct_and_in_range() {
        let moods = [
            op::MOOD_CALM,
            op::MOOD_HAPPY,
            op::MOOD_JOY,
            op::MOOD_FOCUS,
            op::MOOD_SURPRISE,
            op::MOOD_EFFORT,
        ];
        for (i, a) in moods.iter().enumerate() {
            let e = Expr::of(*a);
            for v in [
                e.open, e.teeth, e.squint, e.strain, e.flat, e.droop, e.widen, e.blush, e.upper,
            ] {
                assert!((0.0..=1.0).contains(&v));
            }
            assert!(
                (-1.0..=1.0).contains(&e.smile)
                    && (-1.0..=1.0).contains(&e.raise)
                    && (-1.0..=1.0).contains(&e.tilt)
            );
            for b in &moods[i + 1..] {
                assert_ne!(e, Expr::of(*b));
            }
        }
        assert_eq!(Expr::of(op::MOOD_AUTO), Expr::of(op::MOOD_HAPPY));
        assert_eq!(Expr::of(250), Expr::of(op::MOOD_HAPPY));
    }
}
