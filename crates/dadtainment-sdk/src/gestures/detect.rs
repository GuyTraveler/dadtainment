//! The detectors: each gesture's evidence (0..1) from one fresh pose in
//! the body's frame and the hands' recent shapes. The recognizer (mod.rs)
//! turns evidence into strength, hysteresis, dwell and `fired`.
//!
//! Thresholds are in torso lengths (TL) and seconds; docs/GESTURES.md has
//! the table of what tells each gesture apart. Sizes are always compared
//! with the player's learnt jitter too: a motion must stand clear of it.

use super::frame::Frame;
use super::track::{Band, Shape, Track, band, ramp};
use super::{COUNT, Gesture as G};
use crate::Vec2;

/// The shape window (s): about a second, so a gesture is read within a
/// second of starting.
const WINDOW: f32 = 0.9;
/// The rhythmic hand motions, in `hand_scores` order.
const HAND: [G; 7] = [
    G::Wave,
    G::Pat,
    G::Stroke,
    G::Scrub,
    G::Stir,
    G::Wiggle,
    G::Tickle,
];
/// Each rhythm's typical pace (2 x size x rate, TL/s): vigour 1.
fn ref_pace(g: G) -> f32 {
    match g {
        G::Wave => 1.6,
        G::Pat => 0.9,
        G::Stroke => 1.3,
        G::Scrub => 1.0,
        G::Stir => 1.3,
        G::Wiggle => 1.8,
        G::Tickle => 1.6,
        G::Towel => 1.4,
        G::Rock => 0.45,
        _ => 1.0,
    }
}
const SIDE: [f32; 2] = [-1.0, 1.0];

/// Evidence for every gesture this pose.
#[derive(Clone, Debug, Default)]
pub struct Out {
    /// Evidence to start (some gestures need more to start than to go on).
    pub on: [f32; COUNT],
    /// Evidence to go on.
    pub hold: [f32; COUNT],
    pub moment: [bool; COUNT],
    pub at: [Option<Vec2>; COUNT],
    pub hand: [Option<usize>; COUNT],
    pub vigor: [f32; COUNT],
    pub rate: [f32; COUNT],
    pub beat: [bool; COUNT],
}

impl Out {
    fn set(&mut self, g: G, e: f32) {
        self.on[g as usize] = e;
        self.hold[g as usize] = e;
    }
}

#[derive(Clone, Copy, Debug)]
struct Closing {
    t0: f32,
    d: f32,
    at: Vec2,
}

/// A band's strength with its jitter floor learnt (minimum statistics) and
/// taken off.
#[derive(Clone, Debug, Default)]
struct Floored {
    band: Band,
    floor: f32,
    learnt: bool,
}

impl Floored {
    fn feed(&mut self, x: f32, dt: f32, t: f32, settle: f32) -> f32 {
        let r = self.band.feed(x, dt);
        if t > settle {
            if !self.learnt {
                self.learnt = true;
                self.floor = r;
            } else if r < self.floor {
                self.floor += (r - self.floor) * 0.2;
            } else {
                self.floor *= 1.0 + 0.06 * dt;
            }
        }
        self.value()
    }
    fn fade(&mut self, dt: f32) -> f32 {
        self.band.fade(dt);
        self.value()
    }
    fn value(&self) -> f32 {
        let r = self.band.rms();
        let f = if self.learnt { self.floor * 1.15 } else { r };
        (r * r - f * f).max(0.0).sqrt()
    }
}

#[derive(Clone, Debug)]
pub struct Detect {
    t0: Option<f32>,
    tracks: [Track; 4],
    last: Out,
    throw_until: f32,
    low_at: f32,
    scoop_until: f32,
    apart_at: f32,
    apart_order: f32,
    closing: Option<Closing>,
    clap_until: f32,
    jump_up: bool,
    body_busy: f32,
    open_at: f32,
    bands: [Floored; 4],
    quiet_until: f32,
    held_off: f32,
    /// A line about the body's readers (for tuning).
    pub debug: String,
}

impl Default for Detect {
    fn default() -> Self {
        let never = -100.0;
        Detect {
            t0: None,
            tracks: Default::default(),
            last: Out::default(),
            throw_until: 0.0,
            low_at: never,
            scoop_until: 0.0,
            apart_at: never,
            apart_order: 1.0,
            closing: None,
            clap_until: 0.0,
            jump_up: false,
            body_busy: never,
            open_at: never,
            bands: Default::default(),
            quiet_until: 0.0,
            held_off: 0.0,
            debug: String::new(),
        }
    }
}

/// How clearly a size stands out of the jitter.
fn clear(size: f32, noise: f32) -> f32 {
    // (Jitter alone, after its learnt spread is taken off, measures about
    // 1.7 sigma one time in three over a second's window.)
    ramp(size, 2.5 * noise, 3.5 * noise)
}

/// The rhythmic one-hand motions' scores for one shape, in `HAND` order.
fn hand_scores(s: &Shape, short: bool) -> [f32; 7] {
    let y = s.mean.y;
    let f = s.freq;
    let revs = s.reversals as f32;
    // The size of a back-and-forth: its swing, kept honest by the
    // jitter-corrected spread (jitter inflates the extremes).
    let size = s.swing.min(s.amp * 1.4);
    // (A short look has fewer samples: it must stand further clear.)
    let snr = clear(s.amp, s.noise * if short { 1.35 } else { 1.0 });
    let fast = ramp(f, 2.9, 3.5);
    let slow = 1.0 - fast;
    // Over the body, below the shoulders (a hand up by the head is a
    // wave or a throw's wind-up).
    let zone = band(y, -1.25, -1.05, 0.1, 0.25) * ramp(s.hi.y, 0.35, 0.2);
    // A rhythm repeats itself evenly (fidgeting doesn't).
    let steady = ramp(s.even, 0.4, 0.6);
    let minor = if s.amp > 1e-4 {
        s.amp_minor / s.amp
    } else {
        0.0
    };
    let round =
        ramp(minor, 0.25, 0.4) * ramp(s.turns.abs(), 0.45, 0.7) * ramp(s.circ.abs(), 0.3, 0.5);
    let notround = 1.0 - ramp(minor, 0.25, 0.4) * ramp(s.turns.abs(), 0.3, 0.55);
    let lin = ramp(s.linear, 0.5, 0.72);
    let vert = ramp(s.axis.y.abs(), 0.78, 0.9);
    let horiz = ramp(s.axis.x.abs(), 0.6, 0.8);
    let short = band(size, 0.06, 0.1, 0.34, 0.4);
    // Back and forth: twice, or once and most of the way back again.
    let again = ramp(revs, 1.0, 2.0).max(ramp(s.back, 0.6, 0.85));
    let wave = snr
        * ramp(y, 0.05, 0.18)
        * horiz
        * ramp(size, 0.24, 0.32)
        * again
        * steady
        * notround
        * slow
        * ramp(s.linear, 0.3, 0.5)
        * ramp(f, 0.6, 0.9);
    // A pat: quick (pats come at 1.5-3 a second; a hand drifting about
    // the tummy is slower) short bobs, up and down.
    let pat =
        snr * zone * vert * lin * short * again * steady * notround * slow * ramp(f, 1.1, 1.3);
    // A stroke: a long sweep and back along the same line (a reach to a
    // place and a stop never comes back).
    let stroke = snr
        * zone
        * lin
        * notround
        * ramp(size, 0.34, 0.42)
        * ramp(s.back, 0.45, 0.65)
        * steady
        * ramp(f, 2.9, 2.4);
    let zone2 = band(y, -1.25, -1.05, 0.25, 0.4);
    let scrub = snr * zone2 * round * band(s.amp, 0.05, 0.08, 0.34, 0.42) * ramp(f, 1.2, 1.5);
    let stir = snr * zone2 * round * ramp(s.amp, 0.36, 0.46);
    let wiggle = snr
        * band(y, -0.25, -0.1, 0.7, 0.85)
        * fast
        * band(size, 0.08, 0.11, 0.3, 0.36)
        * ramp(revs, 2.0, 3.0)
        * notround;
    let tickle = snr
        * band(y, -1.35, -1.2, -0.25, -0.1)
        * fast
        * band(size, 0.08, 0.11, 0.32, 0.4)
        * ramp(revs, 2.0, 3.0)
        * notround;
    [wave, pat, stroke, scrub, stir, wiggle, tickle]
}

impl Detect {
    /// The player is out of view (or their shoulders are).
    pub fn lost(&mut self, t: f32) {
        for tr in &mut self.tracks {
            tr.push(t, None);
        }
        self.closing = None;
        self.last = Out::default();
    }

    /// No fresh pose this frame: the last evidence holds (no new moments).
    pub fn hold(&self, _t: f32) -> Out {
        let mut o = self.last.clone();
        o.moment = [false; COUNT];
        o.beat = [false; COUNT];
        o
    }

    /// The hands' and their middle's shapes (for debugging and tuning).
    pub fn shapes(&self) -> [Option<Shape>; 4] {
        [0, 1, 2, 3].map(|k| self.tracks[k].shape)
    }

    pub fn read(&mut self, t: f32, dt: f32, f: &Frame, turn: f32, listen: &[bool; COUNT]) -> Out {
        let t0 = *self.t0.get_or_insert(t);
        let mut o = Out::default();
        let both = f.hand[0].zip(f.hand[1]);
        self.tracks[0].push(t, f.hand[0]);
        self.tracks[1].push(t, f.hand[1]);
        self.tracks[2].push(t, both.map(|(l, r)| (l + r) * 0.5));
        self.tracks[3].push(t, both.map(|(l, r)| r - l));
        for tr in &mut self.tracks {
            tr.analyse(t, WINDOW);
        }
        // A hand not seen still (out of view at rest) borrows the other's
        // jitter; the hands' middle and difference carry about half and
        // twice a hand's.
        for k in 0..2 {
            if !self.tracks[k].noise_learnt() {
                // The other hand's, else the shoulders' (the hands jitter
                // about three times as much: smaller, lighter smoothing).
                let n = if self.tracks[1 - k].noise_learnt() {
                    self.tracks[1 - k].noise2
                } else {
                    (f.jitter2 * 3.0).max(1e-5)
                };
                self.tracks[k].borrow_noise(n);
            }
        }
        let hands_noise = self.tracks[0].noise2.max(self.tracks[1].noise2);
        self.tracks[2].borrow_noise(hands_noise * 0.5);
        self.tracks[3].borrow_noise(hands_noise * 2.0);
        let beats = [0, 1, 2, 3].map(|k| self.tracks[k].beat());
        let vel = [self.tracks[0].vel(t), self.tracks[1].vel(t)];
        let hand_any = [f.hand[0].or(f.hand_faint[0]), f.hand[1].or(f.hand_faint[1])];

        // The hands' rhythms wait until the player's jitter is known (the
        // first second: a game's countdown), and rest while the whole
        // body moves (a jump, a squat swings the arms) or just after a
        // throw or a scoop.
        let ready = t - t0 >= 0.9;
        let body = self.jump_up || f.rise.abs() > 0.12;
        if body {
            self.quiet_until = self.quiet_until.max(t + 0.5);
        }
        let damp = if !ready {
            0.0
        } else if t < self.quiet_until {
            0.15
        } else {
            1.0
        };
        self.rhythm(&mut o, f, listen, beats, damp);
        let squat = self.holds(&mut o, t, f, vel, hand_any, turn);
        self.moments(&mut o, t, f, hand_any);
        for g in [G::Throw, G::Scoop, G::Jump] {
            if o.moment[g as usize] {
                self.quiet_until = t + 0.8;
            }
        }
        self.march(&mut o, t, dt, f, squat, t0 + 1.0);
        self.last = o.clone();
        o
    }

    /// A track's rhythm scores: the better of its full and short looks.
    fn scores(&self, k: usize) -> Option<[f32; 7]> {
        let tr = &self.tracks[k];
        let a = tr.shape.map(|s| hand_scores(&s, false));
        let b = tr.short.map(|s| hand_scores(&s, true));
        match (a, b) {
            (Some(a), Some(b)) => Some(std::array::from_fn(|i| a[i].max(b[i]))),
            (a, b) => a.or(b),
        }
    }

    fn rhythm(
        &mut self,
        o: &mut Out,
        f: &Frame,
        listen: &[bool; COUNT],
        beats: [bool; 4],
        damp: f32,
    ) {
        let shapes = [0, 1, 2, 3].map(|k| self.tracks[k].shape);
        // Each hand's scores. A one-handed rhythm wants the other hand
        // quiet, or doing the same (both hands scrubbing is scrubbing).
        let scores = [0, 1].map(|k| self.scores(k));
        let top_class = |sc: &Option<[f32; 7]>| {
            sc.and_then(|v| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .filter(|m| *m.1 > 0.25)
                    .map(|m| m.0)
            })
        };
        let classes = [top_class(&scores[0]), top_class(&scores[1])];
        let mut best = [(0.0f32, 0usize); 7];
        for k in 0..2 {
            let (Some(s), Some(sc)) = (shapes[k], scores[k]) else {
                continue;
            };
            let other_busy = shapes[1 - k]
                .is_some_and(|o| o.amp > 0.15f32.max(0.6 * s.amp) && classes[1 - k] != classes[k]);
            let alone = if other_busy { 0.3 } else { 1.0 };
            for (c, v) in sc.into_iter().enumerate() {
                if v * alone > best[c].0 {
                    best[c] = (v * alone, k);
                }
            }
        }
        // Both hands together: their middle (moving in step) and their
        // difference (moving against each other).
        let (mut towel, mut rock, mut suppress) = (0.0f32, 0.0f32, 0.0f32);
        if let Some((l, r)) = both(f) {
            // Cradled forearms are about level (clasped hands hang).
            let mut level = 0.6;
            let el: Vec<f32> = (0..2)
                .filter_map(|k| f.elbow[k].map(|e| ramp(([l, r][k].y - e.y).abs(), 0.32, 0.2)))
                .collect();
            if !el.is_empty() {
                level = el.iter().sum::<f32>() / el.len() as f32;
            }
            // Both looks (the full window and the short one), the better.
            let mut two = TwoHands::default();
            for (m, d) in [
                (self.tracks[2].shape, self.tracks[3].shape),
                (self.tracks[2].short, self.tracks[3].short),
            ] {
                if let (Some(m), Some(d)) = (m, d) {
                    let x = two_hands(&m, &d, level);
                    two = two.max(&x);
                }
            }
            towel = two.towel;
            rock = two.rock;
            let common = two.common;
            self.held_off = self
                .held_off
                .max(two.clapping.max(two.pumping).max(two.lifting));
            suppress = towel.max(rock).max(two.clapping).max(two.pumping);
            for c in [2, 3, 4] {
                best[c].0 *= 1.0 - two.lifting;
            }
            if common > 0.5 {
                for (c, v) in self.scores(2).unwrap_or_default().into_iter().enumerate() {
                    if c != 2 && v * common > best[c].0 {
                        best[c] = (v * common, 2);
                    }
                }
            }
        }
        // (Clapping, pumping arms and lifting together hold the one-hand
        // rhythms off a moment longer, through a dropped wrist or two.)
        suppress = suppress.max(self.held_off);
        self.held_off *= 0.9;
        let mut cands: Vec<(G, f32, usize)> = HAND
            .iter()
            .enumerate()
            .map(|(c, g)| (*g, best[c].0 * (1.0 - 0.9 * suppress) * damp, best[c].1))
            .collect();
        cands.push((G::Towel, towel * damp, 2));
        cands.push((G::Rock, rock * damp, 2));
        // One wins (of those listened for); the rest are damped.
        let top = cands
            .iter()
            .filter(|c| listen[c.0 as usize])
            .map(|c| c.1)
            .fold(0.0f32, f32::max);
        for (g, e, k) in cands {
            let i = g as usize;
            let e = if e < top { e * 0.3 } else { e };
            o.set(g, e);
            if let Some(s) = shapes[k] {
                o.at[i] = Some(s.mean);
                o.hand[i] = (k < 2).then_some(k);
                o.rate[i] = s.freq;
                o.vigor[i] = (s.pace() / ref_pace(g)).clamp(0.0, 3.0);
                o.beat[i] = beats[k];
            }
        }
    }

    /// The held poses; returns the squat's evidence (for the march).
    fn holds(
        &mut self,
        o: &mut Out,
        t: f32,
        f: &Frame,
        _vel: [Vec2; 2],
        hand_any: [Option<Vec2>; 2],
        turn: f32,
    ) -> f32 {
        // How still each hand has been over the last moment.
        let still = [0, 1].map(|k| {
            self.tracks[k]
                .spread(t, 0.3)
                .map_or(0.0, |s| ramp(s, 0.07, 0.04))
        });
        // Squatting swings the arms forward for balance: not an offer.
        let crouched = ramp(-f.rise, 0.12, 0.2);
        // Offer: a hand held out towards the screen (the arm points at the
        // camera, so it looks short), up at chest to shoulder height (a
        // bent arm resting at the side holds its hand lower), on its own
        // side (not folded across), still.
        let mut offer = (0.0f32, None, None);
        for k in 0..2 {
            if let Some(w) = f.hand[k] {
                let height = band(w.y, -0.62, -0.48, 0.15, 0.3);
                let fore = ramp(w.distance(f.shoulder[k]) / f.arm, 0.72, 0.58);
                let own = ramp(SIDE[k] * w.x, -0.22, -0.1);
                let e = height * fore * own * still[k] * (1.0 - crouched);
                if e > offer.0 {
                    offer = (e, Some(w), Some(k));
                }
            }
        }
        o.set(G::Offer, offer.0);
        o.at[G::Offer as usize] = offer.1;
        o.hand[G::Offer as usize] = offer.2;

        // Hug: both wrists across to the other side at chest height, the
        // arms having been open wide just before (to start; folded arms
        // never were).
        if let (Some(l), Some(r)) = (hand_any[0], hand_any[1]) {
            if l.distance(r) > 1.15 && l.y > -0.7 && r.y > -0.7 {
                self.open_at = t;
            }
            let h = |y: f32| band(y, -0.8, -0.65, 0.3, 0.45);
            let e = (ramp(l.x, -0.12, 0.02) * h(l.y)).min(ramp(-r.x, -0.12, 0.02) * h(r.y));
            let i = G::Hug as usize;
            o.hold[i] = e;
            o.on[i] = if t - self.open_at < 1.8 { e } else { 0.0 };
            o.at[i] = Some((l + r) * 0.5);
        }

        // Arms out: wrists well beyond the shoulders, about level.
        let out = [0, 1].map(|k| {
            hand_any[k].map_or(0.0, |w| {
                ramp(SIDE[k] * w.x, 0.75, 0.92) * band(w.y, -0.55, -0.4, 0.4, 0.55)
            })
        });
        o.set(G::ArmsWide, out[0].min(out[1]));
        let mut point = (0.0f32, 0usize);
        for k in 0..2 {
            let steady = if f.hand[k].is_some() {
                still[k].max(0.3)
            } else {
                0.8
            };
            let e = out[k] * (1.0 - out[1 - k]) * ramp(steady, 0.2, 0.5);
            if e > point.0 {
                point = (e, k);
            }
        }
        o.set(G::Point, point.0);
        o.at[G::Point as usize] = hand_any[point.1];
        o.hand[G::Point as usize] = Some(point.1);

        // Both arms up: each wrist over the head, or (beyond the top of
        // the picture) its elbow well up with the hand above it.
        let head = f.nose.map_or(0.5, |n| n.y.max(0.3));
        let up = [0, 1].map(|k| {
            let w = hand_any[k].map_or(0.0, |w| ramp(w.y, head - 0.1, head + 0.05));
            let e = f.elbow[k].or(f.elbow_faint[k]).map_or(0.0, |e| {
                ramp(e.y, 0.12, 0.28)
                    * hand_any[k].map_or(1.0, |w| ramp(w.y - e.y, -0.05, 0.1))
                    * 0.9
            });
            w.max(e)
        });
        o.set(G::ArmsUp, up[0].min(up[1]));

        // Squat: the shoulders well below where they stand (the hips too,
        // when seen).
        let hips = f.hip_rise.map_or(1.0, |h| ramp(-h, 0.08, 0.18));
        let squat = ramp(-f.rise, 0.2, 0.32) * hips;
        o.set(G::Squat, squat);

        // A turn of the body: the SDK's Turning, confirmed by the shoulders
        // narrowing (a turn of the head alone moves the nose, not them).
        o.set(
            G::Turn,
            ramp(turn.abs(), 0.4, 0.6) * ramp(f.narrow, 0.06, 0.12),
        );
        squat
    }

    fn moments(&mut self, o: &mut Out, t: f32, f: &Frame, hand_any: [Option<Vec2>; 2]) {
        // Throw: a hand flung down fast (most of a torso length in a
        // quarter of a second) from up beside the head (out to its side,
        // not at the face); the other hand not coming down with it (that's
        // both arms lowered).
        if t >= self.throw_until {
            let falls = [0, 1].map(|k| self.tracks[k].fall(t, 0.25));
            for k in 0..2 {
                let Some((fall, top)) = falls[k] else {
                    continue;
                };
                let other = falls[1 - k].map_or(0.0, |(d, _)| d);
                let noise = self.tracks[k].noise2.sqrt();
                if fall > 0.68f32.max(5.0 * noise)
                    && top.y > 0.1
                    && SIDE[k] * top.x > 0.15
                    && other < 0.35
                {
                    let i = G::Throw as usize;
                    o.moment[i] = true;
                    o.at[i] = f.hand[k];
                    o.hand[i] = Some(k);
                    o.vigor[i] = (fall / 0.9).clamp(0.3, 2.0);
                    self.throw_until = t + 0.6;
                    break;
                }
            }
        }

        // Scoop: both hands down low together, then lifted (side by side,
        // not crossing) up to the chest.
        if let (Some(l), Some(r)) = (hand_any[0], hand_any[1]) {
            if l.y < -0.7 && r.y < -0.7 && (l.x - r.x).abs() < 0.5 {
                self.low_at = t;
            }
            let m = (l + r) * 0.5;
            let lifted = self.tracks[2].rise(t, 0.45).unwrap_or(0.0);
            if t >= self.scoop_until
                && t - self.low_at < 0.9
                && m.y > -0.45
                && lifted > 0.45
                && r.x - l.x > 0.05
                && r.x - l.x < 0.85
            {
                let i = G::Scoop as usize;
                o.moment[i] = true;
                o.at[i] = Some(m);
                o.vigor[i] = (lifted / 0.7).clamp(0.3, 2.0);
                self.scoop_until = t + 0.8;
            }
        }

        // Clap: the hands come together fast from apart, and part again
        // the same way round (passing each other is a hug or folded arms;
        // clasping them is slow and they stay).
        match both(f) {
            Some((l, r)) => {
                let d = l.distance(r);
                let dx = r.x - l.x;
                let m = (l + r) * 0.5;
                if d > 0.45 {
                    self.apart_at = t;
                    self.apart_order = dx.signum();
                }
                match self.closing {
                    None => {
                        if d < 0.2
                            && t - self.apart_at < 0.25
                            && t >= self.clap_until
                            && band(m.y, -1.0, -0.9, 0.55, 0.7) > 0.5
                        {
                            self.closing = Some(Closing { t0: t, d, at: m });
                        }
                    }
                    Some(mut c) => {
                        if dx * self.apart_order < -0.03 || t - c.t0 > 0.35 {
                            self.closing = None;
                        } else if d > c.d + 0.1 && dx * self.apart_order > 0.1 {
                            let i = G::Clap as usize;
                            o.moment[i] = true;
                            o.at[i] = Some(c.at);
                            self.clap_until = t + 0.12;
                            self.closing = None;
                        } else {
                            if d < c.d {
                                c.d = d;
                                c.at = m;
                            }
                            self.closing = Some(c);
                        }
                    }
                }
            }
            None => self.closing = None,
        }

        // Jump: the shoulders (and the hips, when seen) well over where
        // they stand; once until landing.
        let hips_up = f.hip_rise.is_none_or(|h| h > 0.09);
        if !self.jump_up && f.rise > 0.14 && hips_up {
            self.jump_up = true;
            self.body_busy = t;
            let i = G::Jump as usize;
            o.moment[i] = true;
            o.vigor[i] = (f.rise / 0.25).clamp(0.3, 2.0);
        }
        if self.jump_up && f.rise < 0.06 {
            self.jump_up = false;
        }
    }

    /// Marching or jogging on the spot: Lost Temple's stepping reader
    /// (tuned on the S21 FE playtests), read as a rhythm, not a size, each
    /// signal with its jitter floor learnt and taken off. The shoulders'
    /// and hips' bob is the anchor; the knees alone, or the arms or a sway
    /// with some bob, are enough. Not while jumping or squatting, nor
    /// walking in or away.
    fn march(&mut self, o: &mut Out, t: f32, dt: f32, f: &Frame, squat: f32, settle: f32) {
        let busy = f.rise.abs() > 0.1 || squat > 0.2 || self.jump_up;
        if busy {
            self.body_busy = t;
        } else {
            self.bands[0].feed((f.rise + f.hip_rise.unwrap_or(f.rise)) * 0.5, dt, t, settle);
        }
        match (f.knees[0], f.knees[1]) {
            (Some(l), Some(r)) if !busy => {
                self.bands[1].feed(l.y - r.y, dt, t, settle);
            }
            _ => {
                self.bands[1].fade(dt);
            }
        }
        match both(f) {
            Some((l, r)) if l.y < -0.45 && r.y < -0.45 => {
                self.bands[2].feed(l.y - r.y, dt, t, settle);
            }
            _ => {
                self.bands[2].fade(dt);
            }
        }
        self.bands[3].feed(f.at_world.x, dt, t, settle);
        let bob = self.bands[0].value() / 0.03;
        let knees = self.bands[1].value() / 0.08;
        let arms = self.bands[2].value() / 0.1;
        let sway = self.bands[3].value() / 0.03;
        let with_bob = ramp(bob, 0.3, 0.6);
        let score = knees
            .max(bob * 0.8)
            .max(arms * with_bob)
            .max(sway * 0.7 * with_bob);
        let on_the_spot = ramp(f.scale_rate.abs(), 0.12, 0.06);
        let calm = if t - self.body_busy < 1.2 { 0.0 } else { 1.0 };
        let e = ramp(score, 0.3, 0.5) * on_the_spot * calm;
        self.debug = format!(
            "march b{bob:.2} k{knees:.2} a{arms:.2} s{sway:.2} spot{on_the_spot:.2} calm{calm} rise{:.2}",
            f.rise
        );
        let i = G::March as usize;
        o.set(G::March, e);
        o.vigor[i] = (score / 1.2).clamp(0.0, 2.5);
        o.rate[i] = 0.0;
    }
}

/// What both hands are doing together, from their middle's and their
/// difference's shapes.
#[derive(Clone, Copy, Debug, Default)]
struct TwoHands {
    towel: f32,
    rock: f32,
    clapping: f32,
    pumping: f32,
    lifting: f32,
    common: f32,
}

impl TwoHands {
    fn max(&self, o: &TwoHands) -> TwoHands {
        TwoHands {
            towel: self.towel.max(o.towel),
            rock: self.rock.max(o.rock),
            clapping: self.clapping.max(o.clapping),
            pumping: self.pumping.max(o.pumping),
            lifting: self.lifting.max(o.lifting),
            common: self.common.max(o.common),
        }
    }
}

fn two_hands(m: &Shape, d: &Shape, level: f32) -> TwoHands {
    let sep = d.mean.length();
    let common = ramp(m.swing / (d.swing + 0.04), 1.3, 2.2);
    let anti = ramp(d.swing / (m.swing + 0.04), 1.3, 2.2);
    let horiz = |s: &Shape| ramp(s.axis.x.abs(), 0.6, 0.8);
    let vert = |s: &Shape| ramp(s.axis.y.abs(), 0.6, 0.8);
    // Towelling: the hands apart, rubbing quickly side to side together
    // (rocking is slower, the hands close).
    let towel = clear(m.amp, m.noise)
        * common
        * horiz(m)
        * ramp(m.linear, 0.4, 0.6)
        * ramp(m.swing, 0.16, 0.24)
        * ramp(m.reversals as f32, 1.0, 2.0)
        * band(m.freq, 1.0, 1.2, 3.6, 4.2)
        * band(m.mean.y, -1.0, -0.85, 0.25, 0.4)
        * ramp(sep, 0.28, 0.36);
    // Cradled: the hands close together in front, the forearms level.
    let cradle = ramp(sep, 0.42, 0.32) * band(m.mean.y, -1.05, -0.9, -0.2, -0.05) * level;
    let rock = clear(m.amp, m.noise)
        * common
        * cradle
        * horiz(m)
        * ramp(m.swing, 0.12, 0.18)
        * ramp(m.reversals as f32, 0.0, 1.0)
        * ramp(m.freq, 1.45, 1.25);
    let clapping = anti
        * horiz(d)
        * ramp(d.swing, 0.2, 0.3)
        * ramp(d.reversals as f32, 0.0, 1.0)
        * clear(d.amp, d.noise);
    let pumping = anti
        * vert(d)
        * ramp(d.swing, 0.15, 0.25)
        * ramp(m.mean.y, -0.45, -0.6)
        * clear(d.amp, d.noise);
    // Both hands lifting and lowering together is a scoop (or two pats),
    // never a stroke, nor a circle.
    let lifting = common * vert(m) * ramp(m.amp, 0.15, 0.3);
    TwoHands {
        towel,
        rock,
        clapping,
        pumping,
        lifting,
        common,
    }
}

fn both(f: &Frame) -> Option<(Vec2, Vec2)> {
    f.hand[0].zip(f.hand[1])
}
