//! A point's recent path in the body's own frame (torso lengths from the
//! middle of the shoulders, y up), and the shape of its motion over the
//! last moment: how big, along which axis, how straight or round, how many
//! times it turned back, how fast it repeats.
//!
//! Everything here is robust to the phone's keypoints rather than exact:
//! - samples come irregularly (a camera at 15-30 Hz, frames dropped,
//!   a hand missing for a few frames): every measure uses the samples'
//!   own times, and short gaps are bridged;
//! - jitter is measured, not assumed: while a hand is still, its spread is
//!   learnt (per player, per hand) and taken off the motion's size, so a
//!   noisy far-away child's resting hand reads as resting;
//! - turning back (a reversal) needs a real swing (hysteresis), never one
//!   frame's wobble;
//! - roundness is the share of steps turning the same way (the sign of the
//!   cross product), which jitter cannot fake: a line, a figure of eight or
//!   noise read near 0, a circle or an ellipse near 1.

use std::collections::VecDeque;

use crate::Vec2;

/// How much history is kept (s).
pub const KEEP: f32 = 1.6;
/// A gap longer than this (s) starts the path afresh.
const GAP: f32 = 0.4;
/// The jitter assumed before any is learnt (torso lengths, per axis).
const NOISE0: f32 = 0.02;
const NOISE_MIN: f32 = 0.004;
const NOISE_MAX: f32 = 0.15;

/// The shape of the last moment's motion.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shape {
    pub n: usize,
    /// Seconds covered.
    pub span: f32,
    pub mean: Vec2,
    pub lo: Vec2,
    pub hi: Vec2,
    /// Peak-to-peak size along the main axis (jitter taken off): for a
    /// circle, its diameter.
    pub amp: f32,
    /// Peak-to-peak size across it.
    pub amp_minor: f32,
    /// The main axis (unit; its sign means nothing).
    pub axis: Vec2,
    /// 0 (round, or no motion) .. 1 (along a line).
    pub linear: f32,
    /// -1 .. 1: the share of steps turning the same way (+ anticlockwise).
    pub circ: f32,
    /// Turns made (signed, + anticlockwise).
    pub turns: f32,
    /// Times it turned back along the main axis.
    pub reversals: u32,
    /// The mean length of the full swings between reversals (or the one
    /// partial swing, before the first).
    pub swing: f32,
    /// Repeats per second (0: not known yet).
    pub freq: f32,
    /// When it last turned back (s, the track's clock).
    pub last_rev: f32,
    /// 0..1: how much of the last swing has been retraced (1 once it
    /// has turned back twice: a repeat).
    pub back: f32,
    /// 0..1: how alike the last swings are (1: a steady rhythm).
    pub even: f32,
    /// The raw spread before the jitter is taken off: the variance along
    /// the main axis, and the mean of both axes.
    pub raw_major: f32,
    pub raw_mean: f32,
    /// The learnt jitter (one sigma per axis, TL) when measured.
    pub noise: f32,
}

/// One point's path.
#[derive(Clone, Debug)]
pub struct Track {
    pts: VecDeque<(f32, Vec2)>,
    /// The learnt jitter (variance per axis, torso lengths squared).
    pub noise2: f32,
    pub shape: Option<Shape>,
    /// The same over the last 60% of the window.
    pub short: Option<Shape>,
    beat_t: f32,
    noise_learnt: bool,
    last_analysed: Option<f32>,
}

impl Default for Track {
    fn default() -> Self {
        Track {
            pts: VecDeque::new(),
            noise2: NOISE0 * NOISE0,
            shape: None,
            short: None,
            beat_t: f32::MIN,
            noise_learnt: false,
            last_analysed: None,
        }
    }
}

impl Track {
    /// Forget the path (keeps the learnt jitter).
    pub fn clear(&mut self) {
        self.pts.clear();
        self.shape = None;
        self.short = None;
    }

    pub fn push(&mut self, t: f32, p: Option<Vec2>) {
        if let Some(&(lt, _)) = self.pts.back()
            && t - lt > GAP
        {
            self.clear();
        }
        if let Some(p) = p {
            self.pts.push_back((t, p));
        }
        while self.pts.front().is_some_and(|(f, _)| *f < t - KEEP) {
            self.pts.pop_front();
        }
    }

    /// The latest position, if seen lately.
    pub fn latest(&self, now: f32) -> Option<Vec2> {
        self.pts
            .back()
            .filter(|(t, _)| now - *t <= GAP)
            .map(|(_, p)| *p)
    }

    /// When it was last seen.
    pub fn last_t(&self) -> Option<f32> {
        self.pts.back().map(|(t, _)| *t)
    }

    /// Positions over the last `secs` (oldest first).
    pub fn recent(&self, now: f32, secs: f32) -> impl Iterator<Item = &(f32, Vec2)> {
        self.pts.iter().filter(move |(t, _)| *t >= now - secs)
    }

    /// Velocity now (torso lengths a second): a straight-line fit over the
    /// last 0.2 s, so one jittery sample doesn't make a flick.
    pub fn vel(&self, now: f32) -> Vec2 {
        let w: Vec<(f32, Vec2)> = self.recent(now, 0.2).copied().collect();
        let w = if w.len() >= 3 {
            w
        } else {
            self.pts.iter().rev().take(3).rev().copied().collect()
        };
        if w.len() < 2 {
            return Vec2::ZERO;
        }
        let n = w.len() as f32;
        let mt = w.iter().map(|(t, _)| *t).sum::<f32>() / n;
        let mp = w.iter().map(|(_, p)| *p).sum::<Vec2>() / n;
        let (mut stt, mut stp) = (0.0, Vec2::ZERO);
        for (t, p) in &w {
            stt += (t - mt) * (t - mt);
            stp += (*p - mp) * (t - mt);
        }
        if stt < 1e-6 { Vec2::ZERO } else { stp / stt }
    }

    /// A new reversal since the last call (one beat of a rhythm).
    pub fn beat(&mut self) -> bool {
        match self.shape {
            Some(s) if s.reversals > 0 && s.last_rev > self.beat_t + 1e-4 => {
                self.beat_t = s.last_rev;
                true
            }
            _ => false,
        }
    }

    /// Measures the shape of the last `window` seconds (None: too little
    /// seen), and learns the jitter.
    ///
    /// The jitter is learnt by minimum statistics (as speech enhancement
    /// learns a noise floor): the spread of a still moment is jitter, and
    /// nobody keeps a hand perfectly still for long, so the estimate drops
    /// at once to a quieter window and creeps up slowly otherwise. Hands
    /// rest between gestures (and through a game's countdown), which is
    /// where it is learnt.
    pub fn analyse(&mut self, now: f32, window: f32) {
        let dt = self.last_analysed.map_or(0.0, |t| (now - t).max(0.0));
        self.last_analysed = Some(now);
        self.shape = self.measure(now, window);
        // A short look too: once the hand has arrived, the reach that
        // brought it there leaves this one sooner.
        self.short = self.measure(now, window * 0.6);
        if let Some(s) = self.shape
            && s.span >= window * 0.6
        {
            // (The quietest of many short windows underestimates the
            // jitter: Martin's bias compensation, about 1.6 here.)
            let v = (s.raw_mean * 1.6).clamp(NOISE_MIN * NOISE_MIN, NOISE_MAX * NOISE_MAX);
            if !self.noise_learnt {
                // (Only a quiet first look counts: a player may start
                // moving at once.)
                if s.raw_major < 0.06 * 0.06 {
                    self.noise_learnt = true;
                    self.noise2 = v;
                }
            } else if v < self.noise2 {
                self.noise2 += (v - self.noise2) * 0.3;
            } else {
                self.noise2 = (self.noise2 * (1.0 + 0.12 * dt)).min(v);
            }
        }
    }

    /// Has the jitter been learnt yet (from a moment of this point)?
    pub fn noise_learnt(&self) -> bool {
        self.noise_learnt
    }

    /// Takes a jitter estimate from elsewhere (the other hand) until this
    /// point's own is learnt.
    pub fn borrow_noise(&mut self, noise2: f32) {
        if !self.noise_learnt {
            self.noise2 = noise2;
        }
    }

    /// How much it has moved about over the last `secs` (the spread about
    /// its mean, jitter taken off, TL): ~0 for a hand held still. None if
    /// too little was seen.
    pub fn spread(&self, now: f32, secs: f32) -> Option<f32> {
        let w: Vec<Vec2> = self.recent(now, secs).map(|(_, p)| *p).collect();
        if w.len() < 3 {
            return None;
        }
        let m = w.iter().copied().sum::<Vec2>() / w.len() as f32;
        let v = w.iter().map(|p| p.distance_squared(m)).sum::<f32>() / w.len() as f32;
        Some((v - 2.0 * self.noise2).max(0.0).sqrt())
    }

    /// How far it fell (TL) from its highest point in the last `secs` to
    /// now (each end averaged over two samples against jitter), and how
    /// high that point was.
    pub fn fall(&self, now: f32, secs: f32) -> Option<(f32, Vec2)> {
        let w: Vec<Vec2> = self.recent(now, secs).map(|(_, p)| *p).collect();
        if w.len() < 4 {
            return None;
        }
        let sm: Vec<Vec2> = w.windows(2).map(|p| (p[0] + p[1]) * 0.5).collect();
        let top = sm.iter().copied().max_by(|a, b| a.y.total_cmp(&b.y))?;
        Some((top.y - sm[sm.len() - 1].y, top))
    }

    /// How far it rose (TL) from its lowest point in the last `secs`.
    pub fn rise(&self, now: f32, secs: f32) -> Option<f32> {
        let w: Vec<Vec2> = self.recent(now, secs).map(|(_, p)| *p).collect();
        if w.len() < 4 {
            return None;
        }
        let sm: Vec<f32> = w.windows(2).map(|p| (p[0].y + p[1].y) * 0.5).collect();
        let low = sm.iter().copied().fold(f32::MAX, f32::min);
        Some(sm[sm.len() - 1] - low)
    }

    fn measure(&self, now: f32, window: f32) -> Option<Shape> {
        let w: Vec<(f32, Vec2)> = self.recent(now, window).copied().collect();
        let n = w.len();
        if n < 6 {
            return None;
        }
        let span = w[n - 1].0 - w[0].0;
        if span < 0.3_f32.min(window * 0.5) {
            return None;
        }
        // No smoothing here (the core already smooths, and a 5 Hz flutter
        // at an 18 Hz camera has only a few samples a swing): jitter is
        // handled by taking its learnt spread off and by hysteresis.
        let p: Vec<Vec2> = w.iter().map(|(_, p)| *p).collect();
        let ts: Vec<f32> = w.iter().map(|(t, _)| *t).collect();
        let mean = p.iter().copied().sum::<Vec2>() / n as f32;
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        let (mut sxx, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
        for q in &p {
            lo = lo.min(*q);
            hi = hi.max(*q);
            let d = *q - mean;
            sxx += d.x * d.x;
            syy += d.y * d.y;
            sxy += d.x * d.y;
        }
        let nf = n as f32;
        let (sxx, syy, sxy) = (sxx / nf, syy / nf, sxy / nf);
        let tr = sxx + syy;
        let det = sxx * syy - sxy * sxy;
        let disc = (tr * tr * 0.25 - det).max(0.0).sqrt();
        let (l1, l2) = (tr * 0.5 + disc, (tr * 0.5 - disc).max(0.0));
        let axis = if sxy.abs() > 1e-9 {
            Vec2::new(l1 - syy, sxy).normalize_or(Vec2::X)
        } else if sxx >= syy {
            Vec2::X
        } else {
            Vec2::Y
        };
        // Jitter off.
        let nz = self.noise2;
        let (l1c, l2c) = ((l1 - nz).max(0.0), (l2 - nz).max(0.0));
        let amp = 2.0 * std::f32::consts::SQRT_2 * l1c.sqrt();
        let amp_minor = 2.0 * std::f32::consts::SQRT_2 * l2c.sqrt();
        let linear = if l1c + l2c > 1e-7 {
            (l1c - l2c) / (l1c + l2c)
        } else {
            0.0
        };

        // Roundness: the share of steps turning the same way, and the turns
        // made, from the signed area swept (jitter sweeps no net area)
        // against the ellipse the motion spans. A line spans no ellipse:
        // no turns.
        let (mut sc, mut sa, mut area) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n - 1 {
            let (a, b) = (p[i] - mean, p[i + 1] - mean);
            let c = a.perp_dot(b);
            sc += c;
            sa += c.abs();
            area += 0.5 * c;
        }
        let circ = if sa > 1e-9 { sc / sa } else { 0.0 };
        // (Against the raw ellipse, jitter and all: jitter sweeps no net
        // area, so a still hand makes no turns.)
        let ellipse = std::f32::consts::PI * 2.0 * (l1 * l2).sqrt();
        let turns = if amp_minor > 0.15 * amp && ellipse > 1e-6 {
            area / ellipse
        } else {
            0.0
        };

        // Turning back along the main axis, with hysteresis.
        let s: Vec<f32> = p.iter().map(|q| (*q - mean).dot(axis)).collect();
        let h = (0.3 * amp).max(2.5 * nz.sqrt()).max(0.025);
        let mut dir = 0.0f32;
        let (mut ext, mut ext_t) = (s[0], ts[0]);
        let mut extremes: Vec<(f32, f32)> = Vec::new();
        for i in 1..n {
            let v = s[i];
            if dir == 0.0 {
                if (v - s[0]).abs() > h {
                    dir = (v - s[0]).signum();
                    extremes.push((ts[0], s[0]));
                    ext = v;
                    ext_t = ts[i];
                }
            } else if (dir > 0.0 && v > ext) || (dir < 0.0 && v < ext) {
                ext = v;
                ext_t = ts[i];
            } else if (ext - v).abs() > h {
                extremes.push((ext_t, ext));
                dir = -dir;
                ext = v;
                ext_t = ts[i];
            }
        }
        // (The first entry is where the path started, not a reversal.)
        let reversals = extremes.len().saturating_sub(1) as u32;
        let swing = if extremes.len() >= 3 {
            extremes
                .windows(2)
                .skip(1)
                .map(|e| (e[1].1 - e[0].1).abs())
                .sum::<f32>()
                / (extremes.len() - 2) as f32
        } else if extremes.len() == 2 {
            (extremes[1].1 - extremes[0].1)
                .abs()
                .max((ext - extremes[1].1).abs())
        } else {
            hi.distance(lo)
        };
        let last_rev = if reversals > 0 {
            extremes[extremes.len() - 1].0
        } else {
            f32::MIN
        };
        // Coming back along the same line: after one reversal, how much of
        // the swing before it has been retraced (a reach and a stop
        // retrace nothing); two or more reversals are a repeat.
        let back = match reversals {
            0 => 0.0,
            1 => {
                let before = (extremes[1].1 - extremes[0].1).abs().max(1e-4);
                ((s[n - 1] - extremes[1].1).abs() / before).min(1.0)
            }
            _ => 1.0,
        };
        // How even the swings are (a rhythm repeats itself; fidgeting and
        // talking with the hands don't): the last two full swings' sizes,
        // or the first one's and how far back the second has come.
        let full: Vec<f32> = extremes
            .windows(2)
            .skip(1)
            .map(|e| (e[1].1 - e[0].1).abs())
            .collect();
        let even = match full.len() {
            0 => back,
            1 => back.max(
                ((s[n - 1] - extremes[extremes.len() - 1].1).abs() / full[0].max(1e-4)).min(1.0),
            ),
            k => {
                let (a, b) = (full[k - 1], full[k - 2]);
                // The latest may still be growing: judge it at least by the
                // swing in progress.
                let a = a.max((s[n - 1] - extremes[extremes.len() - 1].1).abs().min(b));
                a.min(b) / a.max(b).max(1e-4)
            }
        };
        let freq = if reversals >= 2 {
            let first = extremes[1].0;
            (reversals - 1) as f32 / (2.0 * (last_rev - first).max(0.05))
        } else if reversals == 1 {
            // One half swing seen, and part of the next.
            let half = (extremes[1].0 - extremes[0].0)
                .max(now - extremes[1].0)
                .max(0.08);
            0.5 / half
        } else {
            0.0
        };
        // A round motion's rate is its turning.
        let freq = if circ.abs() > 0.6 && turns.abs() > 0.4 {
            turns.abs() / span.max(0.1)
        } else {
            freq
        };
        Some(Shape {
            n,
            span,
            mean,
            lo,
            hi,
            amp,
            amp_minor,
            axis,
            linear,
            circ,
            turns,
            reversals,
            swing,
            freq,
            last_rev,
            back,
            even,
            raw_major: l1,
            raw_mean: (l1 + l2) * 0.5,
            noise: self.noise2.sqrt(),
        })
    }
}

impl Shape {
    /// The rhythm's vigour: speed along the swing (torso lengths a second).
    pub fn pace(&self) -> f32 {
        2.0 * self.amp * self.freq
    }
}

/// Smoothstep from `a` to `b` (decreasing when `a > b`).
pub fn ramp(x: f32, a: f32, b: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 between `a1` and `b1`, falling to 0 at `a0` and `b0`.
pub fn band(x: f32, a0: f32, a1: f32, b1: f32, b0: f32) -> f32 {
    ramp(x, a0, a1) * ramp(x, b0, b1)
}

/// Exponential smoothing towards `target` with time constant `tau` (s).
pub fn ema(cur: f32, target: f32, dt: f32, tau: f32) -> f32 {
    cur + (target - cur) * (1.0 - (-dt / tau.max(1e-4)).exp())
}

/// One signal's strength in a rhythm band (Lost Temple's stepping band:
/// a light low-pass against jitter, two slow high-passes against drift
/// and sway, and the RMS of what's left over about a second).
#[derive(Clone, Debug, Default)]
pub struct Band {
    started: bool,
    fast: f32,
    slow: f32,
    slow2: f32,
    power: f32,
}

impl Band {
    pub fn feed(&mut self, x: f32, dt: f32) -> f32 {
        if !self.started {
            self.started = true;
            self.fast = x;
            self.slow = x;
            self.slow2 = 0.0;
        }
        self.fast = ema(self.fast, x, dt, 0.04);
        self.slow = ema(self.slow, self.fast, dt, 0.25);
        let h = self.fast - self.slow;
        self.slow2 = ema(self.slow2, h, dt, 0.25);
        let b = h - self.slow2;
        self.power = ema(self.power, b * b, dt, 0.7);
        self.power.sqrt()
    }

    /// Out of view: the strength fades, and starts afresh when back.
    pub fn fade(&mut self, dt: f32) -> f32 {
        self.started = false;
        self.power = ema(self.power, 0.0, dt, 0.5);
        self.power.sqrt()
    }

    pub fn rms(&self) -> f32 {
        self.power.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(f: impl Fn(f32) -> Vec2, secs: f32) -> Track {
        let mut tr = Track::default();
        let mut t = 0.0;
        while t < secs {
            tr.push(t, Some(f(t)));
            tr.analyse(t, 0.9);
            t += 1.0 / 30.0;
        }
        tr
    }

    #[test]
    fn a_circle_is_round_and_a_line_is_straight() {
        use std::f32::consts::TAU;
        let c = feed(
            |t| Vec2::new(0.15 * (TAU * 2.0 * t).cos(), 0.15 * (TAU * 2.0 * t).sin()),
            2.0,
        )
        .shape
        .unwrap();
        assert!(
            c.circ > 0.95
                && c.linear < 0.2
                && (c.amp - 0.3).abs() < 0.05
                && (c.freq - 2.0).abs() < 0.3,
            "{c:?}"
        );
        let l = feed(|t| Vec2::new(0.2 * (TAU * 1.5 * t).sin(), 0.0), 2.0)
            .shape
            .unwrap();
        assert!(
            l.circ.abs() < 0.3
                && l.linear > 0.9
                && l.reversals >= 2
                && (l.freq - 1.5).abs() < 0.3
                && (l.amp - 0.4).abs() < 0.06,
            "{l:?}"
        );
    }

    #[test]
    fn ramps_go_both_ways() {
        assert_eq!(ramp(0.0, 0.0, 1.0), 0.0);
        assert_eq!(ramp(1.0, 0.0, 1.0), 1.0);
        assert_eq!(ramp(0.0, 1.0, 0.0), 1.0);
        assert!(band(0.5, 0.0, 0.2, 0.8, 1.0) == 1.0 && band(1.0, 0.0, 0.2, 0.8, 1.0) == 0.0);
    }
}
