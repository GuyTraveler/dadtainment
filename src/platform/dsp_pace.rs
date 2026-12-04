//! When the Snapdragon 855/865's Hexagon pose engine runs a frame, and how
//! hard its DSP works (src/pose/rustpipe/hexagon.rs). Plain logic, tested on the desktop; the engine feeds it the
//! thermal state, whether a game is playing, the frame's motion and each
//! result's person count.
#![cfg_attr(not(target_os = "android"), allow(dead_code))]

/// The DSP's power level when warm: S10e, home screen, 10 min from ~31 C:
/// level 100 takes the pose pipeline from ~330 to ~175 mA and the skin rise
/// from 5.7 to 3.8 C, at ~7 ms more per frame (31.7 vs 24.7 ms) and the same
/// rate.
pub const WARM_POWERSAVE: u32 = 100;
/// Back to full power only after the phone has been cool (thermal status
/// 0 and ThermalGuard level 0) this long, so the level doesn't flap.
pub const RECOVER_SECS: f64 = 60.0;
/// Nobody seen in this many inferred frames in a row (~1 s) lets the
/// engine halve its rate outside games.
pub const IDLE_AFTER_FRAMES: u32 = 30;
/// Mean absolute luma change (0-255) on the coarse grid that counts as
/// motion: someone stepping in runs the next frame at once. (Sensor noise
/// on a still room stays near 1-2.)
pub const MOTION_THRESHOLD: f32 = 6.0;
/// The coarse luma grid's size.
const GRID_W: usize = 32;
const GRID_H: usize = 18;

/// When the Hexagon engine runs a frame, and how hard the DSP works. Pure
/// state: litert.rs feeds it the thermal state, whether a game is playing,
/// the frame's motion and each result's person count.
#[derive(Default)]
pub struct Pacer {
    /// Inferred frames in a row with nobody found.
    empty_for: u32,
    /// The last frame was skipped (idle: every other frame runs).
    skipped_last: bool,
    /// The coarse luma of the last inferred frame.
    pub luma: Vec<u8>,
    /// The DSP is at WARM_POWERSAVE.
    warm: bool,
    /// Since when the phone has been cool (seconds), while warm.
    cool_since: Option<f64>,
}

impl Pacer {
    /// Whether to run this frame: always in a game, with anyone in view
    /// (joining on the menus needs every frame), or on motion; otherwise,
    /// after IDLE_AFTER_FRAMES of nobody, every other frame.
    pub fn should_run(&mut self, in_game: bool, motion: f32) -> bool {
        if in_game || self.empty_for < IDLE_AFTER_FRAMES || motion > MOTION_THRESHOLD {
            self.skipped_last = false;
            return true;
        }
        self.skipped_last = !self.skipped_last;
        !self.skipped_last
    }

    /// A frame ran and found `people`.
    pub fn ran(&mut self, people: usize) {
        self.empty_for = if people == 0 {
            self.empty_for.saturating_add(1)
        } else {
            0
        };
    }

    /// Whether the engine is halving its rate now.
    pub fn idle(&self) -> bool {
        self.empty_for >= IDLE_AFTER_FRAMES
    }

    /// The DSP power level to switch to, if it should change: WARM_POWERSAVE
    /// from thermal status 1 or ThermalGuard's first easing level; 0 again
    /// only after RECOVER_SECS of both back at 0.
    pub fn power(&mut self, status: u32, guard_level: u32, now_s: f64) -> Option<u32> {
        let warm_now = status >= 1 || guard_level >= 1;
        if !self.warm {
            if warm_now {
                self.warm = true;
                self.cool_since = None;
                return Some(WARM_POWERSAVE);
            }
            return None;
        }
        if warm_now {
            self.cool_since = None;
            return None;
        }
        let since = *self.cool_since.get_or_insert(now_s);
        if now_s - since >= RECOVER_SECS {
            self.warm = false;
            self.cool_since = None;
            return Some(0);
        }
        None
    }
}

/// A coarse luma grid (GRID_W x GRID_H samples) of a packed RGBA frame.
pub fn luma_grid(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut g = Vec::with_capacity(GRID_W * GRID_H);
    for gy in 0..GRID_H {
        let y = (gy * 2 + 1) * h / (GRID_H * 2);
        for gx in 0..GRID_W {
            let x = (gx * 2 + 1) * w / (GRID_W * 2);
            let i = (y * w + x) * 4;
            let p = rgba.get(i..i + 3).unwrap_or(&[0, 0, 0]);
            g.push(((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8);
        }
    }
    g
}

/// Mean absolute difference of two luma grids (infinite if they don't
/// match: the first frame counts as motion).
pub fn motion(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return f32::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as i32 - y as i32).unsigned_abs())
        .sum::<u32>() as f32
        / a.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_the_rate_only_when_nobody_has_been_seen_for_a_while() {
        let mut p = Pacer::default();
        // Someone in view: every frame.
        for _ in 0..100 {
            assert!(p.should_run(false, 0.0));
            p.ran(1);
        }
        // Nobody: still every frame for IDLE_AFTER_FRAMES...
        for _ in 0..IDLE_AFTER_FRAMES {
            assert!(p.should_run(false, 0.0));
            p.ran(0);
        }
        // ... then every other frame.
        let runs: Vec<bool> = (0..6)
            .map(|_| {
                let r = p.should_run(false, 0.0);
                if r {
                    p.ran(0);
                }
                r
            })
            .collect();
        assert_eq!(runs, [false, true, false, true, false, true]);
        assert!(p.idle());
    }

    #[test]
    fn motion_or_a_person_restores_the_full_rate_at_once() {
        let mut p = Pacer::default();
        for _ in 0..IDLE_AFTER_FRAMES {
            p.should_run(false, 0.0);
            p.ran(0);
        }
        assert!(!p.should_run(false, 0.0), "idle: this frame is skipped");
        assert!(
            p.should_run(false, MOTION_THRESHOLD + 1.0),
            "motion runs the very next frame"
        );
        p.ran(1);
        assert!(!p.idle());
        assert!(
            p.should_run(false, 0.0) && p.should_run(false, 0.0),
            "someone in view: every frame"
        );
    }

    #[test]
    fn a_game_always_runs_every_frame() {
        let mut p = Pacer::default();
        for _ in 0..200 {
            assert!(p.should_run(true, 0.0));
            p.ran(0);
        }
    }

    #[test]
    fn power_steps_down_when_warm_and_back_only_after_a_cool_minute() {
        let mut p = Pacer::default();
        assert_eq!(p.power(0, 0, 0.0), None);
        assert_eq!(p.power(1, 0, 10.0), Some(WARM_POWERSAVE));
        assert_eq!(p.power(1, 1, 20.0), None);
        // Cool again: not before RECOVER_SECS...
        assert_eq!(p.power(0, 0, 30.0), None);
        assert_eq!(p.power(0, 0, 30.0 + RECOVER_SECS - 1.0), None);
        // ... and a warm moment in between starts the wait again.
        assert_eq!(p.power(1, 0, 95.0), None);
        assert_eq!(p.power(0, 0, 96.0), None);
        assert_eq!(p.power(0, 0, 96.0 + RECOVER_SECS - 0.5), None);
        assert_eq!(p.power(0, 0, 96.0 + RECOVER_SECS), Some(0));
        // ThermalGuard's easing level alone also steps down.
        assert_eq!(p.power(0, 1, 200.0), Some(WARM_POWERSAVE));
    }

    #[test]
    fn motion_measures_the_mean_luma_change() {
        let (w, h) = (64, 36);
        let dark = vec![0u8; w * h * 4];
        let mut bright = vec![0u8; w * h * 4];
        for px in bright.chunks_exact_mut(4) {
            px.copy_from_slice(&[100, 100, 100, 255]);
        }
        let (a, b) = (luma_grid(&dark, w, h), luma_grid(&bright, w, h));
        assert_eq!(a.len(), GRID_W * GRID_H);
        assert_eq!(motion(&a, &a), 0.0);
        assert!((motion(&a, &b) - 99.0).abs() <= 1.0);
        assert_eq!(motion(&a, &[]), f32::INFINITY);
    }
}
