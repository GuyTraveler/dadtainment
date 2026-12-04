//! Left / right tracking diagnostics (the S21 FE report: the player on
//! the right was tracked well and the left one poorly). Every pose the
//! engine returns is counted in the screen third it stands in (screen x =
//! 1 - image x: the picture is mirrored for the players), with its core
//! joints' confidence (shoulders and hips) and its torso height; every
//! 10 s one log line (tag `event`, "pose sides") sums them up, with how
//! often a frame had fewer people than the one before (someone lost).
//! On a phone where one side struggles, that side's count, confidence or
//! size drops against the other's. Pure counting: unit-tested below.

use crate::pose::movenet::POSE_FLOATS;

/// BlazePose-layout indices (the engines' common output): shoulders, hips.
const CORE: [usize; 4] = [11, 12, 23, 24];
/// A core joint counts from this confidence.
const SEEN: f32 = 0.2;

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Side {
    pub poses: u32,
    pub conf_sum: f32,
    pub torso_sum: f32,
}

/// The player's own left / right landmark pairs (BlazePose): shoulder,
/// elbow, wrist, hip, knee, ankle. After the mirror, left is screen left.
const PAIRS: [(usize, usize); 6] = [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28)];
const PAIR_NAMES: [&str; 6] = ["sh", "el", "wr", "hip", "kn", "an"];
/// The tracker's thresholds (pose/mod.rs VISIBLE, HIDDEN): a joint is drawn
/// from the first, and dropped under the second.
const DRAWN: f32 = 0.5;
const KEPT: f32 = 0.3;

/// The main (strongest) person's left- and right-labelled joints: summed
/// confidence, and how often each is at the tracker's thresholds. A side
/// of the body the tracker drops shows here as its confidence under the
/// other's ("left side of the body not tracked", 2026-11-16).
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct BodySides {
    pub frames: u32,
    /// Per pair, [left, right].
    pub conf: [[f32; 2]; 6],
    pub drawn: [[u32; 2]; 6],
    pub kept: [[u32; 2]; 6],
}

impl BodySides {
    fn add(&mut self, p: &[f32; POSE_FLOATS]) {
        self.frames += 1;
        for (k, &(l, r)) in PAIRS.iter().enumerate() {
            for (s, i) in [l, r].into_iter().enumerate() {
                let c = p[i * 3 + 2];
                self.conf[k][s] += c;
                self.drawn[k][s] += (c >= DRAWN) as u32;
                self.kept[k][s] += (c >= KEPT) as u32;
            }
        }
    }

    /// "main L/R conf sh 0.41/0.22 ...; drawn L 40% R 12%; kept L 70% R 45%".
    fn line(&self) -> String {
        if self.frames == 0 {
            return "main none".into();
        }
        let n = self.frames as f32;
        let conf: Vec<String> = PAIR_NAMES
            .iter()
            .zip(&self.conf)
            .map(|(name, c)| format!("{name} {:.2}/{:.2}", c[0] / n, c[1] / n))
            .collect();
        let pct = |v: &[[u32; 2]; 6], s: usize| {
            100.0 * v.iter().map(|x| x[s]).sum::<u32>() as f32 / (6.0 * n)
        };
        format!(
            "main L/R conf {}; drawn L {:.0}% R {:.0}%; kept L {:.0}% R {:.0}%",
            conf.join(" "),
            pct(&self.drawn, 0),
            pct(&self.drawn, 1),
            pct(&self.kept, 0),
            pct(&self.kept, 1)
        )
    }
}

#[derive(Default)]
pub struct Sides {
    /// Screen thirds: left, centre, right.
    pub thirds: [Side; 3],
    /// The strongest person's left and right joints.
    pub body: BodySides,
    pub frames: u32,
    /// Frames with fewer poses than the frame before.
    pub drops: u32,
    last_count: usize,
    since_ns: i64,
}

impl Sides {
    /// One frame's poses (image-normalised x, y, confidence per joint) from
    /// an image `h` pixels tall.
    pub fn add(&mut self, poses: &[[f32; POSE_FLOATS]], h: usize) {
        self.frames += 1;
        if poses.len() < self.last_count {
            self.drops += 1;
        }
        self.last_count = poses.len();
        // The engines return the strongest person first.
        if let Some(p) = poses
            .first()
            .filter(|p| CORE.iter().any(|&i| p[i * 3 + 2] >= SEEN))
        {
            self.body.add(p);
        }
        for p in poses {
            let j = |i: usize| (p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
            let seen: Vec<(f32, f32, f32)> =
                CORE.iter().map(|&i| j(i)).filter(|c| c.2 >= SEEN).collect();
            if seen.is_empty() {
                continue;
            }
            let x = seen.iter().map(|c| c.0).sum::<f32>() / seen.len() as f32;
            let screen_x = 1.0 - x;
            let third = ((screen_x * 3.0).floor() as i32).clamp(0, 2) as usize;
            let conf = CORE.iter().map(|&i| j(i).2).sum::<f32>() / CORE.len() as f32;
            let (sh, hp) = ((j(11).1 + j(12).1) * 0.5, (j(23).1 + j(24).1) * 0.5);
            let torso = (hp - sh).abs() * h as f32;
            let s = &mut self.thirds[third];
            s.poses += 1;
            s.conf_sum += conf;
            s.torso_sum += torso;
        }
    }

    /// The summary line, every 10 s (None in between); resets the counts.
    pub fn report(&mut self, now_ns: i64) -> Option<String> {
        if self.since_ns == 0 {
            self.since_ns = now_ns;
        }
        if now_ns - self.since_ns < 10_000_000_000 || self.frames == 0 {
            return None;
        }
        let f = self.frames as f32;
        let part = |name: &str, s: &Side| {
            if s.poses == 0 {
                format!("{name} none")
            } else {
                let n = s.poses as f32;
                format!(
                    "{name} {:.2}/frame conf {:.2} torso {:.0} px",
                    n / f,
                    s.conf_sum / n,
                    s.torso_sum / n
                )
            }
        };
        let line = format!(
            "pose sides (screen): {} | {} | {}; {} frames, {} with someone lost; {}",
            part("left", &self.thirds[0]),
            part("centre", &self.thirds[1]),
            part("right", &self.thirds[2]),
            self.frames,
            self.drops,
            self.body.line()
        );
        *self = Sides {
            last_count: self.last_count,
            since_ns: now_ns,
            ..Sides::default()
        };
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(x: f32, conf: f32) -> [f32; POSE_FLOATS] {
        let mut p = [0.0; POSE_FLOATS];
        for (i, y) in [(11, 0.3), (12, 0.3), (23, 0.6), (24, 0.6)] {
            p[i * 3] = x;
            p[i * 3 + 1] = y;
            p[i * 3 + 2] = conf;
        }
        p
    }

    #[test]
    fn counts_each_side_mirrored_and_reports_every_ten_seconds() {
        let mut s = Sides::default();
        assert!(s.report(1).is_none());
        // Image x 0.8 is the screen's left (mirrored); 0.2 its right.
        s.add(&[pose(0.8, 0.5), pose(0.2, 0.9)], 360);
        s.add(&[pose(0.2, 0.9)], 360);
        assert_eq!(s.thirds[0].poses, 1);
        assert_eq!(s.thirds[2].poses, 2);
        assert_eq!(s.drops, 1);
        assert!((s.thirds[0].torso_sum - 108.0).abs() < 0.01);
        assert!(s.report(5_000_000_000).is_none());
        let line = s.report(10_000_000_001).expect("a line after 10 s");
        assert!(
            line.contains("left 0.50/frame conf 0.50")
                && line.contains("right 1.00/frame conf 0.90")
                && line.contains("centre none"),
            "{line}"
        );
        assert_eq!(s.frames, 0);
    }

    #[test]
    fn the_main_players_sides_are_compared() {
        let mut s = Sides::default();
        let mut p = pose(0.5, 0.9);
        // Their left wrist faint (kept, not drawn), the right one clear.
        p[15 * 3 + 2] = 0.4;
        p[16 * 3 + 2] = 0.8;
        // Someone weaker behind them is not the main player.
        s.add(&[p, pose(0.2, 0.3)], 360);
        assert_eq!(s.body.frames, 1);
        assert_eq!(s.body.drawn[2], [0, 1]);
        assert_eq!(s.body.kept[2], [1, 1]);
        let line = s.report(10_000_000_001).and(s.report(20_000_000_002));
        assert!(line.is_none());
        s.add(&[p], 360);
        let line = s.report(30_000_000_003).expect("a line");
        assert!(
            line.contains("wr 0.40/0.80") && line.contains("sh 0.90/0.90"),
            "{line}"
        );
    }

    #[test]
    fn unseen_poses_are_not_counted() {
        let mut s = Sides::default();
        s.add(&[pose(0.5, 0.1)], 360);
        assert_eq!(s.thirds.iter().map(|t| t.poses).sum::<u32>(), 0);
    }
}
