//! Real recordings through the gesture reader: the core's pose recordings
//! (`<recording>/poses.csv`, src/pose/replay.rs) and Lost Temple's
//! `lt-trace` logcat lines. Recordings are personal data: they stay on the
//! PC where they were made, are read from where they are, and are never
//! copied or committed. The SDK's ignored test `replay_recording` reads
//! one named by `DAD_GESTURE_POSES` (or `DAD_GESTURE_TRACE`).

use super::{Gesture, Recognizer};
use crate::protocol::LANDMARKS;
use crate::{Body, landmark as lm};

/// Poses (seconds, body) from a core recording's `poses.csv`
/// (`timestamp_ms,pose_count,x,y,visibility,...`, upright, normalised,
/// y down): the first pose of each line, in the play field's world units.
pub fn parse_poses_csv(text: &str) -> Vec<(f32, Body)> {
    let mut out = Vec::new();
    let mut t0 = None;
    for l in text.lines() {
        let v: Vec<f32> = l.split(',').filter_map(|f| f.trim().parse().ok()).collect();
        if v.len() < 2 + 33 * 3 || v[1] < 1.0 {
            continue;
        }
        let t = v[0] / 1000.0;
        let t0 = *t0.get_or_insert(t);
        let mut j = [[0.0f32; 3]; LANDMARKS];
        for (i, jj) in j.iter_mut().enumerate().take(33) {
            let (x, y, vis) = (v[2 + i * 3], v[3 + i * 3], v[4 + i * 3]);
            *jj = [(x - 0.5) * 1920.0, (0.5 - y) * 1080.0, vis];
        }
        out.push((t - t0, Body::from_joints(0, j)));
    }
    out
}

/// The joints an `lt-trace` line keeps (Lost Temple's trace.rs).
const TRACE_JOINTS: [usize; 13] = [
    lm::NOSE,
    lm::LEFT_SHOULDER,
    lm::RIGHT_SHOULDER,
    lm::LEFT_ELBOW,
    lm::RIGHT_ELBOW,
    lm::LEFT_WRIST,
    lm::RIGHT_WRIST,
    lm::LEFT_HIP,
    lm::RIGHT_HIP,
    lm::LEFT_KNEE,
    lm::RIGHT_KNEE,
    lm::LEFT_ANKLE,
    lm::RIGHT_ANKLE,
];

/// A pose (seconds, slot, body) from an `lt-trace` line (a logcat prefix
/// before "lt-trace" is skipped).
pub fn parse_trace_line(line: &str) -> Option<(f32, usize, Body)> {
    let rest = &line[line.find("lt-trace ")? + 9..];
    let mut it = rest.split_whitespace();
    let t: f32 = it.next()?.parse().ok()?;
    let slot: usize = it.next()?.parse().ok()?;
    let mut j = [[0.0f32; 3]; LANDMARKS];
    for &k in &TRACE_JOINTS {
        let mut f = it.next()?.split(',').map(|x| x.parse::<f32>());
        j[k] = [f.next()?.ok()?, f.next()?.ok()?, f.next()?.ok()?];
    }
    Some((t, slot, Body::from_joints(slot, j)))
}

/// Replays poses through a reader at `fps` (the game's frame rate, the
/// poses arriving when they were recorded): every gesture that fired, with
/// its time.
pub fn replay(poses: &[(f32, Body)], fps: f32) -> Vec<(f32, Gesture)> {
    let mut r = Recognizer::new();
    let mut out = Vec::new();
    let Some(end) = poses.last().map(|p| p.0) else {
        return out;
    };
    let dt = 1.0 / fps;
    let (mut t, mut i) = (0.0, 0);
    let mut cur: Option<Body> = None;
    while t <= end {
        while i < poses.len() && poses[i].0 <= t {
            cur = Some(poses[i].1);
            i += 1;
        }
        let rd = r.update(cur.as_ref(), dt);
        for g in Gesture::ALL {
            if rd.fired(g) {
                out.push((t, g));
            }
        }
        t += dt;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trace_line_parses() {
        let mut line = String::from("11-12 10:00:00.000 I/dadtainment: lt-trace 1.250 0");
        for k in 0..13 {
            line.push_str(&format!(" {},{},0.9", k * 10, -k * 5));
        }
        line.push_str(" | 0.1 0.0 0 0,0,0,0");
        let (t, slot, b) = parse_trace_line(&line).unwrap();
        assert!((t - 1.25).abs() < 1e-4 && slot == 0);
        assert_eq!(b.joint(lm::LEFT_SHOULDER).unwrap().x, 10.0);
    }

    /// Replays a local recording (personal data: never committed, read in
    /// place): `DAD_GESTURE_POSES=<recording>/poses.csv` or
    /// `DAD_GESTURE_TRACE=<logcat with lt-trace lines>`, then
    /// `cargo test -p dadtainment-sdk replay_recording -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn replay_recording() {
        let poses: Vec<(f32, Body)> = if let Ok(p) = std::env::var("DAD_GESTURE_POSES") {
            parse_poses_csv(&std::fs::read_to_string(p).expect("read the recording"))
        } else if let Ok(p) = std::env::var("DAD_GESTURE_TRACE") {
            let text = std::fs::read_to_string(p).expect("read the trace");
            text.lines()
                .filter_map(parse_trace_line)
                .filter(|(_, s, _)| *s == 0)
                .map(|(t, _, b)| (t, b))
                .collect()
        } else {
            println!("set DAD_GESTURE_POSES or DAD_GESTURE_TRACE to replay a recording");
            return;
        };
        println!(
            "{} poses over {:.1} s",
            poses.len(),
            poses.last().map_or(0.0, |p| p.0)
        );
        let fired = replay(&poses, 30.0);
        for (t, g) in &fired {
            println!("{t:7.2}s  {}", g.name());
        }
        let mut counts = [0u32; super::super::COUNT];
        for (_, g) in &fired {
            counts[*g as usize] += 1;
        }
        for g in Gesture::ALL {
            if counts[g as usize] > 0 {
                println!("{:>10}: {}", g.name(), counts[g as usize]);
            }
        }
    }
}
