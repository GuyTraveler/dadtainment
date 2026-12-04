//! Scoring results files against a reference (the joints the game uses,
//! errors in torso lengths with x scaled by the 16:9 aspect), and fitting
//! MoveNet's per-joint offsets.

use crate::rec::{self, load_results};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Nose, shoulders, elbows, wrists, hips, knees, ankles.
pub const JOINTS: [usize; 13] = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
pub const WRISTS: [usize; 2] = [15, 16];
const ASPECT: f64 = 16.0 / 9.0;

fn xy(p: &[f32; 99], j: usize) -> [f32; 2] {
    [p[3 * j], p[3 * j + 1]]
}

fn mid(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]
}

/// np.linalg.norm of a float32 2-vector (computed in float32).
fn norm32(v: [f32; 2]) -> f32 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

fn hips(p: &[f32; 99]) -> [f32; 2] {
    mid(xy(p, 23), xy(p, 24))
}

fn shoulders(p: &[f32; 99]) -> [f32; 2] {
    mid(xy(p, 11), xy(p, 12))
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Joint j's error (candidate - reference), aspect-scaled, float64.
fn diff(c: &[f32; 99], r: &[f32; 99], j: usize, aspect: f64) -> [f64; 2] {
    [
        (c[3 * j] - r[3 * j]) as f64 * aspect,
        (c[3 * j + 1] - r[3 * j + 1]) as f64,
    ]
}

fn len64(d: [f64; 2]) -> f64 {
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}

/// numpy's pairwise summation (np.add.reduce on float64).
pub fn np_sum(a: &[f64]) -> f64 {
    fn pw(a: &[f64]) -> f64 {
        let n = a.len();
        if n < 8 {
            let mut s = 0.0;
            for v in a {
                s += v;
            }
            s
        } else if n <= 128 {
            let mut r = [0f64; 8];
            r.copy_from_slice(&a[..8]);
            let mut i = 8;
            while i < n - n % 8 {
                for j in 0..8 {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            for v in &a[i..] {
                s += v;
            }
            s
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            pw(&a[..n2]) + pw(&a[n2..])
        }
    }
    0.0 + pw(a)
}

/// np.mean (NaN if empty).
pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    np_sum(v) / v.len() as f64
}

/// np.median (NaN if empty or any NaN).
fn median(v: &[f64]) -> f64 {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// Python's `format(v, '.Nf')`, with nan as Python prints it.
fn fixed(v: f64, n: usize) -> String {
    if v.is_nan() {
        "nan".into()
    } else {
        format!("{v:.n$}")
    }
}

fn name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The reference's one-player frames: (pose count, first pose).
fn load_single(path: &Path) -> Result<BTreeMap<u32, (usize, Option<[f32; 99]>)>, String> {
    Ok(load_results(path, false)?
        .into_iter()
        .map(|(k, v)| (k, (v.len(), v.first().copied())))
        .collect())
}

/// score: each candidate on the frames all of them have.
pub fn score(reference: &Path, candidates: &[String]) -> Result<(), String> {
    let refs = load_single(reference)?;
    let cands: Vec<_> = candidates
        .iter()
        .map(|p| load_single(Path::new(p)))
        .collect::<Result<_, _>>()?;
    let mut common: Option<BTreeSet<u32>> = None;
    for c in &cands {
        let keys: BTreeSet<u32> = c.keys().copied().collect();
        common = Some(match common {
            None => keys,
            Some(k) => k.intersection(&keys).copied().collect(),
        });
    }
    let common = common.unwrap_or_default();
    for (p, cand) in candidates.iter().zip(&cands) {
        let (mut total, mut found) = (0usize, 0usize);
        let (mut errs, mut werrs, mut pck) = (Vec::new(), Vec::new(), Vec::new());
        for (idx, (n, r)) in &refs {
            if *n != 1 || !cand.contains_key(idx) || !common.contains(idx) {
                continue;
            }
            total += 1;
            let (cn, c) = &cand[idx];
            if *cn == 0 {
                continue;
            }
            found += 1;
            let (r, c) = (r.as_ref().unwrap(), c.as_ref().unwrap());
            let torso = norm32(sub(shoulders(r), hips(r))) as f64;
            let e: Vec<f64> = JOINTS
                .iter()
                .map(|&j| len64(diff(c, r, j, ASPECT)) / torso)
                .collect();
            errs.push(mean(&e));
            let w: Vec<f64> = WRISTS
                .iter()
                .map(|&j| len64(diff(c, r, j, ASPECT)) / torso)
                .collect();
            werrs.push(mean(&w));
            pck.push(e.iter().filter(|&&x| x < 0.1).count() as f64 / e.len() as f64);
        }
        println!(
            "{:<40} frames={total} found={}% err={} wrist={} pck10={}%",
            name(Path::new(p)),
            fixed(100.0 * found as f64 / total.max(1) as f64, 1),
            fixed(median(&errs), 3),
            fixed(median(&werrs), 3),
            fixed(100.0 * mean(&pck), 1),
        );
    }
    Ok(())
}

/// score-multi: each reference player matched to the nearest
/// tracked pose by hip centre (within 0.08).
pub fn score_multi(quad: &Path, candidates: &[String]) -> Result<(), String> {
    let refs = load_results(&quad.join("quad_reference.csv"), true)?;
    for p in candidates {
        let cand = load_results(Path::new(p), true)?;
        let (mut total, mut found) = (0usize, 0usize);
        let (mut tracked, mut errs, mut werrs, mut pck) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (k, r) in &refs {
            let Some(c) = cand.get(k) else { continue };
            tracked.push(c.len() as f64);
            for rp in r {
                total += 1;
                if c.is_empty() {
                    continue;
                }
                let dist = |cp: &[f32; 99]| norm32(sub(hips(cp), hips(rp)));
                let mut j = 0;
                for (i, cp) in c.iter().enumerate() {
                    if dist(cp) < dist(&c[j]) {
                        j = i;
                    }
                }
                if dist(&c[j]) > 0.08 {
                    continue;
                }
                found += 1;
                let torso = norm32(sub(shoulders(rp), hips(rp))) as f64;
                let d = |i: usize| len64(diff(&c[j], rp, i, ASPECT)) / torso;
                let js: Vec<f64> = JOINTS
                    .iter()
                    .filter(|&&i| rp[3 * i + 2] > 0.5)
                    .map(|&i| d(i))
                    .collect();
                let ws: Vec<f64> = WRISTS
                    .iter()
                    .filter(|&&i| rp[3 * i + 2] > 0.5)
                    .map(|&i| d(i))
                    .collect();
                errs.push(mean(&js));
                if !ws.is_empty() {
                    werrs.push(mean(&ws));
                }
                pck.push(if js.is_empty() {
                    f64::NAN
                } else {
                    js.iter().filter(|&&x| x < 0.1).count() as f64 / js.len() as f64
                });
            }
        }
        println!(
            "{:<32} poses/frame={} players found={}% err={} wrist={} pck10={}%",
            name(Path::new(p)),
            fixed(mean(&tracked), 2),
            fixed(100.0 * found as f64 / total as f64, 1),
            fixed(median(&errs), 3),
            fixed(median(&werrs), 3),
            fixed(100.0 * mean(&pck), 1),
        );
    }
    Ok(())
}

/// Python's repr of a float (shortest round trip; exponent form below
/// 1e-4 and from 1e16).
pub fn py_repr(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    let e = format!("{v:e}");
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let point = exp + 1; // digits before the decimal point
        let s = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if point as usize >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(point as usize - digits.len()))
        } else {
            format!(
                "{}.{}",
                &digits[..point as usize],
                &digits[point as usize..]
            )
        };
        format!("{sign}{s}")
    } else {
        let m = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        format!(
            "{sign}{m}e{}{:02}",
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

/// fit-offsets: the median signed error per joint (torso lengths, x
/// aspect-scaled) on the reference's one-player frames, as JSON
/// {joint: [bx, by]}.
pub fn fit_offsets(reference: &Path, results: &Path, out: &Path) -> Result<(), String> {
    let nonempty = |p: &Path| -> Result<BTreeMap<u32, (usize, [f32; 99])>, String> {
        Ok(load_results(p, false)?
            .into_iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (k, (v.len(), v[0])))
            .collect())
    };
    let (refs, cand) = (nonempty(reference)?, nonempty(results)?);
    let mut d: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); JOINTS.len()];
    for (k, (n, r)) in &refs {
        let Some((_, c)) = cand.get(k) else { continue };
        if *n != 1 {
            continue;
        }
        let t = sub(shoulders(r), hips(r));
        let torso = len64([t[0] as f64 * ASPECT, t[1] as f64]);
        for (slot, &j) in d.iter_mut().zip(&JOINTS) {
            let e = diff(c, r, j, ASPECT);
            slot.0.push(e[0] / torso);
            slot.1.push(e[1] / torso);
        }
    }
    let mut json = String::from("{");
    for (i, (&j, (x, y))) in JOINTS.iter().zip(&d).enumerate() {
        let (bx, by) = (median(x), median(y));
        json.push_str(&format!(
            "{}\n \"{j}\": [\n  {},\n  {}\n ]",
            if i > 0 { "," } else { "" },
            py_repr(bx),
            py_repr(by)
        ));
    }
    json.push_str("\n}");
    std::fs::write(out, json).map_err(|e| format!("{}: {e}", out.display()))?;
    for (&j, (x, y)) in JOINTS.iter().zip(&d) {
        println!("{j:>3} {:+.3} {:+.3}", median(x), median(y));
    }
    Ok(())
}

/// live: the recording's live poses.csv (timestamp-keyed) as
/// a frame-indexed results file.
pub fn live(rec_dir: &Path, out: &Path) -> Result<(), String> {
    let ts: BTreeMap<i64, u32> = rec::frames(rec_dir)?
        .into_iter()
        .map(|f| (f.timestamp_ms, f.index))
        .collect();
    let path = rec_dir.join("poses.csv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut o = String::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let (t, rest) = match line.split_once(',') {
            Some((t, r)) => (t, format!(",{r}")),
            None => (line, String::new()),
        };
        if let Some(idx) = t.trim().parse::<i64>().ok().and_then(|t| ts.get(&t)) {
            o.push_str(&format!("{idx}{rest}\r\n"));
        }
    }
    std::fs::write(out, o).map_err(|e| format!("{}: {e}", out.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_python_repr() {
        assert_eq!(py_repr(0.0029698794820860147), "0.0029698794820860147");
        assert_eq!(py_repr(-1e-05), "-1e-05");
        assert_eq!(py_repr(1.5e16), "1.5e+16");
        assert_eq!(py_repr(2.0), "2.0");
        assert_eq!(py_repr(0.0001), "0.0001");
    }

    #[test]
    fn sums_pair_as_numpy() {
        let v: Vec<f64> = (0..300).map(|i| 1.0 / (i as f64 + 1.0)).collect();
        let simple: f64 = v.iter().sum();
        assert!((np_sum(&v) - simple).abs() < 1e-12);
    }
}
