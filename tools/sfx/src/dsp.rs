//! The building blocks: sample times, envelopes, filters and the WAV
//! writer. Each step keeps the original arithmetic order so the generated
//! files come out bit for bit as before.

use std::f64::consts::PI;
use std::path::Path;

pub const RATE: f64 = 44100.0;

/// Sample count for a duration.
pub fn len(secs: f64) -> usize {
    (secs * RATE) as usize
}

/// Sample times for a duration.
pub fn t(secs: f64) -> Vec<f64> {
    (0..len(secs)).map(|i| i as f64 / RATE).collect()
}

/// `n` evenly spaced values from `start` to `stop` (both included).
pub fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f64;
    let mut y: Vec<f64> = (0..n).map(|i| i as f64 * step + start).collect();
    y[n - 1] = stop;
    y
}

/// Linear attack then exponential decay over n samples; `clamp_attack`
/// keeps the attack within the sound.
pub fn env(n: usize, attack: f64, release: f64, curve: f64, clamp_attack: bool) -> Vec<f64> {
    let mut a = len(attack).max(1);
    if clamp_attack {
        a = a.min(n);
    }
    let r = len(release).max(1) as f64;
    let mut e = linspace(0.0, 1.0, a);
    e.extend((0..n - a).map(|i| (-curve * (i as f64 / r)).exp()));
    e
}

pub fn sin_at(c: f64, x: &[f64]) -> Vec<f64> {
    x.iter().map(|x| (c * x).sin()).collect()
}

pub fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a * b).collect()
}

pub fn scale(a: &[f64], k: f64) -> Vec<f64> {
    a.iter().map(|a| a * k).collect()
}

pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// The sign as -1, 0 or 1.
pub fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// One-pole low-pass, enough for shaping noise.
pub fn lowpass1(x: &[f64], cutoff: f64) -> Vec<f64> {
    let a = (-2.0 * PI * cutoff / RATE).exp();
    let mut acc = 0.0;
    x.iter()
        .map(|v| {
            acc = (1.0 - a) * v + a * acc;
            acc
        })
        .collect()
}

pub fn highpass1(x: &[f64], cutoff: f64) -> Vec<f64> {
    let lp = lowpass1(x, cutoff);
    x.iter().zip(lp).map(|(x, l)| x - l).collect()
}

#[derive(Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn neg(self) -> C {
        C(-self.0, -self.1)
    }
    /// Smith's division.
    fn div(self, o: C) -> C {
        let (a, b, c, d) = (self.0, self.1, o.0, o.1);
        if c.abs() >= d.abs() {
            let rat = d / c;
            let scl = 1.0 / (c + d * rat);
            C((a + b * rat) * scl, (b - a * rat) * scl)
        } else {
            let rat = c / d;
            let scl = 1.0 / (d + c * rat);
            C((a * rat + b) * scl, (b * rat - a) * scl)
        }
    }
}

/// Second-order Butterworth (b, a) for a cutoff in Hz: the analog
/// prototype, pre-warped, moved to low or high pass and through the
/// bilinear transform.
pub fn butter2(cutoff: f64, high: bool) -> ([f64; 3], [f64; 3]) {
    let wn = cutoff / (RATE / 2.0);
    let fs = 2.0;
    let wo = 2.0 * fs * (PI * wn / fs).tan();
    // Poles of the prototype: -exp(i pi m / 4), m = -1, 1.
    let proto: Vec<C> = [-1.0f64, 1.0]
        .iter()
        .map(|&m| {
            let arg = C(0.0 * m - PI * 0.0, 0.0 * 0.0 + PI * m).div(C(4.0, 0.0));
            let e = arg.0.exp();
            C(e * arg.1.cos(), e * arg.1.sin()).neg()
        })
        .collect();
    let wc = C(wo, 0.0);
    let (p, k) = if high {
        let p: Vec<C> = proto.iter().map(|&q| wc.div(q)).collect();
        let k = C(1.0, 0.0).div(proto[0].neg().mul(proto[1].neg())).0;
        (p, k)
    } else {
        (proto.iter().map(|&q| wc.mul(q)).collect(), wo.powf(2.0))
    };
    let fs2 = C(2.0 * fs, 0.0);
    let pz: Vec<C> = p.iter().map(|&q| fs2.add(q).div(fs2.sub(q))).collect();
    let zprod = if high { C(4.0 * 4.0, 0.0) } else { C(1.0, 0.0) };
    let k = k * zprod.div(fs2.sub(p[0]).mul(fs2.sub(p[1]))).0;
    // poly(pz): [1, -pz0] convolved with [1, -pz1].
    let (n0, n1) = (pz[0].neg(), pz[1].neg());
    let a1 = n0.add(n1);
    let a2 = n0.mul(n1);
    let a = [1.0, a1.0, a2.0];
    let b = if high {
        [k, k * -2.0, k]
    } else {
        [k, k * 2.0, k]
    };
    (b, a)
}

/// Direct form II transposed filtering (a[0] = 1).
pub fn lfilter(b: [f64; 3], a: [f64; 3], x: &[f64]) -> Vec<f64> {
    let (b, a) = (b.map(|v| v / a[0]), a.map(|v| v / a[0]));
    let mut z = [0.0f64; 2];
    x.iter()
        .map(|&xn| {
            let y = z[0] + b[0] * xn;
            z[0] = z[1] + xn * b[1] - y * a[1];
            z[1] = xn * b[2] - y * a[2];
            y
        })
        .collect()
}

pub fn lowpass2(x: &[f64], cutoff: f64) -> Vec<f64> {
    let (b, a) = butter2(cutoff, false);
    lfilter(b, a, x)
}

pub fn highpass2(x: &[f64], cutoff: f64) -> Vec<f64> {
    let (b, a) = butter2(cutoff, true);
    lfilter(b, a, x)
}

/// Normalises to `gain` of full scale and writes 16-bit mono PCM.
pub fn save(dir: &Path, name: &str, x: &[f64], gain: f64) -> Result<(), String> {
    let peak = x.iter().fold(f64::NEG_INFINITY, |m, v| m.max(v.abs()));
    let peak = if peak == 0.0 { 1.0 } else { peak };
    let mut data = Vec::with_capacity(x.len() * 2);
    for v in x {
        let s = (v / peak * gain).clamp(-1.0, 1.0);
        data.extend(((s * 32767.0) as i16).to_le_bytes());
    }
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend(b"RIFF");
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend((RATE as u32).to_le_bytes());
    out.extend((RATE as u32 * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(name);
    std::fs::write(&path, out).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("{name}: {:.2} s", x.len() as f64 / RATE);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterworth_matches_the_reference_designs() {
        // (cutoff, high pass, b0, a1, a2) from the original design.
        let cases = [
            (
                1500.0,
                false,
                0x3f844206628836ae,
                0xbffb3198a38ba783,
                0x3fe7a751ad3fd271,
            ),
            (
                3000.0,
                false,
                0x3fa1cf79ba56e294,
                0xbff6852452d0f8eb,
                0x3fe17e271437aa7c,
            ),
            (
                9000.0,
                false,
                0x3fcb4a5f990f4530,
                0xbfd5b4a72beebfbb,
                0x3fc892ccbc1a9436,
            ),
            (
                6000.0,
                false,
                0x3fbcafa6636cb3f4,
                0xbfeb644418f656d7,
                0x3fd3782e955961a4,
            ),
            (
                1400.0,
                true,
                0x3febca091a98604e,
                0xbffb82cd74b75f37,
                0x3fe8228980f2c2d1,
            ),
            (
                7000.0,
                true,
                0x3fdef79ff22f0a28,
                0xbfe5c8a0b959c054,
                0x3fd04d3e5608a800,
            ),
        ];
        for (c, high, b0, a1, a2) in cases {
            let (b, a) = butter2(c, high);
            assert_eq!(
                [b[0].to_bits(), a[1].to_bits(), a[2].to_bits()],
                [b0, a1, a2],
                "{c} {high}"
            );
            assert_eq!(b[1], if high { -2.0 * b[0] } else { 2.0 * b[0] });
            assert_eq!(a[0], 1.0);
        }
    }

    #[test]
    fn envelope_rises_then_decays() {
        let e = env(1000, 0.001, 0.005, 4.0, false);
        assert_eq!(e.len(), 1000);
        assert_eq!(e[0], 0.0);
        assert_eq!(e[43], 1.0);
        assert!(e[999] < 0.01);
        assert_eq!(linspace(1.0, -1.0, 3), [1.0, 0.0, -1.0]);
    }
}
