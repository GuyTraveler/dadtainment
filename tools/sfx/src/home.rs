//! The home screen's theme (assets/home.wav, 16-bit mono WAV, 44.1 kHz; see
//! src/sfx.rs). Like the Popcorn sounds, everything is made from code (no
//! samples), so the music is ours to ship and can be rebuilt.
//!
//! The vibe: the home screen's deep-blue synth night (and the DadTainment
//! brand), not Popcorn's bouncy fairground. A calm synthwave loop, 8 bars at
//! 76 bpm in A minor (Am F C G): warm detuned pads, a soft sub bass, a
//! plucked arpeggio with a dotted echo, a gentle kick and snap, and in the
//! second half a small bell motif. It plays quietly for as long as a family
//! takes to choose, so it stays mellow and repeats seamlessly (tails wrap
//! round to the start).

use crate::dsp::*;
use crate::rng::Rng;
use std::f64::consts::PI;
use std::path::Path;

const BPM: f64 = 76.0;
const BARS: usize = 8;

fn env_c(n: usize, attack: f64, release: f64, curve: f64) -> Vec<f64> {
    env(n, attack, release, curve, true)
}

fn saw(freq: f64, secs: f64, phase: f64) -> Vec<f64> {
    t(secs)
        .iter()
        .map(|x| 2.0 * ((freq * x + phase) % 1.0) - 1.0)
        .collect()
}

/// A MIDI note's frequency.
fn note(n: i32) -> f64 {
    440.0 * 2f64.powf((n - 69) as f64 / 12.0)
}

/// Adds a sound at a beat; whatever runs past the end wraps to the start.
fn place(mix: &mut [f64], beat: f64, sig: &[f64], at_beats: f64, gain: f64) {
    let total = mix.len();
    let mut i = (at_beats * beat * RATE) as usize % total;
    let sig: Vec<f64> = sig.iter().map(|s| s * gain).collect();
    let mut from = 0;
    while from < sig.len() {
        let end = total.min(i + sig.len() - from);
        for k in i..end {
            mix[k] += sig[from + k - i];
        }
        from += end - i;
        i = 0;
    }
}

/// A filter applied as if the loop played on forever (no click at the seam).
fn circular(f: impl Fn(&[f64]) -> Vec<f64>, x: &[f64]) -> Vec<f64> {
    let twice: Vec<f64> = x.iter().chain(x).copied().collect();
    f(&twice)[x.len()..].to_vec()
}

pub fn make(out: &Path) -> Result<(), String> {
    let mut rng = Rng::new(11);
    let beat = 60.0 / BPM;
    let total = (BARS as f64 * 4.0 * beat * RATE) as usize;
    let mut mix = vec![0.0; total];
    // Am, F, C, G (roots as MIDI notes; chord tones above the root).
    let chords: [(i32, [i32; 4]); 4] = [
        (57, [0, 3, 7, 12]),
        (53, [0, 4, 7, 12]),
        (48, [0, 4, 7, 12]),
        (55, [0, 4, 7, 11]),
    ];
    for bar in 0..BARS {
        let (root, tones) = chords[bar % 4];
        let bar4 = (bar * 4) as f64;
        let bar_secs = 4.0 * beat;

        // Pad: each chord tone as three slightly detuned saws, darkened,
        // with a slow swell that overlaps the next chord.
        let secs = bar_secs + 0.9;
        let mut pad = vec![0.0; len(secs)];
        for k in &tones[..3] {
            let f = note(root + 12 + k);
            for cents in [-7.0, 0.0, 7.0] {
                let s = saw(f * 2f64.powf(cents / 1200.0), secs, rng.random());
                pad = add(&pad, &s);
            }
        }
        let pad = mul(&lowpass2(&pad, 1500.0), &env_c(pad.len(), 0.55, 1.4, 1.2));
        place(&mut mix, beat, &pad, bar4, 0.05);

        // Sub bass: the root, round and soft, on 1, the "and" of 2, and 3.
        for (at, length) in [(0.0, 1.4), (1.5, 0.5), (2.0, 1.8)] {
            let x = t(length * beat);
            let e = env_c(x.len(), 0.01, length * beat * 0.8, 2.0);
            let sub: Vec<f64> = sin_at(2.0 * PI * note(root - 12), &x)
                .iter()
                .zip(e)
                .map(|(s, e)| (s * 1.6).tanh() * e)
                .collect();
            place(&mut mix, beat, &sub, bar4 + at, 0.32);
        }

        // Arpeggio: eighth notes up and down the chord, an octave up, plucked.
        for (s, p) in [0, 1, 2, 3, 2, 1, 2, 3].into_iter().enumerate() {
            let f = note(root + 24 + tones[p]);
            let x = t(beat * 0.9);
            let (a, b) = (sin_at(2.0 * PI * f, &x), sin_at(4.0 * PI * f, &x));
            let e = env_c(x.len(), 0.004, 0.18, 4.0);
            let pluck: Vec<f64> = (0..x.len()).map(|i| (a[i] + 0.35 * b[i]) * e[i]).collect();
            let accent = if s % 2 == 0 { 1.0 } else { 0.7 };
            place(
                &mut mix,
                beat,
                &pluck,
                bar4 + s as f64 * 0.5,
                0.075 * accent,
            );
        }

        // Drums, gentle: a round kick on 1 and 3, a soft snap on 2 and 4, a
        // quiet hat on the off-beats.
        for b in [0.0, 2.0] {
            let x = t(0.35);
            let mut acc = 0.0;
            let phase: Vec<f64> = x
                .iter()
                .map(|x| {
                    acc += 45.0 + 75.0 * (-x * 30.0).exp();
                    acc
                })
                .collect();
            let e = env_c(x.len(), 0.002, 0.22, 3.0);
            let kick: Vec<f64> = phase
                .iter()
                .zip(e)
                .map(|(p, e)| (2.0 * PI * p / RATE).sin() * e)
                .collect();
            place(&mut mix, beat, &kick, bar4 + b, 0.38);
        }
        for b in [1.0, 3.0] {
            let n = len(0.16);
            let snap = mul(
                &lowpass2(&highpass2(&rng.normals(n), 1400.0), 6000.0),
                &env_c(n, 0.001, 0.06, 4.0),
            );
            place(&mut mix, beat, &snap, bar4 + b, 0.07);
        }
        for b in 0..4 {
            let n = len(0.05);
            let hat = mul(
                &highpass2(&rng.normals(n), 7000.0),
                &env_c(n, 0.001, 0.015, 5.0),
            );
            place(&mut mix, beat, &hat, bar4 + b as f64 + 0.5, 0.035);
        }

        // Second half: a small bell motif over the top (the DadTainment "sting").
        if bar >= 4 {
            let motif: &[(f64, i32)] = match bar {
                4 => &[(0.0, 76), (1.5, 74), (2.0, 72)],
                5 => &[(0.0, 72), (2.0, 69)],
                6 => &[(0.0, 76), (1.5, 79), (2.0, 76)],
                _ => &[(0.0, 74), (2.0, 71)],
            };
            for &(at, n) in motif {
                let f = note(n);
                let x = t(beat * 2.0);
                let mut bell = vec![0.0; x.len()];
                for (m, a) in [(1.0, 1.0), (2.01, 0.35), (3.98, 0.12)] {
                    bell = add(&bell, &scale(&sin_at(2.0 * PI * f * m, &x), a));
                }
                let bell = mul(&bell, &env_c(x.len(), 0.005, 0.9, 3.0));
                place(&mut mix, beat, &bell, bar4 + at, 0.07);
            }
        }
    }

    // A little space: a soft feedback echo of the whole mix (wrapped, so the
    // loop stays seamless), and a gentle top-end roll-off.
    let delay = (beat * 0.75 * RATE) as usize;
    let mut wet = vec![0.0; total];
    for k in 1..4 {
        let shift = (delay * k) % total;
        let g = 0.28f64.powf(k as f64);
        for (i, w) in wet.iter_mut().enumerate() {
            *w += mix[(i + total - shift) % total] * g;
        }
    }
    let echo = circular(|x| lowpass2(x, 3000.0), &wet);
    let mix = circular(|x| lowpass2(x, 9000.0), &add(&mix, &echo));
    let name = "home.wav";
    save(out, name, &mix, 0.5)
}
