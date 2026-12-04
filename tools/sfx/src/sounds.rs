//! Popcorn Party's sound effects and music loop (16-bit mono WAV, 44.1 kHz;
//! top level of assets/, see src/sfx.rs). Everything is generated from code
//! (no samples), so the sounds are ours to ship and can be rebuilt.

use crate::dsp::*;
use crate::rng::Rng;
use std::f64::consts::PI;
use std::path::Path;

fn env4(n: usize, attack: f64, release: f64, curve: f64) -> Vec<f64> {
    env(n, attack, release, curve, false)
}

/// A kernel popping: a sharp click and a short, bright noise burst with a
/// tiny resonant body.
fn pop(rng: &mut Rng, pitch: f64) -> Vec<f64> {
    let n = len(0.09);
    let noise = highpass1(&rng.normals(n), 1500.0);
    let body = mul(
        &sin_at(2.0 * PI * pitch, &t(0.09)),
        &env4(n, 0.0005, 0.02, 5.0),
    );
    let mut click = vec![0.0; n];
    click[..40].copy_from_slice(&linspace(1.0, -1.0, 40));
    let e = env4(n, 0.0005, 0.015, 6.0);
    (0..n)
        .map(|i| noise[i] * e[i] * 0.8 + body[i] * 0.5 + click[i] * 0.6)
        .collect()
}

fn chime(freqs: &[f64], secs: f64, decay: f64) -> Vec<f64> {
    let x = t(secs);
    let mut s = vec![0.0; x.len()];
    for (i, f) in freqs.iter().enumerate() {
        let w = 0.6f64.powf(i as f64);
        s = add(&s, &scale(&sin_at(2.0 * PI * f, &x), w));
    }
    mul(&s, &env4(x.len(), 0.004, secs / decay, 4.0))
}

fn tone(freq: f64, secs: f64, square: bool, decay: f64) -> Vec<f64> {
    let x = t(secs);
    let w: Vec<f64> = sin_at(2.0 * PI * freq, &x)
        .into_iter()
        .map(|s| if square { sign(s) * 0.5 + s * 0.5 } else { s })
        .collect();
    mul(&w, &env4(x.len(), 0.003, secs / decay, 4.0))
}

pub fn make(out: &Path) -> Result<(), String> {
    let mut rng = Rng::new(7);

    // Popcorn popping: three variants so bursts don't sound mechanical.
    for (i, p) in [620.0, 760.0, 900.0].into_iter().enumerate() {
        let s = pop(&mut rng, p);
        save(out, &format!("pop{}.wav", i + 1), &s, 0.8)?;
    }

    // Catching popcorn in the bucket: a soft papery thump + small rattle.
    let n = len(0.16);
    let x = t(0.16);
    let c = 2.0 * PI * 180.0;
    let e = env4(n, 0.002, 0.04, 5.0);
    let thump: Vec<f64> = (0..n)
        .map(|i| (c * x[i] * (1.0 - 0.4 * x[i] / 0.16)).sin() * e[i])
        .collect();
    let noise = rng.normals(n);
    let rattle = scale(
        &mul(
            &lowpass1(&highpass1(&noise, 2500.0), 7000.0),
            &env4(n, 0.002, 0.03, 6.0),
        ),
        0.5,
    );
    save(out, "catch.wav", &add(&thump, &rattle), 0.75)?;

    // Golden (buttered) piece: bright two-note chime.
    let g = chime(&[1318.0, 2637.0], 0.12, 3.0);
    let g2 = chime(&[1760.0, 3520.0], 0.35, 3.0);
    let mut golden = vec![0.0; len(0.42)];
    for (i, v) in g.iter().enumerate() {
        golden[i] += v;
    }
    let at = len(0.07);
    for (i, v) in g2.iter().enumerate() {
        golden[at + i] += v;
    }
    save(out, "golden.wav", &golden, 0.7)?;

    // Combo milestone: quick rising arpeggio.
    let mut combo: Vec<f64> = [784.0, 988.0, 1175.0, 1568.0]
        .iter()
        .flat_map(|&f| chime(&[f, f * 2.0], 0.07, 2.0))
        .collect();
    combo.extend(chime(&[2093.0, 4186.0], 0.3, 3.0));
    save(out, "combo.wav", &combo, 0.6)?;

    // Countdown beeps and the start horn.
    save(out, "beep.wav", &tone(880.0, 0.18, true, 3.0), 0.55)?;
    let x = t(0.7);
    let mut horn = vec![0.0; x.len()];
    for (f, a) in [(523.0, 1.0), (659.0, 0.7), (784.0, 0.6)] {
        let s: Vec<f64> = sin_at(2.0 * PI * f, &x)
            .into_iter()
            .map(|s| sign(s) * a)
            .collect();
        horn = add(&horn, &s);
    }
    save(
        out,
        "go.wav",
        &mul(&lowpass1(&horn, 3000.0), &env4(x.len(), 0.01, 0.35, 3.0)),
        0.6,
    )?;

    // Popper motor: steady low hum with fan noise (loops seamlessly: whole
    // number of 60 Hz cycles).
    let x = t(2.0);
    let (s1, s2, s3) = (
        sin_at(2.0 * PI * 60.0, &x),
        sin_at(2.0 * PI * 120.0, &x),
        sin_at(2.0 * PI * 180.0, &x),
    );
    let hum: Vec<f64> = (0..x.len())
        .map(|i| s1[i] * 0.5 + s2[i] * 0.3 + s3[i] * 0.1)
        .collect();
    let fan = scale(&lowpass1(&rng.normals(x.len()), 900.0), 2.5);
    save(out, "hum.wav", &add(&hum, &fan), 0.35)?;

    // Round over: whistle; results: cheer and fanfare.
    let x = t(0.9);
    let wob = sin_at(2.0 * PI * 28.0, &x);
    let e = env4(x.len(), 0.02, 0.5, 2.0);
    let whistle: Vec<f64> = (0..x.len())
        .map(|i| (2.0 * PI * (2300.0 + 120.0 * wob[i]) * x[i]).sin() * e[i])
        .collect();
    save(out, "whistle.wav", &whistle, 0.5)?;

    let x = t(2.5);
    let crowd = lowpass1(&highpass1(&rng.normals(x.len()), 300.0), 3500.0);
    let (a, b) = (sin_at(2.0 * PI * 3.1, &x), sin_at(2.0 * PI * 1.7, &x));
    let e = env4(x.len(), 0.25, 1.2, 2.5);
    let crowd: Vec<f64> = (0..x.len())
        .map(|i| crowd[i] * ((0.6 + 0.4 * a[i] * b[i]) * e[i]))
        .collect();
    save(out, "cheer.wav", &crowd, 0.55)?;

    let fanfare: Vec<f64> = [(523.0, 0.15), (659.0, 0.15), (784.0, 0.15), (1047.0, 0.6)]
        .iter()
        .flat_map(|&(f, d)| lowpass1(&tone(f, d, true, 2.0), 4000.0))
        .collect();
    save(out, "fanfare.wav", &fanfare, 0.6)?;

    // Join / UI tick.
    save(out, "join.wav", &chime(&[988.0, 1976.0], 0.25, 3.0), 0.55)?;
    save(out, "tick.wav", &tone(1400.0, 0.05, true, 1.5), 0.35)?;

    // Music: a light, bouncy 8-bar loop (C major, 112 bpm): bass, chords, a
    // hand-clap backbeat and shaker. Quiet under the effects.
    let beat = 60.0 / 112.0;
    let bars = 8;
    let total = (bars as f64 * 4.0 * beat * RATE) as usize;
    let mut music = vec![0.0; total];
    let mut place = |sig: &[f64], at_beats: f64| {
        let i = (at_beats * beat * RATE) as usize;
        let end = total.min(i + sig.len());
        for k in i..end {
            music[k] += sig[k - i];
        }
    };
    let progression = [
        (130.81, [261.6, 329.6, 392.0]),
        (174.61, [349.2, 440.0, 523.3]),
        (196.00, [392.0, 493.9, 587.3]),
        (130.81, [261.6, 329.6, 392.0]),
    ];
    for bar in 0..bars {
        let (root, chord) = progression[bar % 4];
        let bar4 = (bar * 4) as f64;
        for b in 0..4 {
            let f = if b % 2 == 0 { root } else { root * 1.5 };
            place(
                &scale(&lowpass1(&tone(f, beat * 0.9, true, 4.0), 900.0), 0.5),
                bar4 + b as f64,
            );
            // Off-beat chord stabs.
            let mut stab = vec![0.0; len(beat * 0.35)];
            for f in chord {
                stab = add(&stab, &lowpass1(&tone(f, beat * 0.35, true, 3.0), 2500.0));
            }
            place(&scale(&stab, 0.18), bar4 + b as f64 + 0.5);
        }
        for b in [1.0, 3.0] {
            let n = len(0.12);
            let clap = mul(
                &highpass1(&rng.normals(n), 1200.0),
                &env4(n, 0.001, 0.03, 5.0),
            );
            place(&scale(&clap, 0.35), bar4 + b);
        }
        for s in 0..8 {
            let n = len(0.05);
            let shaker = mul(
                &highpass1(&rng.normals(n), 6000.0),
                &env4(n, 0.001, 0.01, 5.0),
            );
            place(&scale(&shaker, 0.12), bar4 + s as f64 * 0.5);
        }
        // A simple melody on bars 5-8.
        if bar >= 4 {
            let melody = [
                chord[2] * 2.0,
                chord[1] * 2.0,
                chord[2] * 2.0,
                chord[0] * 2.0,
            ];
            for (k, f) in melody.into_iter().enumerate() {
                place(&scale(&chime(&[f], beat * 0.8, 3.0), 0.25), bar4 + k as f64);
            }
        }
    }
    save(out, "music.wav", &music, 0.5)
}
