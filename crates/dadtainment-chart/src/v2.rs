//! Chart engine v2 (Francci's charts; docs/FRANCCI-REDUX.md in the games
//! repository): the song's fingerprint (tempo, key,
//! energy, structure with choruses: it seeds and drives each song's
//! environment) and charts for both of Francci's modes, Catch (front view:
//! taps, doubles, holds, swipes, wheels, bursts) and Slash (behind view:
//! arrows, circles, leans, tunnels, dodges), at Normal, Hard and Expert.
//!
//! Like v1 it is deterministic (fixed algorithms, a generator seeded only
//! from the fingerprint) and body-relative: Catch positions are in torso
//! lengths from the centre of the shoulders, `x > 0` the right of the
//! (mirrored) screen. Times are seconds from the start of the music.
//!
//! Structure: beat-synchronous features (chroma, loudness) summed per bar,
//! a bar-by-bar self-similarity matrix, boundaries at peaks of a
//! checkerboard novelty curve (Foote 2000), sections labelled by
//! similarity; the loudest label that repeats is the chorus (the loudest
//! long sections when nothing repeats). Key: the mean chroma correlated
//! with the Krumhansl-Kessler major and minor profiles in all 12 keys.

use std::fmt::Write as _;

use crate::{Analysis, LEAD_IN_SECS, LEAD_OUT_SECS, Rng, percentile};

/// Chart (v2) and fingerprint file format versions.
pub const CHART_VERSION: u32 = 2;
pub const FINGERPRINT_VERSION: u32 = 1;

pub const KEY_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// A section of the song.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Section {
    pub start: f32,
    pub end: f32,
    /// Mean loudness relative to the song's loudest section (0..1).
    pub energy: f32,
    /// Sections with the same label sound alike (repeats).
    pub label: u8,
    pub chorus: bool,
}

/// What a song is like, for its environment (and the chart's seed).
#[derive(Clone, PartialEq, Debug)]
pub struct Fingerprint {
    pub bpm: f32,
    pub duration: f32,
    /// Mean and peak RMS loudness (0..~0.5 for normalised music).
    pub energy_mean: f32,
    pub energy_peak: f32,
    /// Mean brightness (spectral centroid, 0 dark .. 1 bright).
    pub brightness: f32,
    /// Tonic pitch class (0 = C .. 11 = B) and mode.
    pub key: u8,
    pub minor: bool,
    /// How clearly the beat stands out (0 vague .. 1 strong pulse).
    pub pulse: f32,
    pub sections: Vec<Section>,
    /// Beat times (s), and each beat's loudness relative to the song's
    /// loudest beats (0..1): lights and crowds can follow them.
    pub beats: Vec<f32>,
    pub beat_energy: Vec<f32>,
    /// Deterministic seed from the analysis (picks the world and the chart's variations).
    pub seed: u64,
}

/// Per-beat features shared by the fingerprint and the charts.
pub struct BeatFeatures {
    /// Onset strength at the beat.
    pub strength: Vec<f32>,
    /// Mean loudness over the beat.
    pub energy: Vec<f32>,
    /// Mean brightness over the beat.
    pub brightness: Vec<f32>,
    /// Mean chroma over the beat (sums to 1, or 0 in silence).
    pub chroma: Vec<[f32; 12]>,
    /// Beat of the bar the downbeats fall on (0..3).
    pub phase: usize,
}

pub fn beat_features(a: &Analysis) -> BeatFeatures {
    let beats = &a.beats;
    let span = |i: usize| -> (f32, f32) {
        let t = beats[i];
        let next = beats
            .get(i + 1)
            .copied()
            .unwrap_or(t + 60.0 / a.bpm.max(1.0));
        (t, next.max(t + 1e-3))
    };
    let window = |t0: f32, t1: f32, v: &[f32]| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        let (f0, f1) = (a.frame_at(t0), a.frame_at(t1).max(a.frame_at(t0) + 1));
        v[f0..f1.min(v.len())].iter().sum::<f32>() / (f1.min(v.len()) - f0).max(1) as f32
    };
    let strength: Vec<f32> = beats
        .iter()
        .map(|&t| {
            let f = a.frame_at(t);
            a.onset[f.saturating_sub(2)..(f + 3).min(a.onset.len())]
                .iter()
                .copied()
                .fold(0.0, f32::max)
        })
        .collect();
    let energy: Vec<f32> = (0..beats.len())
        .map(|i| window(span(i).0, span(i).1, &a.energy))
        .collect();
    let brightness: Vec<f32> = (0..beats.len())
        .map(|i| window(span(i).0, span(i).1, &a.brightness))
        .collect();
    let chroma: Vec<[f32; 12]> = (0..beats.len())
        .map(|i| {
            let (t0, t1) = span(i);
            let c0 = ((t0 - a.chroma_offset_secs) / a.chroma_hop_secs)
                .floor()
                .max(0.0) as usize;
            let c1 = (((t1 - a.chroma_offset_secs) / a.chroma_hop_secs)
                .ceil()
                .max(0.0) as usize)
                .max(c0 + 1)
                .min(a.chroma.len());
            let mut p = [0.0f32; 12];
            for c in &a.chroma[c0.min(c1)..c1] {
                for k in 0..12 {
                    p[k] += c[k];
                }
            }
            normalise(&mut p);
            p
        })
        .collect();
    let phase = (0..4)
        .max_by(|&p, &q| {
            let s = |k: usize| strength.iter().skip(k).step_by(4).sum::<f32>();
            s(p).total_cmp(&s(q)).then(q.cmp(&p))
        })
        .unwrap_or(0);
    BeatFeatures {
        strength,
        energy,
        brightness,
        chroma,
        phase,
    }
}

fn normalise(p: &mut [f32; 12]) {
    let s: f32 = p.iter().sum();
    if s > 1e-6 {
        for v in p.iter_mut() {
            *v /= s;
        }
    }
}

/// Krumhansl-Kessler key profiles (C major, C minor).
const MAJOR: [f32; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const MINOR: [f32; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

fn correlation(a: &[f32; 12], b: &[f32; 12]) -> f32 {
    let (ma, mb) = (a.iter().sum::<f32>() / 12.0, b.iter().sum::<f32>() / 12.0);
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        num += (a[i] - ma) * (b[i] - mb);
        da += (a[i] - ma).powi(2);
        db += (b[i] - mb).powi(2);
    }
    if da <= 1e-12 || db <= 1e-12 {
        0.0
    } else {
        num / (da * db).sqrt()
    }
}

/// Key (tonic, minor) of a mean chroma profile.
pub fn estimate_key(chroma: &[f32; 12]) -> (u8, bool) {
    let mut best = (f32::MIN, 0u8, false);
    for tonic in 0..12 {
        for (minor, profile) in [(false, &MAJOR), (true, &MINOR)] {
            let mut rotated = [0.0f32; 12];
            for i in 0..12 {
                rotated[(i + tonic) % 12] = profile[i];
            }
            let r = correlation(chroma, &rotated);
            if r > best.0 + 1e-6 {
                best = (r, tonic as u8, minor);
            }
        }
    }
    (best.1, best.2)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut num, mut na, mut nb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        num += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        num / (na * nb).sqrt()
    }
}

const BAR: usize = 4;
/// Checkerboard kernel half-size (bars), and the shortest section (bars).
const KERNEL_BARS: usize = 4;
const MIN_SECTION_BARS: usize = 4;

/// Sections from the bar-by-bar self-similarity of chroma and loudness.
fn sections(a: &Analysis, f: &BeatFeatures) -> Vec<Section> {
    let beats = &a.beats;
    if beats.len() < BAR * 2 {
        return vec![Section {
            start: 0.0,
            end: a.duration,
            energy: 1.0,
            label: 0,
            chorus: false,
        }];
    }
    // Bars start on downbeats.
    let starts: Vec<usize> = (f.phase..beats.len()).step_by(BAR).collect();
    let peak_energy = percentile(&f.energy, 0.95).max(1e-6);
    // Bar features: chroma (12) and loudness (weighted to matter as much).
    let feats: Vec<Vec<f32>> = starts
        .iter()
        .map(|&s| {
            let e = s + BAR;
            let mut v = vec![0.0f32; 13];
            for i in s..e.min(beats.len()) {
                for k in 0..12 {
                    v[k] += f.chroma[i][k];
                }
                v[12] += f.energy[i] / peak_energy;
            }
            let n = (e.min(beats.len()) - s).max(1) as f32;
            for x in &mut v {
                *x /= n;
            }
            v[12] *= 0.35;
            v
        })
        .collect();
    let n = feats.len();
    let sim = |i: usize, j: usize| cosine(&feats[i], &feats[j]);
    // Novelty: checkerboard kernel along the diagonal.
    let novelty: Vec<f32> = (0..n)
        .map(|c| {
            if c < KERNEL_BARS || c + KERNEL_BARS > n {
                return 0.0;
            }
            let mut s = 0.0;
            for i in c - KERNEL_BARS..c + KERNEL_BARS {
                for j in c - KERNEL_BARS..c + KERNEL_BARS {
                    let same = (i < c) == (j < c);
                    s += if same { sim(i, j) } else { -sim(i, j) };
                }
            }
            s / (4 * KERNEL_BARS * KERNEL_BARS) as f32
        })
        .collect();
    let mean = novelty.iter().sum::<f32>() / n as f32;
    let sd = (novelty.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32).sqrt();
    let threshold = mean + 0.5 * sd;
    // Peaks, strongest first, at least MIN_SECTION_BARS apart (and from the ends).
    let mut peaks: Vec<usize> = (1..n.saturating_sub(1))
        .filter(|&c| {
            novelty[c] > threshold && novelty[c] >= novelty[c - 1] && novelty[c] > novelty[c + 1]
        })
        .collect();
    peaks.sort_by(|&p, &q| novelty[q].total_cmp(&novelty[p]).then(p.cmp(&q)));
    let mut bounds: Vec<usize> = vec![0, n];
    for p in peaks {
        if bounds.iter().all(|&b| p.abs_diff(b) >= MIN_SECTION_BARS) {
            bounds.push(p);
        }
    }
    bounds.sort();

    // Section summaries and labels.
    let time_of = |bar: usize| {
        if bar == 0 {
            0.0
        } else if bar >= n {
            a.duration
        } else {
            beats[starts[bar]]
        }
    };
    let mut out: Vec<Section> = Vec::new();
    let mut means: Vec<Vec<f32>> = Vec::new();
    let mut labels: Vec<u8> = Vec::new();
    for w in bounds.windows(2) {
        let (b0, b1) = (w[0], w[1]);
        let mut m = vec![0.0f32; 13];
        for fv in &feats[b0..b1] {
            for k in 0..13 {
                m[k] += fv[k];
            }
        }
        for x in &mut m {
            *x /= (b1 - b0) as f32;
        }
        // Like an earlier section: its label.
        let label = means
            .iter()
            .zip(&labels)
            .find(|(prev, _)| {
                cosine(&prev[..12], &m[..12]) > 0.97
                    && (prev[12] / m[12].max(1e-6)).clamp(0.0, 9.0).ln().abs() < 0.35
            })
            .map(|(_, &l)| l)
            .unwrap_or_else(|| labels.iter().copied().max().map_or(0, |l| l + 1));
        out.push(Section {
            start: time_of(b0),
            end: time_of(b1),
            energy: m[12] / 0.35,
            label,
            chorus: false,
        });
        means.push(m);
        labels.push(label);
    }
    let top = out.iter().map(|s| s.energy).fold(1e-6, f32::max);
    for s in &mut out {
        s.energy = (s.energy / top).clamp(0.0, 1.0);
    }
    // Chorus: the loudest label that repeats (if loud enough); otherwise
    // the loudest long sections.
    let section_energies: Vec<f32> = out.iter().map(|s| s.energy).collect();
    let median = percentile(&section_energies, 0.5);
    let mut best: Option<(f32, u8)> = None;
    for &l in &labels {
        let members: Vec<&Section> = out.iter().filter(|s| s.label == l).collect();
        if members.len() < 2 {
            continue;
        }
        let e = members.iter().map(|s| s.energy).sum::<f32>() / members.len() as f32;
        if e >= median && best.is_none_or(|(be, bl)| e > be + 1e-6 || (e >= be - 1e-6 && l < bl)) {
            best = Some((e, l));
        }
    }
    match best {
        Some((_, l)) => {
            for s in &mut out {
                s.chorus = s.label == l;
            }
        }
        None => {
            let q = percentile(&section_energies, 0.75);
            for s in &mut out {
                s.chorus = s.energy >= q && s.end - s.start >= 8.0 && section_energies.len() > 1;
            }
        }
    }
    out
}

fn q2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn q3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

/// The song's fingerprint.
pub fn fingerprint(a: &Analysis) -> Fingerprint {
    let f = beat_features(a);
    let energy_mean = if a.energy.is_empty() {
        0.0
    } else {
        a.energy.iter().sum::<f32>() / a.energy.len() as f32
    };
    let energy_peak = percentile(&a.energy, 0.99);
    let brightness = if a.brightness.is_empty() {
        0.0
    } else {
        a.brightness.iter().sum::<f32>() / a.brightness.len() as f32
    };
    let mut mean_chroma = [0.0f32; 12];
    for c in &f.chroma {
        for k in 0..12 {
            mean_chroma[k] += c[k];
        }
    }
    normalise(&mut mean_chroma);
    let (key, minor) = estimate_key(&mean_chroma);
    // Pulse: onset strength on the beats against everywhere.
    let all = if a.onset.is_empty() {
        0.0
    } else {
        a.onset.iter().sum::<f32>() / a.onset.len() as f32
    };
    let on_beats = if f.strength.is_empty() {
        0.0
    } else {
        f.strength.iter().sum::<f32>() / f.strength.len() as f32
    };
    // (Log scale: on-beat onsets 2x the average -> ~0.25, 16x -> 1.)
    let pulse = if all > 1e-6 {
        ((on_beats / all).max(1.0).log2() / 4.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let peak_beat = percentile(&f.energy, 0.95).max(1e-6);
    let mut fp = Fingerprint {
        bpm: q2(a.bpm),
        duration: q2(a.duration),
        energy_mean: q3(energy_mean),
        energy_peak: q3(energy_peak),
        brightness: q3(brightness),
        key,
        minor,
        pulse: q2(pulse),
        sections: sections(a, &f)
            .into_iter()
            .map(|s| Section {
                start: q3(s.start),
                end: q3(s.end),
                energy: q2(s.energy),
                ..s
            })
            .collect(),
        beats: a.beats.iter().map(|&b| q3(b)).collect(),
        beat_energy: f
            .energy
            .iter()
            .map(|&e| q2((e / peak_beat).clamp(0.0, 1.0)))
            .collect(),
        seed: 0,
    };
    // Seed from the (quantised) description itself: tempo, key, structure,
    // the beat grid and the energy curve.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    eat((fp.bpm * 100.0) as u64);
    eat(fp.key as u64 * 2 + fp.minor as u64);
    for s in &fp.sections {
        eat((s.start * 10.0) as u64);
        eat(s.label as u64);
    }
    for (b, e) in fp.beats.iter().zip(&fp.beat_energy) {
        eat((b * 100.0) as u64);
        eat((e * 100.0) as u64);
    }
    fp.seed = h;
    fp
}

impl Fingerprint {
    /// Text form (`francci-fingerprint 1`).
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "francci-fingerprint {FINGERPRINT_VERSION}");
        let _ = writeln!(s, "bpm {:.2}", self.bpm);
        let _ = writeln!(s, "duration {:.2}", self.duration);
        let _ = writeln!(s, "energy {:.3} {:.3}", self.energy_mean, self.energy_peak);
        let _ = writeln!(s, "brightness {:.3}", self.brightness);
        let _ = writeln!(
            s,
            "key {} {}",
            KEY_NAMES[self.key as usize % 12],
            if self.minor { "minor" } else { "major" }
        );
        let _ = writeln!(s, "pulse {:.2}", self.pulse);
        let _ = writeln!(s, "seed {:016x}", self.seed);
        for x in &self.sections {
            let _ = writeln!(
                s,
                "section {} {} {:.2} {} {}",
                (x.start * 1000.0).round() as i64,
                (x.end * 1000.0).round() as i64,
                x.energy,
                x.label,
                if x.chorus { "chorus" } else { "-" }
            );
        }
        let _ = write!(s, "beats");
        for b in &self.beats {
            let _ = write!(s, " {}", (b * 1000.0).round() as i64);
        }
        let _ = writeln!(s);
        let _ = write!(s, "beat_energy");
        for e in &self.beat_energy {
            let _ = write!(s, " {}", (e * 100.0).round() as i64);
        }
        let _ = writeln!(s);
        s
    }

    pub fn parse(text: &str) -> Option<Fingerprint> {
        let mut lines = text.lines();
        if lines.next()?.trim() != format!("francci-fingerprint {FINGERPRINT_VERSION}") {
            return None;
        }
        let mut fp = Fingerprint {
            bpm: 0.0,
            duration: 0.0,
            energy_mean: 0.0,
            energy_peak: 0.0,
            brightness: 0.0,
            key: 0,
            minor: false,
            pulse: 0.0,
            sections: Vec::new(),
            beats: Vec::new(),
            beat_energy: Vec::new(),
            seed: 0,
        };
        for line in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.as_slice() {
                ["bpm", v] => fp.bpm = v.parse().ok()?,
                ["duration", v] => fp.duration = v.parse().ok()?,
                ["energy", m, p] => {
                    fp.energy_mean = m.parse().ok()?;
                    fp.energy_peak = p.parse().ok()?;
                }
                ["brightness", v] => fp.brightness = v.parse().ok()?,
                ["key", k, m] => {
                    fp.key = KEY_NAMES.iter().position(|n| n == k)? as u8;
                    fp.minor = match *m {
                        "minor" => true,
                        "major" => false,
                        _ => return None,
                    };
                }
                ["pulse", v] => fp.pulse = v.parse().ok()?,
                ["seed", v] => fp.seed = u64::from_str_radix(v, 16).ok()?,
                ["section", s, e, en, l, c] => fp.sections.push(Section {
                    start: s.parse::<i64>().ok()? as f32 / 1000.0,
                    end: e.parse::<i64>().ok()? as f32 / 1000.0,
                    energy: en.parse().ok()?,
                    label: l.parse().ok()?,
                    chorus: *c == "chorus",
                }),
                ["beats", rest @ ..] => {
                    fp.beats = rest
                        .iter()
                        .map(|v| v.parse::<i64>().ok().map(|m| m as f32 / 1000.0))
                        .collect::<Option<_>>()?
                }
                ["beat_energy", rest @ ..] => {
                    fp.beat_energy = rest
                        .iter()
                        .map(|v| v.parse::<i64>().ok().map(|m| m as f32 / 100.0))
                        .collect::<Option<_>>()?
                }
                [] => {}
                _ => return None,
            }
        }
        Some(fp)
    }

    /// The section at time `t`.
    pub fn section_at(&self, t: f32) -> Option<&Section> {
        self.sections.iter().find(|s| t >= s.start && t < s.end)
    }
}

// ---- charts ---------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Normal,
    Hard,
    Expert,
}

impl Level {
    pub const ALL: [Level; 3] = [Level::Normal, Level::Hard, Level::Expert];

    pub fn name(self) -> &'static str {
        match self {
            Level::Normal => "normal",
            Level::Hard => "hard",
            Level::Expert => "expert",
        }
    }

    /// Shortest time between two notes for the same hand.
    pub fn min_gap(self) -> f32 {
        match self {
            Level::Normal => 0.6,
            Level::Hard => 0.45,
            Level::Expert => 0.33,
        }
    }

    /// Shortest time between any two notes.
    pub fn min_spacing(self) -> f32 {
        match self {
            Level::Normal => 0.5,
            Level::Hard => 0.33,
            Level::Expert => 0.25,
        }
    }

    /// Shortest time between two whole-body moves (Slash leans, tunnels,
    /// dodges): slow enough for a child to step across.
    pub fn body_gap(self) -> f32 {
        match self {
            Level::Normal => 6.0,
            Level::Hard => 4.0,
            Level::Expert => 3.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    fn letter(self) -> char {
        match self {
            Side::Left => 'L',
            Side::Right => 'R',
        }
    }
    fn parse(s: &str) -> Option<Side> {
        match s {
            "L" => Some(Side::Left),
            "R" => Some(Side::Right),
            _ => None,
        }
    }
    fn index(self) -> usize {
        self as usize
    }
    fn sign(self) -> f32 {
        if self == Side::Left { -1.0 } else { 1.0 }
    }
    fn other(self) -> Side {
        if self == Side::Left {
            Side::Right
        } else {
            Side::Left
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WheelNote {
    pub time: f32,
    /// 0 coral (left arm's colour), 1 teal (right arm's).
    pub color: u8,
    /// Where on the ring (degrees, 0 = right, counter-clockwise).
    pub angle: f32,
}

#[derive(Clone, PartialEq, Debug)]
pub enum CatchNote {
    /// Touch with one hand on the beat.
    Tap {
        time: f32,
        side: Side,
        x: f32,
        y: f32,
    },
    /// Both hands at once (`x`, `y` for the right hand; the left mirrors
    /// unless `left` is given).
    Double {
        time: f32,
        x: f32,
        y: f32,
        left: Option<(f32, f32)>,
    },
    /// Keep the hand there for `dur`.
    Hold {
        time: f32,
        side: Side,
        x: f32,
        y: f32,
        dur: f32,
    },
    /// Sweep the hand from (x, y), outward (away from the body) or inward,
    /// over `len` torso lengths during `dur`.
    Swipe {
        time: f32,
        side: Side,
        x: f32,
        y: f32,
        outward: bool,
        len: f32,
        dur: f32,
    },
    /// Turn both arms like a steering wheel; meet each coloured note.
    Wheel {
        start: f32,
        end: f32,
        clockwise: bool,
        notes: Vec<WheelNote>,
    },
    /// Flap both arms fast from `start` to `end` (chorus endings).
    Burst { start: f32, end: f32 },
}

impl CatchNote {
    pub fn start(&self) -> f32 {
        match *self {
            CatchNote::Tap { time, .. }
            | CatchNote::Double { time, .. }
            | CatchNote::Hold { time, .. }
            | CatchNote::Swipe { time, .. } => time,
            CatchNote::Wheel { start, .. } | CatchNote::Burst { start, .. } => start,
        }
    }
    pub fn end(&self) -> f32 {
        match *self {
            CatchNote::Tap { time, .. } | CatchNote::Double { time, .. } => time,
            CatchNote::Hold { time, dur, .. } | CatchNote::Swipe { time, dur, .. } => time + dur,
            CatchNote::Wheel { end, .. } | CatchNote::Burst { end, .. } => end,
        }
    }
    /// Takes the whole body for its duration (no other note meanwhile).
    pub fn exclusive(&self) -> bool {
        matches!(
            self,
            CatchNote::Hold { .. } | CatchNote::Wheel { .. } | CatchNote::Burst { .. }
        )
    }
    /// Hands it uses (left, right).
    pub fn hands(&self) -> [bool; 2] {
        match self {
            CatchNote::Tap { side, .. }
            | CatchNote::Hold { side, .. }
            | CatchNote::Swipe { side, .. } => [*side == Side::Left, *side == Side::Right],
            _ => [true, true],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum SlashNote {
    /// Swing that hand in direction `dir` (0 up, then clockwise in 45°
    /// steps: 1 up-right, 2 right, ... 7 up-left) as it arrives in `lane`
    /// (0 left, 1 right).
    Arrow {
        time: f32,
        side: Side,
        dir: u8,
        lane: u8,
    },
    /// Spin the arm in a big circle for `dur`.
    Circle { time: f32, side: Side, dur: f32 },
    /// Lean or step into the orb on that side.
    Lean { time: f32, side: Side },
    /// Keep the body in that side's lane for `dur`.
    Tunnel { time: f32, side: Side, dur: f32 },
    /// Get out of `lane` (0 left, 1 right) as the block passes.
    Dodge { time: f32, lane: u8 },
}

impl SlashNote {
    pub fn start(&self) -> f32 {
        match *self {
            SlashNote::Arrow { time, .. }
            | SlashNote::Circle { time, .. }
            | SlashNote::Lean { time, .. }
            | SlashNote::Tunnel { time, .. }
            | SlashNote::Dodge { time, .. } => time,
        }
    }
    pub fn end(&self) -> f32 {
        match *self {
            SlashNote::Circle { time, dur, .. } | SlashNote::Tunnel { time, dur, .. } => time + dur,
            _ => self.start(),
        }
    }
    /// A whole-body move (spaced by `Level::body_gap`).
    pub fn body(&self) -> bool {
        matches!(
            self,
            SlashNote::Lean { .. } | SlashNote::Tunnel { .. } | SlashNote::Dodge { .. }
        )
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct ChartV2 {
    pub level: Level,
    pub bpm: f32,
    pub duration: f32,
    pub catch: Vec<CatchNote>,
    pub slash: Vec<SlashNote>,
}

/// Shoulder offset from the body centre (torso lengths), and comfortable reach.
const SHOULDER: f32 = 0.35;
const REACH: (f32, f32) = (0.75, 1.0);

/// One beat's role in the chart.
#[derive(Clone, Copy)]
struct BeatInfo {
    time: f32,
    /// Beat of the bar (0 = downbeat).
    bar_pos: usize,
    /// 0 quiet, 1 medium, 2 loud.
    level: u8,
    strength: f32,
    /// Against its own passage (+-8 beats).
    local: f32,
    bright: f32,
    chorus: bool,
}

fn beat_infos(a: &Analysis, f: &BeatFeatures, fp: &Fingerprint) -> Vec<BeatInfo> {
    let (lo, hi) = (percentile(&f.energy, 0.35), percentile(&f.energy, 0.7));
    let (b_lo, b_hi) = (
        percentile(&f.brightness, 0.1),
        percentile(&f.brightness, 0.9),
    );
    (0..a.beats.len())
        .map(|i| {
            let (s, e) = (i.saturating_sub(8), (i + 9).min(a.beats.len()));
            BeatInfo {
                time: a.beats[i],
                bar_pos: (i + 4 - f.phase) % 4,
                level: if f.energy[i] >= hi {
                    2
                } else if f.energy[i] >= lo {
                    1
                } else {
                    0
                },
                strength: f.strength[i],
                local: f.strength[i] / percentile(&f.strength[s..e], 0.5).max(1e-3),
                bright: ((f.brightness[i] - b_lo) / (b_hi - b_lo).max(1e-3)).clamp(0.0, 1.0),
                chorus: fp.section_at(a.beats[i]).is_some_and(|s| s.chorus),
            }
        })
        .collect()
}

fn q(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn qt(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

/// Builds both modes' charts for one level.
pub fn make_chart_v2(a: &Analysis, fp: &Fingerprint, level: Level) -> ChartV2 {
    let mut chart = ChartV2 {
        level,
        bpm: fp.bpm,
        duration: fp.duration,
        catch: Vec::new(),
        slash: Vec::new(),
    };
    if a.beats.len() < 16 || a.bpm <= 0.0 {
        return chart;
    }
    let f = beat_features(a);
    let info = beat_infos(a, &f, fp);
    chart.catch = catch_chart(a, fp, &info, level);
    chart.slash = slash_chart(a, fp, &info, level);
    chart
}

fn in_play(t: f32, duration: f32) -> bool {
    t >= LEAD_IN_SECS && t <= duration - LEAD_OUT_SECS
}

/// Is beat `i` a candidate for a note at this level (before spacing rules)?
fn wanted(b: &BeatInfo, level: Level) -> bool {
    let floor = match level {
        Level::Normal => 0.45,
        Level::Hard => 0.35,
        Level::Expert => 0.3,
    };
    let keep = match (level, b.level, b.chorus) {
        (Level::Normal, 0, _) => b.bar_pos == 0,
        (Level::Normal, 1, false) => b.bar_pos % 2 == 0,
        (Level::Normal, _, _) => true,
        (Level::Hard, 0, _) => b.bar_pos % 2 == 0,
        (Level::Hard, _, _) | (Level::Expert, _, _) => true,
    };
    keep && b.local >= floor
}

fn catch_chart(a: &Analysis, fp: &Fingerprint, info: &[BeatInfo], level: Level) -> Vec<CatchNote> {
    let beat = 60.0 / a.bpm;
    let mut rng = Rng(fp.seed ^ 0xCA7C ^ (level as u64) << 8);
    let med = percentile(&info.iter().map(|b| b.strength).collect::<Vec<_>>(), 0.5);
    let accent = percentile(&info.iter().map(|b| b.strength).collect::<Vec<_>>(), 0.85);

    // Reserved stretches first: a burst at the end of each chorus, and
    // wheels in loud non-chorus passages.
    let mut reserved: Vec<CatchNote> = Vec::new();
    for s in fp.sections.iter().filter(|s| s.chorus) {
        let len = (2.0 * 4.0 * beat)
            .clamp(2.0, 4.0)
            .min(s.end - s.start - 1.0);
        let end = s.end.min(fp.duration - LEAD_OUT_SECS);
        let start = end - len;
        if len >= 1.5 && in_play(start, fp.duration) {
            reserved.push(CatchNote::Burst {
                start: qt(start),
                end: qt(end),
            });
        }
    }
    let wheel_every = match level {
        Level::Normal => 2,
        Level::Hard | Level::Expert => 1,
    };
    let mut candidates = 0;
    for s in fp
        .sections
        .iter()
        .filter(|s| !s.chorus && s.energy >= 0.45 && s.end - s.start >= 12.0)
    {
        candidates += 1;
        if candidates % wheel_every != 0 {
            continue;
        }
        let bars = if level == Level::Normal { 2.0 } else { 4.0 };
        let (start_t, end_t) = (
            s.start + 0.25 * (s.end - s.start),
            s.start + 0.25 * (s.end - s.start) + bars * 4.0 * beat,
        );
        let in_window: Vec<&BeatInfo> = info
            .iter()
            .filter(|b| b.time >= start_t && b.time < end_t)
            .collect();
        if in_window.len() < 4 || !in_play(start_t, fp.duration) || !in_play(end_t, fp.duration) {
            continue;
        }
        let clockwise = rng.unit() < 0.5;
        let step = if level == Level::Normal { 2 } else { 1 };
        let mut angle = 90.0f32;
        let mut notes = Vec::new();
        for (k, b) in in_window.iter().enumerate().step_by(step) {
            // Colours change every two notes; the ring turns 45° a note.
            notes.push(WheelNote {
                time: qt(b.time),
                color: ((k / step / 2) % 2) as u8,
                angle: angle.rem_euclid(360.0).round(),
            });
            angle += if clockwise { -45.0 } else { 45.0 };
        }
        let start = notes[0].time - beat;
        let end = notes.last().map_or(start, |n| n.time) + 0.5 * beat;
        // Never on top of a burst.
        if reserved
            .iter()
            .any(|r| r.start() < end + beat && start < r.end() + beat)
        {
            continue;
        }
        reserved.push(CatchNote::Wheel {
            start: qt(start),
            end: qt(end),
            clockwise,
            notes,
        });
    }
    reserved.sort_by(|x, y| x.start().total_cmp(&y.start()));

    let gap = level.min_gap();
    // Room around a wheel or burst: at least a beat's worth and a hand gap.
    let margin = (0.75 * beat).max(gap);
    let clear = |t0: f32, t1: f32, reserved: &[CatchNote]| {
        reserved
            .iter()
            .all(|r| t1 < r.start() - margin || t0 > r.end() + margin)
    };
    let mut busy = [f32::NEG_INFINITY; 2];
    let mut last_note = f32::NEG_INFINITY;
    // When the last note (a swipe or hold) ends.
    let mut last_end = f32::NEG_INFINITY;
    let mut last_angle = [0.6f32; 2];
    let mut next_side = Side::Right;
    let mut last_double = f32::NEG_INFINITY;
    let max_move: f32 = match level {
        Level::Normal => 0.7,
        Level::Hard => 0.9,
        Level::Expert => 1.1,
    };
    let double_spacing = beat
        * match level {
            Level::Normal => 8.0,
            Level::Hard => 4.0,
            Level::Expert => 4.0,
        };
    let mut out: Vec<CatchNote> = Vec::new();
    // Candidate times: wanted beats, plus strong off-beats at Expert.
    let mut events: Vec<(f32, usize, bool)> = Vec::new();
    for (i, b) in info.iter().enumerate() {
        if wanted(b, level) {
            events.push((b.time, i, false));
        }
        if level == Level::Expert && b.level >= 1 && i + 1 < info.len() {
            let mid = 0.5 * (b.time + info[i + 1].time);
            let fr = a.frame_at(mid);
            let s = a.onset[fr.saturating_sub(2)..(fr + 3).min(a.onset.len())]
                .iter()
                .copied()
                .fold(0.0, f32::max);
            if s > med.max(0.3) {
                events.push((mid, i, true));
            }
        }
    }
    events.sort_by(|x, y| x.0.total_cmp(&y.0));
    let place =
        |side: Side, b: &BeatInfo, rng: &mut Rng, last_angle: &mut [f32; 2]| -> (f32, f32) {
            let target = (-0.6 + 2.4 * b.bright + (rng.unit() - 0.5) * 0.6).clamp(-0.8, 1.9);
            let i = side.index();
            let ang = last_angle[i] + (target - last_angle[i]).clamp(-max_move, max_move);
            last_angle[i] = ang;
            let reach = REACH.0 + (REACH.1 - REACH.0) * rng.unit();
            (
                q(side.sign() * (SHOULDER + reach * ang.cos())),
                q(reach * ang.sin()),
            )
        };
    for &(t, i, off) in &events {
        let b = &info[i];
        if !in_play(t, fp.duration) || t - last_note < level.min_spacing() - 1e-3 {
            continue;
        }
        let free = |h: usize, busy: &[f32; 2]| t - busy[h] >= gap;
        // Double on loud downbeat accents.
        if !off
            && b.bar_pos == 0
            && b.level == 2
            && b.strength >= accent
            && t - last_double >= double_spacing
            && free(0, &busy)
            && free(1, &busy)
            && clear(t, t, &reserved)
        {
            let (x, y) = place(Side::Right, b, &mut rng, &mut last_angle);
            let left = (level == Level::Expert && rng.unit() < 0.4).then(|| {
                let (lx, ly) = place(Side::Left, b, &mut rng, &mut last_angle);
                (lx, ly)
            });
            if left.is_none() {
                last_angle[0] = last_angle[1];
            }
            out.push(CatchNote::Double {
                time: qt(t),
                x,
                y,
                left,
            });
            busy = [t; 2];
            last_end = last_end.max(t);
            last_note = t;
            last_double = t;
            continue;
        }
        let side = if free(next_side.index(), &busy) {
            next_side
        } else if free(next_side.other().index(), &busy) {
            next_side.other()
        } else {
            continue;
        };
        // Hold on sustained passages (the next two beats quiet), swipe on
        // accents in loud passages, else a tap.
        let quiet_next = i + 2 < info.len()
            && info[i + 1].strength < 0.6 * med
            && info[i + 2].strength < 0.6 * med
            && b.level >= 1;
        let hold_dur = beat * if level == Level::Normal { 1.5 } else { 2.0 };
        let swipe_chance = match level {
            Level::Normal => 0.12,
            Level::Hard => 0.2,
            Level::Expert => 0.28,
        };
        let (x, y) = place(side, b, &mut rng, &mut last_angle);
        if !off
            && quiet_next
            && in_play(t + hold_dur, fp.duration)
            && clear(t, t + hold_dur, &reserved)
            && t - last_end >= gap
            && free(side.other().index(), &busy)
        {
            out.push(CatchNote::Hold {
                time: qt(t),
                side,
                x,
                y,
                dur: qt(hold_dur),
            });
            // Exclusive: nothing else until it ends (and a gap after).
            busy = [t + hold_dur; 2];
            last_note = t + hold_dur;
            last_end = t + hold_dur;
            next_side = side.other();
            continue;
        }
        if !clear(t, t, &reserved) {
            continue;
        }
        let swipe_dur = (0.75 * beat).min(0.6);
        if !off
            && b.level >= 1
            && b.strength >= med
            && rng.unit() < swipe_chance
            && in_play(t + swipe_dur, fp.duration)
            && clear(t, t + swipe_dur, &reserved)
        {
            let outward = rng.unit() < 0.65;
            // Outward sweeps start at half reach along the note's angle
            // (and end at the placed point); inward ones start there.
            let (sx, sy) = if outward {
                let ang = last_angle[side.index()];
                (
                    q(side.sign() * (SHOULDER + 0.45 * ang.cos())),
                    q(0.45 * ang.sin()),
                )
            } else {
                (x, y)
            };
            out.push(CatchNote::Swipe {
                time: qt(t),
                side,
                x: sx,
                y: sy,
                outward,
                len: 0.45,
                dur: qt(swipe_dur),
            });
            busy[side.index()] = t + swipe_dur;
            last_end = last_end.max(t + swipe_dur);
        } else {
            out.push(CatchNote::Tap {
                time: qt(t),
                side,
                x,
                y,
            });
            busy[side.index()] = t;
        }
        last_note = t;
        next_side = side.other();
    }
    out.extend(reserved);
    out.sort_by(|x, y| x.start().total_cmp(&y.start()));
    out
}

fn slash_chart(a: &Analysis, fp: &Fingerprint, info: &[BeatInfo], level: Level) -> Vec<SlashNote> {
    let beat = 60.0 / a.bpm;
    let mut rng = Rng(fp.seed ^ 0x51A5 ^ (level as u64) << 8);
    let med = percentile(&info.iter().map(|b| b.strength).collect::<Vec<_>>(), 0.5);
    let gap = level.min_gap();
    let mut out: Vec<SlashNote> = Vec::new();

    // Whole-body moves: a tunnel through each chorus's middle, a lean at
    // section changes, dodges in loud verses; spaced by body_gap.
    let mut body: Vec<SlashNote> = Vec::new();
    let mut last_body = f32::NEG_INFINITY;
    let push_body = |n: SlashNote, body: &mut Vec<SlashNote>, last_body: &mut f32| {
        if in_play(n.start(), fp.duration)
            && in_play(n.end(), fp.duration)
            && n.start() - *last_body >= level.body_gap()
        {
            *last_body = n.end();
            body.push(n);
        }
    };
    let mut side = if rng.unit() < 0.5 {
        Side::Left
    } else {
        Side::Right
    };
    for s in &fp.sections {
        push_body(
            SlashNote::Lean {
                time: qt(s.start + beat),
                side,
            },
            &mut body,
            &mut last_body,
        );
        side = side.other();
        if s.chorus {
            let dur = (8.0 * beat).min(0.4 * (s.end - s.start));
            let mid = 0.5 * (s.start + s.end) - 0.5 * dur;
            push_body(
                SlashNote::Tunnel {
                    time: qt(mid),
                    side,
                    dur: qt(dur),
                },
                &mut body,
                &mut last_body,
            );
            side = side.other();
        } else if level != Level::Normal && s.energy >= 0.4 {
            let mut t = s.start + 4.0 * beat;
            while t < s.end - 2.0 * beat {
                if rng.unit() < 0.5 {
                    push_body(
                        SlashNote::Dodge {
                            time: qt(t),
                            lane: rng.unit().round() as u8,
                        },
                        &mut body,
                        &mut last_body,
                    );
                }
                t += 8.0 * beat;
            }
        }
    }
    body.sort_by(|x, y| x.start().total_cmp(&y.start()));

    // Arrows on wanted beats (and Expert off-beats), circles on sustained passages.
    let dirs: &[u8] = match level {
        Level::Normal => &[4, 4, 0, 2, 6],
        Level::Hard => &[4, 4, 0, 2, 6, 3, 5],
        Level::Expert => &[0, 1, 2, 3, 4, 5, 6, 7],
    };
    let mut busy = [f32::NEG_INFINITY; 2];
    let mut last_note = f32::NEG_INFINITY;
    let mut next_side = Side::Right;
    let mut events: Vec<(f32, usize, bool)> = Vec::new();
    for (i, b) in info.iter().enumerate() {
        if wanted(b, level) {
            events.push((b.time, i, false));
        }
        if level == Level::Expert && b.level == 2 && i + 1 < info.len() {
            events.push((0.5 * (b.time + info[i + 1].time), i, true));
        }
    }
    events.sort_by(|x, y| x.0.total_cmp(&y.0));
    for &(t, i, off) in &events {
        let b = &info[i];
        if !in_play(t, fp.duration) || t - last_note < level.min_spacing() - 1e-3 {
            continue;
        }
        // Body moves leave the arms alone around them (a step, then swing).
        if body.iter().any(|n| {
            matches!(n, SlashNote::Lean { .. } | SlashNote::Dodge { .. })
                && (t - n.start()).abs() < 0.8 * beat.max(0.5)
        }) {
            continue;
        }
        let free = |h: usize| t - busy[h] >= gap;
        let s = if free(next_side.index()) {
            next_side
        } else if free(next_side.other().index()) {
            next_side.other()
        } else {
            continue;
        };
        let quiet_next = i + 2 < info.len()
            && info[i + 1].strength < 0.6 * med
            && info[i + 2].strength < 0.6 * med
            && b.level >= 1;
        if !off
            && quiet_next
            && (level != Level::Normal || b.bar_pos == 0)
            && in_play(t + 2.0 * beat, fp.duration)
        {
            let dur = qt(2.0 * beat);
            out.push(SlashNote::Circle {
                time: qt(t),
                side: s,
                dur,
            });
            busy[s.index()] = t + dur;
        } else {
            // Up on bright beats, down mostly; the arrow arrives in its hand's lane.
            let dir = if b.bright > 0.7 && rng.unit() < 0.5 {
                0
            } else {
                dirs[(rng.next() % dirs.len() as u64) as usize]
            };
            // Sideways arrows point outward from their hand.
            let dir = match (dir, s) {
                (2, Side::Left) => 6,
                (6, Side::Right) => 2,
                (d, _) => d,
            };
            out.push(SlashNote::Arrow {
                time: qt(t),
                side: s,
                dir,
                lane: s.index() as u8,
            });
            busy[s.index()] = t;
        }
        last_note = t;
        next_side = s.other();
    }
    // Arrows never arrive in a lane a dodge is clearing.
    out.retain(|n| match n {
        SlashNote::Arrow { time, lane, .. } => !body.iter().any(|d| matches!(d, SlashNote::Dodge { time: dt, lane: dl } if dl == lane && (dt - time).abs() < 0.6)),
        _ => true,
    });
    out.extend(body);
    out.sort_by(|x, y| x.start().total_cmp(&y.start()));
    out
}

// ---- text format ------------------------------------------------------------

fn ms(t: f32) -> i64 {
    (t * 1000.0).round() as i64
}

fn cm(v: f32) -> i64 {
    (v * 100.0).round() as i64
}

impl ChartV2 {
    /// Text form (`francci-chart 2`): a header, then one line per note,
    /// `catch ...` or `slash ...` (times in ms, positions in 1/100 torso
    /// lengths):
    ///
    /// ```text
    /// catch tap <ms> <L|R> <x> <y>
    /// catch double <ms> <x> <y> [<left x> <left y>]
    /// catch hold <ms> <L|R> <x> <y> <dur ms>
    /// catch swipe <ms> <L|R> <x> <y> <out|in> <len> <dur ms>
    /// catch wheel <start ms> <end ms> <cw|ccw> <ms>:<colour 0|1>:<degrees> ...
    /// catch burst <start ms> <end ms>
    /// slash arrow <ms> <L|R> <dir 0-7> <lane 0|1>
    /// slash circle <ms> <L|R> <dur ms>
    /// slash lean <ms> <L|R>
    /// slash tunnel <ms> <L|R> <dur ms>
    /// slash dodge <ms> <lane 0|1>
    /// ```
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "francci-chart {CHART_VERSION}");
        let _ = writeln!(s, "level {}", self.level.name());
        let _ = writeln!(s, "bpm {:.2}", self.bpm);
        let _ = writeln!(s, "duration {:.2}", self.duration);
        for n in &self.catch {
            let _ = match n {
                CatchNote::Tap { time, side, x, y } => writeln!(
                    s,
                    "catch tap {} {} {} {}",
                    ms(*time),
                    side.letter(),
                    cm(*x),
                    cm(*y)
                ),
                CatchNote::Double { time, x, y, left } => match left {
                    Some((lx, ly)) => writeln!(
                        s,
                        "catch double {} {} {} {} {}",
                        ms(*time),
                        cm(*x),
                        cm(*y),
                        cm(*lx),
                        cm(*ly)
                    ),
                    None => writeln!(s, "catch double {} {} {}", ms(*time), cm(*x), cm(*y)),
                },
                CatchNote::Hold {
                    time,
                    side,
                    x,
                    y,
                    dur,
                } => writeln!(
                    s,
                    "catch hold {} {} {} {} {}",
                    ms(*time),
                    side.letter(),
                    cm(*x),
                    cm(*y),
                    ms(*dur)
                ),
                CatchNote::Swipe {
                    time,
                    side,
                    x,
                    y,
                    outward,
                    len,
                    dur,
                } => writeln!(
                    s,
                    "catch swipe {} {} {} {} {} {} {}",
                    ms(*time),
                    side.letter(),
                    cm(*x),
                    cm(*y),
                    if *outward { "out" } else { "in" },
                    cm(*len),
                    ms(*dur)
                ),
                CatchNote::Wheel {
                    start,
                    end,
                    clockwise,
                    notes,
                } => {
                    let _ = write!(
                        s,
                        "catch wheel {} {} {}",
                        ms(*start),
                        ms(*end),
                        if *clockwise { "cw" } else { "ccw" }
                    );
                    for w in notes {
                        let _ = write!(s, " {}:{}:{}", ms(w.time), w.color, w.angle.round() as i64);
                    }
                    writeln!(s)
                }
                CatchNote::Burst { start, end } => {
                    writeln!(s, "catch burst {} {}", ms(*start), ms(*end))
                }
            };
        }
        for n in &self.slash {
            let _ = match n {
                SlashNote::Arrow {
                    time,
                    side,
                    dir,
                    lane,
                } => writeln!(
                    s,
                    "slash arrow {} {} {} {}",
                    ms(*time),
                    side.letter(),
                    dir,
                    lane
                ),
                SlashNote::Circle { time, side, dur } => writeln!(
                    s,
                    "slash circle {} {} {}",
                    ms(*time),
                    side.letter(),
                    ms(*dur)
                ),
                SlashNote::Lean { time, side } => {
                    writeln!(s, "slash lean {} {}", ms(*time), side.letter())
                }
                SlashNote::Tunnel { time, side, dur } => writeln!(
                    s,
                    "slash tunnel {} {} {}",
                    ms(*time),
                    side.letter(),
                    ms(*dur)
                ),
                SlashNote::Dodge { time, lane } => {
                    writeln!(s, "slash dodge {} {}", ms(*time), lane)
                }
            };
        }
        s
    }

    pub fn parse(text: &str) -> Option<ChartV2> {
        let mut lines = text.lines();
        if lines.next()?.trim() != format!("francci-chart {CHART_VERSION}") {
            return None;
        }
        let mut c = ChartV2 {
            level: Level::Normal,
            bpm: 0.0,
            duration: 0.0,
            catch: Vec::new(),
            slash: Vec::new(),
        };
        let t = |v: &str| v.parse::<i64>().ok().map(|m| m as f32 / 1000.0);
        let p = |v: &str| v.parse::<i64>().ok().map(|m| m as f32 / 100.0);
        for line in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.as_slice() {
                ["level", l] => c.level = *Level::ALL.iter().find(|x| x.name() == *l)?,
                ["bpm", v] => c.bpm = v.parse().ok()?,
                ["duration", v] => c.duration = v.parse().ok()?,
                ["catch", "tap", tm, sd, x, y] => c.catch.push(CatchNote::Tap {
                    time: t(tm)?,
                    side: Side::parse(sd)?,
                    x: p(x)?,
                    y: p(y)?,
                }),
                ["catch", "double", tm, x, y] => c.catch.push(CatchNote::Double {
                    time: t(tm)?,
                    x: p(x)?,
                    y: p(y)?,
                    left: None,
                }),
                ["catch", "double", tm, x, y, lx, ly] => c.catch.push(CatchNote::Double {
                    time: t(tm)?,
                    x: p(x)?,
                    y: p(y)?,
                    left: Some((p(lx)?, p(ly)?)),
                }),
                ["catch", "hold", tm, sd, x, y, d] => c.catch.push(CatchNote::Hold {
                    time: t(tm)?,
                    side: Side::parse(sd)?,
                    x: p(x)?,
                    y: p(y)?,
                    dur: t(d)?,
                }),
                ["catch", "swipe", tm, sd, x, y, o, l, d] => c.catch.push(CatchNote::Swipe {
                    time: t(tm)?,
                    side: Side::parse(sd)?,
                    x: p(x)?,
                    y: p(y)?,
                    outward: match *o {
                        "out" => true,
                        "in" => false,
                        _ => return None,
                    },
                    len: p(l)?,
                    dur: t(d)?,
                }),
                ["catch", "wheel", s, e, dir, rest @ ..] => {
                    let mut notes = Vec::new();
                    for w in rest {
                        let parts: Vec<&str> = w.split(':').collect();
                        let [tm, col, ang] = parts.as_slice() else {
                            return None;
                        };
                        notes.push(WheelNote {
                            time: t(tm)?,
                            color: col.parse().ok()?,
                            angle: ang.parse::<i64>().ok()? as f32,
                        });
                    }
                    c.catch.push(CatchNote::Wheel {
                        start: t(s)?,
                        end: t(e)?,
                        clockwise: match *dir {
                            "cw" => true,
                            "ccw" => false,
                            _ => return None,
                        },
                        notes,
                    })
                }
                ["catch", "burst", s, e] => c.catch.push(CatchNote::Burst {
                    start: t(s)?,
                    end: t(e)?,
                }),
                ["slash", "arrow", tm, sd, d, l] => c.slash.push(SlashNote::Arrow {
                    time: t(tm)?,
                    side: Side::parse(sd)?,
                    dir: d.parse().ok()?,
                    lane: l.parse().ok()?,
                }),
                ["slash", "circle", tm, sd, d] => c.slash.push(SlashNote::Circle {
                    time: t(tm)?,
                    side: Side::parse(sd)?,
                    dur: t(d)?,
                }),
                ["slash", "lean", tm, sd] => c.slash.push(SlashNote::Lean {
                    time: t(tm)?,
                    side: Side::parse(sd)?,
                }),
                ["slash", "tunnel", tm, sd, d] => c.slash.push(SlashNote::Tunnel {
                    time: t(tm)?,
                    side: Side::parse(sd)?,
                    dur: t(d)?,
                }),
                ["slash", "dodge", tm, l] => c.slash.push(SlashNote::Dodge {
                    time: t(tm)?,
                    lane: l.parse().ok()?,
                }),
                [] => {}
                _ => return None,
            }
        }
        Some(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze;

    const RATE: u32 = 22050;

    /// Sine chord tones (each note in 3 octaves) plus a click on every beat.
    fn chord_track(chords: &[(&[u32], f32, f32)], bpm: f32) -> Vec<f32> {
        // (midi notes, seconds, loudness)
        let total: f32 = chords.iter().map(|c| c.1).sum();
        let mut out = vec![0.0f32; (total * RATE as f32) as usize];
        let mut start = 0usize;
        let mut rng = Rng(3);
        for (notes, secs, amp) in chords {
            let n = (*secs * RATE as f32) as usize;
            for &m in notes.iter() {
                for oct in [-12i32, 0, 12] {
                    let f = 440.0 * 2f32.powf((m as i32 + oct - 69) as f32 / 12.0);
                    for i in 0..n {
                        let t = i as f32 / RATE as f32;
                        out[start + i] += amp * 0.08 * (2.0 * std::f32::consts::PI * f * t).sin();
                    }
                }
            }
            start += n;
        }
        let mut t = 0.25f32;
        let mut k = 0;
        while t < total - 0.1 {
            let s = (t * RATE as f32) as usize;
            let amp = if k % 4 == 0 { 0.8 } else { 0.45 };
            let level = chords
                .iter()
                .scan(0.0, |acc, c| {
                    *acc += c.1;
                    Some((*acc, c.2))
                })
                .find(|(end, _)| t < *end)
                .map_or(1.0, |c| c.1);
            for i in 0..(0.03 * RATE as f32) as usize {
                if s + i < out.len() {
                    out[s + i] += level
                        * amp
                        * (rng.unit() * 2.0 - 1.0)
                        * (-(i as f32) / (0.006 * RATE as f32)).exp();
                }
            }
            t += 60.0 / bpm;
            k += 1;
        }
        out
    }

    /// Verse (quiet, C-F) / chorus (loud, Am-G) x 2, 16 s each at 120 BPM.
    fn verse_chorus() -> Vec<f32> {
        let verse: &[(&[u32], f32, f32)] = &[
            (&[60, 64, 67], 4.0, 0.4),
            (&[65, 69, 72], 4.0, 0.4),
            (&[60, 64, 67], 4.0, 0.4),
            (&[65, 69, 72], 4.0, 0.4),
        ];
        let chorus: &[(&[u32], f32, f32)] = &[
            (&[57, 60, 64], 4.0, 1.0),
            (&[55, 59, 62], 4.0, 1.0),
            (&[57, 60, 64], 4.0, 1.0),
            (&[55, 59, 62], 4.0, 1.0),
        ];
        let mut parts = Vec::new();
        for _ in 0..2 {
            parts.extend_from_slice(verse);
            parts.extend_from_slice(chorus);
        }
        parts.extend_from_slice(verse);
        chord_track(&parts, 120.0)
    }

    #[test]
    fn detects_key() {
        // G major: G C D G; A minor: Am Dm E Am (harmonic minor's E major).
        let g = chord_track(
            &[
                (&[55, 59, 62], 3.0, 1.0),
                (&[60, 64, 67], 3.0, 1.0),
                (&[62, 66, 69], 3.0, 1.0),
                (&[55, 59, 62], 3.0, 1.0),
            ],
            100.0,
        );
        let fp = fingerprint(&analyze(&g, RATE));
        assert_eq!((KEY_NAMES[fp.key as usize], fp.minor), ("G", false));
        let am = chord_track(
            &[
                (&[57, 60, 64], 3.0, 1.0),
                (&[62, 65, 69], 3.0, 1.0),
                (&[64, 68, 71], 3.0, 1.0),
                (&[57, 60, 64], 3.0, 1.0),
            ],
            100.0,
        );
        let fp = fingerprint(&analyze(&am, RATE));
        assert_eq!((KEY_NAMES[fp.key as usize], fp.minor), ("A", true));
    }

    #[test]
    fn finds_the_chorus() {
        let fp = fingerprint(&analyze(&verse_chorus(), RATE));
        // Choruses: 16-32 s and 48-64 s.
        let chorus_at = |t: f32| fp.section_at(t).is_some_and(|s| s.chorus);
        for t in [20.0, 26.0, 52.0, 58.0] {
            assert!(chorus_at(t), "{t} s should be chorus: {:?}", fp.sections);
        }
        for t in [6.0, 38.0, 44.0, 70.0] {
            assert!(
                !chorus_at(t),
                "{t} s should not be chorus: {:?}",
                fp.sections
            );
        }
    }

    #[test]
    fn fingerprint_round_trips() {
        let fp = fingerprint(&analyze(&verse_chorus(), RATE));
        let text = fp.to_text();
        let back = Fingerprint::parse(&text).unwrap();
        assert_eq!(back.to_text(), text);
        assert_eq!(back.seed, fp.seed);
    }

    #[test]
    fn deterministic_and_round_trips() {
        let s = verse_chorus();
        for level in Level::ALL {
            let a1 = analyze(&s, RATE);
            let c1 = make_chart_v2(&a1, &fingerprint(&a1), level).to_text();
            let a2 = analyze(&s, RATE);
            let c2 = make_chart_v2(&a2, &fingerprint(&a2), level).to_text();
            assert_eq!(c1, c2);
            assert_eq!(ChartV2::parse(&c1).unwrap().to_text(), c1);
        }
    }

    /// Every note within reach, per-hand gaps, exclusive notes alone,
    /// body moves spaced, no arrow into a dodge lane.
    fn check_playable(c: &ChartV2, duration: f32) {
        let level = c.level;
        // Catch.
        let mut last = [f32::NEG_INFINITY; 2];
        for (k, n) in c.catch.iter().enumerate() {
            assert!(
                n.start() >= LEAD_IN_SECS - 1.01 && n.end() <= duration - LEAD_OUT_SECS + 1e-3,
                "{n:?} outside play"
            );
            if n.exclusive() {
                for (j, m) in c.catch.iter().enumerate() {
                    if j != k {
                        assert!(
                            m.end() < n.start() || m.start() > n.end(),
                            "{m:?} overlaps exclusive {n:?}"
                        );
                    }
                }
            }
            let hands = n.hands();
            for h in 0..2 {
                if hands[h] && !matches!(n, CatchNote::Wheel { .. } | CatchNote::Burst { .. }) {
                    assert!(
                        n.start() - last[h] >= level.min_gap() - 2e-3,
                        "{level:?}: hand {h} too soon at {}",
                        n.start()
                    );
                    last[h] = n.end();
                }
            }
            if matches!(n, CatchNote::Wheel { .. } | CatchNote::Burst { .. }) {
                last = [n.end(); 2];
            }
            let reach = |x: f32, y: f32| {
                let side = if x < 0.0 { -1.0 } else { 1.0 };
                ((x - side * SHOULDER).powi(2) + y.powi(2)).sqrt()
            };
            match *n {
                CatchNote::Tap { x, y, .. }
                | CatchNote::Hold { x, y, .. }
                | CatchNote::Swipe { x, y, .. }
                | CatchNote::Double { x, y, .. } => {
                    assert!(reach(x, y) <= REACH.1 + 0.02, "{n:?} out of reach");
                }
                _ => {}
            }
        }
        for w in c.catch.windows(2) {
            assert!(
                w[1].start() - w[0].start() >= level.min_spacing() - 2e-3
                    || w[0].exclusive()
                    || w[1].exclusive(),
                "{level:?}: notes too close at {}",
                w[1].start()
            );
        }
        // Slash.
        let body: Vec<&SlashNote> = c.slash.iter().filter(|n| n.body()).collect();
        for w in body.windows(2) {
            assert!(
                w[1].start() - w[0].end() >= level.body_gap() - 1e-3,
                "{level:?}: body moves too close: {:?} {:?}",
                w[0],
                w[1]
            );
        }
        let mut last = [f32::NEG_INFINITY; 2];
        for n in &c.slash {
            let (time, side) = match *n {
                SlashNote::Arrow { time, side, .. } | SlashNote::Circle { time, side, .. } => {
                    (time, side)
                }
                _ => continue,
            };
            let h = side.index();
            assert!(
                time - last[h] >= level.min_gap() - 2e-3,
                "{level:?}: slash hand {h} too soon at {time}"
            );
            last[h] = n.end();
            if let SlashNote::Arrow { lane, .. } = *n {
                assert!(!body.iter().any(|d| matches!(d, SlashNote::Dodge { time: dt, lane: dl } if *dl == lane && (dt - time).abs() < 0.6)));
            }
        }
    }

    #[test]
    fn playable() {
        let s = verse_chorus();
        let a = analyze(&s, RATE);
        let fp = fingerprint(&a);
        let mut counts = Vec::new();
        for level in Level::ALL {
            let c = make_chart_v2(&a, &fp, level);
            check_playable(&c, a.duration);
            counts.push((c.catch.len(), c.slash.len()));
            assert!(
                c.catch.iter().any(|n| matches!(n, CatchNote::Burst { .. })),
                "{level:?}: no burst"
            );
        }
        assert!(
            counts[0].0 < counts[2].0 && counts[0].1 < counts[2].1,
            "density by level: {counts:?}"
        );
    }

    #[test]
    fn silence_has_no_notes() {
        let a = analyze(&vec![0.0; RATE as usize * 20], RATE);
        let fp = fingerprint(&a);
        let c = make_chart_v2(&a, &fp, Level::Normal);
        assert!(c.catch.is_empty() && c.slash.is_empty());
    }
}
