//! Francci's chart engine: turns a piece of music into stars to touch.
//!
//! Deterministic: the same samples always give the same chart (fixed
//! algorithms, no randomness beyond a generator seeded from the music
//! itself, no threads, no hash maps). It has no game-engine dependency, so
//! the game, the `francci_chart` tool and the tests share it.
//!
//! 1. Analysis: mono, ~22 kHz; a 1024-point spectrum every 256 samples
//!    (~11.6 ms); onset strength (spectral flux over 24 log-spaced bands,
//!    adaptively thresholded), loudness and brightness (spectral centroid)
//!    per frame; the tempo from the onset curve's autocorrelation (folded
//!    into 80-160 BPM, a comfortable range for arms); beats by dynamic
//!    programming (Ellis 2007: onsets near the beat, steady spacing).
//! 2. Chart: candidate stars on beats (Easy: every other beat, Normal:
//!    every beat, Hard: plus strong off-beats), fewer in quiet passages;
//!    hands alternate, both hands on strong accents, holds on sustained
//!    notes; a minimum gap per hand; positions around each shoulder within
//!    reach (higher for brighter sounds), moving little between stars.
//!
//! Positions are body-relative: `x`, `y` in torso lengths from the centre of
//! the shoulders, `x > 0` the side shown on the right of the (mirrored)
//! screen; the game places them on each player's own body, so one chart
//! fits adults and small children.

use std::f32::consts::PI;
use std::fmt::Write as _;

pub mod v2;

/// Chart file format version.
pub const VERSION: u32 = 1;

const ANALYSIS_RATE: f32 = 22050.0;
const FFT_SIZE: usize = 1024;
const HOP: usize = 256;
const BANDS: usize = 24;

/// No stars in the first seconds (time to get ready) or the last ones.
const LEAD_IN_SECS: f32 = 2.5;
const LEAD_OUT_SECS: f32 = 1.5;

pub struct Analysis {
    /// Seconds per analysis frame.
    pub hop_secs: f32,
    /// Onset strength per frame (>= 0, ~1 for a typical strong onset).
    pub onset: Vec<f32>,
    /// RMS loudness per frame.
    pub energy: Vec<f32>,
    /// Spectral centroid per frame, 0 (100 Hz) .. 1 (8 kHz), log scale.
    pub brightness: Vec<f32>,
    pub bpm: f32,
    /// Beat times in seconds.
    pub beats: Vec<f32>,
    pub duration: f32,
    /// Pitch-class profile (C, C#, ... B; each frame sums to 1, or all 0 in
    /// silence) every `chroma_hop_secs`, from a 4096-point spectrum (fine
    /// enough for semitones above ~130 Hz). Frame `c` is centred at
    /// `c * chroma_hop_secs + chroma_offset_secs`.
    pub chroma: Vec<[f32; 12]>,
    pub chroma_hop_secs: f32,
    pub chroma_offset_secs: f32,
}

impl Analysis {
    /// Time (s) of a frame's centre.
    fn frame_time(&self, f: usize) -> f32 {
        f as f32 * self.hop_secs + 0.5 * FFT_SIZE as f32 * self.hop_secs / HOP as f32
    }

    fn frame_at(&self, t: f32) -> usize {
        let f = (t - 0.5 * FFT_SIZE as f32 * self.hop_secs / HOP as f32) / self.hop_secs;
        (f.max(0.0).round() as usize).min(self.onset.len().saturating_sub(1))
    }
}

/// Decodes an Ogg Vorbis file to mono samples and its sample rate.
#[cfg(feature = "decode")]
pub fn decode_ogg(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    let mut reader = lewton::inside_ogg::OggStreamReader::new(std::io::Cursor::new(bytes))
        .map_err(|e| e.to_string())?;
    let channels = reader.ident_hdr.audio_channels.max(1) as usize;
    let rate = reader.ident_hdr.audio_sample_rate;
    let mut mono = Vec::new();
    while let Some(packet) = reader.read_dec_packet_itl().map_err(|e| e.to_string())? {
        for frame in packet.chunks(channels) {
            mono.push(frame.iter().map(|&s| s as f32).sum::<f32>() / (channels as f32 * 32768.0));
        }
    }
    Ok((mono, rate))
}

/// Decodes a WAV file (PCM 8/16/24/32-bit or 32-bit float) to mono samples
/// and its sample rate.
pub fn decode_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
    let u32_at =
        |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    let (mut format, mut channels, mut rate, mut bits) = (0u16, 0usize, 0u32, 0u16);
    let mut i = 12;
    while i + 8 <= bytes.len() {
        let (id, size) = (&bytes[i..i + 4], u32_at(i + 4) as usize);
        let body = i + 8;
        let end = (body + size).min(bytes.len());
        if id == b"fmt " && size >= 16 {
            format = u16_at(body);
            channels = u16_at(body + 2).max(1) as usize;
            rate = u32_at(body + 4);
            bits = u16_at(body + 14);
            if format == 0xFFFE && size >= 26 {
                // WAVE_FORMAT_EXTENSIBLE: the real format leads the sub-format GUID.
                format = u16_at(body + 24);
            }
        } else if id == b"data" {
            let width = (bits as usize / 8).max(1);
            let sample = |s: &[u8]| -> f32 {
                match (format, bits) {
                    (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                    (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                    (1, 24) => {
                        (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0
                    }
                    (1, 32) => {
                        i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0
                    }
                    (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                    _ => 0.0,
                }
            };
            if !matches!((format, bits), (1, 8 | 16 | 24 | 32) | (3, 32)) {
                return Err(format!(
                    "unsupported WAV encoding (format {format}, {bits} bits)"
                ));
            }
            let mono = bytes[body..end]
                .chunks_exact(width * channels)
                .map(|frame| frame.chunks_exact(width).map(sample).sum::<f32>() / channels as f32)
                .collect();
            return Ok((mono, rate));
        }
        i = body + size + (size & 1);
    }
    Err("WAV file without audio data".into())
}

/// Decodes Ogg Vorbis or WAV (by its header) to mono samples and a rate.
pub fn decode_audio(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.starts_with(b"OggS") {
        #[cfg(feature = "decode")]
        return decode_ogg(bytes);
        #[cfg(not(feature = "decode"))]
        return Err("Ogg Vorbis decoding not built in".into());
    } else if bytes.starts_with(b"RIFF") {
        decode_wav(bytes)
    } else {
        Err("not Ogg Vorbis or WAV".into())
    }
}

/// Analyses mono `samples` at `rate` Hz.
pub fn analyze(samples: &[f32], rate: u32) -> Analysis {
    let factor = ((rate as f32 / ANALYSIS_RATE).round() as usize).max(1);
    let ar = rate as f32 / factor as f32;
    let x: Vec<f32> = samples
        .chunks(factor)
        .map(|c| c.iter().sum::<f32>() / c.len() as f32)
        .collect();
    let hop_secs = HOP as f32 / ar;
    let duration = samples.len() as f32 / rate as f32;
    let frames = if x.len() >= FFT_SIZE {
        (x.len() - FFT_SIZE) / HOP + 1
    } else {
        0
    };

    let window: Vec<f32> = (0..FFT_SIZE)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / FFT_SIZE as f32).cos())
        .collect();
    // Bin -> band (log-spaced 60 Hz .. min(8 kHz, Nyquist)).
    let top = 8000.0f32.min(ar * 0.5);
    let band_of: Vec<Option<usize>> = (0..FFT_SIZE / 2)
        .map(|k| {
            let f = k as f32 * ar / FFT_SIZE as f32;
            (f >= 60.0 && f < top)
                .then(|| (((f / 60.0).ln() / (top / 60.0).ln()) * BANDS as f32) as usize)
                .map(|b| b.min(BANDS - 1))
        })
        .collect();

    let mut re = vec![0.0f32; FFT_SIZE];
    let mut im = vec![0.0f32; FFT_SIZE];
    let mut prev = [0.0f32; BANDS];
    let mut flux = Vec::with_capacity(frames);
    let mut energy = Vec::with_capacity(frames);
    let mut brightness = Vec::with_capacity(frames);
    for f in 0..frames {
        let frame = &x[f * HOP..f * HOP + FFT_SIZE];
        energy.push((frame.iter().map(|v| v * v).sum::<f32>() / FFT_SIZE as f32).sqrt());
        for i in 0..FFT_SIZE {
            re[i] = frame[i] * window[i];
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        let mut bands = [0.0f32; BANDS];
        let (mut weighted, mut total) = (0.0f32, 0.0f32);
        for k in 1..FFT_SIZE / 2 {
            let mag = (re[k] * re[k] + im[k] * im[k]).sqrt();
            if let Some(b) = band_of[k] {
                bands[b] += mag;
            }
            weighted += mag * k as f32 * ar / FFT_SIZE as f32;
            total += mag;
        }
        let centroid = if total > 1e-6 {
            weighted / total
        } else {
            100.0
        };
        brightness.push(((centroid / 100.0).max(1.0).log2() / 80.0f32.log2()).clamp(0.0, 1.0));
        let mut sum = 0.0;
        for b in 0..BANDS {
            let v = (1.0 + 100.0 * bands[b] / FFT_SIZE as f32).ln();
            if f > 0 {
                sum += (v - prev[b]).max(0.0);
            }
            prev[b] = v;
        }
        flux.push(sum);
    }

    // Adaptive threshold: subtract the local mean (+-0.25 s), then scale so
    // a typical strong onset is ~1.
    let half = (0.25 / hop_secs).round() as usize;
    let mut prefix = vec![0.0f64; flux.len() + 1];
    for (i, v) in flux.iter().enumerate() {
        prefix[i + 1] = prefix[i] + *v as f64;
    }
    let mut onset: Vec<f32> = (0..flux.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(half), (i + half + 1).min(flux.len()));
            let mean = ((prefix[b] - prefix[a]) / (b - a) as f64) as f32;
            (flux[i] - mean).max(0.0)
        })
        .collect();
    let scale = percentile(
        &onset
            .iter()
            .copied()
            .filter(|v| *v > 0.0)
            .collect::<Vec<_>>(),
        0.95,
    );
    if scale > 1e-6 {
        for v in &mut onset {
            *v /= scale;
        }
    }

    let (chroma, chroma_hop_secs, chroma_offset_secs) = chroma_frames(&x, ar);
    let mut a = Analysis {
        hop_secs,
        onset,
        energy,
        brightness,
        bpm: 0.0,
        beats: Vec::new(),
        duration,
        chroma,
        chroma_hop_secs,
        chroma_offset_secs,
    };
    a.bpm = tempo(&a.onset, hop_secs);
    if a.bpm > 0.0 {
        a.beats = track_beats(&a, a.bpm);
    }
    a
}

const CHROMA_FFT: usize = 4096;
const CHROMA_HOP: usize = 4 * HOP;

/// Pitch-class profiles of `x` (mono at `ar` Hz): 100 Hz-4 kHz, each bin's
/// log magnitude to its nearest semitone. Returns the frames, their hop
/// and the first frame's centre (s).
fn chroma_frames(x: &[f32], ar: f32) -> (Vec<[f32; 12]>, f32, f32) {
    let frames = if x.len() >= CHROMA_FFT {
        (x.len() - CHROMA_FFT) / CHROMA_HOP + 1
    } else {
        0
    };
    let window: Vec<f32> = (0..CHROMA_FFT)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / CHROMA_FFT as f32).cos())
        .collect();
    let class_of: Vec<Option<usize>> = (0..CHROMA_FFT / 2)
        .map(|k| {
            let f = k as f32 * ar / CHROMA_FFT as f32;
            (f >= 100.0 && f <= 4000.0).then(|| {
                let midi = 69.0 + 12.0 * (f / 440.0).log2();
                (midi.round() as i64).rem_euclid(12) as usize
            })
        })
        .collect();
    let mut re = vec![0.0f32; CHROMA_FFT];
    let mut im = vec![0.0f32; CHROMA_FFT];
    let mut out = Vec::with_capacity(frames);
    for c in 0..frames {
        let frame = &x[c * CHROMA_HOP..c * CHROMA_HOP + CHROMA_FFT];
        for i in 0..CHROMA_FFT {
            re[i] = frame[i] * window[i];
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        let mut p = [0.0f32; 12];
        for k in 1..CHROMA_FFT / 2 {
            if let Some(pc) = class_of[k] {
                let mag = (re[k] * re[k] + im[k] * im[k]).sqrt();
                p[pc] += (1.0 + 10.0 * mag).ln();
            }
        }
        let sum: f32 = p.iter().sum();
        if sum > 1e-3 {
            for v in &mut p {
                *v /= sum;
            }
        } else {
            p = [0.0; 12];
        }
        out.push(p);
    }
    (out, CHROMA_HOP as f32 / ar, 0.5 * CHROMA_FFT as f32 / ar)
}

/// Tempo (BPM) from the onset curve's autocorrelation, weighted towards
/// ~120 BPM and folded into 80-160. 0 if there is no pulse.
fn tempo(onset: &[f32], hop_secs: f32) -> f32 {
    let n = onset.len();
    let lag_of = |bpm: f32| 60.0 / bpm / hop_secs;
    let (lo, hi) = (lag_of(200.0).floor() as usize, lag_of(50.0).ceil() as usize);
    if n < hi * 4 {
        return 0.0;
    }
    let mut best = (0.0f32, 0usize);
    let mut ac = vec![0.0f32; hi + 2];
    for lag in lo.max(1)..=hi + 1 {
        let r: f32 =
            (0..n - lag).map(|t| onset[t] * onset[t + lag]).sum::<f32>() / (n - lag) as f32;
        ac[lag] = r;
    }
    for lag in lo.max(1)..=hi {
        let bpm = 60.0 / (lag as f32 * hop_secs);
        let w = (-0.5 * ((bpm / 120.0).log2() / 0.9).powi(2)).exp();
        if ac[lag] * w > best.0 {
            best = (ac[lag] * w, lag);
        }
    }
    if best.0 <= 1e-9 {
        return 0.0;
    }
    // Parabolic refinement of the peak lag.
    let l = best.1;
    let (y0, y1, y2) = (ac[l - 1], ac[l], ac[l + 1]);
    let d = y0 - 2.0 * y1 + y2;
    let lag = l as f32
        + if d.abs() > 1e-12 {
            (0.5 * (y0 - y2) / d).clamp(-0.5, 0.5)
        } else {
            0.0
        };
    let mut bpm = 60.0 / (lag * hop_secs);
    while bpm < 80.0 {
        bpm *= 2.0;
    }
    while bpm > 160.0 {
        bpm /= 2.0;
    }
    bpm
}

/// Beat times by dynamic programming over the onset curve (Ellis 2007).
fn track_beats(a: &Analysis, bpm: f32) -> Vec<f32> {
    let n = a.onset.len();
    let period = 60.0 / bpm / a.hop_secs;
    let tightness = 100.0;
    let mut score = vec![0.0f32; n];
    let mut back = vec![usize::MAX; n];
    let (min_gap, max_gap) = (
        (period * 0.5).round() as usize,
        (period * 2.0).round() as usize,
    );
    for t in 0..n {
        // The best previous beat: a high score about one period back.
        let mut best = (0.0f32, usize::MAX);
        if t >= min_gap {
            for p in t.saturating_sub(max_gap)..=t - min_gap {
                let r = ((t - p) as f32 / period).ln();
                let s = score[p] - tightness * r * r;
                if best.1 == usize::MAX || s > best.0 {
                    best = (s, p);
                }
            }
        }
        // Starting a new chain beats continuing a poor one.
        if best.1 != usize::MAX && best.0 > 0.0 {
            score[t] = a.onset[t] + best.0;
            back[t] = best.1;
        } else {
            score[t] = a.onset[t];
        }
    }
    // The best-scoring frame in the last period, then follow the links.
    let tail = n.saturating_sub(period.ceil() as usize);
    let Some(mut t) = (tail..n).max_by(|&x, &y| score[x].total_cmp(&score[y]).then(y.cmp(&x)))
    else {
        return Vec::new();
    };
    let mut beats = vec![a.frame_time(t)];
    while back[t] != usize::MAX {
        t = back[t];
        beats.push(a.frame_time(t));
    }
    beats.reverse();
    beats
}

/// Radix-2 in-place FFT (length a power of two).
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        let (wr, wi) = (ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let nr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = nr;
            }
        }
        len <<= 1;
    }
}

fn percentile(values: &[f32], p: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f32 * p).round() as usize]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hand {
    Left,
    Right,
    Both,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Difficulty {
    Easy,
    Normal,
    Hard,
}

impl Difficulty {
    pub const ALL: [Difficulty; 3] = [Difficulty::Easy, Difficulty::Normal, Difficulty::Hard];

    pub fn name(self) -> &'static str {
        match self {
            Difficulty::Easy => "easy",
            Difficulty::Normal => "normal",
            Difficulty::Hard => "hard",
        }
    }

    /// Shortest time between two stars for the same hand.
    pub fn min_gap(self) -> f32 {
        match self {
            Difficulty::Easy => 0.9,
            Difficulty::Normal => 0.5,
            Difficulty::Hard => 0.33,
        }
    }

    /// Shortest time between any two stars (young children on Easy: about
    /// one a second at most, whatever the tempo).
    pub fn min_spacing(self) -> f32 {
        match self {
            Difficulty::Easy => 1.1,
            Difficulty::Normal => 0.6,
            Difficulty::Hard => 0.3,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Note {
    /// When the star should be touched (s from the start of the music).
    pub time: f32,
    pub hand: Hand,
    /// Target for the hand on `x`'s side (torso lengths from the shoulders'
    /// centre); a `Both` star mirrors it for the other hand.
    pub x: f32,
    pub y: f32,
    /// > 0: keep the hand there this long (s).
    pub hold: f32,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Chart {
    pub difficulty: Difficulty,
    pub bpm: f32,
    pub duration: f32,
    pub notes: Vec<Note>,
}

/// SplitMix64: a tiny deterministic generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A seed from the music itself: the beat grid and onset curve, quantized.
fn seed(a: &Analysis) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    eat((a.bpm * 100.0) as u64);
    for b in &a.beats {
        eat((b * 100.0) as u64);
    }
    for o in a.onset.iter().step_by(16) {
        eat((o * 16.0) as u64);
    }
    h
}

/// Builds the chart for one difficulty.
pub fn make_chart(a: &Analysis, difficulty: Difficulty) -> Chart {
    let mut chart = Chart {
        difficulty,
        bpm: a.bpm,
        duration: a.duration,
        notes: Vec::new(),
    };
    if a.beats.len() < 8 {
        return chart;
    }
    let mut rng = Rng(seed(a) ^ difficulty as u64);
    let beat_secs = 60.0 / a.bpm;

    // Per-beat features.
    let window = |t0: f32, t1: f32, v: &[f32]| -> f32 {
        let (f0, f1) = (a.frame_at(t0), a.frame_at(t1).max(a.frame_at(t0) + 1));
        v[f0..f1.min(v.len())].iter().sum::<f32>() / (f1.min(v.len()) - f0).max(1) as f32
    };
    let strength_at = |t: f32| -> f32 {
        let f = a.frame_at(t);
        a.onset[f.saturating_sub(2)..(f + 3).min(a.onset.len())]
            .iter()
            .copied()
            .fold(0.0, f32::max)
    };
    let beats = &a.beats;
    let strength: Vec<f32> = beats.iter().map(|&t| strength_at(t)).collect();
    let energy: Vec<f32> = beats
        .iter()
        .map(|&t| window(t, t + beat_secs, &a.energy))
        .collect();
    let bright: Vec<f32> = beats
        .iter()
        .map(|&t| window(t, t + beat_secs, &a.brightness))
        .collect();
    let (lo, hi) = (percentile(&energy, 0.35), percentile(&energy, 0.7));
    let med = percentile(&strength, 0.5);
    // Each beat against its own passage (+-8 beats), so quiet passages
    // (a pianissimo opening) still get stars.
    let local: Vec<f32> = (0..beats.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(8), (i + 9).min(beats.len()));
            strength[i] / percentile(&strength[a..b], 0.5).max(1e-3)
        })
        .collect();
    let accent = percentile(
        &strength,
        match difficulty {
            Difficulty::Easy => 0.9,
            Difficulty::Normal => 0.85,
            Difficulty::Hard => 0.8,
        },
    );
    let (b_lo, b_hi) = (percentile(&bright, 0.1), percentile(&bright, 0.9));
    let level = |i: usize| -> u8 {
        if energy[i] >= hi {
            2
        } else if energy[i] >= lo {
            1
        } else {
            0
        }
    };
    // Downbeat phase (4/4): the beat of the bar with the strongest onsets.
    let phase = (0..4)
        .max_by(|&p, &q| {
            let s = |k: usize| strength.iter().skip(k).step_by(4).sum::<f32>();
            s(p).total_cmp(&s(q)).then(q.cmp(&p))
        })
        .unwrap_or(0);

    // Candidate times: (time, beat index, strength, off-beat, wanted). Beats
    // the rules leave out stay as fillers for long empty stretches.
    let mut events: Vec<(f32, usize, f32, bool, bool)> = Vec::new();
    for (i, &t) in beats.iter().enumerate() {
        let bar_pos = (i + 4 - phase) % 4;
        let keep = match (difficulty, level(i)) {
            (Difficulty::Easy, 0) => bar_pos == 0,
            (Difficulty::Easy, _) => bar_pos % 2 == 0,
            (Difficulty::Normal, 0) => bar_pos % 2 == 0,
            (Difficulty::Normal, _) | (Difficulty::Hard, _) => true,
        };
        let floor = match difficulty {
            Difficulty::Easy => 0.5,
            Difficulty::Normal => 0.4,
            Difficulty::Hard => 0.3,
        };
        events.push((t, i, strength[i], false, keep && local[i] >= floor));
        if difficulty == Difficulty::Hard && level(i) >= 1 && i + 1 < beats.len() {
            let mid = 0.5 * (t + beats[i + 1]);
            let s = strength_at(mid);
            if s > med.max(0.3) {
                events.push((mid, i, s, true, true));
            }
        }
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The longest the sky stays empty.
    let max_gap = match difficulty {
        Difficulty::Easy => 2.5,
        Difficulty::Normal => 1.8,
        Difficulty::Hard => 1.2,
    };

    let gap = difficulty.min_gap();
    let max_move: f32 = match difficulty {
        Difficulty::Easy => 0.5,
        Difficulty::Normal => 0.8,
        Difficulty::Hard => 1.1,
    };
    // Last star end per hand (index 0 left, 1 right) and its angle.
    let mut busy_until = [f32::NEG_INFINITY; 2];
    let mut last_angle = [0.6f32; 2];
    let mut next_side = 1usize;
    let mut last_both = f32::NEG_INFINITY;
    let both_spacing = beat_secs
        * match difficulty {
            Difficulty::Easy => 16.0,
            Difficulty::Normal => 8.0,
            Difficulty::Hard => 4.0,
        };
    let mut last_star = LEAD_IN_SECS - max_gap;
    for &(t, i, s, off, wanted) in &events {
        if t < LEAD_IN_SECS
            || t > a.duration - LEAD_OUT_SECS
            || t - last_star < difficulty.min_spacing() - 1e-3
        {
            continue;
        }
        if !wanted && t - last_star < max_gap {
            continue;
        }
        let bar_pos = (i + 4 - phase) % 4;
        let free = |h: usize| t - busy_until[h] >= gap;
        let both = !off
            && bar_pos == 0
            && level(i) == 2
            && s >= accent
            && t - last_both >= both_spacing
            && free(0)
            && free(1);
        let hand = if both {
            Hand::Both
        } else if free(next_side) {
            if next_side == 1 {
                Hand::Right
            } else {
                Hand::Left
            }
        } else if free(1 - next_side) {
            if next_side == 1 {
                Hand::Left
            } else {
                Hand::Right
            }
        } else {
            continue;
        };
        // Height follows brightness; a little variety; little movement.
        let b = ((bright[i] - b_lo) / (b_hi - b_lo).max(1e-3)).clamp(0.0, 1.0);
        let side = if hand == Hand::Left { 0 } else { 1 };
        let target = (-0.6 + 2.6 * b + (rng.unit() - 0.5) * 0.5).clamp(-0.9, 2.0);
        let angle = last_angle[side] + (target - last_angle[side]).clamp(-max_move, max_move);
        let reach = 0.8 + 0.25 * rng.unit();
        let shoulder = 0.35;
        let sign = if hand == Hand::Left { -1.0 } else { 1.0 };
        let (x, y) = (sign * (shoulder + reach * angle.cos()), reach * angle.sin());
        // Hold on sustained, steady passages (the next two beats quiet).
        let mut hold = 0.0;
        if difficulty != Difficulty::Easy
            && !off
            && level(i) >= 1
            && i + 2 < beats.len()
            && hand != Hand::Both
        {
            let quiet =
                strength[i + 1] < 0.6 * med && strength[i + 2] < 0.6 * med && energy[i + 1] >= lo;
            if quiet {
                hold = beat_secs
                    * if difficulty == Difficulty::Normal {
                        1.5
                    } else {
                        2.0
                    };
            }
        }
        let q = |v: f32| (v * 100.0).round() / 100.0;
        chart.notes.push(Note {
            time: (t * 1000.0).round() / 1000.0,
            hand,
            x: q(x),
            y: q(y),
            hold: (hold * 1000.0).round() / 1000.0,
        });
        last_star = t;
        match hand {
            Hand::Both => {
                busy_until = [t + hold; 2];
                last_angle = [angle; 2];
                last_both = t;
            }
            _ => {
                busy_until[side] = t + hold;
                last_angle[side] = angle;
                next_side = 1 - side;
            }
        }
    }
    chart
}

impl Chart {
    /// Text form (`francci-chart 1`): a header, then one line per star:
    /// `note <ms> <L|R|B> <x*100> <y*100> <hold ms>`.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "francci-chart {VERSION}");
        let _ = writeln!(s, "difficulty {}", self.difficulty.name());
        let _ = writeln!(s, "bpm {:.2}", self.bpm);
        let _ = writeln!(s, "duration {:.2}", self.duration);
        for n in &self.notes {
            let h = match n.hand {
                Hand::Left => 'L',
                Hand::Right => 'R',
                Hand::Both => 'B',
            };
            let _ = writeln!(
                s,
                "note {} {h} {} {} {}",
                (n.time * 1000.0).round() as i64,
                (n.x * 100.0).round() as i64,
                (n.y * 100.0).round() as i64,
                (n.hold * 1000.0).round() as i64
            );
        }
        s
    }

    pub fn parse(text: &str) -> Option<Chart> {
        let mut lines = text.lines();
        if lines.next()?.trim() != format!("francci-chart {VERSION}") {
            return None;
        }
        let mut chart = Chart {
            difficulty: Difficulty::Normal,
            bpm: 0.0,
            duration: 0.0,
            notes: Vec::new(),
        };
        for line in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.as_slice() {
                ["difficulty", d] => {
                    chart.difficulty = *Difficulty::ALL.iter().find(|x| x.name() == *d)?
                }
                ["bpm", v] => chart.bpm = v.parse().ok()?,
                ["duration", v] => chart.duration = v.parse().ok()?,
                ["note", t, h, x, y, hold] => chart.notes.push(Note {
                    time: t.parse::<i64>().ok()? as f32 / 1000.0,
                    hand: match *h {
                        "L" => Hand::Left,
                        "R" => Hand::Right,
                        "B" => Hand::Both,
                        _ => return None,
                    },
                    x: x.parse::<i64>().ok()? as f32 / 100.0,
                    y: y.parse::<i64>().ok()? as f32 / 100.0,
                    hold: hold.parse::<i64>().ok()? as f32 / 1000.0,
                }),
                [] => {}
                _ => return None,
            }
        }
        Some(chart)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Clicks (short decaying noise bursts) at `bpm` for `secs`, with every
    /// fourth click louder.
    fn click_track(bpm: f32, secs: f32, rate: u32) -> Vec<f32> {
        let mut out = vec![0.0f32; (secs * rate as f32) as usize];
        let mut rng = Rng(1);
        let mut k = 0;
        let mut t = 0.5f32;
        while t < secs - 0.1 {
            let start = (t * rate as f32) as usize;
            let amp = if k % 4 == 0 { 0.9 } else { 0.5 };
            for i in 0..(0.03 * rate as f32) as usize {
                if start + i < out.len() {
                    out[start + i] += amp
                        * (rng.unit() * 2.0 - 1.0)
                        * (-(i as f32) / (0.006 * rate as f32)).exp();
                }
            }
            t += 60.0 / bpm;
            k += 1;
        }
        out
    }

    /// A 16-bit stereo WAV (what the Android import writes is mono; both decode).
    fn wav16(samples: &[f32], rate: u32, channels: u16) -> Vec<u8> {
        let data: Vec<u8> = samples
            .iter()
            .flat_map(|&s| {
                std::iter::repeat_n(
                    ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes(),
                    channels as usize,
                )
            })
            .flatten()
            .collect();
        let mut w = Vec::new();
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        w.extend_from_slice(&16u32.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&channels.to_le_bytes());
        w.extend_from_slice(&rate.to_le_bytes());
        w.extend_from_slice(&(rate * 2 * channels as u32).to_le_bytes());
        w.extend_from_slice(&(2 * channels).to_le_bytes());
        w.extend_from_slice(&16u16.to_le_bytes());
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(data.len() as u32).to_le_bytes());
        w.extend_from_slice(&data);
        w
    }

    #[test]
    fn decodes_wav() {
        let track = click_track(120.0, 20.0, 22050);
        for channels in [1, 2] {
            let (samples, rate) = decode_audio(&wav16(&track, 22050, channels)).unwrap();
            assert_eq!((samples.len(), rate), (track.len(), 22050));
            assert!(
                samples
                    .iter()
                    .zip(&track)
                    .all(|(a, b)| (a - b.clamp(-1.0, 1.0)).abs() < 1e-3)
            );
        }
        assert!(decode_audio(b"ID3 not supported").is_err());
    }

    #[test]
    fn finds_tempo_and_beats() {
        for &(bpm, rate) in &[(120.0, 44100), (96.0, 48000), (140.0, 44100)] {
            let a = analyze(&click_track(bpm, 40.0, rate), rate);
            assert!((a.bpm - bpm).abs() < 1.5, "{bpm} BPM detected as {}", a.bpm);
            // Beats line up with the clicks (within 30 ms) after the start.
            let period = 60.0 / bpm;
            let off: Vec<f32> = a
                .beats
                .iter()
                .filter(|&&b| b > 2.0 && b < 38.0)
                .map(|&b| {
                    let k = ((b - 0.5) / period).round();
                    (b - (0.5 + k * period)).abs()
                })
                .collect();
            assert!(
                off.len() as f32 > 30.0 / period,
                "too few beats: {}",
                off.len()
            );
            let worst = off.iter().copied().fold(0.0, f32::max);
            assert!(worst < 0.03, "{bpm} BPM: beat off by {worst} s");
        }
    }

    #[test]
    fn deterministic() {
        let s = click_track(118.0, 30.0, 44100);
        for d in Difficulty::ALL {
            let a = make_chart(&analyze(&s, 44100), d).to_text();
            let b = make_chart(&analyze(&s, 44100), d).to_text();
            assert_eq!(a, b);
            assert_eq!(Chart::parse(&a).unwrap().to_text(), a);
        }
    }

    #[test]
    fn playable() {
        let s = click_track(128.0, 60.0, 44100);
        let a = analyze(&s, 44100);
        let mut counts = Vec::new();
        for d in Difficulty::ALL {
            let c = make_chart(&a, d);
            counts.push(c.notes.len());
            let mut last = [f32::NEG_INFINITY; 2];
            for w in c.notes.windows(2) {
                assert!(
                    w[1].time - w[0].time >= d.min_spacing() - 2e-3,
                    "{d:?}: stars too close at {}",
                    w[1].time
                );
                // Never a long empty sky (one beat of slack past max_gap).
                assert!(
                    w[1].time - w[0].time <= 2.5 + 0.6,
                    "{d:?}: gap before {}",
                    w[1].time
                );
            }
            for n in &c.notes {
                assert!(n.time >= LEAD_IN_SECS && n.time <= a.duration - LEAD_OUT_SECS);
                // Within reach of the shoulder on its side.
                let side = if n.x < 0.0 { -1.0 } else { 1.0 };
                let r = ((n.x - side * 0.35).powi(2) + n.y.powi(2)).sqrt();
                assert!(r < 1.1, "{n:?} out of reach");
                let hands: &[usize] = match n.hand {
                    Hand::Left => &[0],
                    Hand::Right => &[1],
                    Hand::Both => &[0, 1],
                };
                for &h in hands {
                    assert!(
                        n.time - last[h] >= d.min_gap() - 1e-3,
                        "{d:?}: hand {h} too soon at {}",
                        n.time
                    );
                    last[h] = n.time + n.hold;
                }
            }
        }
        assert!(
            counts[0] < counts[1] && counts[1] <= counts[2],
            "density by difficulty: {counts:?}"
        );
        assert!(counts[0] >= 20, "easy too sparse: {counts:?}");
    }

    #[test]
    fn silence_has_no_stars() {
        let a = analyze(&vec![0.0; 44100 * 20], 44100);
        assert!(make_chart(&a, Difficulty::Normal).notes.is_empty());
    }
}
