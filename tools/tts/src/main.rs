//! Pre-renders spoken lines to OGG clips (docs/SDK-SPEECH.md).
//!
//! ```text
//! prerender <lines.txt> <game-module>/assets [--model DIR] [--ort DIR]
//! prerender tools/tts/engine-lines.txt assets --flat
//! prerender <lines.txt> <assets> --compare [--flat]   (renders in memory, checks the committed clips)
//! prerender <lines.txt> <assets> --check   [--flat]   (lists lines with no clip; renders nothing)
//! ```
//!
//! `lines.txt` has one line per row, `text` (the guide's voice) or
//! `bright|text` (the brighter voice). Each becomes
//! `<assets>/say/<voice>-<FNV-1a 64 of the normalised text>.ogg`, the name
//! `dadtainment_sdk::speech::clip_name` looks for, so `ctx.say(text, voice)`
//! plays it with no speech engine running on the phone. Clips already there
//! are kept (delete `say/` to re-render); clips no longer listed are removed.
//!
//! `--flat` (the engine's own lines, tools/tts/engine-lines.txt): each clip
//! goes to the top of `<assets>` as `say-<voice>-<hash>.ogg` instead, since
//! the engine's embedded assets must sit at the top of assets/ (src/sfx.rs);
//! only `say-*.ogg` files there are pruned.
//!
//! The voice is Kokoro-82M (hexgrad, Apache-2.0 weights; the int8 ONNX export
//! of kokoro-onnx's model-files-v1.0 release) run by ONNX Runtime through the
//! engine's own `ort` binding, with misaki's English G2P as ported to Rust by
//! misaki-rs (spaCy `en_core_web_sm` tagger included) and NO espeak fallback:
//! nothing GPL is used, even on the build machine. A word misaki doesn't know
//! stops the run (respell it in the line).
//!
//! This replaces the earlier Python tool (kokoro-onnx + misaki + soundfile)
//! and renders the same audio: the same model and voices, the same phonemes,
//! kokoro-onnx's token and style handling and its librosa-style trim, then
//! the same finish (trim, 12 ms fades, peak at -1 dBFS) and mono 24 kHz Ogg
//! Vorbis at libsndfile's default quality (0.4).
//!
//! Setup (the model is ~120 MB, never shipped; tools/tts/model is git-ignored):
//! ```text
//! curl -L -o tools/tts/model/kokoro-v1.0.int8.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx
//! curl -L -o tools/tts/model/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
//! curl -L -o tools/tts/model/config.json https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/config.json
//! powershell -ExecutionPolicy Bypass -File tools\fetch_onnxruntime.ps1     (onnxruntime.dll)
//! cargo run --release --manifest-path tools/tts/Cargo.toml -- <lines.txt> <assets>
//! ```

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::Read;
use std::num::{NonZeroU8, NonZeroU32};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use misaki_rs::{G2P, Language};
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};

const SAMPLE_RATE: u32 = 24_000;
/// kokoro-onnx's MAX_PHONEME_LENGTH; every spoken line is far shorter.
const MAX_PHONEMES: usize = 510;
/// Voice 0 (the guide): Kokoro's warmest US voice, a touch unhurried for
/// small children. Voice 1 (bright): a lighter, livelier voice.
const VOICES: [(&str, f32); 2] = [("af_heart", 0.9), ("af_bella", 1.0)];
/// libsndfile's default Vorbis quality, which the Python tool's soundfile used.
const VORBIS_QUALITY: f32 = 0.4;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("prerender: {e}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    lines: PathBuf,
    assets: PathBuf,
    model: PathBuf,
    ort: Option<PathBuf>,
    flat: bool,
    compare: bool,
    check: bool,
}

fn args() -> Result<Args, String> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pos = Vec::new();
    let mut a = Args {
        lines: PathBuf::new(),
        assets: PathBuf::new(),
        model: here.join("model"),
        ort: None,
        flat: false,
        compare: false,
        check: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--model" => a.model = it.next().ok_or("--model needs a directory")?.into(),
            "--ort" => a.ort = Some(it.next().ok_or("--ort needs a directory")?.into()),
            "--flat" => a.flat = true,
            "--compare" => a.compare = true,
            "--check" => a.check = true,
            _ if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => pos.push(PathBuf::from(s)),
        }
    }
    if pos.len() != 2 {
        return Err("usage: prerender <lines.txt> <assets> [--flat] [--model DIR] [--ort DIR] [--compare | --check]".into());
    }
    a.assets = pos.pop().unwrap();
    a.lines = pos.pop().unwrap();
    Ok(a)
}

/// The text the clip name hashes: whitespace collapsed, lower case, no
/// trailing full stops (the SDK's `speech::normalise`).
fn normalise(text: &str) -> String {
    let mut s = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    while s.ends_with('.') {
        s.pop();
    }
    s
}

/// `say/<voice>-<FNV-1a 64>.ogg`, as `dadtainment_sdk::speech::clip_name`.
fn clip_name(text: &str, voice: usize) -> String {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for b in normalise(text).bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    format!("say/{voice}-{h:016x}.ogg")
}

fn read_lines(path: &Path) -> Result<Vec<(usize, String)>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for row in text.lines() {
        let mut row = row.trim();
        if row.is_empty() || row.starts_with('#') {
            continue;
        }
        let mut voice = 0;
        if let Some((v, t)) = row.split_once('|') {
            match v.trim().to_lowercase().as_str() {
                "guide" => (voice, row) = (0, t.trim()),
                "bright" => (voice, row) = (1, t.trim()),
                _ => {}
            }
        }
        out.push((voice, row.to_string()));
    }
    Ok(out)
}

/// What the voice reads for a line: symbols as words.
fn speakable(text: &str) -> String {
    let t = text
        .replace('+', " plus ")
        .replace('\u{2212}', " minus ")
        .replace(" - ", " minus ")
        .replace('\u{d7}', " times ")
        .replace('\u{f7}', " divided by ")
        .replace('=', " equals ");
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The Kokoro voice: model, voice styles and phoneme vocabulary.
struct Kokoro {
    session: Session,
    ids_name: String,
    speed_int: bool,
    styles: HashMap<String, Vec<f32>>,
    vocab: HashMap<char, i64>,
}

impl Kokoro {
    fn load(model: &Path, ort_dir: &Path) -> Result<Self, String> {
        let lib = ort_dir.join("onnxruntime.dll");
        if !lib.exists() {
            return Err(format!(
                "no {} (tools/fetch_onnxruntime.ps1 fetches it, or pass --ort DIR)",
                lib.display()
            ));
        }
        let env = ort::init_from(&lib)
            .map_err(|e| e.to_string())?
            .with_name("prerender")
            .build()
            .map_err(|e| e.to_string())?;
        let onnx = model.join("kokoro-v1.0.int8.onnx");
        let session = Session::builder(&env)
            .map_err(|e| e.to_string())?
            .with_intra_threads(2)
            .map_err(|e| e.to_string())?
            .commit_from_file(&onnx)
            .map_err(|e| format!("{}: {e}", onnx.display()))?;
        let names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let ids_name = if names.iter().any(|n| n == "input_ids") {
            "input_ids"
        } else {
            "tokens"
        }
        .to_string();
        let speed_int = session.inputs().iter().any(|i| {
            i.name() == "speed"
                && matches!(i.dtype(), ValueType::Tensor { ty, .. } if *ty != TensorElementType::Float32)
        });
        let styles = read_npz(&model.join("voices-v1.0.bin"))?;
        let cfg = model.join("config.json");
        let json: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(&cfg).map_err(|e| format!("{}: {e}", cfg.display()))?,
        )
        .map_err(|e| format!("{}: {e}", cfg.display()))?;
        let mut vocab = HashMap::new();
        for (k, v) in json["vocab"]
            .as_object()
            .ok_or("config.json has no vocab")?
        {
            let mut cs = k.chars();
            if let (Some(c), None, Some(id)) = (cs.next(), cs.next(), v.as_i64()) {
                vocab.insert(c, id);
            }
        }
        Ok(Self {
            session,
            ids_name,
            speed_int,
            styles,
            vocab,
        })
    }

    /// kokoro-onnx's `create(phonemes, voice, speed, is_phonemes=True)` for
    /// one batch: tokens padded with 0 each end, the style row for the token
    /// count (row n - 1: re-rendering the committed clips matched only with
    /// that row), then its librosa-style trim.
    fn speak(&mut self, phonemes: &str, voice: &str, speed: f32) -> Result<Vec<f32>, String> {
        let phonemes = phonemes.split_whitespace().collect::<Vec<_>>().join(" ");
        if phonemes.chars().count() > MAX_PHONEMES {
            return Err(format!(
                "{} phonemes, more than {MAX_PHONEMES}: split the line",
                phonemes.chars().count()
            ));
        }
        let tokens: Vec<i64> = phonemes
            .chars()
            .filter_map(|c| self.vocab.get(&c).copied())
            .collect();
        if tokens.is_empty() {
            return Err(format!(
                "no phonemes of {phonemes:?} are in the model vocabulary"
            ));
        }
        let style = self
            .styles
            .get(voice)
            .ok_or_else(|| format!("no voice {voice}"))?;
        let rows = style.len() / 256;
        // kokoro-onnx's _style_for: n phonemes use row n - 1.
        let row = tokens.len().min(rows) - 1;
        let style = style[row * 256..(row + 1) * 256].to_vec();
        let mut ids = vec![0i64];
        ids.extend(&tokens);
        ids.push(0);
        let n = ids.len();
        let ids = Tensor::from_array(([1usize, n], ids)).map_err(|e| e.to_string())?;
        let style = Tensor::from_array(([1usize, 256], style)).map_err(|e| e.to_string())?;
        let outputs = if self.speed_int {
            let speed = Tensor::from_array(([1usize], vec![speed.round().max(1.0) as i32]))
                .map_err(|e| e.to_string())?;
            self.session.run(
                ort::inputs![self.ids_name.as_str() => ids, "style" => style, "speed" => speed],
            )
        } else {
            let speed = Tensor::from_array(([1usize], vec![speed])).map_err(|e| e.to_string())?;
            self.session.run(
                ort::inputs![self.ids_name.as_str() => ids, "style" => style, "speed" => speed],
            )
        }
        .map_err(|e| e.to_string())?;
        let (_, audio) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        Ok(librosa_trim(audio).to_vec())
    }
}

/// voices-v1.0.bin: a NumPy .npz of `<voice>.npy` float32 arrays (510, 1, 256).
fn read_npz(path: &Path) -> Result<HashMap<String, Vec<f32>>, String> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = HashMap::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = f.name().trim_end_matches(".npy").to_string();
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if !buf.starts_with(b"\x93NUMPY") {
            return Err(format!("{name}: not a .npy array"));
        }
        let (hlen, start) = if buf[6] == 1 {
            (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
        } else {
            (
                u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize,
                12,
            )
        };
        let header = String::from_utf8_lossy(&buf[start..start + hlen]);
        if !header.contains("'<f4'") || header.contains("'fortran_order': True") {
            return Err(format!(
                "{name}: expected a C-order float32 array, got {header}"
            ));
        }
        let data = &buf[start + hlen..];
        let v = data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        out.insert(name, v);
    }
    Ok(out)
}

/// kokoro-onnx's trim (librosa.effects.trim, top_db 60 below the loudest
/// 2048-sample RMS frame, hop 512, centred frames).
fn librosa_trim(y: &[f32]) -> &[f32] {
    const FRAME: usize = 2048;
    const HOP: usize = 512;
    let n = y.len();
    let padded = n + FRAME;
    if padded < FRAME {
        return y;
    }
    let frames = 1 + (padded - FRAME) / HOP;
    let at = |i: isize| -> f32 {
        if i < 0 || i as usize >= n {
            0.0
        } else {
            y[i as usize]
        }
    };
    let power: Vec<f32> = (0..frames)
        .map(|f| {
            let s = (f * HOP) as isize - (FRAME / 2) as isize;
            let sum: f32 = (0..FRAME as isize).map(|k| at(s + k) * at(s + k)).sum();
            sum / FRAME as f32
        })
        .collect();
    let peak = power.iter().cloned().fold(0.0f32, f32::max);
    let db =
        |p: f32| 10.0 * (p.max(1e-10) as f64).log10() - 10.0 * (peak.max(1e-10) as f64).log10();
    let loud: Vec<usize> = (0..frames).filter(|&f| db(power[f]) > -60.0).collect();
    match (loud.first(), loud.last()) {
        (Some(&a), Some(&b)) => {
            let start = (a * HOP).min(n);
            let end = ((b + 1) * HOP).min(n);
            &y[start..end]
        }
        _ => &y[0..0],
    }
}

/// Trims silence, a soft fade at each end, peak at -1 dBFS.
fn finish(samples: &[f32]) -> Vec<f32> {
    let rate = SAMPLE_RATE as f32;
    let mut a: Vec<f32> = samples.to_vec();
    let first = a.iter().position(|s| s.abs() > 0.01);
    let last = a.iter().rposition(|s| s.abs() > 0.01);
    if let (Some(f), Some(l)) = (first, last) {
        let from = f.saturating_sub((0.02 * rate) as usize);
        let to = (l + (0.08 * rate) as usize).min(a.len());
        a = a[from..to].to_vec();
    }
    let n = (a.len() / 4).min((0.012 * rate) as usize);
    let len = a.len();
    if n > 0 {
        // np.linspace(0, 1, n): n points from 0 to 1 inclusive.
        let step = if n > 1 { 1.0 / (n - 1) as f32 } else { 0.0 };
        for i in 0..n {
            let up = i as f32 * step;
            a[i] *= up;
            a[len - n + i] *= 1.0 - up;
        }
    }
    let peak = a.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if peak > 0.0 {
        for s in &mut a {
            *s *= 0.89 / peak;
        }
    }
    a
}

fn encode_ogg(samples: &[f32]) -> Result<Vec<u8>, String> {
    let mut enc = vorbis_enc::EncoderBuilder::new(
        NonZeroU32::new(SAMPLE_RATE).unwrap(),
        NonZeroU8::new(1).unwrap(),
        Vec::new(),
    )
    // A fixed serial: the same line always makes the same file.
    .stream_serial(0x5341_5900)
    .bitrate_management_strategy(vorbis_enc::BitrateManagementStrategy::QualityVbr {
        target_quality: VORBIS_QUALITY,
    })
    .build()
    .map_err(|e| e.to_string())?;
    for block in samples.chunks(4096) {
        enc.encode_audio_block([block]).map_err(|e| e.to_string())?;
    }
    enc.finish().map_err(|e| e.to_string())
}

fn decode_ogg(path: &Path) -> Result<(Vec<f32>, u32, i32), String> {
    let f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = lewton::inside_ogg::OggStreamReader::new(f).map_err(|e| e.to_string())?;
    let rate = r.ident_hdr.audio_sample_rate;
    let nominal = r.ident_hdr.bitrate_nominal;
    let mut out = Vec::new();
    while let Some(p) = r.read_dec_packet_itl().map_err(|e| e.to_string())? {
        out.extend(p.iter().map(|&s| s as f32 / 32768.0));
    }
    // lewton trims the end to the granule position only from the second
    // audio page on; a clip on one page comes out padded to a block end.
    if let Some(end) = r.get_last_absgp() {
        out.truncate(end as usize);
    }
    Ok((out, rate, nominal))
}

/// The best normalised cross-correlation of `a` and `b` within +-`lag` samples.
fn correlation(a: &[f32], b: &[f32], lag: isize) -> (f64, isize) {
    let mut best = (f64::MIN, 0);
    for d in -lag..=lag {
        let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
        for (i, &x) in a.iter().enumerate() {
            let j = i as isize + d;
            if j < 0 || j as usize >= b.len() {
                continue;
            }
            let y = b[j as usize] as f64;
            ab += x as f64 * y;
            aa += (x as f64).powi(2);
            bb += y * y;
        }
        let c = ab / (aa.sqrt() * bb.sqrt()).max(1e-12);
        if c > best.0 {
            best = (c, d);
        }
    }
    best
}

fn run() -> Result<(), String> {
    let a = args()?;
    let place = |name: &str| {
        if a.flat {
            name.replace('/', "-")
        } else {
            name.to_string()
        }
    };
    let folder = if a.flat {
        a.assets.clone()
    } else {
        a.assets.join("say")
    };
    let lines = read_lines(&a.lines)?;

    if a.check {
        let mut missing = 0;
        for (voice, text) in &lines {
            let name = place(&clip_name(text, *voice));
            if !a.assets.join(&name).exists() {
                println!(
                    "missing {name}  {}{text}",
                    if *voice == 1 { "bright|" } else { "" }
                );
                missing += 1;
            }
        }
        println!("prerender: {} lines, {missing} without a clip", lines.len());
        return Ok(());
    }

    let g2p = G2P::new(Language::EnglishUS);
    let ort_dir = a.ort.clone().unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/onnxruntime-dml")
    });
    let mut tts = Kokoro::load(&a.model, &ort_dir)?;
    let render =
        |tts: &mut Kokoro, voice: usize, text: &str| -> Result<(String, Vec<f32>), String> {
            let (phonemes, tokens) = g2p
                .g2p(&speakable(text))
                .map_err(|e| format!("{text:?}: {e}"))?;
            let unknown: Vec<&str> = tokens
                .iter()
                .filter(|t| t.phonemes.is_none() && t.text.chars().any(char::is_alphanumeric))
                .map(|t| t.text.as_str())
                .collect();
            if !unknown.is_empty() || phonemes.contains('\u{2753}') {
                return Err(format!(
                    "misaki doesn't know {unknown:?} in {text:?}: respell it"
                ));
            }
            let (style, speed) = VOICES[voice];
            let audio = tts
                .speak(&phonemes, style, speed)
                .map_err(|e| format!("{text:?}: {e}"))?;
            Ok((phonemes, finish(&audio)))
        };

    if a.compare {
        println!(
            "clip | committed s | rust s | correlation (lag) | nominal kbps committed/rust | phonemes"
        );
        for (voice, text) in &lines {
            let name = place(&clip_name(text, *voice));
            let path = a.assets.join(&name);
            if !path.exists() {
                continue;
            }
            let (old, rate, nominal) = decode_ogg(&path)?;
            let (phonemes, new) = render(&mut tts, *voice, text)?;
            let ours = encode_ogg(&new)?;
            let tmp = std::env::temp_dir().join("prerender-compare.ogg");
            fs::write(&tmp, &ours).map_err(|e| e.to_string())?;
            let (new_dec, _, new_nominal) = decode_ogg(&tmp)?;
            let (c, lag) = correlation(&old, &new_dec, 240);
            println!(
                "{text} | {:.3} | {:.3} | {c:.4} ({lag}) | {}/{} | {phonemes}",
                old.len() as f32 / rate as f32,
                new_dec.len() as f32 / SAMPLE_RATE as f32,
                nominal / 1000,
                new_nominal / 1000,
            );
        }
        return Ok(());
    }

    fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut wanted = BTreeSet::new();
    let mut made = 0;
    for (voice, text) in &lines {
        let name = place(&clip_name(text, *voice));
        wanted.insert(name.clone());
        let path = a.assets.join(&name);
        if path.exists() {
            continue;
        }
        let (phonemes, audio) = render(&mut tts, *voice, text)?;
        fs::write(&path, encode_ogg(&audio)?).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("{name}  {text}  /{phonemes}/");
        made += 1;
    }
    let mut gone = 0;
    for e in fs::read_dir(&folder).map_err(|e| e.to_string())? {
        let f = e
            .map_err(|e| e.to_string())?
            .file_name()
            .to_string_lossy()
            .to_string();
        if a.flat && !(f.starts_with("say-") && f.ends_with(".ogg")) {
            continue;
        }
        if !wanted.contains(&place(&format!("say/{f}"))) && !wanted.contains(&f) {
            fs::remove_file(folder.join(&f)).map_err(|e| e.to_string())?;
            gone += 1;
        }
    }
    let total: u64 = wanted
        .iter()
        .filter_map(|n| fs::metadata(a.assets.join(n)).ok())
        .map(|m| m.len())
        .sum();
    println!(
        "prerender: {} clips ({made} new, {gone} removed), {:.2} MB",
        wanted.len(),
        total as f64 / 1e6
    );
    Ok(())
}
