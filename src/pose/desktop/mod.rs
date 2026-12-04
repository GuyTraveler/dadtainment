//! Laptop play without any other program: the engine reads the webcam
//! (camera.rs, Media Foundation) and finds the players on the GPU
//! (infer.rs, ONNX Runtime + DirectML, else the CPU), the same engines and
//! decoding as the phones' pipeline (rustpipe/): BlazePose for one player,
//! MoveNet MultiPose for several. Started by `DAD_CAMERA` (dev.rs);
//! tools/play_laptop.cmd sets it up.
//!
//! Two threads: the camera's, which only reads frames into a one-frame
//! slot (a newer frame replaces one not yet taken), and inference, which
//! takes the newest, converts it to RGBA, runs the engine and hands the
//! poses to the tracker (`submit_frame`), so poses lag the camera by one
//! frame's work at most, never a queue.
//!
//! Environment:
//! - `DAD_CAMERA=<index|name>`: the camera, by Media Foundation's index
//!   (`DAD_CAMERA=list` logs them) or part of its name (`C920`).
//! - `DAD_POSE_DEVICE=gpu|cpu`: where the models run (default gpu; the CPU
//!   when DirectML is unavailable).
//! - `DAD_POSE_ENGINE=auto|blazepose|movenet`: auto as on the phones.
//! - `DAD_POSES=<1..4>`: a fixed pose count instead of the game's.
//! - `DAD_CAMERA_KEEP_FPS=1`: the camera keeps 30 fps in dim light (a
//!   darker picture) rather than exposing longer (a C920 under lamps drops
//!   to 15 fps); off by default, put back when the camera closes.
//! - `DAD_CAMERA_SNAPSHOT=<file.jpg>`: saves one converted frame.
//! - `DAD_POSE_RECORD=<poses.csv>`: every frame's raw poses, before the
//!   tracker, in the phone recordings' format (`timestamp_ms,pose_count,
//!   x,y,visibility,...`), for the tracker's phantom replay test
//!   (pose/mod.rs `phantom_replay`). Personal data: keep it on the machine.
//! - `DAD_POSE_MODELS=<dir>`, `DAD_ORT_DIR=<dir>`: where the models and
//!   onnxruntime.dll + DirectML.dll are (default: next to the engine, then
//!   tools/pose_onnx and target/onnxruntime-dml under the current folder).

mod camera;
mod infer;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::looks::LOOK_FLOATS;
use super::sampler::LookSampler;
use super::{
    DEBUG_VIEW, MAX_PLAYERS, PoseFrame, PoseSourceKind, PreviewFrame, WANTED_POSES, submit_frame,
    submit_preview,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const FPS: f32 = 30.0;
const STATS_EVERY: Duration = Duration::from_secs(2);
const LOG_EVERY: Duration = Duration::from_secs(10);
const LOOK_EVERY: Duration = Duration::from_millis(500);
const PREVIEW_WIDTH: usize = 480;

/// The latest stats summary (`stats_line`).
static STATS: Mutex<Option<String>> = Mutex::new(None);
/// Stops the pipeline and frees the camera (tests; the game keeps it).
static STOP: AtomicBool = AtomicBool::new(false);

/// "cam 30.0 fps | pose 30.0/s gpu 4.1 ms | delay ..." for DAD_STATS
/// (dev.rs), while the desktop camera runs.
pub fn stats_line() -> Option<String> {
    STATS.lock().ok()?.clone()
}

fn search_dirs(var: &str, sub: &str) -> Vec<PathBuf> {
    if let Ok(d) = std::env::var(var) {
        return vec![PathBuf::from(d)];
    }
    let mut dirs = Vec::new();
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
    {
        dirs.push(exe_dir);
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join(sub));
    }
    dirs
}

/// Starts the camera and pose inference when `DAD_CAMERA` is set. Returns
/// at once: models load and the camera opens on the inference thread.
pub fn start_from_env() {
    let Ok(which) = std::env::var("DAD_CAMERA") else {
        return;
    };
    if which == "list" {
        match camera::list() {
            Ok(names) => {
                for (i, name) in names.iter().enumerate() {
                    bevy::log::info!("desktop camera {i}: {name}");
                }
            }
            Err(e) => bevy::log::warn!("desktop camera: {e}"),
        }
        return;
    }
    let device = std::env::var("DAD_POSE_DEVICE").unwrap_or_else(|_| "gpu".into());
    let choice = std::env::var("DAD_POSE_ENGINE").unwrap_or_else(|_| "auto".into());
    let fixed_poses = std::env::var("DAD_POSES")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .map(|n| n.clamp(1, MAX_PLAYERS));
    let spawned = std::thread::Builder::new()
        .name("desktop pose".into())
        .spawn(move || {
            if let Err(e) = run(&which, &device, &choice, fixed_poses) {
                bevy::log::error!("desktop pose: {e}");
                if let Ok(mut s) = STATS.lock() {
                    *s = Some(format!("camera off: {e}"));
                }
            }
        });
    if let Err(e) = spawned {
        bevy::log::error!("desktop pose: no thread: {e}");
    }
}

fn run(which: &str, device: &str, choice: &str, fixed_poses: Option<usize>) -> Result<(), String> {
    let t0 = Instant::now();
    let ort_dir = infer::find_dir(
        &search_dirs("DAD_ORT_DIR", "target/onnxruntime-dml"),
        "onnxruntime.dll",
    )
    .ok_or("no onnxruntime.dll (run tools/fetch_onnxruntime.ps1, or set DAD_ORT_DIR)")?;
    let model_dir = infer::find_dir(
        &search_dirs("DAD_POSE_MODELS", "tools/pose_onnx"),
        infer::LANDMARKS,
    )
    .ok_or("no pose models (tools/npu/README.md, \"Laptop models\"; or set DAD_POSE_MODELS)")?;
    let mut engine = infer::Auto::load(&ort_dir, &model_dir, device, choice)?;
    let device_name = match engine.device {
        infer::Device::Gpu => "gpu",
        infer::Device::Cpu => "cpu",
    };
    bevy::log::info!(
        "desktop pose: engines on the {device_name} in {} ms (BlazePose {}, MoveNet {}; models {}, runtime {})",
        t0.elapsed().as_millis(),
        engine.blaze.is_some(),
        engine.movenet.is_some(),
        model_dir.display(),
        ort_dir.display()
    );
    let latest = Arc::new(camera::Latest::default());
    let opened = camera::start(
        which,
        WIDTH,
        HEIGHT,
        FPS,
        std::env::var("DAD_CAMERA_KEEP_FPS").is_ok_and(|v| v != "0"),
        latest.clone(),
    )?;
    bevy::log::info!("desktop camera: {opened}");
    if let Ok(mut s) = STATS.lock() {
        *s = Some(format!("camera {opened}; engines on the {device_name}"));
    }

    let mut rgba = Vec::new();
    let mut looks = LookSampler::default();
    let mut last_look = Instant::now() - LOOK_EVERY;
    let mut stats = Stats::new(&latest);
    let mut warmed = false;
    let mut record = std::env::var("DAD_POSE_RECORD")
        .ok()
        .and_then(|p| std::fs::File::create(p).ok());
    let started = Instant::now();
    loop {
        if STOP.load(Ordering::Relaxed) {
            // The camera thread lets the device go.
            latest.stop.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let Some(frame) = latest.take(Duration::from_secs(1)) else {
            stats.report(&latest, &mut engine, device_name);
            continue;
        };
        let t_take = Instant::now();
        if !camera::to_rgba(&frame, &mut rgba) {
            continue;
        }
        let (w, h) = (frame.width, frame.height);
        let t_rgba = Instant::now();
        let wanted = fixed_poses.unwrap_or_else(|| {
            (WANTED_POSES.load(Ordering::Relaxed) as usize).clamp(1, MAX_PLAYERS)
        });
        let Some(poses) = engine.process(&rgba, w, h, wanted) else {
            continue;
        };
        let t_poses = Instant::now();
        let count = poses.len().min(MAX_PLAYERS);
        let flat: Vec<f32> = poses.iter().take(count).flatten().copied().collect();
        if let Some(file) = record.as_mut() {
            use std::io::Write;
            let mut line = format!("{},{count}", started.elapsed().as_millis());
            for v in &flat {
                line.push_str(&format!(",{v:.4}"));
            }
            let _ = writeln!(file, "{line}");
        }
        // The webcam sees the room un-mirrored; players see a mirror.
        let mut out = PoseFrame::from_flat(&flat, count, true, PoseSourceKind::Camera);
        if count > 0 && last_look.elapsed() >= LOOK_EVERY {
            last_look = Instant::now();
            let samples = looks.sample(&rgba, w, h, 0, &flat, count);
            for (pose, sample) in out.poses.iter_mut().zip(samples.chunks_exact(LOOK_FLOATS)) {
                if sample[LOOK_FLOATS - 1] > 0.0 {
                    let mut s = [0.0; LOOK_FLOATS];
                    s.copy_from_slice(sample);
                    pose.look = Some(s);
                }
            }
        }
        submit_frame(out);
        let t_done = Instant::now();
        if DEBUG_VIEW.load(Ordering::Relaxed) && frame.index % 2 == 0 {
            send_preview(&rgba, w, h);
        }
        // The first frames include the GPU's warm-up: not counted.
        if !warmed {
            warmed = frame.index >= 30;
            // DAD_CAMERA_SNAPSHOT=<file.jpg>: the frame inference saw, once
            // (checking the camera's picture and colours).
            if warmed {
                if let Ok(path) = std::env::var("DAD_CAMERA_SNAPSHOT") {
                    let saved = jpeg_encoder::Encoder::new_file(&path, 90)
                        .map_err(|e| e.to_string())
                        .and_then(|enc| {
                            enc.encode(&rgba, w as u16, h as u16, jpeg_encoder::ColorType::Rgba)
                                .map_err(|e| e.to_string())
                        });
                    bevy::log::info!("desktop camera: snapshot {path}: {saved:?}");
                }
            }
            stats = Stats::new(&latest);
            let _ = engine.take_stats();
            continue;
        }
        stats.add(&frame, t_take, t_rgba, t_poses, t_done, count);
        stats.report(&latest, &mut engine, device_name);
    }
}

/// Timing since the last report.
struct Stats {
    since: Instant,
    last_log: Instant,
    frames_at: (u32, u32),
    results: u32,
    poses: u32,
    convert_ms: f64,
    infer_ms: Vec<f32>,
    wait_ms: f64,
    arrival_to_pose_ms: Vec<f32>,
    capture_to_pose_ms: Vec<f32>,
}

impl Stats {
    fn new(latest: &camera::Latest) -> Stats {
        Stats {
            since: Instant::now(),
            last_log: Instant::now(),
            frames_at: (
                latest.frames.load(Ordering::Relaxed),
                latest.dropped.load(Ordering::Relaxed),
            ),
            results: 0,
            poses: 0,
            convert_ms: 0.0,
            infer_ms: Vec::new(),
            wait_ms: 0.0,
            arrival_to_pose_ms: Vec::new(),
            capture_to_pose_ms: Vec::new(),
        }
    }

    fn add(
        &mut self,
        f: &camera::RawFrame,
        take: Instant,
        rgba: Instant,
        poses: Instant,
        done: Instant,
        count: usize,
    ) {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        self.results += 1;
        self.poses += count as u32;
        self.wait_ms += ms(take - f.arrived);
        self.convert_ms += ms(rgba - take);
        self.infer_ms.push(ms(poses - rgba) as f32);
        let a = ms(done - f.arrived) as f32;
        self.arrival_to_pose_ms.push(a);
        if let Some(c) = f.capture_to_arrival {
            self.capture_to_pose_ms.push(a + ms(c) as f32);
        }
    }

    fn report(&mut self, latest: &camera::Latest, engine: &mut infer::Auto, device: &str) {
        let span = self.since.elapsed();
        if span < STATS_EVERY {
            return;
        }
        let secs = span.as_secs_f64();
        let (frames, dropped) = (
            latest.frames.load(Ordering::Relaxed),
            latest.dropped.load(Ordering::Relaxed),
        );
        let (f0, d0) = self.frames_at;
        let cam_fps = frames.wrapping_sub(f0) as f64 / secs;
        let skipped = dropped.wrapping_sub(d0);
        let n = self.results.max(1) as f64;
        let median = |v: &mut Vec<f32>| {
            v.sort_by(f32::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let p95 = |v: &[f32]| {
            v.get((v.len() as f32 * 0.95) as usize)
                .or(v.last())
                .copied()
                .unwrap_or(0.0)
        };
        let infer = median(&mut self.infer_ms);
        let infer95 = p95(&self.infer_ms);
        let arrival = median(&mut self.arrival_to_pose_ms);
        let capture = median(&mut self.capture_to_pose_ms);
        let capture = if self.capture_to_pose_ms.is_empty() {
            "n/a".to_string()
        } else {
            format!("{capture:.0} ms")
        };
        let line = format!(
            "cam {cam_fps:.1} fps ({skipped} skipped) | pose {:.1}/s {:.2} people | {device} infer p50 {infer:.1} p95 {infer95:.1} ms, rgba {:.1} ms, wait {:.1} ms | delay arrival->pose {arrival:.0} ms, capture->pose {capture} | {}",
            self.results as f64 / secs,
            self.poses as f64 / n,
            self.convert_ms / n,
            self.wait_ms / n,
            engine.take_stats(),
        );
        if let Ok(mut s) = STATS.lock() {
            *s = Some(line.clone());
        }
        let log = self.last_log.elapsed() >= LOG_EVERY;
        if log {
            bevy::log::info!("desktop pose: {line}");
        }
        let last_log = if log { Instant::now() } else { self.last_log };
        *self = Stats::new(latest);
        self.last_log = last_log;
    }
}

/// Debug view: a small un-mirrored copy (the view mirrors it).
fn send_preview(rgba: &[u8], w: usize, h: usize) {
    let scale = PREVIEW_WIDTH as f32 / w.max(h) as f32;
    let (pw, ph) = (
        ((w as f32) * scale).round() as usize,
        ((h as f32) * scale).round() as usize,
    );
    let mut out = vec![0u8; pw * ph * 4];
    for y in 0..ph {
        let sy = (((y as f32 + 0.5) / scale) as usize).min(h - 1);
        for x in 0..pw {
            let sx = (((x as f32 + 0.5) / scale) as usize).min(w - 1);
            out[(y * pw + x) * 4..][..4].copy_from_slice(&rgba[(sy * w + sx) * 4..][..4]);
        }
    }
    submit_preview(PreviewFrame {
        width: pw as u32,
        height: ph as u32,
        rgba: out,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dirs() -> Option<(PathBuf, PathBuf)> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let ort = infer::find_dir(
            &[std::env::var("DAD_ORT_DIR")
                .map(PathBuf::from)
                .unwrap_or(root.join("target/onnxruntime-dml"))],
            "onnxruntime.dll",
        )?;
        let models = infer::find_dir(
            &[std::env::var("DAD_POSE_MODELS")
                .map(PathBuf::from)
                .unwrap_or(root.join("tools/pose_onnx"))],
            infer::LANDMARKS,
        )?;
        Some((ort, models))
    }

    /// The laptop engines over a recording (the app's record mode), as
    /// results for `pose-eval score` (tools/pose-eval): `DAD_RECORDING=<dir>
    /// DAD_RESULTS=<out.csv> [DAD_POSE_DEVICE=cpu] [DAD_POSE_ENGINE=movenet]
    /// [DAD_POSES=n] cargo test --release --lib desktop::tests::replay --
    /// --ignored --nocapture`
    #[test]
    #[ignore]
    fn replay() {
        let (Ok(rec), Some((ort, models))) = (std::env::var("DAD_RECORDING"), dirs()) else {
            eprintln!("DAD_RECORDING, onnxruntime.dll or the models missing: skipped");
            return;
        };
        let rec = PathBuf::from(rec);
        let device = std::env::var("DAD_POSE_DEVICE").unwrap_or_else(|_| "gpu".into());
        let choice = std::env::var("DAD_POSE_ENGINE").unwrap_or_else(|_| "auto".into());
        let poses_wanted = std::env::var("DAD_POSES")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(1usize);
        let mut engine = infer::Auto::load(&ort, &models, &device, &choice).unwrap();
        let csv = std::fs::read_to_string(rec.join("frames.csv")).unwrap();
        let mut out = String::new();
        let (mut frames, mut infer_ms) = (0usize, Vec::new());
        for line in csv.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            let (index, rotation): (u32, u32) = (f[0].parse().unwrap(), f[2].parse().unwrap());
            let bytes = std::fs::read(rec.join(format!("frame_{index:05}.jpg"))).unwrap();
            let mut img = super::super::replay::decode_jpeg(&bytes).unwrap();
            if rotation == 180 {
                let px: &mut [[u8; 4]] = img.rgba.as_chunks_mut::<4>().0;
                px.reverse();
            }
            let t = Instant::now();
            let poses = engine
                .process(&img.rgba, img.width, img.height, poses_wanted)
                .unwrap_or_default();
            infer_ms.push(t.elapsed().as_secs_f32() * 1e3);
            out.push_str(&format!("{index},{}", poses.len()));
            for v in poses.iter().flatten() {
                out.push_str(&format!(",{v:.5}"));
            }
            out.push('\n');
            frames += 1;
        }
        infer_ms[..frames.min(30)]
            .iter_mut()
            .for_each(|v| *v = f32::NAN);
        let mut ms: Vec<f32> = infer_ms.into_iter().filter(|v| v.is_finite()).collect();
        ms.sort_by(f32::total_cmp);
        let stages = engine.take_stats();
        eprintln!(
            "{frames} frames on the {:?}: process p50 {:.2} p95 {:.2} ms | {stages}",
            engine.device,
            ms[ms.len() / 2],
            ms[ms.len() * 95 / 100]
        );
        if let Ok(path) = std::env::var("DAD_RESULTS") {
            std::fs::write(path, out).unwrap();
        }
    }

    /// The live camera for `DAD_SECONDS` (default 20) without the game:
    /// `DAD_CAMERA=C920 cargo test --release --lib desktop::tests::live --
    /// --ignored --nocapture` prints the stats line every 2 s.
    #[test]
    #[ignore]
    fn live() {
        let (Ok(which), Some((ort, models))) = (std::env::var("DAD_CAMERA"), dirs()) else {
            eprintln!("DAD_CAMERA, onnxruntime.dll or the models missing: skipped");
            return;
        };
        unsafe {
            std::env::set_var("DAD_ORT_DIR", &ort);
            std::env::set_var("DAD_POSE_MODELS", &models);
        }
        let secs = std::env::var("DAD_SECONDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20u64);
        let device = std::env::var("DAD_POSE_DEVICE").unwrap_or_else(|_| "gpu".into());
        let fixed = std::env::var("DAD_POSES").ok().and_then(|n| n.parse().ok());
        std::thread::spawn(move || {
            if let Err(e) = run(&which, &device, "auto", fixed) {
                eprintln!("desktop pose: {e}");
            }
        });
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(secs) {
            std::thread::sleep(STATS_EVERY);
            eprintln!(
                "{:5.1}s {}",
                start.elapsed().as_secs_f32(),
                stats_line().unwrap_or_default()
            );
        }
        STOP.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(500));
    }
}
