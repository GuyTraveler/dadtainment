//! Person segmentation for the players' camera cut-outs in 3D games
//! (scene3d PLAYER_CARD), on the phone. NEEDS THE PHONE TEST: written and
//! built on the desktop, not yet run on a device.
//!
//! - Model: MediaPipe selfie segmenter (Apache-2.0), Qualcomm AI Hub's
//!   w8a16 ONNX export (256 x 256, uint16 I/O; app/src/qnn/assets:
//!   mediapipe_selfie.onnx + its external weights mediapipe_selfie.data),
//!   on ONNX Runtime with the QNN NPU (CPU if the NPU refuses it).
//! - Only while a game shows cards (`WANTED`), at most `HZ` times a second,
//!   on its own thread: the camera thread only copies a frame and the pose
//!   boxes when the segmenter is idle, so the pose pipeline never waits.
//! - Per player: a square crop around their pose box, the matte smoothed
//!   over time (an exponential filter against flicker: "visual stability
//!   first"), and a fixed-size, mirrored cut-out (colour + matte) with a
//!   "bulge" height map for the card's relight.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};

use ort::ep::{ArbitrarilyConfigurableExecutionProvider, QNN};
use ort::memory::Allocator;
use ort::session::Session;
use ort::value::Tensor;

use super::engine::{environment, err};

/// Cards are on in the running game (scene3d sets it).
pub static WANTED: AtomicBool = AtomicBool::new(false);
/// Matte updates a second.
const HZ: u64 = 8;
const N: usize = 256;
/// The cut-out handed to the cards (1:2, the shape of a standing person).
pub const CUT_W: usize = 160;
pub const CUT_H: usize = 320;
/// How much of the new matte a frame takes (the rest is the last one).
const BLEND: f32 = 0.55;

/// One player's cut-out.
#[derive(Clone)]
pub struct Cut {
    /// Where the player stands across the (mirrored) view, 0..1.
    pub x: f32,
    pub rgba: Vec<u8>,
    pub height: Vec<u8>,
    pub mean: [f32; 3],
    pub serial: u64,
}

struct Job {
    rgba: Vec<u8>,
    w: usize,
    h: usize,
    flip: bool,
    /// Pose boxes (upright, normalized): x0, y0, x1, y1.
    boxes: Vec<[f32; 4]>,
}

static JOB: Mutex<Option<Job>> = Mutex::new(None);
static READY: Condvar = Condvar::new();
static CUTS: Mutex<Vec<Cut>> = Mutex::new(Vec::new());
static SERIAL: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);
static STARTED: AtomicBool = AtomicBool::new(false);

/// The newest cut-outs (each with a serial that changes when it updates).
pub fn latest() -> Vec<Cut> {
    CUTS.lock().map(|c| c.clone()).unwrap_or_default()
}

/// From the camera thread: hands the segmenter a frame if it's wanted,
/// due and idle. `poses`: the flat pose format (33 x [x, y, visibility]).
pub fn offer(
    rgba: &[u8],
    w: usize,
    h: usize,
    rotation: u32,
    poses: &[f32],
    count: usize,
    now_ns: i64,
) {
    if !WANTED.load(Ordering::Relaxed) || count == 0 {
        return;
    }
    // Off unless asked for (`--ez cutouts true`): on the S21 FE (2026-11-12)
    // the 3D games' cards started this second QNN session and the pose
    // engine stopped after its first frame (the game fell back to 4 fps).
    // Until it is made safe beside the pose engine, the cards stay empty.
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| crate::platform::host::bool_or("cutouts", false)) {
        return;
    }
    let now = now_ns.max(0) as u64;
    if now.saturating_sub(LAST.load(Ordering::Relaxed)) < 1_000_000_000 / HZ {
        return;
    }
    let Ok(mut job) = JOB.try_lock() else {
        return;
    };
    if job.is_some() {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    let mut boxes = Vec::new();
    for p in poses.chunks_exact(33 * 3).take(count) {
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for j in p.chunks_exact(3) {
            if j[2] >= 0.5 {
                x0 = x0.min(j[0]);
                x1 = x1.max(j[0]);
                y0 = y0.min(j[1]);
                y1 = y1.max(j[1]);
            }
        }
        if x1 > x0 && y1 > y0 {
            let (pw, ph) = (x1 - x0, y1 - y0);
            // Room for hair above the nose and feet below the ankles.
            boxes.push([
                x0 - pw * 0.15,
                y0 - ph * 0.18,
                x1 + pw * 0.15,
                y1 + ph * 0.06,
            ]);
        }
    }
    if boxes.is_empty() || rgba.len() < w * h * 4 {
        return;
    }
    *job = Some(Job {
        rgba: rgba[..w * h * 4].to_vec(),
        w,
        h,
        flip: rotation == 180,
        boxes,
    });
    drop(job);
    READY.notify_one();
    if !STARTED.swap(true, Ordering::SeqCst) {
        let _ = std::thread::Builder::new()
            .name("segment".into())
            .spawn(run);
    }
}

struct Model {
    session: Session,
    binding: ort::session::IoBinding,
    input: Tensor<u16>,
    output: Tensor<u16>,
    out_scale: f32,
}

/// The model's two files (graph + external weights) copied out of the APK
/// once: ONNX Runtime finds external weights beside the graph's path.
fn model_path() -> Result<std::path::PathBuf, String> {
    let dir = crate::pose::android::files_dir()
        .ok_or("no files dir")?
        .join("seg");
    std::fs::create_dir_all(&dir).map_err(err)?;
    for name in ["mediapipe_selfie.onnx", "mediapipe_selfie.data"] {
        let bytes = super::load_model(name)?;
        let path = dir.join(name);
        if std::fs::metadata(&path).map(|m| m.len()).ok() != Some(bytes.len() as u64) {
            std::fs::write(&path, &bytes).map_err(err)?;
        }
    }
    Ok(dir.join("mediapipe_selfie.onnx"))
}

fn load() -> Result<Model, String> {
    let env = environment()?;
    let path = model_path()?;
    let npu = (|| -> Result<Session, String> {
        let qnn = QNN::default()
            .with_arbitrary_config("backend_path", "libQnnHtp.so")
            .with_arbitrary_config("htp_performance_mode", "power_saver")
            .build()
            .error_on_failure();
        Session::builder(&env)
            .map_err(err)?
            .with_execution_providers([qnn])
            .map_err(err)?
            .with_intra_threads(1)
            .map_err(err)?
            .commit_from_file(&path)
            .map_err(err)
    })();
    let session = match npu {
        Ok(s) => s,
        Err(e) => {
            bevy::log::warn!("segment: NPU session failed ({e}); using the CPU");
            Session::builder(&env)
                .map_err(err)?
                .with_intra_threads(2)
                .map_err(err)?
                .commit_from_file(&path)
                .map_err(err)?
        }
    };
    let in_name = session
        .inputs()
        .first()
        .ok_or("no input")?
        .name()
        .to_string();
    let out_name = session
        .outputs()
        .first()
        .ok_or("no output")?
        .name()
        .to_string();
    let allocator = Allocator::default();
    let input = Tensor::<u16>::new(&allocator, [1usize, 3, N, N]).map_err(err)?;
    let mut output = Tensor::<u16>::new(&allocator, [1usize, 1, N, N]).map_err(err)?;
    let mut binding = session.create_binding().map_err(err)?;
    binding.bind_input(&in_name, &input).map_err(err)?;
    binding.bind_output(&out_name, &mut output).map_err(err)?;
    bevy::log::info!("segment: selfie segmenter ready ({in_name} -> {out_name})");
    // AI Hub's w8a16 export: output scale 1.5199e-5 (metadata.json).
    Ok(Model {
        session,
        binding,
        input,
        output,
        out_scale: 0.000_015_199_416,
    })
}

fn run() {
    let mut model = match load() {
        Ok(m) => m,
        Err(e) => {
            bevy::log::warn!("segment: no segmenter: {e}");
            return;
        }
    };
    // Smoothed mattes, by where the player stands.
    let mut mattes: Vec<(f32, Vec<f32>)> = Vec::new();
    loop {
        let job = {
            let Ok(mut guard) = JOB.lock() else {
                return;
            };
            while guard.is_none() {
                guard = match READY.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            guard.take()
        };
        let Some(job) = job else {
            continue;
        };
        let t0 = std::time::Instant::now();
        let mut cuts = Vec::new();
        let mut next = Vec::new();
        for b in &job.boxes {
            // A 1:2 box around the person, in pixels (upright frame).
            let (cx, cy) = (
                (b[0] + b[2]) * 0.5 * job.w as f32,
                (b[1] + b[3]) * 0.5 * job.h as f32,
            );
            let bh = ((b[3] - b[1]) * job.h as f32)
                .max((b[2] - b[0]) * job.w as f32 * 2.0)
                .max(16.0);
            let bw = bh * 0.5;
            // The model's square crop: the box's height.
            let side = bh;
            let pixel = |x: f32, y: f32| -> [f32; 3] {
                let (mut px, mut py) = (x.round() as i64, y.round() as i64);
                if job.flip {
                    px = job.w as i64 - 1 - px;
                    py = job.h as i64 - 1 - py;
                }
                if px < 0 || py < 0 || px >= job.w as i64 || py >= job.h as i64 {
                    return [0.0; 3];
                }
                let i = (py as usize * job.w + px as usize) * 4;
                [
                    job.rgba[i] as f32,
                    job.rgba[i + 1] as f32,
                    job.rgba[i + 2] as f32,
                ]
            };
            {
                let (_, dst) = model.input.extract_tensor_mut();
                for y in 0..N {
                    for x in 0..N {
                        let c = pixel(
                            cx - side * 0.5 + (x as f32 + 0.5) / N as f32 * side,
                            cy - side * 0.5 + (y as f32 + 0.5) / N as f32 * side,
                        );
                        for k in 0..3 {
                            dst[k * N * N + y * N + x] = (c[k] / 255.0 * 65535.0) as u16;
                        }
                    }
                }
            }
            if let Err(e) = model.session.run_binding(&model.binding) {
                bevy::log::warn!("segment: inference failed: {e}");
                break;
            }
            let raw = model.output.extract_tensor().1;
            let mut m: Vec<f32> = raw
                .iter()
                .map(|&v| (v as f32 * model.out_scale).clamp(0.0, 1.0))
                .collect();
            // Temporal smoothing against the same player's last matte.
            let x_norm = cx / job.w as f32;
            if let Some((_, prev)) = mattes.iter().find(|(x, _)| (x - x_norm).abs() < 0.08) {
                for (a, b) in m.iter_mut().zip(prev) {
                    *a = *a * BLEND + b * (1.0 - BLEND);
                }
            }
            next.push((x_norm, m.clone()));
            // The cut-out: mirrored (players see themselves as in a mirror).
            let mut rgba = vec![0u8; CUT_W * CUT_H * 4];
            let mut alpha = vec![0f32; CUT_W * CUT_H];
            let mut mean = [0.0f32; 3];
            let mut wsum = 0.0;
            for y in 0..CUT_H {
                for x in 0..CUT_W {
                    let fx = cx + bw * 0.5 - (x as f32 + 0.5) / CUT_W as f32 * bw;
                    let fy = cy - bh * 0.5 + (y as f32 + 0.5) / CUT_H as f32 * bh;
                    let mx = (((fx - (cx - side * 0.5)) / side * N as f32) as isize)
                        .clamp(0, N as isize - 1) as usize;
                    let my = (((fy - (cy - side * 0.5)) / side * N as f32) as isize)
                        .clamp(0, N as isize - 1) as usize;
                    let a = ((m[my * N + mx] - 0.3) / 0.5).clamp(0.0, 1.0);
                    let c = pixel(fx, fy);
                    let i = (y * CUT_W + x) * 4;
                    rgba[i..i + 4].copy_from_slice(&[
                        c[0] as u8,
                        c[1] as u8,
                        c[2] as u8,
                        (a * 255.0) as u8,
                    ]);
                    alpha[y * CUT_W + x] = a;
                    if a > 0.5 {
                        for k in 0..3 {
                            let s = c[k] / 255.0;
                            mean[k] += if s <= 0.04045 {
                                s / 12.92
                            } else {
                                ((s + 0.055) / 1.055).powf(2.4)
                            };
                        }
                        wsum += 1.0;
                    }
                }
            }
            cuts.push(Cut {
                x: 1.0 - x_norm,
                height: bulge(&alpha),
                rgba,
                mean: mean.map(|v| if wsum > 0.0 { v / wsum } else { 0.3 }),
                serial: SERIAL.fetch_add(1, Ordering::Relaxed) + 1,
            });
        }
        mattes = next;
        if let Ok(mut c) = CUTS.lock() {
            *c = cuts;
        }
        if job.boxes.len() > 0 && SERIAL.load(Ordering::Relaxed) % 64 < job.boxes.len() as u64 {
            bevy::log::info!(
                "segment: {} players in {:.1} ms",
                job.boxes.len(),
                t0.elapsed().as_secs_f32() * 1e3
            );
        }
    }
}

/// A "bulge" height map from the matte (blurred twice, square-rooted):
/// flat on the torso, falling off at the silhouette, as the card shader
/// expects (a cheap stand-in for a distance-transform map).
pub fn bulge(alpha: &[f32]) -> Vec<u8> {
    let blur = |src: &[f32], horizontal: bool| -> Vec<f32> {
        let r = 6isize;
        let mut out = vec![0f32; src.len()];
        for y in 0..CUT_H as isize {
            for x in 0..CUT_W as isize {
                let mut s = 0.0;
                for d in -r..=r {
                    let (xx, yy) = if horizontal {
                        ((x + d).clamp(0, CUT_W as isize - 1), y)
                    } else {
                        (x, (y + d).clamp(0, CUT_H as isize - 1))
                    };
                    s += src[yy as usize * CUT_W + xx as usize];
                }
                out[y as usize * CUT_W + x as usize] = s / (2 * r + 1) as f32;
            }
        }
        out
    };
    let mut b = alpha.to_vec();
    for _ in 0..2 {
        b = blur(&blur(&b, true), false);
    }
    let mut out = vec![0u8; CUT_W * CUT_H * 4];
    for (i, v) in b.iter().enumerate() {
        let h = (v * alpha[i]).max(0.0).sqrt();
        let g = (h * 255.0) as u8;
        out[i * 4..i * 4 + 4].copy_from_slice(&[g, g, g, 255]);
    }
    out
}
