//! The pose pipeline, all in Rust (the app has no Java; host.rs starts it):
//!
//! The NDK camera (camera.rs) delivers YUV frames; they become RGBA
//! (sampler.rs), the latency-priority exposure (exposure.rs, opt-in)
//! watches their brightness, and the engines find the players:
//!
//! - on a Qualcomm NPU (ONNX Runtime + QNN): BlazePose for one player
//!   (blaze.rs, pose/blazepose.rs), MoveNet for several (engine.rs,
//!   movenet.rs);
//! - elsewhere, MoveNet on LiteRT (litert.rs: Google Tensor's TPU through
//!   NNAPI, the GPU, the CPU; whichever is fastest and correct).
//!
//! The colour sampler reads their looks, and the poses go straight to the
//! tracker. Benchmarks: `--es replay <dir>` plays a recording instead of the
//! live image (the camera keeps running, so the cost stays what play costs)
//! and logs results per frame; `--ei record <s>` records; `--ez noinfer`
//! infers once and reuses it; `--ei hz` caps the inference rate; `--ei
//! poses` fixes the pose count.
//!
//! Logs the same lines as PoseTracker.java did (tags PoseTracker and
//! Latency), so the bench scripts read them as before.

mod blaze;
mod camera;
pub(crate) mod edgetpu;
pub(crate) mod engine;
mod hint;
// Person segmentation for 3D games' camera cut-outs (scene3d PLAYER_CARD).
pub(crate) mod segment;

/// The engine chosen on this phone, remembered across starts (in the app's
/// files) for the same system build, app version and model: a new system
/// update or app version chooses afresh.
mod engine_choice {
    fn path() -> Option<std::path::PathBuf> {
        crate::pose::android::files_dir().map(|d| d.join("engine_choice.txt"))
    }

    fn key(model: &[u8]) -> String {
        format!(
            "{} | {} | {}",
            crate::platform::device::build_fingerprint(),
            env!("CARGO_PKG_VERSION"),
            model.len()
        )
    }

    pub fn load(model: &[u8]) -> Option<String> {
        let text = std::fs::read_to_string(path()?).ok()?;
        let (key, accelerator) = text.trim().rsplit_once('\n')?;
        (key == self::key(model) && !accelerator.is_empty()).then(|| accelerator.to_string())
    }

    pub fn save(model: &[u8], accelerator: &str) {
        if let (Some(path), false) = (path(), accelerator.is_empty()) {
            let _ = std::fs::write(path, format!("{}\n{accelerator}\n", key(model)));
        }
    }

    pub fn forget() {
        if let Some(path) = path() {
            let _ = std::fs::remove_file(path);
        }
    }
}
pub(crate) mod litert;
pub(crate) mod litert_npu;

use std::ffi::CString;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

use blaze::BlazeEngine;
use camera::{Camera, Config, Frame};
use engine::{Engine, Options};

use super::aim;
use super::looks::LOOK_FLOATS;
use super::movenet::POSE_FLOATS;
use super::replay::{FrameRecorder, Image, ReplaySource, ResultLog};
use super::sampler::{LookSampler, mean_luma, yuv_to_rgba};
use super::{
    DEBUG_VIEW, PoseFrame, PoseSourceKind, PreviewFrame, WANTED_POSES, submit_frame, submit_preview,
};
use crate::platform::host;

/// The "auto" engine (AutoPoseEngine.java): BlazePose for one player (one
/// landmark pass, the best wrists), MoveNet MultiPose for several (one pass
/// for everyone, so the NPU cost stays flat). Either may be missing.
struct Auto {
    movenet: Option<Engine>,
    blaze: Option<BlazeEngine>,
    used_single: bool,
}

/// Which NPU engines a pipeline loads: "auto" (both), "movenet" or "npu".
#[derive(Clone, Debug)]
pub struct Models {
    pub choice: String,
    pub movenet: String,
    pub detector: String,
    pub landmarks: String,
}

impl Auto {
    fn load(models: &Models, options: &Options) -> Result<Auto, String> {
        let movenet = (models.choice != "npu")
            .then(|| load_model(&models.movenet).and_then(|m| Engine::new(&m, options)))
            .transpose()
            .map_err(|e| format!("MoveNet: {e}"))?;
        let blaze = (models.choice != "movenet")
            .then(|| -> Result<BlazeEngine, String> {
                BlazeEngine::new(
                    &load_model(&models.detector)?,
                    &load_model(&models.landmarks)?,
                    options,
                )
            })
            .transpose()
            .map_err(|e| format!("BlazePose: {e}"))?;
        if movenet.is_none() && blaze.is_none() {
            return Err("no engine".into());
        }
        Ok(Auto {
            movenet,
            blaze,
            used_single: false,
        })
    }

    fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        stride: usize,
        rotation: u32,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        match (&mut self.blaze, &mut self.movenet) {
            (Some(blaze), movenet) if max_poses <= 1 || movenet.is_none() => {
                if !self.used_single {
                    // Whoever BlazePose tracked is from before MoveNet took
                    // over: find the player afresh.
                    blaze.reset();
                    self.used_single = true;
                }
                blaze.process(rgba, w, h, stride, rotation, max_poses)
            }
            (_, Some(movenet)) => {
                self.used_single = false;
                movenet.process(rgba, w, h, stride, rotation, max_poses)
            }
            _ => None,
        }
    }

    fn take_stats(&mut self) -> String {
        let mut parts = Vec::new();
        if let Some(b) = &mut self.blaze {
            parts.push(b.take_stats());
        }
        if let Some(m) = &mut self.movenet {
            parts.push(m.take_stats());
        }
        parts.join(" | ")
    }
}

/// The engine family this phone runs.
enum PoseEngine {
    Npu(Auto),
    LiteRt(litert::LiteRtEngine),
    /// Google Tensor's TPU without NNAPI (edgetpu.rs).
    EdgeTpu(edgetpu::TpuEngine),
    /// Made on the camera's frame thread (`ready`): the GPU delegate's
    /// OpenGL backend works only on the thread that created it.
    LiteRtLater {
        model: Vec<u8>,
        accelerator: String,
    },
}

impl PoseEngine {
    /// The engine to run frames with, made on the calling thread.
    fn ready(self) -> Result<PoseEngine, String> {
        match self {
            PoseEngine::LiteRtLater { model, accelerator } => {
                // The choice made on an earlier start of this app on this
                // system build: choosing again (timing the CPU, NNAPI, the
                // GPU, the NPU) took ~10 s on the Pixel 9a, on the camera's
                // thread, so the camera stalled at every start.
                if accelerator.is_empty() {
                    if let Some(cached) = engine_choice::load(&model) {
                        match Self::chosen(&model, &cached) {
                            Ok(engine) => {
                                bevy::log::info!(
                                    "rustpipe: engine {cached} (as chosen before on this phone)"
                                );
                                return Ok(engine);
                            }
                            Err(e) => {
                                bevy::log::warn!(
                                    "rustpipe: the engine chosen before ({cached}) failed ({e}); choosing again"
                                );
                                engine_choice::forget();
                            }
                        }
                    }
                }
                let engine = Self::chosen(&model, &accelerator)?;
                // Not a choice made behind the lock screen (the app is
                // starved there: once it stored NNAPI instead of the NPU).
                if accelerator.is_empty() && !crate::platform::host::keyguard_locked() {
                    engine_choice::save(&model, engine.accelerator());
                }
                Ok(engine)
            }
            e => Ok(e),
        }
    }

    /// LiteRT's own choice (or `accelerator` when given), then the TPU
    /// without NNAPI if LiteRT has none (edgetpu.rs race).
    fn chosen(model: &[u8], accelerator: &str) -> Result<PoseEngine, String> {
        let lite = if accelerator == "edgetpu" {
            None
        } else {
            Some(litert::choose(model, accelerator)?)
        };
        Ok(match edgetpu::race(model, lite, accelerator)? {
            edgetpu::Choice::LiteRt(l) => PoseEngine::LiteRt(l),
            edgetpu::Choice::EdgeTpu(t) => PoseEngine::EdgeTpu(t),
        })
    }

    /// The accelerator name a later start can ask for again.
    fn accelerator(&self) -> &str {
        match self {
            PoseEngine::LiteRt(l) => &l.accelerator,
            PoseEngine::EdgeTpu(_) => "edgetpu",
            _ => "",
        }
    }

    fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        stride: usize,
        rotation: u32,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        match self {
            PoseEngine::Npu(a) => a.process(rgba, w, h, stride, rotation, max_poses),
            PoseEngine::LiteRt(l) => l.process(rgba, w, h, stride, rotation, max_poses),
            PoseEngine::EdgeTpu(t) => t.process(rgba, w, h, stride, rotation, max_poses),
            PoseEngine::LiteRtLater { .. } => None,
        }
    }

    fn take_stats(&mut self) -> String {
        match self {
            PoseEngine::Npu(a) => a.take_stats(),
            PoseEngine::LiteRt(l) => l.take_stats(),
            PoseEngine::EdgeTpu(t) => t.take_stats(),
            PoseEngine::LiteRtLater { .. } => String::new(),
        }
    }
}

/// A frame's work (convert, downscale, NPU, decode) should take no longer
/// than this: what the Java path's pose thread took on the big cores.
const FRAME_WORK_TARGET_NS: i64 = 10_000_000;

const MAX_POSES: usize = 4;
const STATS_INTERVAL_NS: i64 = 2_000_000_000;
const LOOK_INTERVAL_NS: i64 = 500_000_000;
const PREVIEW_WIDTH: usize = 480;

/// Device orientation in degrees (platform/orientation.rs, from the accelerometer).
static DEVICE_ORIENTATION: AtomicI32 = AtomicI32::new(0);

pub fn set_device_orientation(degrees: i32) {
    DEVICE_ORIENTATION.store(degrees, Ordering::Relaxed);
}

/// 0 starting, 1 frames are being processed, -1 failed (no engine or
/// camera; the reason is in the log).
static STATE: AtomicI32 = AtomicI32::new(0);

fn android_log(tag: &str, text: &str) {
    if let (Ok(t), Ok(m)) = (CString::new(tag), CString::new(text)) {
        // SAFETY: valid C strings; liblog copies them.
        unsafe {
            ndk_sys::__android_log_write(
                ndk_sys::android_LogPriority::ANDROID_LOG_INFO.0 as i32,
                t.as_ptr(),
                m.as_ptr(),
            )
        };
    }
}

fn clock_ns(clock: libc_clock::Clock) -> i64 {
    libc_clock::now(clock)
}

/// clock_gettime without a libc dependency (the NDK's libc is linked anyway).
mod libc_clock {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
    }
    #[derive(Clone, Copy)]
    pub enum Clock {
        Monotonic = 1,
        Boottime = 7,
    }
    pub fn now(clock: Clock) -> i64 {
        let mut ts = Timespec { sec: 0, nsec: 0 };
        // SAFETY: a valid out pointer.
        unsafe { clock_gettime(clock as i32, &mut ts) };
        ts.sec * 1_000_000_000 + ts.nsec
    }
}
use libc_clock::Clock;

/// A model: an APK asset, or an absolute path on the phone (A/B tests).
pub(crate) fn load_model(name: &str) -> Result<Vec<u8>, String> {
    if name.starts_with('/') {
        return std::fs::read(name).map_err(|e| format!("{name}: {e}"));
    }
    use std::io::Read;
    let app = bevy::window::ANDROID_APP.get().ok_or("no Android app")?;
    let path = CString::new(name).map_err(|e| e.to_string())?;
    let mut asset = app
        .asset_manager()
        .open(&path)
        .ok_or(format!("no asset {name}"))?;
    let mut bytes = Vec::new();
    asset.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

/// Replay mode: a recording's folder and the window of it to preload.
#[derive(Clone, Debug)]
pub struct ReplayOptions {
    pub dir: PathBuf,
    pub first: u32,
    pub count: u32,
}

/// The pipeline's launch options (as PoseTracker.Options had them).
#[derive(Clone, Debug)]
pub struct PipeOptions {
    pub camera_id: String,
    pub width: i32,
    pub fps: i32,
    pub exposure_cap_us: i32,
    /// Auto-exposure metering on the people's part of the picture
    /// (`--es aemeter off`: the camera's own), compensation steps
    /// (`--ei aecomp`), and the automatic +1/3 EV under bright lights
    /// (`--ez aecompauto true`). See camera.rs Config.
    pub ae_meter: bool,
    pub ae_comp: i32,
    pub ae_comp_auto: bool,
    pub latency_log: bool,
    /// "auto" (the NPU engines, else LiteRT), "movenet", "npu" or "litert".
    pub engine: String,
    pub models: Models,
    pub npu: Options,
    pub litert_model: String,
    /// "" = the fastest correct one; nnapi, gpu, gpu32 or cpu.
    pub litert_accelerator: String,
    pub replay: Option<ReplayOptions>,
    pub tag: String,
    pub record_seconds: u32,
    pub no_inference: bool,
    pub poses: Option<usize>,
    pub hz: u32,
}

/// The options from the launch intent (`--es engine movenet`, ...).
pub fn options_from_host() -> PipeOptions {
    let replay = host::string("replay")
        .filter(|d| !d.is_empty())
        .map(|dir| ReplayOptions {
            dir: dir.into(),
            first: host::int_or("replayfirst", 0).max(0) as u32,
            count: host::int_or("replaycount", 0).max(0) as u32,
        });
    PipeOptions {
        camera_id: host::string_or("camid", ""),
        width: host::int_or("camwidth", 640).max(64),
        fps: host::int_or("camfps", 30).max(1),
        // Off by default (capping exposure cut ~17 ms of camera latency,
        // but with a live player the avatar's legs jittered visibly):
        // `--ei exposurecap 16700`.
        exposure_cap_us: host::int_or("exposurecap", 0).max(0),
        ae_meter: host::string_or("aemeter", "people") != "off",
        ae_comp: host::int_or("aecomp", 0),
        ae_comp_auto: host::bool_or("aecompauto", false),
        latency_log: host::bool_or("latencylog", false),
        engine: host::string_or("engine", "auto"),
        models: Models {
            choice: match host::string_or("engine", "auto").as_str() {
                e @ ("movenet" | "npu") => e.to_string(),
                _ => "auto".into(),
            },
            movenet: host::string_or("npumovenet", "movenet_multipose_512x288.onnx"),
            detector: host::string_or("npudet", "pose_detector_w8a16.onnx"),
            landmarks: host::string_or("npulmk", "pose_landmarks_w8a16.onnx"),
        },
        npu: Options {
            // "burst" also holds CPU and bus clocks high and hit thermal
            // status 3 in under 3 minutes; power_saver keeps up with 30 fps.
            perf_mode: host::string_or("npumode", "power_saver"),
            spin: host::bool_or("npuspin", true),
            offload_io: host::bool_or("npuoffload", true),
        },
        litert_model: host::string_or("litertmodel", "movenet_heads_512x288.tflite"),
        litert_accelerator: host::string_or("litert", ""),
        replay,
        tag: host::string_or("tag", "run"),
        record_seconds: host::int_or("record", 0).max(0) as u32,
        no_inference: host::bool_or("noinfer", false),
        poses: host::has("poses")
            .then(|| host::int_or("poses", 4).clamp(1, MAX_POSES as i32) as usize),
        hz: host::int_or("hz", 0).max(0) as u32,
    }
}

fn load_engine(o: &PipeOptions) -> Result<PoseEngine, String> {
    if o.engine != "litert" {
        match Auto::load(&o.models, &o.npu) {
            Ok(a) => {
                bevy::log::info!(
                    "rustpipe: engines ready ({}: MoveNet {}, BlazePose {}; {:?})",
                    o.models.choice,
                    a.movenet.is_some(),
                    a.blaze.is_some(),
                    o.npu
                );
                return Ok(PoseEngine::Npu(a));
            }
            // Only "auto" moves on to LiteRT (a phone without the NPU runtime).
            Err(e) if o.engine == "auto" => {
                bevy::log::info!("rustpipe: no NPU engine here ({e}); trying LiteRT")
            }
            Err(e) => return Err(e),
        }
    }
    if !litert::available() {
        return Err("no pose engine in this build".into());
    }
    let model = load_model(&o.litert_model)?;
    Ok(PoseEngine::LiteRtLater {
        model,
        accelerator: o.litert_accelerator.clone(),
    })
}

// ---- the frame loop -------------------------------------------------------

/// Per-frame state on the camera's image thread.
struct FrameLoop {
    engine: PoseEngine,
    looks: LookSampler,
    /// Left / right tracking counts, logged every 10 s (pose/sides.rs).
    sides: super::sides::Sides,
    rgba: Vec<u8>,
    realtime: bool,
    sensor_orientation: i32,
    latency_log: bool,
    last_look: i64,
    replay: Option<ReplaySource>,
    results: Option<ResultLog>,
    recorder: Option<FrameRecorder>,
    record_seconds: u32,
    no_inference: bool,
    frozen: Option<Vec<[f32; POSE_FLOATS]>>,
    poses_fixed: Option<usize>,
    hz: u32,
    last_submit: i64,
    // Stats since the last log line (PoseTracker's format).
    stats_start: i64,
    /// Said once that portrait frames give no poses.
    warned_portrait: bool,
    frames: u32,
    results_n: u32,
    poses_seen: u32,
    convert_ns: i64,
    submit_ns: i64,
    latency_ms_sum: f64,
    sensor_latency_ns_sum: i64,
    rotation: i32,
    frame_size: (usize, usize),
    /// The frame thread's performance-hint session, once tried.
    hint: Option<hint::Hint>,
    hint_tried: bool,
}

unsafe extern "C" {
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    fn gettid() -> i32;
}

/// The cores faster than the slowest cluster, as an affinity mask (0 when
/// the clocks can't be read or all cores are alike).
fn fast_cores() -> u64 {
    let max_khz: Vec<(usize, u64)> = (0..64)
        .map_while(|i| {
            let path = format!("/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq");
            std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{i}"))
                .exists()
                .then(|| {
                    (
                        i,
                        std::fs::read_to_string(path)
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(0),
                    )
                })
        })
        .collect();
    let slowest = max_khz
        .iter()
        .map(|&(_, f)| f)
        .filter(|&f| f > 0)
        .min()
        .unwrap_or(0);
    max_khz
        .iter()
        .filter(|&&(_, f)| f > slowest)
        .fold(0, |m, &(i, _)| m | 1 << i)
}

/// Frames are converted, inferred and decoded on the camera's callback
/// thread, which the scheduler otherwise keeps on the little cores (where
/// each step took 2-4x longer). Nice -8, as CameraX gave its own camera
/// thread, and (without performance hints) the faster cores. Also used by
/// the engine benchmarks (platform/bench.rs), to time under the game's conditions.
pub(crate) fn raise_priority_once() {
    thread_local!(static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    DONE.with(|done| {
        if !done.replace(true) {
            // SAFETY: plain syscalls on the calling thread.
            let r = unsafe { setpriority(0, gettid() as u32, -8) };
            let mask = fast_cores();
            let a = if mask != 0 {
                unsafe { sched_setaffinity(0, std::mem::size_of::<u64>(), &mask) }
            } else {
                -1
            };
            bevy::log::info!(
                "rustpipe: frame thread priority -8 ({}), cores {:#x} ({})",
                if r == 0 { "ok" } else { "refused" },
                mask,
                if a == 0 { "ok" } else { "refused" }
            );
        }
    });
}

impl FrameLoop {
    fn on_frame(&mut self, frame: &Frame, controls: &mut camera::Controls) {
        raise_priority_once();
        STATE.store(1, Ordering::Relaxed);
        let t0 = clock_ns(Clock::Monotonic);
        // Inference rate cap (`--ei hz`): skipped frames cost the camera only.
        if self.hz > 0 && t0 - self.last_submit < 1_000_000_000 / self.hz as i64 {
            return;
        }
        self.last_submit = t0;
        let (cw, ch) = (frame.yuv.width, frame.yuv.height);
        yuv_to_rgba(&frame.yuv, &mut self.rgba);
        controls.on_frame_luma(|| mean_luma(&self.rgba, cw, ch));
        let camera_rotation =
            (self.sensor_orientation + DEVICE_ORIENTATION.load(Ordering::Relaxed)).rem_euclid(360);
        // Auto-exposure on the people's part of the upright picture (once
        // per turn of the phone), and the picture's light for the aim hint
        // and the automatic compensation, twice a second (576 pixels).
        controls.meter(aim::sensor_region(aim::PEOPLE_REGION, camera_rotation));
        if self.frames % 15 == 0 {
            let light = aim::frame_light(&self.rgba, cw, ch, camera_rotation);
            controls.light(&light);
            aim::submit_light(light);
        }
        let t1 = clock_ns(Clock::Monotonic);

        // A recording instead of the live image (the camera frame was still
        // converted, as in play).
        let replayed = self.replay.as_mut().and_then(|r| r.next());
        let (rgba, w, h, rotation, replay_index): (&[u8], usize, usize, i32, Option<u32>) =
            match &replayed {
                Some(f) => (
                    &f.image.rgba,
                    f.image.width,
                    f.image.height,
                    f.rotation as i32,
                    Some(f.index),
                ),
                None => (&self.rgba, cw, ch, camera_rotation, None),
            };
        self.rotation = rotation;
        self.frame_size = (w, h);
        let wanted = self
            .poses_fixed
            .unwrap_or_else(|| (WANTED_POSES.load(Ordering::Relaxed) as usize).clamp(1, MAX_POSES));
        let poses = match &self.frozen {
            Some(p) => p.clone(),
            None => {
                let Some(p) = self
                    .engine
                    .process(rgba, w, h, w * 4, rotation as u32, wanted)
                else {
                    // The engines take landscape frames only (0 or 180):
                    // a phone standing upright or lying flat gives none.
                    if rotation % 180 == 90 && !self.warned_portrait {
                        self.warned_portrait = true;
                        bevy::log::warn!(
                            "rustpipe: the phone stands in portrait ({rotation} degrees); poses need it in landscape"
                        );
                    }
                    return;
                };
                if self.no_inference {
                    self.frozen = Some(p.clone());
                }
                p
            }
        };
        let t2 = clock_ns(Clock::Monotonic);
        let count = poses.len().min(MAX_POSES);
        self.sides.add(&poses[..count], h);
        if let Some(line) = self.sides.report(t2) {
            bevy::log::info!("{line}");
        }
        let flat: Vec<f32> = poses.iter().take(count).flatten().copied().collect();
        // The rear camera sees the room un-mirrored; flip it so players see
        // themselves as in a mirror.
        let mut out = PoseFrame::from_flat(&flat, count, true, PoseSourceKind::Camera);
        // The players' colours for their avatars, twice a second.
        if count > 0 && t2 - self.last_look >= LOOK_INTERVAL_NS {
            self.last_look = t2;
            let looks = self.looks.sample(rgba, w, h, rotation as u32, &flat, count);
            for (pose, sample) in out.poses.iter_mut().zip(looks.chunks_exact(LOOK_FLOATS)) {
                if sample[LOOK_FLOATS - 1] > 0.0 {
                    let mut s = [0.0; LOOK_FLOATS];
                    s.copy_from_slice(sample);
                    pose.look = Some(s);
                }
            }
        }
        submit_frame(out);
        // Cut-outs for a 3D game's cards: the segmenter's own thread, only
        // while wanted and idle (a frame copy here, nothing else).
        segment::offer(rgba, w, h, rotation as u32, &flat, count, t2);
        let now = clock_ns(Clock::Monotonic);
        if let (Some(index), Some(log)) = (replay_index, &self.results) {
            log.log(index, &flat, count);
        }
        // Recording (`--ei record`): the live frame as captured, and its poses.
        if self.record_seconds > 0 {
            let now_ms = (now / 1_000_000) as u64;
            if self.recorder.is_none() {
                if let Some(root) = host::external_dir() {
                    self.recorder = FrameRecorder::start(&root, self.record_seconds, now_ms);
                }
                if self.recorder.is_none() {
                    self.record_seconds = 0;
                }
            }
            if let Some(rec) = &mut self.recorder {
                rec.offer_frame(
                    &Image {
                        width: cw,
                        height: ch,
                        rgba: self.rgba.clone(),
                    },
                    now_ms,
                    camera_rotation as u32,
                );
                rec.offer_poses(now_ms, &flat, count);
                if !rec.is_active() {
                    self.recorder = None;
                    self.record_seconds = 0;
                }
            }
        }
        let boot = clock_ns(Clock::Boottime) - now;
        if self.realtime {
            self.sensor_latency_ns_sum += now + boot - frame.timestamp_ns;
            if self.latency_log {
                // One clock (CLOCK_MONOTONIC, as SurfaceFlinger's frame
                // times): capture, arrival here, poses handed to the game.
                android_log(
                    "Latency",
                    &format!("{} {} {}", frame.timestamp_ns - boot, t0, now),
                );
            }
        }
        // Debug view: a small upright copy, after the poses are on their way.
        if DEBUG_VIEW.load(Ordering::Relaxed) && self.frames % 2 == 0 {
            send_preview(rgba, w, h, rotation == 180);
        }
        self.frames += 1;
        self.results_n += 1;
        self.poses_seen += count as u32;
        self.convert_ns += t1 - t0;
        self.submit_ns += t2 - t1;
        self.latency_ms_sum += (now - t0) as f64 / 1e6;
        // Tell the system how long this frame's work took (hint.rs).
        if self.hint.is_none() && !self.hint_tried {
            self.hint_tried = true;
            self.hint = hint::Hint::for_this_thread(FRAME_WORK_TARGET_NS);
            bevy::log::info!(
                "rustpipe: performance hints {}",
                if self.hint.is_some() {
                    "on"
                } else {
                    "unavailable"
                }
            );
        }
        if let Some(h) = &self.hint {
            h.report(now - t0);
        }
        self.log_stats(now);
    }

    fn log_stats(&mut self, now: i64) {
        let elapsed = now - self.stats_start;
        if elapsed < STATS_INTERVAL_NS || self.frames == 0 {
            return;
        }
        let (f, r) = (self.frames as f64, self.results_n.max(1) as f64);
        let secs = elapsed as f64 / 1e9;
        let (w, h) = self.frame_size;
        let replay = match &mut self.replay {
            Some(rp) => {
                let s = format!(" | replay decode {:.1} ms", rp.decode_ns as f64 / 1e6 / f);
                rp.decode_ns = 0;
                s
            }
            None => String::new(),
        };
        android_log(
            "PoseTracker",
            &format!(
                "camera {:.1} fps | toBitmap {:.1} ms | rotate 0.0 ms | submit {:.1} ms | results {:.1} fps | latency {:.0} ms | sensor-to-pose {} | poses/result {:.2} | {w}x{h} rot={}{replay} | {}",
                f / secs,
                self.convert_ns as f64 / 1e6 / f,
                self.submit_ns as f64 / 1e6 / f,
                self.results_n as f64 / secs,
                self.latency_ms_sum / r,
                if self.realtime {
                    format!("{:.0} ms", self.sensor_latency_ns_sum as f64 / 1e6 / r)
                } else {
                    "n/a".into()
                },
                self.poses_seen as f64 / r,
                self.rotation,
                self.engine.take_stats()
            ),
        );
        self.stats_start = now;
        self.frames = 0;
        self.results_n = 0;
        self.poses_seen = 0;
        self.convert_ns = 0;
        self.submit_ns = 0;
        self.latency_ms_sum = 0.0;
        self.sensor_latency_ns_sum = 0;
    }
}

/// A small upright copy of the frame for the debug view (nearest pixel:
/// it only shows where the players stand).
fn send_preview(rgba: &[u8], w: usize, h: usize, flip: bool) {
    let scale = PREVIEW_WIDTH as f32 / w.max(h) as f32;
    let (pw, ph) = (
        ((w as f32) * scale).round() as usize,
        ((h as f32) * scale).round() as usize,
    );
    let mut out = vec![0u8; pw * ph * 4];
    for y in 0..ph {
        let sy = ((y as f32 + 0.5) / scale) as usize;
        let sy = if flip {
            h - 1 - sy.min(h - 1)
        } else {
            sy.min(h - 1)
        };
        for x in 0..pw {
            let sx = ((x as f32 + 0.5) / scale) as usize;
            let sx = if flip {
                w - 1 - sx.min(w - 1)
            } else {
                sx.min(w - 1)
            };
            out[(y * pw + x) * 4..(y * pw + x) * 4 + 4]
                .copy_from_slice(&rgba[(sy * w + sx) * 4..(sy * w + sx) * 4 + 4]);
        }
    }
    submit_preview(PreviewFrame {
        width: pw as u32,
        height: ph as u32,
        rgba: out,
    });
}

static PIPE: Mutex<Option<Camera>> = Mutex::new(None);
/// Paused before the camera was open (the thermal guard can pause early).
static PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn start_from_options() {
    start(options_from_host());
}

/// Starts the pipeline: engines (compiling a model takes a few seconds)
/// and the camera on a thread of their own. Returns at once.
pub fn start(o: PipeOptions) {
    STATE.store(0, Ordering::Relaxed);
    super::super::platform::orientation::start();
    std::thread::spawn(move || {
        let engine = match load_engine(&o) {
            Ok(e) => e,
            Err(e) => {
                bevy::log::error!("rustpipe: engine unavailable: {e}");
                STATE.store(-1, Ordering::Relaxed);
                return;
            }
        };
        // Replays preload before the camera starts (seconds of decoding).
        let (replay, results) = match &o.replay {
            Some(r) => match ReplaySource::open(&r.dir, r.first, r.count) {
                Ok(src) => (
                    Some(src),
                    host::external_dir().and_then(|d| {
                        ResultLog::create(d.join("results").join(format!("{}.csv", o.tag)))
                    }),
                ),
                Err(e) => {
                    bevy::log::error!("rustpipe: replay disabled: {e}");
                    (None, None)
                }
            },
            None => (None, None),
        };
        let config = Config {
            camera_id: (!o.camera_id.is_empty()).then(|| o.camera_id.clone()),
            width: o.width,
            height: o.width * 9 / 16,
            fps: o.fps,
            exposure_cap_ns: o.exposure_cap_us as i64 * 1000,
            metering: o.ae_meter,
            ae_comp: o.ae_comp,
            ae_comp_auto: o.ae_comp_auto,
        };
        // The frame loop needs the camera's orientation and clock, known
        // once it is open: filled in on the first frame.
        let mut state: Option<FrameLoop> = None;
        let mut parts = Some((engine, replay, results));
        let info = std::sync::Arc::new(Mutex::new(None::<camera::Info>));
        let info_cb = info.clone();
        let latency_log = o.latency_log;
        let on_frame = Box::new(move |frame: &Frame, controls: &mut camera::Controls| {
            if state.is_none() {
                let Some(i) = info_cb.lock().ok().and_then(|g| *g) else {
                    return;
                };
                let Some((engine, replay, results)) = parts.take() else {
                    return;
                };
                let engine = match engine.ready() {
                    Ok(e) => e,
                    Err(e) => {
                        bevy::log::error!("rustpipe: engine unavailable: {e}");
                        STATE.store(-1, Ordering::Relaxed);
                        return;
                    }
                };
                state = Some(FrameLoop {
                    engine,
                    looks: LookSampler::default(),
                    sides: Default::default(),
                    rgba: Vec::new(),
                    realtime: i.realtime_timestamps,
                    sensor_orientation: i.sensor_orientation,
                    latency_log,
                    last_look: 0,
                    replay,
                    results,
                    recorder: None,
                    record_seconds: o.record_seconds,
                    no_inference: o.no_inference,
                    frozen: None,
                    poses_fixed: o.poses,
                    hz: o.hz,
                    last_submit: 0,
                    stats_start: clock_ns(Clock::Monotonic),
                    warned_portrait: false,
                    frames: 0,
                    results_n: 0,
                    poses_seen: 0,
                    convert_ns: 0,
                    submit_ns: 0,
                    latency_ms_sum: 0.0,
                    sensor_latency_ns_sum: 0,
                    rotation: 0,
                    frame_size: (0, 0),
                    hint: None,
                    hint_tried: false,
                });
            }
            if let Some(s) = state.as_mut() {
                s.on_frame(frame, controls);
            }
        });
        match Camera::open(&config, on_frame) {
            Ok(cam) => {
                bevy::log::info!("rustpipe: running on camera {}", cam.id);
                cam.set_latency_log(latency_log);
                if let Ok(mut g) = info.lock() {
                    *g = Some(cam.info);
                }
                if PAUSED.load(Ordering::Relaxed) {
                    cam.pause();
                }
                if let Ok(mut p) = PIPE.lock() {
                    *p = Some(cam);
                }
            }
            Err(e) => {
                bevy::log::error!("rustpipe: camera unavailable: {e}");
                STATE.store(-1, Ordering::Relaxed);
            }
        }
    });
}

/// Thermal pause: the camera stops (no frames, no inference); the engines stay loaded.
pub fn pause(pause: bool) {
    PAUSED.store(pause, Ordering::Relaxed);
    if let Ok(p) = PIPE.lock() {
        if let Some(cam) = p.as_ref() {
            if pause { cam.pause() } else { cam.resume() }
        }
    }
}
