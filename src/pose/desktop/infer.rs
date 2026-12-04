//! The pose models on the laptop: ONNX Runtime with the DirectML execution
//! provider (the GPU), else its CPU provider, running the float versions
//! of the models the phones run quantized on their NPU (the w8a16 models'
//! quantize/dequantize pairs ran 10-30x slower on DirectML than the float
//! graphs). The engines mirror the phone's (rustpipe/blaze.rs and
//! engine.rs) and share their decoding: BlazePose for one player
//! (pose/blazepose.rs), MoveNet MultiPose for several (pose/movenet_float.rs,
//! the LiteRT twin's decoder).
//!
//! Models (tools/npu/README.md, "Laptop models"): `pose_detector.onnx`,
//! `pose_landmarks.onnx` and `movenet_multipose_512x288.onnx`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use ort::ep::directml::{DeviceFilter, PerformancePreference};
use ort::ep::{CPU, DirectML, ExecutionProviderDispatch};
use ort::memory::Allocator;
use ort::session::{IoBinding, Session};
use ort::value::Tensor;

use crate::pose::blazepose::{
    self, Affine, DET, HEATMAP, HEATMAP_CHANNELS, LANDMARK_VALUES, LMK, Letterbox, POSE_FLOATS,
    Roi, Tracker,
};
use crate::pose::movenet_float::{FloatDecoder, FloatHeads};
use crate::pose::scale::downscale_4_5;

pub const DETECTOR: &str = "pose_detector.onnx";
pub const LANDMARKS: &str = "pose_landmarks.onnx";
pub const MOVENET: &str = "movenet_multipose_512x288.onnx";

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Where the inference runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Gpu,
    Cpu,
}

/// ONNX Runtime, loaded once per process from `dir` (onnxruntime.dll and
/// DirectML.dll side by side). DirectML.dll is loaded first by its full
/// path: ONNX Runtime asks for it by name, and Windows' own (older) copy in
/// System32 would otherwise answer.
pub fn environment(dir: &Path) -> Result<ort::environment::Environment, String> {
    static ENV: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        let dml = dir.join("DirectML.dll");
        if dml.exists() {
            let wide: Vec<u16> = dml.as_os_str().encode_wide_nul();
            // SAFETY: loads a signed system library by full path; it stays
            // loaded for the process's life.
            if let Err(e) = unsafe {
                windows::Win32::System::LibraryLoader::LoadLibraryW(windows::core::PCWSTR(
                    wide.as_ptr(),
                ))
            } {
                bevy::log::warn!("desktop pose: cannot load {}: {e}", dml.display());
            }
        }
        let lib = dir.join("onnxruntime.dll");
        if !lib.exists() {
            return Err(format!(
                "no {} (tools/fetch_onnxruntime.ps1 fetches it)",
                lib.display()
            ));
        }
        ort::init_from(&lib)
            .map_err(err)?
            .with_name("dadtainment")
            .build()
            .map_err(err)
    })
    .clone()
}

trait EncodeWideNul {
    fn encode_wide_nul(&self) -> Vec<u16>;
}

impl EncodeWideNul for std::ffi::OsStr {
    fn encode_wide_nul(&self) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        self.encode_wide().chain(std::iter::once(0)).collect()
    }
}

/// A session on `device`; Err if that device cannot run the model.
fn session(
    env: &ort::environment::Environment,
    model: &Path,
    device: Device,
) -> Result<Session, String> {
    let mut builder = Session::builder(env).map_err(err)?;
    builder = match device {
        Device::Gpu => {
            // The discrete GPU on a laptop with two (DirectML's first
            // adapter can be the integrated one: 3-5x slower here).
            let dml: ExecutionProviderDispatch = DirectML::default()
                .with_device_filter(DeviceFilter::Gpu)
                .with_performance_preference(PerformancePreference::HighPerformance)
                .build()
                .error_on_failure();
            // DirectML runs one graph at a time with its own memory plan.
            builder
                .with_execution_providers([dml])
                .map_err(err)?
                .with_memory_pattern(false)
                .map_err(err)?
                .with_parallel_execution(false)
                .map_err(err)?
        }
        Device::Cpu => builder
            .with_execution_providers([CPU::default().build()])
            .map_err(err)?
            .with_intra_threads(4)
            .map_err(err)?
            // No busy-waiting: the game renders on the same cores.
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(err)?,
    };
    builder
        .commit_from_file(model)
        .map_err(|e| format!("{}: {e}", model.display()))
}

fn output_with_last_dim(session: &Session, last_dim: i64) -> Result<String, String> {
    session
        .outputs()
        .iter()
        .find(|o| {
            o.dtype()
                .tensor_shape()
                .is_some_and(|s| s.last() == Some(&last_dim))
        })
        .map(|o| o.name().to_string())
        .ok_or(format!("no output ending in {last_dim}"))
}

/// Binds the input afresh and runs: ONNX Runtime copies a CPU input to the
/// GPU when it is bound, not when the session runs, so with DirectML an
/// input bound once and rewritten in place would stay the first frame.
/// (A no-op cost on the CPU.)
fn run_bound(
    session: &mut Session,
    binding: &mut IoBinding,
    name: &str,
    input: &Tensor<f32>,
) -> Result<(), String> {
    binding.bind_input(name, input).map_err(err)?;
    session.run_binding(binding).map_err(err)?;
    Ok(())
}

fn input_name(session: &Session) -> Result<String, String> {
    Ok(session
        .inputs()
        .first()
        .ok_or("model has no input")?
        .name()
        .to_string())
}

/// Time spent per stage since the last report.
#[derive(Default, Clone, Copy)]
pub struct Timing {
    /// Crops, scaling and input conversion on the CPU.
    pub draw_ns: u64,
    /// Model runs (inputs to the device, the run, outputs back).
    pub run_ns: u64,
    pub decode_ns: u64,
    pub runs: u64,
    pub frames: u64,
}

/// BlazePose with the float models: the phone's blaze.rs with float
/// landmark input (RGB in [0, 1]) and a float heatmap.
pub struct BlazeEngine {
    detector: Session,
    det_binding: IoBinding,
    det_in_name: String,
    det_input: Tensor<f32>,
    det_boxes: Tensor<f32>,
    det_scores: Tensor<f32>,
    landmarks: Session,
    lmk_binding: IoBinding,
    lmk_in_name: String,
    lmk_input: Tensor<f32>,
    lmk_landmarks: Tensor<f32>,
    lmk_presence: Tensor<f32>,
    lmk_heatmap: Tensor<f32>,
    anchors: Vec<[f32; 2]>,
    tracker: Tracker,
    scratch: Vec<u8>,
    crop: Vec<u8>,
    pub timing: Timing,
}

impl BlazeEngine {
    pub fn new(
        env: &ort::environment::Environment,
        dir: &Path,
        device: Device,
    ) -> Result<BlazeEngine, String> {
        let det = session(env, &dir.join(DETECTOR), device)?;
        let lmk = session(env, &dir.join(LANDMARKS), device)?;
        let allocator = Allocator::default();
        // Detector: [1, 224, 224, 3] floats in [-1, 1] -> boxes [1, 2254, 12]
        // and score logits [1, 2254, 1].
        let anchors = blazepose::anchors();
        let det_input = Tensor::<f32>::new(&allocator, [1usize, DET, DET, 3]).map_err(err)?;
        let mut det_boxes =
            Tensor::<f32>::new(&allocator, [1usize, anchors.len(), 12]).map_err(err)?;
        let mut det_scores =
            Tensor::<f32>::new(&allocator, [1usize, anchors.len(), 1]).map_err(err)?;
        let mut det_binding = det.create_binding().map_err(err)?;
        let det_in_name = input_name(&det)?;
        det_binding
            .bind_output(output_with_last_dim(&det, 12)?, &mut det_boxes)
            .map_err(err)?;
        det_binding
            .bind_output(output_with_last_dim(&det, 1)?, &mut det_scores)
            .map_err(err)?;
        // Landmarks: [1, 256, 256, 3] floats in [0, 1] -> landmarks [1, 195],
        // presence [1, 1], heatmap logits [1, 64, 64, 39].
        let lmk_input = Tensor::<f32>::new(&allocator, [1usize, LMK, LMK, 3]).map_err(err)?;
        let mut lmk_landmarks =
            Tensor::<f32>::new(&allocator, [1usize, LANDMARK_VALUES]).map_err(err)?;
        let mut lmk_presence = Tensor::<f32>::new(&allocator, [1usize, 1]).map_err(err)?;
        let mut lmk_heatmap =
            Tensor::<f32>::new(&allocator, [1usize, HEATMAP, HEATMAP, HEATMAP_CHANNELS])
                .map_err(err)?;
        let mut lmk_binding = lmk.create_binding().map_err(err)?;
        let lmk_in_name = input_name(&lmk)?;
        lmk_binding
            .bind_output("Identity", &mut lmk_landmarks)
            .map_err(err)?;
        lmk_binding
            .bind_output("Identity_1", &mut lmk_presence)
            .map_err(err)?;
        lmk_binding
            .bind_output("Identity_3", &mut lmk_heatmap)
            .map_err(err)?;
        Ok(BlazeEngine {
            detector: det,
            det_binding,
            det_in_name,
            det_input,
            det_boxes,
            det_scores,
            landmarks: lmk,
            lmk_binding,
            lmk_in_name,
            lmk_input,
            lmk_landmarks,
            lmk_presence,
            lmk_heatmap,
            anchors,
            tracker: Tracker::default(),
            scratch: Vec::new(),
            crop: vec![0; LMK * LMK * 4],
            timing: Timing::default(),
        })
    }

    pub fn reset(&mut self) {
        self.tracker.reset();
    }

    /// Up to `max_poses` people in an upright RGBA frame. None if a model
    /// run fails.
    pub fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        let to_upright = Affine::IDENTITY;
        let (uw, uh) = (w as f32, h as f32);
        let failed = std::cell::Cell::new(false);
        let t = std::cell::Cell::new(Timing::default());
        let add = |f: &dyn Fn(&mut Timing)| {
            let mut v = t.get();
            f(&mut v);
            t.set(v);
        };
        let BlazeEngine {
            detector,
            det_binding,
            det_in_name,
            det_input,
            det_boxes,
            det_scores,
            landmarks,
            lmk_binding,
            lmk_in_name,
            lmk_input,
            lmk_landmarks,
            lmk_presence,
            lmk_heatmap,
            anchors,
            tracker,
            scratch,
            crop,
            ..
        } = &mut *self;
        let poses = tracker.step(
            uw,
            uh,
            max_poses,
            |x0, y0, ww, wh| {
                let t0 = Instant::now();
                let lb = Letterbox::new(x0, y0, ww, wh);
                blazepose::detector_input(
                    rgba,
                    w,
                    h,
                    w * 4,
                    &to_upright,
                    &lb,
                    scratch,
                    det_input.extract_tensor_mut().1,
                );
                let t1 = Instant::now();
                if let Err(e) = run_bound(detector, det_binding, det_in_name, det_input) {
                    bevy::log::warn!("desktop pose: detector failed: {e}");
                    failed.set(true);
                    return Vec::new();
                }
                let t2 = Instant::now();
                let rois = blazepose::decode_detections(
                    det_boxes.extract_tensor().1,
                    det_scores.extract_tensor().1,
                    anchors,
                    &lb,
                );
                add(&|v| {
                    v.draw_ns += (t1 - t0).as_nanos() as u64;
                    v.run_ns += (t2 - t1).as_nanos() as u64;
                    v.decode_ns += t2.elapsed().as_nanos() as u64;
                    v.runs += 1;
                });
                rois
            },
            |roi: &Roi| {
                let t0 = Instant::now();
                let crop_to_upright =
                    blazepose::landmark_input(rgba, w, h, w * 4, &to_upright, roi, crop);
                let input = lmk_input.extract_tensor_mut().1;
                for (px, o) in crop.chunks_exact(4).zip(input.chunks_exact_mut(3)) {
                    o[0] = px[0] as f32 * (1.0 / 255.0);
                    o[1] = px[1] as f32 * (1.0 / 255.0);
                    o[2] = px[2] as f32 * (1.0 / 255.0);
                }
                let t1 = Instant::now();
                if let Err(e) = run_bound(landmarks, lmk_binding, lmk_in_name, lmk_input) {
                    bevy::log::warn!("desktop pose: landmark model failed: {e}");
                    failed.set(true);
                    return None;
                }
                let t2 = Instant::now();
                let person = blazepose::decode_landmarks_float(
                    &crop_to_upright,
                    lmk_landmarks.extract_tensor().1,
                    lmk_presence.extract_tensor().1[0],
                    lmk_heatmap.extract_tensor().1,
                    uw,
                    uh,
                );
                add(&|v| {
                    v.draw_ns += (t1 - t0).as_nanos() as u64;
                    v.run_ns += (t2 - t1).as_nanos() as u64;
                    v.decode_ns += t2.elapsed().as_nanos() as u64;
                    v.runs += 1;
                });
                person
            },
        );
        let d = t.get();
        self.timing.draw_ns += d.draw_ns;
        self.timing.run_ns += d.run_ns;
        self.timing.decode_ns += d.decode_ns;
        self.timing.runs += d.runs;
        self.timing.frames += 1;
        if failed.get() {
            self.tracker.reset();
            return None;
        }
        Some(poses)
    }
}

/// MoveNet MultiPose with the float heads (the LiteRT twin's graph): one
/// pass for everyone. The 1280x720 frame is halved (2x2 means) to the
/// phone's 640x360, then scaled 4:5 to the model's 512x288 as on the phone.
pub struct MoveNetEngine {
    session: Session,
    binding: IoBinding,
    input_name: String,
    input: Tensor<f32>,
    heads: Vec<Tensor<f32>>,
    shapes: Vec<[usize; 3]>,
    nhwc: Vec<Vec<f32>>,
    decoder: FloatDecoder,
    in_w: usize,
    in_h: usize,
    half: Vec<u8>,
    small: Vec<u8>,
    rows: Vec<u16>,
    pub timing: Timing,
}

/// The heads, in the decoder's order.
const HEADS: [&str; 4] = ["center", "kpt_heatmap", "kpt_offset", "kpt_regress"];

impl MoveNetEngine {
    pub fn new(
        env: &ort::environment::Environment,
        dir: &Path,
        device: Device,
    ) -> Result<MoveNetEngine, String> {
        let session = session(env, &dir.join(MOVENET), device)?;
        let shape_of = |name: &str| -> Result<Vec<usize>, String> {
            let outlet = session
                .inputs()
                .iter()
                .chain(session.outputs())
                .find(|o| o.name() == name)
                .ok_or(format!("model has no {name}"))?;
            Ok(outlet
                .dtype()
                .tensor_shape()
                .ok_or(format!("{name} is not a tensor"))?
                .iter()
                .map(|&d| d.max(1) as usize)
                .collect())
        };
        let name = input_name(&session)?;
        let in_shape = shape_of(&name)?;
        if in_shape.len() != 4 || in_shape[3] != 3 {
            return Err(format!(
                "{MOVENET}: expected a [1, h, w, 3] float input, found {in_shape:?}"
            ));
        }
        let (in_h, in_w) = (in_shape[1], in_shape[2]);
        let allocator = Allocator::default();
        let input = Tensor::<f32>::new(&allocator, in_shape.clone()).map_err(err)?;
        let mut binding = session.create_binding().map_err(err)?;
        let (mut heads, mut shapes, mut nhwc) = (Vec::new(), Vec::new(), Vec::new());
        for head in HEADS {
            // NCHW [1, c, h, w].
            let s = shape_of(head)?;
            let mut t = Tensor::<f32>::new(&allocator, s.clone()).map_err(err)?;
            binding.bind_output(head, &mut t).map_err(err)?;
            heads.push(t);
            shapes.push([s[1], s[2], s[3]]);
            nhwc.push(vec![0.0; s[1] * s[2] * s[3]]);
        }
        let decoder =
            FloatDecoder::new((shapes[0][2], shapes[0][1]), (shapes[3][2], shapes[3][1]))?;
        Ok(MoveNetEngine {
            session,
            binding,
            input_name: name,
            input,
            heads,
            shapes,
            nhwc,
            decoder,
            in_w,
            in_h,
            half: Vec::new(),
            small: Vec::new(),
            rows: Vec::new(),
            timing: Timing::default(),
        })
    }

    /// Up to `max_poses` people in an upright RGBA frame of 2 or 1 times
    /// 5/4 the model's input (1280x720 or 640x360 for 512x288).
    pub fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        let t0 = Instant::now();
        let (sw, sh) = (self.in_w * 5 / 4, self.in_h * 5 / 4);
        let src: &[u8] = if (w, h) == (sw * 2, sh * 2) {
            half_rgba(rgba, w, h, &mut self.half);
            &self.half
        } else if (w, h) == (sw, sh) {
            rgba
        } else {
            return None;
        };
        self.small.resize(self.in_w * self.in_h * 4, 0);
        if !downscale_4_5(src, sw, sh, &mut self.small, false, &mut self.rows) {
            return None;
        }
        let input = self.input.extract_tensor_mut().1;
        for (px, o) in self.small.chunks_exact(4).zip(input.chunks_exact_mut(3)) {
            o[0] = px[0] as f32;
            o[1] = px[1] as f32;
            o[2] = px[2] as f32;
        }
        let t1 = Instant::now();
        if let Err(e) = run_bound(
            &mut self.session,
            &mut self.binding,
            &self.input_name,
            &self.input,
        ) {
            bevy::log::warn!("desktop pose: MoveNet failed: {e}");
            return None;
        }
        let t2 = Instant::now();
        for ((head, &[c, gh, gw]), out) in self.heads.iter().zip(&self.shapes).zip(&mut self.nhwc) {
            nchw_to_nhwc(head.extract_tensor().1, c, gh, gw, out);
        }
        let [c, hm, o, r] = [0, 1, 2, 3].map(|i| self.nhwc[i].as_slice());
        let poses = self.decoder.decode(
            &FloatHeads {
                center: c,
                heatmap: hm,
                offset: o,
                regress: r,
            },
            max_poses,
            w as f32 / h as f32,
        );
        self.timing.draw_ns += (t1 - t0).as_nanos() as u64;
        self.timing.run_ns += (t2 - t1).as_nanos() as u64;
        self.timing.decode_ns += t2.elapsed().as_nanos() as u64;
        self.timing.runs += 1;
        self.timing.frames += 1;
        Some(poses)
    }
}

/// Half size, each pixel the mean of 2x2 (replay.rs `half`, on slices).
pub fn half_rgba(src: &[u8], w: usize, h: usize, out: &mut Vec<u8>) {
    let (hw, hh) = (w / 2, h / 2);
    out.resize(hw * hh * 4, 0);
    for (y, o) in out.chunks_exact_mut(hw * 4).enumerate() {
        let r0 = &src[2 * y * w * 4..][..w * 4];
        let r1 = &src[(2 * y + 1) * w * 4..][..w * 4];
        for (x, px) in o.chunks_exact_mut(4).enumerate() {
            for c in 0..4 {
                let i = 8 * x + c;
                let s = r0[i] as u32 + r0[i + 4] as u32 + r1[i] as u32 + r1[i + 4] as u32;
                px[c] = ((s + 2) / 4) as u8;
            }
        }
    }
}

/// [c][y][x] -> [y][x][c].
pub fn nchw_to_nhwc(src: &[f32], c: usize, h: usize, w: usize, out: &mut [f32]) {
    for ch in 0..c {
        for (i, v) in src[ch * h * w..(ch + 1) * h * w].iter().enumerate() {
            out[i * c + ch] = *v;
        }
    }
}

/// The phone's "auto" engine: BlazePose for one player, MoveNet for several.
pub struct Auto {
    pub blaze: Option<BlazeEngine>,
    pub movenet: Option<MoveNetEngine>,
    used_single: bool,
    pub device: Device,
}

impl Auto {
    /// Both engines on `device` ("gpu": DirectML, falling back to the CPU
    /// when DirectML can't run them; "cpu"). `choice`: "auto", "blazepose"
    /// or "movenet".
    pub fn load(
        ort_dir: &Path,
        model_dir: &Path,
        device: &str,
        choice: &str,
    ) -> Result<Auto, String> {
        let env = environment(ort_dir)?;
        let try_on = |d: Device| -> Result<Auto, String> {
            let blaze = (choice != "movenet")
                .then(|| BlazeEngine::new(&env, model_dir, d))
                .transpose()?;
            let movenet = (choice != "blazepose")
                .then(|| MoveNetEngine::new(&env, model_dir, d))
                .transpose()?;
            Ok(Auto {
                blaze,
                movenet,
                used_single: false,
                device: d,
            })
        };
        if device != "cpu" {
            match try_on(Device::Gpu) {
                Ok(a) => return Ok(a),
                Err(e) => {
                    bevy::log::warn!("desktop pose: DirectML unavailable ({e}); using the CPU")
                }
            }
        }
        try_on(Device::Cpu)
    }

    pub fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        match (&mut self.blaze, &mut self.movenet) {
            (Some(blaze), movenet) if max_poses <= 1 || movenet.is_none() => {
                if !self.used_single {
                    blaze.reset();
                    self.used_single = true;
                }
                blaze.process(rgba, w, h, max_poses)
            }
            (_, Some(movenet)) => {
                self.used_single = false;
                movenet.process(rgba, w, h, max_poses)
            }
            _ => None,
        }
    }

    /// "blazepose: draw .. run .. decode .. ms/frame (N runs/frame) | movenet: ..."
    /// since the last call.
    pub fn take_stats(&mut self) -> String {
        let mut parts = Vec::new();
        let mut line = |name: &str, t: &mut Timing| {
            if t.frames > 0 {
                let n = t.frames as f64;
                parts.push(format!(
                    "{name} draw {:.1} run {:.1} decode {:.1} ms/frame ({:.1} runs)",
                    t.draw_ns as f64 / 1e6 / n,
                    t.run_ns as f64 / 1e6 / n,
                    t.decode_ns as f64 / 1e6 / n,
                    t.runs as f64 / n
                ));
            }
            *t = Timing::default();
        };
        if let Some(b) = &mut self.blaze {
            line("blazepose", &mut b.timing);
        }
        if let Some(m) = &mut self.movenet {
            line("movenet", &mut m.timing);
        }
        parts.join(" | ")
    }
}

/// The first of `candidates` that holds `file`.
pub fn find_dir(candidates: &[PathBuf], file: &str) -> Option<PathBuf> {
    candidates.iter().find(|d| d.join(file).is_file()).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transposes_heads() {
        // 2 channels of 2x3.
        let src: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let mut out = vec![0.0; 12];
        nchw_to_nhwc(&src, 2, 2, 3, &mut out);
        assert_eq!(
            out,
            [0.0, 6.0, 1.0, 7.0, 2.0, 8.0, 3.0, 9.0, 4.0, 10.0, 5.0, 11.0]
        );
    }

    #[test]
    fn halves_by_2x2_means() {
        let (w, h) = (4, 2);
        let mut src = vec![0u8; w * h * 4];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i % 4 * 10 + i / 16) as u8;
        }
        let mut out = Vec::new();
        half_rgba(&src, w, h, &mut out);
        assert_eq!(out.len(), 2 * 4);
        // The mean of four pixels' first channel: rows 0 and 1 add 0 and 1.
        assert_eq!(out[0], ((0 + 0 + 1 + 1 + 2) / 4) as u8);
    }
}
