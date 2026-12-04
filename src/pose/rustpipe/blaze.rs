//! BlazePose for one player on the Hexagon NPU from Rust: the detector and
//! landmark models (the same w8a16 ONNX models and QNN session options as
//! NpuPoseEngine.java), with the crops, decoding and tracking of
//! pose/blazepose.rs. Input and outputs live in preallocated tensors bound
//! once; a frame writes the inputs in place and reads the outputs in place.

use std::time::Instant;

use ort::memory::Allocator;
use ort::session::{IoBinding, Session};
use ort::value::Tensor;

use super::engine::{Options, environment, err, npu_session};
use crate::pose::blazepose::{
    self, Affine, DET, HEATMAP, HEATMAP_CHANNELS, LANDMARK_VALUES, LMK, Letterbox, POSE_FLOATS,
    Roi, Tracker,
};

pub struct BlazeEngine {
    _env: ort::environment::Environment,
    detector: Session,
    det_binding: IoBinding,
    det_input: Tensor<f32>,
    det_boxes: Tensor<f32>,
    det_scores: Tensor<f32>,
    landmarks: Session,
    lmk_binding: IoBinding,
    lmk_input: Tensor<u8>,
    lmk_landmarks: Tensor<f32>,
    lmk_presence: Tensor<f32>,
    lmk_heatmap: Tensor<i16>,
    heatmap_zero: i32,
    heatmap_scale: f32,
    anchors: Vec<[f32; 2]>,
    tracker: Tracker,
    scratch: Vec<u8>,
    pub draw_ns: u64,
    pub run_ns: u64,
    pub decode_ns: u64,
    pub frames: u64,
}

fn output_name(session: &Session, last_dim: i64) -> Result<String, String> {
    session
        .outputs()
        .iter()
        .find(|o| {
            o.dtype()
                .tensor_shape()
                .is_some_and(|s| s.last() == Some(&last_dim))
        })
        .map(|o| o.name().to_string())
        .ok_or(format!("detector has no output ending in {last_dim}"))
}

impl BlazeEngine {
    pub fn new(
        detector: &[u8],
        landmarks: &[u8],
        options: &Options,
    ) -> Result<BlazeEngine, String> {
        let env = environment()?;
        let det = npu_session(&env, detector, options)?;
        let lmk = npu_session(&env, landmarks, options)?;
        let allocator = Allocator::default();

        // Detector: [1, 224, 224, 3] floats in [-1, 1] -> boxes [1, 2254, 12]
        // and score logits [1, 2254, 1].
        let det_in_name = det
            .inputs()
            .first()
            .ok_or("detector has no input")?
            .name()
            .to_string();
        let det_input = Tensor::<f32>::new(&allocator, [1usize, DET, DET, 3]).map_err(err)?;
        let anchors = blazepose::anchors();
        let mut det_boxes =
            Tensor::<f32>::new(&allocator, [1usize, anchors.len(), 12]).map_err(err)?;
        let mut det_scores =
            Tensor::<f32>::new(&allocator, [1usize, anchors.len(), 1]).map_err(err)?;
        let mut det_binding = det.create_binding().map_err(err)?;
        det_binding
            .bind_input(&det_in_name, &det_input)
            .map_err(err)?;
        det_binding
            .bind_output(&output_name(&det, 12)?, &mut det_boxes)
            .map_err(err)?;
        det_binding
            .bind_output(&output_name(&det, 1)?, &mut det_scores)
            .map_err(err)?;

        // Landmarks: [1, 256, 256, 4] RGBA bytes -> landmarks [1, 195],
        // presence [1, 1], heatmap [1, 64, 64, 39] int16 (still quantized).
        let lmk_in_name = lmk
            .inputs()
            .first()
            .ok_or("landmark model has no input")?
            .name()
            .to_string();
        let lmk_input = Tensor::<u8>::new(&allocator, [1usize, LMK, LMK, 4]).map_err(err)?;
        let mut lmk_landmarks =
            Tensor::<f32>::new(&allocator, [1usize, LANDMARK_VALUES]).map_err(err)?;
        let mut lmk_presence = Tensor::<f32>::new(&allocator, [1usize, 1]).map_err(err)?;
        let mut lmk_heatmap =
            Tensor::<i16>::new(&allocator, [1usize, HEATMAP, HEATMAP, HEATMAP_CHANNELS])
                .map_err(err)?;
        let mut lmk_binding = lmk.create_binding().map_err(err)?;
        lmk_binding
            .bind_input(&lmk_in_name, &lmk_input)
            .map_err(err)?;
        lmk_binding
            .bind_output("Identity", &mut lmk_landmarks)
            .map_err(err)?;
        lmk_binding
            .bind_output("Identity_1", &mut lmk_presence)
            .map_err(err)?;
        lmk_binding
            .bind_output("Identity_3", &mut lmk_heatmap)
            .map_err(err)?;
        let (heatmap_zero, heatmap_scale) = {
            let meta = lmk.metadata().map_err(err)?;
            let zero = meta
                .custom("Identity_3_zero_point")
                .ok_or("no Identity_3_zero_point")?;
            let scale = meta
                .custom("Identity_3_scale")
                .ok_or("no Identity_3_scale")?;
            (
                zero.trim().parse::<i32>().map_err(err)?,
                scale.trim().parse::<f32>().map_err(err)?,
            )
        };
        Ok(BlazeEngine {
            _env: env,
            detector: det,
            det_binding,
            det_input,
            det_boxes,
            det_scores,
            landmarks: lmk,
            lmk_binding,
            lmk_input,
            lmk_landmarks,
            lmk_presence,
            lmk_heatmap,
            heatmap_zero,
            heatmap_scale,
            anchors,
            tracker: Tracker::default(),
            scratch: Vec::new(),
            draw_ns: 0,
            run_ns: 0,
            decode_ns: 0,
            frames: 0,
        })
    }

    /// Forgets the tracked player (another engine ran meanwhile).
    pub fn reset(&mut self) {
        self.tracker.reset();
    }

    /// Up to `max_poses` people (BlazePose is meant for one) in an RGBA
    /// frame needing `rotation` degrees to be upright. None if inference
    /// fails.
    pub fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        stride: usize,
        rotation: u32,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        let to_upright = Affine::upright(w as f32, h as f32, rotation);
        let (uw, uh) = if rotation % 180 == 90 {
            (h as f32, w as f32)
        } else {
            (w as f32, h as f32)
        };
        // Shared by the two model closures below.
        let failed = std::cell::Cell::new(false);
        let (draw, run, decode) = (
            std::cell::Cell::new(0u64),
            std::cell::Cell::new(0u64),
            std::cell::Cell::new(0u64),
        );
        let add =
            |c: &std::cell::Cell<u64>, d: std::time::Duration| c.set(c.get() + d.as_nanos() as u64);
        // Split borrows: the tracker drives the two model calls.
        let BlazeEngine {
            detector,
            det_binding,
            det_input,
            det_boxes,
            det_scores,
            landmarks,
            lmk_binding,
            lmk_input,
            lmk_landmarks,
            lmk_presence,
            lmk_heatmap,
            heatmap_zero,
            heatmap_scale,
            anchors,
            tracker,
            scratch,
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
                    stride,
                    &to_upright,
                    &lb,
                    scratch,
                    det_input.extract_tensor_mut().1,
                );
                let t1 = Instant::now();
                if let Err(e) = detector.run_binding(det_binding) {
                    bevy::log::warn!("rustpipe: detector failed: {e}");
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
                add(&draw, t1 - t0);
                add(&run, t2 - t1);
                add(&decode, t2.elapsed());
                rois
            },
            |roi: &Roi| {
                let t0 = Instant::now();
                let crop_to_upright = blazepose::landmark_input(
                    rgba,
                    w,
                    h,
                    stride,
                    &to_upright,
                    roi,
                    lmk_input.extract_tensor_mut().1,
                );
                let t1 = Instant::now();
                if let Err(e) = landmarks.run_binding(lmk_binding) {
                    bevy::log::warn!("rustpipe: landmark model failed: {e}");
                    failed.set(true);
                    return None;
                }
                let t2 = Instant::now();
                let person = blazepose::decode_landmarks(
                    &crop_to_upright,
                    lmk_landmarks.extract_tensor().1,
                    lmk_presence.extract_tensor().1[0],
                    lmk_heatmap.extract_tensor().1,
                    *heatmap_zero,
                    *heatmap_scale,
                    uw,
                    uh,
                );
                add(&draw, t1 - t0);
                add(&run, t2 - t1);
                add(&decode, t2.elapsed());
                person
            },
        );
        self.draw_ns += draw.get();
        self.run_ns += run.get();
        self.decode_ns += decode.get();
        self.frames += 1;
        if failed.get() {
            self.tracker.reset();
            return None;
        }
        Some(poses)
    }

    /// "rust npu: draw .. run .. decode .. ms/frame, detector runs N".
    pub fn take_stats(&mut self) -> String {
        let n = self.frames.max(1) as f64;
        let s = format!(
            "rust npu: draw {:.1} run {:.1} decode {:.1} ms/frame, detector runs {}",
            self.draw_ns as f64 / 1e6 / n,
            self.run_ns as f64 / 1e6 / n,
            self.decode_ns as f64 / 1e6 / n,
            self.tracker.detector_runs
        );
        self.draw_ns = 0;
        self.run_ns = 0;
        self.decode_ns = 0;
        self.frames = 0;
        s
    }
}
