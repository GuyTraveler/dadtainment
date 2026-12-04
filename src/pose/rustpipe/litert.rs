//! MoveNet MultiPose on LiteRT from Rust, for phones without a Qualcomm NPU
//! (Google Tensor: the TPU through NNAPI; other phones: the GPU; the CPU).
//! A port of LiteRtMoveNetEngine and LiteRtEngines (Java): the same model
//! (build_movenet.sh step 8, onnx-edit litert-model: a fixed 512x288 RGBA
//! input and the four float heads), the same accelerators and the same choice:
//!
//! - the CPU first, as the reference; then NNAPI (only real accelerators,
//!   float16 allowed, sustained speed) and the GPU delegate (float16; the
//!   model is rescaled for it: tools/onnx-edit fp16-rescale);
//! - each runs a noise image: one whose centre and keypoint logits differ
//!   from the CPU's by more than 1.0 is not used (the S21 FE's GPU once
//!   returned wrong heatmaps), the others are timed over 10 frames and the
//!   fastest wins. `--es litert nnapi|gpu|gpu32|cpu|hexagon` skips the choice.
//! - on a Snapdragon 855/865, the Hexagon DSP (hexagon.rs) with its own
//!   8-bit model, checked by the heatmaps' agreement with the CPU instead.
//!
//! LiteRT's C API comes from the libtensorflowlite_jni.so (and the GPU
//! delegate from libtensorflowlite_gpu_jni.so) the APK ships, loaded at run
//! time: phones without them (the Snapdragon build) just don't offer it.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::pose::movenet::{KEYPOINTS, POSE_FLOATS};
use crate::pose::movenet_float::{FloatDecoder, FloatHeads};
use crate::pose::scale::downscale_4_5;

use super::litert_npu::{self, NpuModel};
use crate::platform::dsp_pace::{Pacer, luma_grid, motion};

#[path = "hexagon.rs"]
mod hexagon;

const TRIAL_FRAMES: usize = 10;
/// Largest accepted difference from the CPU in the centre and keypoint logits.
const MAX_LOGIT_DIFF: f32 = 1.0;
/// The NPU route wins the choice when within this of the fastest (it runs
/// cooler than NNAPI on the same TPU).
const NPU_PREFERENCE_MS: f64 = 1.5;
/// The Hexagon DSP route (hexagon.rs) wins when within this of the fastest:
/// it takes the work off the GPU, which the game renders with (on the
/// Galaxy S10e the GPU route ran it hot).
const HEXAGON_PREFERENCE_MS: f64 = 8.0;
/// Its 8-bit model can't match the float logits within MAX_LOGIT_DIFF:
/// the centre and keypoint heatmaps must instead agree with the CPU's to
/// this signal-to-noise ratio (dB; a broken DSP result scores far lower).
const HEXAGON_MIN_SQNR_DB: f32 = 10.0;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

/// TfLiteNnapiDelegateOptions (nnapi_delegate_c_api.h), returned by value;
/// padded so a larger struct in a newer LiteRT still fits.
#[repr(C)]
struct NnapiOptions {
    execution_preference: c_int,
    accelerator_name: *const c_char,
    cache_dir: *const c_char,
    model_token: *const c_char,
    disallow_nnapi_cpu: c_int,
    allow_fp16: c_int,
    max_number_delegated_partitions: c_int,
    nnapi_support_library_handle: *mut c_void,
    _reserved: [u8; 256],
}

/// TfLiteGpuDelegateOptionsV2 (delegates/gpu/delegate_options.h): only its
/// first two fields are set here (is_precision_loss_allowed,
/// inference_preference); the rest keeps LiteRT's defaults.
#[repr(C, align(8))]
struct GpuOptions([u8; 512]);

type P = *mut c_void;

struct Api {
    model_create: unsafe extern "C" fn(*const c_void, usize) -> P,
    model_delete: unsafe extern "C" fn(P),
    options_create: unsafe extern "C" fn() -> P,
    options_delete: unsafe extern "C" fn(P),
    options_threads: unsafe extern "C" fn(P, i32),
    options_add_delegate: unsafe extern "C" fn(P, P),
    interpreter_create: unsafe extern "C" fn(P, P) -> P,
    interpreter_delete: unsafe extern "C" fn(P),
    allocate: unsafe extern "C" fn(P) -> c_int,
    invoke: unsafe extern "C" fn(P) -> c_int,
    input_tensor: unsafe extern "C" fn(P, i32) -> P,
    output_count: unsafe extern "C" fn(P) -> i32,
    output_tensor: unsafe extern "C" fn(P, i32) -> P,
    num_dims: unsafe extern "C" fn(P) -> i32,
    dim: unsafe extern "C" fn(P, i32) -> i32,
    byte_size: unsafe extern "C" fn(P) -> usize,
    data: unsafe extern "C" fn(P) -> P,
    nnapi_default: unsafe extern "C" fn() -> NnapiOptions,
    nnapi_create: unsafe extern "C" fn(*const NnapiOptions) -> P,
    nnapi_delete: unsafe extern "C" fn(P),
    gpu: Option<GpuApi>,
}

struct GpuApi {
    default: unsafe extern "C" fn() -> GpuOptions,
    create: unsafe extern "C" fn(*const GpuOptions) -> P,
    delete: unsafe extern "C" fn(P),
}

// SAFETY: function pointers into loaded libraries (never unloaded).
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn load_lib(name: &CStr) -> Option<P> {
    // SAFETY: dlopen of a library by name, kept loaded for the process.
    let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
    (!lib.is_null()).then_some(lib)
}

/// Looks a symbol up and casts it to the function type `T`.
unsafe fn sym<T>(lib: P, name: &CStr) -> Result<T, String> {
    // SAFETY: the caller names a symbol whose C signature matches `T`.
    unsafe {
        let p = dlsym(lib, name.as_ptr());
        if p.is_null() {
            return Err(format!("LiteRT has no {}", name.to_string_lossy()));
        }
        Ok(std::mem::transmute_copy::<P, T>(&p))
    }
}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = load_lib(c"libtensorflowlite_jni.so").ok_or("no LiteRT in this build")?;
        // SAFETY: the signatures match LiteRT's C API (c_api.h,
        // c_api_experimental.h, nnapi_delegate_c_api.h, delegate.h).
        unsafe {
            let gpu = load_lib(c"libtensorflowlite_gpu_jni.so").and_then(|g| {
                Some(GpuApi {
                    default: sym(g, c"TfLiteGpuDelegateOptionsV2Default").ok()?,
                    create: sym(g, c"TfLiteGpuDelegateV2Create").ok()?,
                    delete: sym(g, c"TfLiteGpuDelegateV2Delete").ok()?,
                })
            });
            Ok(Api {
                model_create: sym(lib, c"TfLiteModelCreate")?,
                model_delete: sym(lib, c"TfLiteModelDelete")?,
                options_create: sym(lib, c"TfLiteInterpreterOptionsCreate")?,
                options_delete: sym(lib, c"TfLiteInterpreterOptionsDelete")?,
                options_threads: sym(lib, c"TfLiteInterpreterOptionsSetNumThreads")?,
                options_add_delegate: sym(lib, c"TfLiteInterpreterOptionsAddDelegate")?,
                interpreter_create: sym(lib, c"TfLiteInterpreterCreate")?,
                interpreter_delete: sym(lib, c"TfLiteInterpreterDelete")?,
                allocate: sym(lib, c"TfLiteInterpreterAllocateTensors")?,
                invoke: sym(lib, c"TfLiteInterpreterInvoke")?,
                input_tensor: sym(lib, c"TfLiteInterpreterGetInputTensor")?,
                output_count: sym(lib, c"TfLiteInterpreterGetOutputTensorCount")?,
                output_tensor: sym(lib, c"TfLiteInterpreterGetOutputTensor")?,
                num_dims: sym(lib, c"TfLiteTensorNumDims")?,
                dim: sym(lib, c"TfLiteTensorDim")?,
                byte_size: sym(lib, c"TfLiteTensorByteSize")?,
                data: sym(lib, c"TfLiteTensorData")?,
                nnapi_default: sym(lib, c"TfLiteNnapiDelegateOptionsDefault")?,
                nnapi_create: sym(lib, c"TfLiteNnapiDelegateCreate")?,
                nnapi_delete: sym(lib, c"TfLiteNnapiDelegateDelete")?,
                gpu,
            })
        }
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// Whether this build has LiteRT.
pub fn available() -> bool {
    api().is_ok()
}

/// The Hexagon engine's pacing state (dsp_pace.rs).
struct Pace {
    pacer: Pacer,
    start: Instant,
    /// The last result, handed out again for a skipped frame (idle: nobody).
    last: Vec<[f32; POSE_FLOATS]>,
    skipped: u64,
}

/// One head: data pointer, floats, and its NHWC shape.
#[derive(Clone, Copy)]
struct Head {
    /// The output tensor (its buffer is looked up again after each run:
    /// the Hexagon delegate's buffers are not the ones seen at creation).
    tensor: P,
    data: *const f32,
    len: usize,
    h: usize,
    w: usize,
    c: usize,
}

pub struct LiteRtEngine {
    api: &'static Api,
    pub accelerator: String,
    _model_bytes: Vec<u8>,
    model: P,
    options: P,
    interpreter: P,
    delegate: Option<(P, unsafe extern "C" fn(P))>,
    input: *mut u8,
    in_w: usize,
    in_h: usize,
    /// centre, keypoint heatmap, offsets, regression.
    heads: [Head; 4],
    decoder: FloatDecoder,
    rows: Vec<u16>,
    compact: Vec<u8>,
    /// "npu": the model compiled for this phone's NPU (litert_npu.rs)
    /// instead of the interpreter, its outputs' order as centre, heatmap,
    /// offsets, regression, and (while the accelerators are being
    /// compared) copies of the last heads.
    npu: Option<(NpuModel, [usize; 4])>,
    pub keep_heads: bool,
    kept: [Vec<f32>; 4],
    /// "hexagon": when frames run and how hard the DSP works (dsp_pace.rs).
    pace: Option<Box<Pace>>,
    draw_ns: u64,
    run_ns: u64,
    decode_ns: u64,
    frames: u64,
}

// SAFETY: the interpreter is used from one thread at a time (the frame thread).
unsafe impl Send for LiteRtEngine {}

impl Drop for LiteRtEngine {
    fn drop(&mut self) {
        if self.npu.is_some() {
            return;
        }
        // SAFETY: handles created in `new`; the interpreter goes before its delegate.
        unsafe {
            (self.api.interpreter_delete)(self.interpreter);
            (self.api.options_delete)(self.options);
            if let Some((d, delete)) = self.delegate {
                delete(d);
            }
            (self.api.model_delete)(self.model);
        }
    }
}

impl LiteRtEngine {
    pub fn new(model_bytes: Vec<u8>, accelerator: &str) -> Result<LiteRtEngine, String> {
        let api = api()?;
        if accelerator == "npu" {
            return Self::new_npu(api);
        }
        // The DSP runs only 8-bit models: its own model (hexagon.rs).
        let model_bytes = if accelerator == "hexagon" {
            super::load_model(hexagon::MODEL)?
        } else {
            model_bytes
        };
        // SAFETY: LiteRT C API calls with handles it returned; the model
        // bytes outlive the model (kept in the engine).
        unsafe {
            let model =
                (api.model_create)(model_bytes.as_ptr() as *const c_void, model_bytes.len());
            if model.is_null() {
                return Err("not a LiteRT model".into());
            }
            let options = (api.options_create)();
            let delegate: Option<(P, unsafe extern "C" fn(P))> = match accelerator {
                "nnapi" => {
                    let mut o = (api.nnapi_default)();
                    // Only real accelerators: NNAPI's CPU fallback would be
                    // slower than LiteRT's own CPU path.
                    o.disallow_nnapi_cpu = 1;
                    o.allow_fp16 = 1;
                    o.execution_preference = 2; // sustained speed
                    let d = (api.nnapi_create)(&o);
                    (!d.is_null()).then_some((d, api.nnapi_delete))
                }
                "hexagon" => {
                    // The model's input QUANTIZE and output DEQUANTIZEs stay on the CPU.
                    (api.options_threads)(options, 2);
                    hexagon::delegate()
                }
                "gpu" | "gpu32" => {
                    let gpu = api.gpu.as_ref().ok_or("no GPU delegate in this build")?;
                    let mut o = (gpu.default)();
                    // float16 unless "gpu32"; sustained speed.
                    o.0[0..4].copy_from_slice(&i32::from(accelerator == "gpu").to_ne_bytes());
                    o.0[4..8].copy_from_slice(&1i32.to_ne_bytes());
                    let d = (gpu.create)(&o);
                    (!d.is_null()).then_some((d, gpu.delete))
                }
                _ => {
                    (api.options_threads)(options, 2);
                    None
                }
            };
            if accelerator != "cpu" && delegate.is_none() {
                (api.options_delete)(options);
                (api.model_delete)(model);
                return Err(format!("{accelerator}: no delegate"));
            }
            if let Some((d, _)) = delegate {
                (api.options_add_delegate)(options, d);
            }
            let interpreter = (api.interpreter_create)(model, options);
            if interpreter.is_null() || (api.allocate)(interpreter) != 0 {
                if !interpreter.is_null() {
                    (api.interpreter_delete)(interpreter);
                }
                (api.options_delete)(options);
                if let Some((d, delete)) = delegate {
                    delete(d);
                }
                (api.model_delete)(model);
                return Err(format!("{accelerator}: the model doesn't load"));
            }
            let shape = |t: P| -> Vec<usize> {
                (0..(api.num_dims)(t))
                    .map(|i| (api.dim)(t, i) as usize)
                    .collect()
            };
            let input_t = (api.input_tensor)(interpreter, 0);
            let in_shape = shape(input_t);
            let (in_h, in_w) = (in_shape[1], in_shape[2]);
            let input = (api.data)(input_t) as *mut u8;
            if (api.byte_size)(input_t) != in_w * in_h * 4 {
                return Err("the model's input isn't 8-bit RGBA".into());
            }
            // The heads by shape (named PartitionedCall:N, as TensorFlow's
            // converter named them): 1 channel = centre, 17 = keypoint
            // heatmap, 34 at full grid = offsets, 34 at half grid = the
            // pooled regression.
            let mut by_kind: [Option<Head>; 4] = [None; 4];
            for i in 0..(api.output_count)(interpreter) {
                let t = (api.output_tensor)(interpreter, i);
                let s = shape(t);
                let head = Head {
                    tensor: t,
                    data: (api.data)(t) as *const f32,
                    len: (api.byte_size)(t) / 4,
                    h: s[1],
                    w: s[2],
                    c: s[3],
                };
                let slot = match head.c {
                    1 => 0,
                    KEYPOINTS => 1,
                    _ if by_kind[2].is_none() => 2,
                    _ => 3,
                };
                by_kind[slot] = Some(head);
            }
            let [
                Some(center),
                Some(heatmap),
                Some(mut offset),
                Some(mut regress),
            ] = by_kind
            else {
                return Err("the model's heads aren't MoveNet's".into());
            };
            if regress.h > offset.h {
                std::mem::swap(&mut regress, &mut offset);
            }
            let decoder = FloatDecoder::new((center.w, center.h), (regress.w, regress.h))?;
            bevy::log::info!(
                "MoveNet (LiteRT) ready: input {in_w}x{in_h}, grid {}x{} on {accelerator}",
                center.w,
                center.h
            );
            Ok(LiteRtEngine {
                api,
                accelerator: accelerator.to_string(),
                _model_bytes: model_bytes,
                model,
                options,
                interpreter,
                delegate,
                input,
                in_w,
                in_h,
                heads: [center, heatmap, offset, regress],
                decoder,
                rows: Vec::new(),
                compact: Vec::new(),
                npu: None,
                keep_heads: false,
                kept: Default::default(),
                pace: (accelerator == "hexagon").then(|| {
                    Box::new(Pace {
                        pacer: Pacer::default(),
                        start: Instant::now(),
                        last: Vec::new(),
                        skipped: 0,
                    })
                }),
                draw_ns: 0,
                run_ns: 0,
                decode_ns: 0,
                frames: 0,
            })
        }
    }

    /// The model compiled ahead of time for this phone's NPU, run through
    /// LiteRT's CompiledModel API (litert_npu.rs).
    fn new_npu(api: &'static Api) -> Result<LiteRtEngine, String> {
        let asset = litert_npu::model_asset().ok_or("no SoC model name")?;
        let npu = NpuModel::new(super::load_model(&asset)?)?;
        // The heads by shape, as for the interpreter.
        let mut order: [Option<usize>; 4] = [None; 4];
        for (i, o) in npu.outputs.iter().enumerate() {
            let slot = match o.c {
                1 => 0,
                KEYPOINTS => 1,
                _ if order[2].is_none() => 2,
                _ => 3,
            };
            order[slot] = Some(i);
        }
        let [Some(c), Some(hm), Some(mut off), Some(mut reg)] = order else {
            return Err("the NPU model's heads aren't MoveNet's".into());
        };
        if npu.outputs[reg].h > npu.outputs[off].h {
            std::mem::swap(&mut reg, &mut off);
        }
        let (center, regress) = (npu.outputs[c], npu.outputs[reg]);
        let decoder = FloatDecoder::new((center.w, center.h), (regress.w, regress.h))?;
        let none = Head {
            tensor: std::ptr::null_mut(),
            data: std::ptr::null(),
            len: 0,
            h: 0,
            w: 0,
            c: 0,
        };
        bevy::log::info!(
            "MoveNet (LiteRT NPU, {asset}) ready: input {}x{}, grid {}x{}",
            npu.in_w,
            npu.in_h,
            center.w,
            center.h
        );
        Ok(LiteRtEngine {
            api,
            accelerator: "npu".into(),
            _model_bytes: Vec::new(),
            model: std::ptr::null_mut(),
            options: std::ptr::null_mut(),
            interpreter: std::ptr::null_mut(),
            delegate: None,
            input: std::ptr::null_mut(),
            in_w: npu.in_w,
            in_h: npu.in_h,
            heads: [none; 4],
            decoder,
            rows: Vec::new(),
            compact: Vec::new(),
            npu: Some((npu, [c, hm, off, reg])),
            keep_heads: true,
            kept: Default::default(),
            pace: None,
            draw_ns: 0,
            run_ns: 0,
            decode_ns: 0,
            frames: 0,
        })
    }

    /// The last frame's heads (centre, keypoint heatmap, offsets, regression; NHWC).
    pub fn heads(&self) -> [&[f32]; 4] {
        if self.npu.is_some() {
            return [&self.kept[0], &self.kept[1], &self.kept[2], &self.kept[3]];
        }
        // SAFETY: the interpreter's output buffers, live while it is.
        self.heads
            .map(|h| unsafe { std::slice::from_raw_parts(h.data, h.len) })
    }

    /// Up to `max_poses` people in an RGBA frame (`stride` bytes a row)
    /// that needs `rotation` (0 or 180) to be upright; None if it doesn't
    /// fit the 4:5 downscale or inference fails.
    pub fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        stride: usize,
        rotation: u32,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        if rotation != 0 && rotation != 180 || w * 4 != self.in_w * 5 || h * 4 != self.in_h * 5 {
            return None;
        }
        let t0 = Instant::now();
        let src: &[u8] = if stride == w * 4 {
            rgba.get(..w * h * 4)?
        } else {
            self.compact.resize(w * h * 4, 0);
            for y in 0..h {
                self.compact[y * w * 4..(y + 1) * w * 4]
                    .copy_from_slice(rgba.get(y * stride..y * stride + w * 4)?);
            }
            &self.compact
        };
        if let Some(pace) = self.pace.as_mut() {
            // The DSP's power level from the thermal state (with hysteresis),
            // and half the rate while nobody is in view outside games.
            let status = crate::thermal::THERMAL_STATUS.load(Ordering::Relaxed);
            let guard = crate::thermal::level();
            if let Some(level) = pace
                .pacer
                .power(status, guard, pace.start.elapsed().as_secs_f64())
            {
                let ok = hexagon::set_powersave(level);
                bevy::log::info!(
                    "hexagon: DSP powersave level {level} (thermal status {status}, level {guard}){}",
                    if ok { "" } else { ": not set" }
                );
            }
            let grid = luma_grid(src, w, h);
            let in_game = crate::thermal::IN_GAME.load(Ordering::Relaxed);
            if !pace
                .pacer
                .should_run(in_game, motion(&grid, &pace.pacer.luma))
            {
                pace.skipped += 1;
                return Some(pace.last.clone());
            }
            pace.pacer.luma = grid;
        }
        if let Some((npu, order)) = self.npu.as_mut() {
            let rows = &mut self.rows;
            if !npu.write_input(|dst| downscale_4_5(src, w, h, dst, rotation == 180, rows)) {
                return None;
            }
            let t1 = Instant::now();
            if !npu.run() {
                bevy::log::warn!("litert npu: inference failed");
                return None;
            }
            let t2 = Instant::now();
            let (decoder, keep, kept) = (&mut self.decoder, self.keep_heads, &mut self.kept);
            let poses = npu.read_outputs(|outs| {
                let [c, hm, o, r] = order.map(|i| outs[i]);
                if keep {
                    for (k, head) in kept.iter_mut().zip([c, hm, o, r]) {
                        k.clear();
                        k.extend_from_slice(head);
                    }
                }
                decoder.decode(
                    &FloatHeads {
                        center: c,
                        heatmap: hm,
                        offset: o,
                        regress: r,
                    },
                    max_poses,
                    w as f32 / h as f32,
                )
            })?;
            self.draw_ns += (t1 - t0).as_nanos() as u64;
            self.run_ns += (t2 - t1).as_nanos() as u64;
            self.decode_ns += t2.elapsed().as_nanos() as u64;
            self.frames += 1;
            return Some(poses);
        }
        // SAFETY: the input tensor's buffer (in_w * in_h * 4 bytes, checked in
        // new), looked up again: a delegate may have moved it.
        let dst = unsafe {
            self.input = (self.api.data)((self.api.input_tensor)(self.interpreter, 0)) as *mut u8;
            std::slice::from_raw_parts_mut(self.input, self.in_w * self.in_h * 4)
        };
        if !downscale_4_5(src, w, h, dst, rotation == 180, &mut self.rows) {
            return None;
        }
        let t1 = Instant::now();
        // SAFETY: a live interpreter.
        if unsafe { (self.api.invoke)(self.interpreter) } != 0 {
            bevy::log::warn!("litert: inference failed");
            return None;
        }
        let t2 = Instant::now();
        for head in &mut self.heads {
            // SAFETY: an output tensor of the live interpreter.
            head.data = unsafe { (self.api.data)(head.tensor) } as *const f32;
        }
        let [c, hm, o, r] = self.heads();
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
        if let Some(pace) = self.pace.as_mut() {
            pace.pacer.ran(poses.len());
            pace.last.clone_from(&poses);
        }
        self.draw_ns += (t1 - t0).as_nanos() as u64;
        self.run_ns += (t2 - t1).as_nanos() as u64;
        self.decode_ns += t2.elapsed().as_nanos() as u64;
        self.frames += 1;
        Some(poses)
    }

    /// Largest difference from `other`'s last centre and keypoint logits.
    fn max_logit_diff(&self, other: &LiteRtEngine) -> f32 {
        let (a, b) = (self.heads(), other.heads());
        a[0].iter()
            .zip(b[0])
            .chain(a[1].iter().zip(b[1]))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// Signal-to-noise ratio (dB) of the last centre and keypoint logits
    /// against `reference`'s.
    fn logit_sqnr(&self, reference: &LiteRtEngine) -> f32 {
        let (a, b) = (self.heads(), reference.heads());
        let (mut signal, mut noise) = (0.0f64, 0.0f64);
        for (x, y) in a[0].iter().zip(b[0]).chain(a[1].iter().zip(b[1])) {
            signal += (*y as f64).powi(2);
            noise += ((x - y) as f64).powi(2);
        }
        (10.0 * (signal / noise.max(1e-12)).log10()) as f32
    }

    pub fn take_stats(&mut self) -> String {
        let f = self.frames.max(1) as f64;
        let mut s = format!(
            "litert {}: draw {:.1} run {:.1} decode {:.1} ms/frame",
            self.accelerator,
            self.draw_ns as f64 / 1e6 / f,
            self.run_ns as f64 / 1e6 / f,
            self.decode_ns as f64 / 1e6 / f
        );
        if let Some(pace) = self.pace.as_mut() {
            s.push_str(&format!(
                " | skipped {}{}",
                pace.skipped,
                if pace.pacer.idle() { " (idle)" } else { "" }
            ));
            pace.skipped = 0;
        }
        if self.npu.is_none() && self.frames > 0 {
            // The last frame's strongest centre and keypoint logits (a dead
            // accelerator shows here first).
            let [c, hm, _, _] = self.heads();
            let peak = |h: &[f32]| h.iter().copied().fold(f32::MIN, f32::max);
            s.push_str(&format!(" | peak logits {:.1}/{:.1}", peak(c), peak(hm)));
        }
        self.draw_ns = 0;
        self.run_ns = 0;
        self.decode_ns = 0;
        self.frames = 0;
        s
    }
}

/// Camera-sized noise over a gradient: busy enough to drive the network's
/// activations up (LiteRtEngines.probeImage; any fixed noise will do).
pub fn probe_image() -> (Vec<u8>, usize, usize) {
    let (w, h) = (640usize, 360usize);
    let mut seed = 1u64;
    let mut next = |n: u32| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 33) as u32) % n
    };
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let base = ((x * 255 / w + y * 255 / h) / 2) as i32;
            let r = (base + next(129) as i32 - 64).clamp(0, 255);
            let g = (255 - base + next(129) as i32 - 64).clamp(0, 255);
            let b = next(256) as i32;
            rgba[(y * w + x) * 4..(y * w + x) * 4 + 4]
                .copy_from_slice(&[r as u8, g as u8, b as u8, 255]);
        }
    }
    (rgba, w, h)
}

/// The accelerator to use: `forced` ("" = measure), the fastest whose
/// results agree with the CPU's.
pub fn choose(model: &[u8], forced: &str) -> Result<LiteRtEngine, String> {
    // "npu": LiteRT's own NPU route, where this build has a model compiled
    // for the phone's SoC (litert_npu.rs); otherwise it just isn't offered.
    // "hexagon": the Snapdragon 855/865's DSP (hexagon.rs), on those SoCs.
    let candidates: Vec<&str> = if !forced.is_empty() {
        vec![forced]
    } else if hexagon::wanted() {
        vec!["cpu", "hexagon", "nnapi", "gpu"]
    } else {
        vec!["cpu", "npu", "nnapi", "gpu"]
    };
    let (probe, w, h) = probe_image();
    let mut reference: Option<LiteRtEngine> = None;
    let mut best: Option<(LiteRtEngine, f64)> = None;
    let mut npu: Option<(LiteRtEngine, f64)> = None;
    let mut dsp: Option<(LiteRtEngine, f64)> = None;
    for acc in candidates {
        let mut engine = match LiteRtEngine::new(model.to_vec(), acc) {
            Ok(e) => e,
            Err(e) => {
                bevy::log::warn!("LiteRtEngines: {acc}: unavailable ({e})");
                continue;
            }
        };
        if engine.process(&probe, w, h, w * 4, 0, 4).is_none() {
            bevy::log::warn!("LiteRtEngines: {acc}: no result");
            continue;
        }
        let mut diff = 0.0;
        if let (Some(r), "hexagon") = (&reference, acc) {
            let sqnr = engine.logit_sqnr(r);
            bevy::log::info!(
                "LiteRtEngines: hexagon: logits {sqnr:.1} dB from the CPU's (8-bit model)"
            );
            if sqnr < HEXAGON_MIN_SQNR_DB {
                bevy::log::warn!("LiteRtEngines: hexagon: wrong results ({sqnr:.1} dB), not used");
                continue;
            }
        } else if let Some(r) = &reference {
            diff = engine.max_logit_diff(r);
            if diff > MAX_LOGIT_DIFF {
                bevy::log::warn!(
                    "LiteRtEngines: {acc}: wrong results (logits off by {diff:.2}), not used"
                );
                continue;
            }
        }
        // Timed as it will run: no copies of the heads (only the CPU
        // reference's are compared, and they are the interpreter's own).
        if acc != "cpu" {
            engine.keep_heads = false;
        }
        engine.process(&probe, w, h, w * 4, 0, 4);
        let t0 = Instant::now();
        for _ in 0..TRIAL_FRAMES {
            engine.process(&probe, w, h, w * 4, 0, 4);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / TRIAL_FRAMES as f64;
        engine.take_stats();
        bevy::log::info!(
            "LiteRtEngines: {acc}: {ms:.1} ms/frame (logits within {diff:.2} of the CPU)"
        );
        let is_reference = acc == "cpu" && reference.is_none() && forced.is_empty();
        let faster = best.as_ref().is_none_or(|(_, b)| ms < *b);
        if (acc == "npu" || acc == "hexagon") && !forced.is_empty() {
            best = Some((engine, ms));
        } else if acc == "hexagon" {
            // Kept aside: preferred below unless much slower.
            dsp = Some((engine, ms));
        } else if acc == "npu" {
            // Kept aside: preferred below unless much slower.
            npu = Some((engine, ms));
        } else if is_reference {
            // The CPU stays as the reference; it can still win.
            if faster {
                best = Some((LiteRtEngine::new(model.to_vec(), "cpu")?, ms));
            }
            reference = Some(engine);
        } else if faster {
            best = Some((engine, ms));
        }
    }
    // The NPU route is preferred when it is close to the fastest: on a
    // Tensor G4 it ran ~0.7 ms slower than NNAPI but warmed the phone half
    // as much (skin +1.8 vs +3.9 C over 150 s).
    if let Some((n, n_ms)) = npu {
        if best
            .as_ref()
            .is_none_or(|(_, b)| n_ms <= b + NPU_PREFERENCE_MS)
        {
            best = Some((n, n_ms));
        }
    }
    // The DSP likewise, by a wider margin: it frees the GPU the game
    // renders with.
    if let Some((d, d_ms)) = dsp {
        if best
            .as_ref()
            .is_none_or(|(_, b)| d_ms <= b + HEXAGON_PREFERENCE_MS)
        {
            best = Some((d, d_ms));
        }
    }
    let (mut engine, _) = best.ok_or("no LiteRT accelerator")?;
    engine.keep_heads = false;
    bevy::log::info!("LiteRtEngines: using {}", engine.accelerator);
    Ok(engine)
}
