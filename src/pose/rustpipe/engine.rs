//! MoveNet MultiPose on the Hexagon NPU from Rust: ONNX Runtime with the
//! QNN execution provider (the `ort` crate, loading the libonnxruntime.so
//! the APK ships), the 4:5 frame downscale (scale.rs) and the decoder
//! (movenet.rs). The same model, session options and decoding as the Java
//! MoveNetEngine, with the frame read straight from native memory.

use std::time::Instant;

use ort::ep::{ArbitrarilyConfigurableExecutionProvider, QNN};
use ort::memory::Allocator;
use ort::session::{IoBinding, Session};
use ort::value::Tensor;

use crate::pose::movenet::{Decoder, Heads, POSE_FLOATS, Quant};
use crate::pose::scale::downscale_4_5;

/// The model's outputs, in the decoder's order.
const HEADS: [&str; 4] = ["center", "kpt_heatmap", "kpt_offset", "kpt_regress"];

/// The NPU session's tuning (NpuTuning.java defaults: spin, offload).
#[derive(Clone, Debug)]
pub struct Options {
    /// QNN HTP performance mode ("power_saver", "burst", ...).
    pub perf_mode: String,
    /// ONNX Runtime's CPU worker threads busy-wait between tasks.
    pub spin: bool,
    /// Graph input/output (de)quantization on the NPU.
    pub offload_io: bool,
}

pub struct Engine {
    _env: ort::environment::Environment,
    session: Session,
    binding: IoBinding,
    input: Tensor<u8>,
    outputs: Vec<Tensor<u8>>,
    decoder: Decoder,
    in_w: usize,
    in_h: usize,
    /// Scratch: downscale rows, and a compact copy of padded frames.
    rows: Vec<u16>,
    compact: Vec<u8>,
    pub draw_ns: u64,
    pub run_ns: u64,
    pub decode_ns: u64,
    pub frames: u64,
}

pub(crate) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// ONNX Runtime allows one environment per process, ever (a second `build`
/// fails even after the first is dropped): every session shares this one.
pub(crate) fn environment() -> Result<ort::environment::Environment, String> {
    static ENV: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        ort::init_from("libonnxruntime.so")
            .map_err(err)?
            .with_name("dadtainment")
            .build()
            .map_err(err)
    })
    .clone()
}

/// A session on the NPU with NpuPoseEngine.npuOptions' settings.
pub(crate) fn npu_session(
    env: &ort::environment::Environment,
    model: &[u8],
    options: &Options,
) -> Result<Session, String> {
    let qnn = QNN::default()
        .with_arbitrary_config("backend_path", "libQnnHtp.so")
        .with_arbitrary_config("htp_performance_mode", &options.perf_mode)
        .with_arbitrary_config("htp_graph_finalization_optimization_mode", "3")
        .with_arbitrary_config(
            "offload_graph_io_quantization",
            if options.offload_io { "1" } else { "0" },
        )
        .build()
        .error_on_failure();
    let mut builder = Session::builder(env)
        .map_err(err)?
        .with_execution_providers([qnn])
        .map_err(err)?;
    if !options.spin {
        // Everything runs on the NPU: one CPU thread, no busy-waiting.
        builder = builder
            .with_intra_threads(1)
            .map_err(err)?
            .with_inter_threads(1)
            .map_err(err)?
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(err)?
            .with_config_entry("session.inter_op.allow_spinning", "0")
            .map_err(err)?;
    }
    // Fail loudly rather than silently running part of a model on the CPU.
    let mut builder = builder
        .with_config_entry("session.disable_cpu_ep_fallback", "1")
        .map_err(err)?;
    builder.commit_from_memory(model).map_err(err)
}

impl Engine {
    pub fn new(model: &[u8], options: &Options) -> Result<Engine, String> {
        let env = environment()?;
        let session = npu_session(&env, model, options)?;
        let shape_of = |name: &str| -> Result<Vec<i64>, String> {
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
                .to_vec())
        };
        let input_name = session
            .inputs()
            .first()
            .ok_or("model has no input")?
            .name()
            .to_string();
        let in_shape = shape_of(&input_name)?;
        let (in_h, in_w) = (in_shape[1] as usize, in_shape[2] as usize);
        let grid = shape_of("center")?;
        let reg = shape_of("kpt_regress")?;
        let quant = |name: &str| -> Result<Quant, String> {
            let meta = session.metadata().map_err(err)?;
            let scale = meta
                .custom(&format!("{name}_scale"))
                .ok_or(format!("no {name}_scale"))?;
            let zero = meta
                .custom(&format!("{name}_zero_point"))
                .ok_or(format!("no {name}_zero_point"))?;
            Ok(Quant {
                scale: scale.trim().parse().map_err(err)?,
                zero: zero.trim().parse().map_err(err)?,
            })
        };
        let decoder = Decoder::new(
            (grid[3] as usize, grid[2] as usize),
            (reg[3] as usize, reg[2] as usize),
            quant("center")?,
            quant("kpt_heatmap")?,
            quant("kpt_offset")?,
            quant("kpt_regress")?,
        )?;

        // Input and outputs in preallocated memory, bound once: each frame
        // writes the input in place and reads the heads in place.
        let allocator = Allocator::default();
        let input = Tensor::<u8>::new(&allocator, in_shape.clone()).map_err(err)?;
        let mut binding = session.create_binding().map_err(err)?;
        binding.bind_input(&input_name, &input).map_err(err)?;
        let mut outputs = Vec::new();
        for name in HEADS {
            let mut t = Tensor::<u8>::new(&allocator, shape_of(name)?).map_err(err)?;
            binding.bind_output(name, &mut t).map_err(err)?;
            outputs.push(t);
        }
        Ok(Engine {
            _env: env,
            session,
            binding,
            input,
            outputs,
            decoder,
            in_w,
            in_h,
            rows: Vec::new(),
            compact: Vec::new(),
            draw_ns: 0,
            run_ns: 0,
            decode_ns: 0,
            frames: 0,
        })
    }

    /// Up to `max_poses` people in an RGBA frame (`stride` bytes per row)
    /// that needs `rotation` degrees (0 or 180) to be upright. None if the
    /// frame doesn't fit the native downscale (exactly 5/4 of the model
    /// input) or inference fails.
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
            // Padded rows: compact them first (the downscale reads packed rows).
            self.compact.resize(w * h * 4, 0);
            for y in 0..h {
                self.compact[y * w * 4..(y + 1) * w * 4]
                    .copy_from_slice(rgba.get(y * stride..y * stride + w * 4)?);
            }
            &self.compact
        };
        let (_, dst) = self.input.extract_tensor_mut();
        if !downscale_4_5(src, w, h, dst, rotation == 180, &mut self.rows) {
            return None;
        }
        let t1 = Instant::now();
        if let Err(e) = self.session.run_binding(&self.binding) {
            bevy::log::warn!("rustpipe: inference failed: {e}");
            return None;
        }
        let t2 = Instant::now();
        let [c, hm, o, r] = [0, 1, 2, 3].map(|i| self.outputs[i].extract_tensor().1);
        let poses = self.decoder.decode(
            &Heads {
                center: c,
                heatmap: hm,
                offset: o,
                regress: r,
            },
            max_poses,
            w as f32 / h as f32,
        );
        let t3 = Instant::now();
        self.draw_ns += (t1 - t0).as_nanos() as u64;
        self.run_ns += (t2 - t1).as_nanos() as u64;
        self.decode_ns += (t3 - t2).as_nanos() as u64;
        self.frames += 1;
        Some(poses)
    }

    /// "rust movenet: draw .. run .. decode .. ms/frame" since the last call.
    pub fn take_stats(&mut self) -> String {
        let n = self.frames.max(1) as f64;
        let s = format!(
            "rust movenet: draw {:.1} run {:.1} decode {:.1} ms/frame",
            self.draw_ns as f64 / 1e6 / n,
            self.run_ns as f64 / 1e6 / n,
            self.decode_ns as f64 / 1e6 / n
        );
        self.draw_ns = 0;
        self.run_ns = 0;
        self.decode_ns = 0;
        self.frames = 0;
        s
    }
}
