//! Graph surgery on ONNX models, for the NPU model pipeline
//! (tools/npu/build_models.sh, tools/npu/movenet/build_movenet.sh).
//!
//!   onnx-edit prune <in.onnx> <out.onnx> <output name> [...]
//!       Keeps only the named outputs and removes every node and
//!       initializer that no longer contributes to them (e.g. the pose
//!       landmark model's segmentation mask and world landmarks, which the
//!       game does not use). A misspelled output name is an error.
//!   onnx-edit cut-heads <movenet.onnx> <out.onnx> <W> <H>
//!       MoveNet MultiPose (from-tflite output) cut after its six head convs,
//!       fixed WxH input (the decoding moves to the CPU).
//!   onnx-edit prep <in.onnx> <out.onnx>
//!       Float input instead of uint8 + Cast; 2x size Resizes as scales.
//!   onnx-edit fold-norm <in.onnx> <out.onnx>
//!       Input normalization folded into the first conv (+ an exact Pad).
//!   onnx-edit slim <in.onnx> <out.onnx>
//!       kpt_regress average-pooled 2x2 to stride 8.
//!   onnx-edit s2d-stem <in.onnx> <out.onnx>
//!       First conv as SpaceToDepth + 2x2 conv; RGBA input.
//!   onnx-edit resize-to-conv <in.onnx> <out.onnx>
//!       2x bilinear Resize as tiling + DepthToSpace + edge pad + 3x3 blur.
//!   onnx-edit npu-io <in.onnx> <out.onnx> [--u8-input SCALE ZERO_POINT]
//!                    [--raw-output NAME]... [--batch N] [--rgba-input]
//!       uint8 input through a DequantizeLinear; outputs left quantized
//!       (scale / zero point in the metadata as NAME_scale,
//!       NAME_zero_point); static batch; RGBA input (zero 4th-channel
//!       weights).
//!   onnx-edit from-tflite <in.tflite> <out.onnx>
//!       LiteRT model to ONNX (opset 17), for the operators in the pose
//!       models (from_tflite.rs): the pipeline's TFLite-to-ONNX step.
//!   onnx-edit litert-model <in.onnx> <out.tflite>
//!       The MoveNet heads graph (fp16-rescale output, [1, H, W, 3] float
//!       input) as the LiteRT twin: uint8 RGBA input, NHWC float32
//!       (to_tflite.rs; what onnx2tf and TensorFlow's converter made).
//!   onnx-edit dump <model.onnx>
//!       Prints the graph: inputs, outputs, nodes, initializers, value infos.
//!
//! With `--features ort` (ONNX Runtime, the engine's onnxruntime.dll or
//! ORT_DYLIB_PATH):
//!   onnx-edit fold-shapes <in.onnx> <out.onnx>
//!       Batch 1, ONNX Runtime's basic graph optimizations, shape inference.
//!   onnx-edit compare <a.onnx> <b.onnx> [runs] [tolerance] [--inputs <x.npy>]
//!       Both models on the same fixed inputs (or on `runs` samples spread
//!       over a float32 .npy of model inputs, e.g. the calibration arrays:
//!       dynamic dims from the samples, an alpha channel dropped for an RGB
//!       model, values rounded for a uint8 one); the largest output
//!       difference, and the largest output value for scale.
//!   onnx-edit fp16-rescale <in.onnx> <out.onnx> <recording dir> [...]
//!       Where a depthwise conv feeds one 1x1 conv, scales the depthwise
//!       weights and bias down by a power of two and the 1x1 weights up,
//!       until those activations stay below 256 on 8 frames of each
//!       recording (exact; float16 GPU kernels overflowed on ~4600).
//!       Float model with a [1, H, W, 3] input of raw 0..255 RGB.
//!
//! Models are edited at the protobuf level: whatever a step does not
//! touch is written back byte for byte, and the value infos are inferred
//! with ONNX's shape inference rules (infer.rs).

// Recorded frames decoded and scaled as OpenCV does (shared with
// tools/pose-eval).
mod from_tflite;
#[cfg(feature = "ort")]
#[path = "../../pose-eval/src/image.rs"]
mod image;
mod infer;
#[cfg(feature = "ort")]
#[path = "../../pose-eval/src/jpeg.rs"]
mod jpeg;
mod model;
mod onnx;
mod pb;
mod repr;
#[cfg(feature = "ort")]
mod run;
mod steps;
mod to_tflite;

#[cfg(feature = "ort")]
fn with_ort(args: &[String]) -> Option<Result<(), String>> {
    Some(match (args[0].as_str(), args.len()) {
        ("fold-shapes", 3) => run::fold_shapes(&args[1], &args[2]),
        ("compare", _) if args.len() >= 3 => {
            let (pos, inputs) = match args.iter().position(|a| a == "--inputs") {
                Some(i) if i + 1 < args.len() => {
                    let mut p = args[..i].to_vec();
                    p.extend_from_slice(&args[i + 2..]);
                    (p, Some(args[i + 1].clone()))
                }
                _ => (args.to_vec(), None),
            };
            let num = |i: usize, d: f64| {
                pos.get(i)
                    .map_or(Ok(d), |s| s.parse::<f64>().map_err(|e| format!("{s}: {e}")))
            };
            num(3, 4.0).and_then(|r| {
                num(4, 0.0)
                    .and_then(|t| run::compare(&pos[1], &pos[2], r as u64, t, inputs.as_deref()))
            })
        }
        ("fp16-rescale", 4..) => run::fp16_rescale(&args[1], &args[2], &args[3..]),
        _ => return None,
    })
}

#[cfg(not(feature = "ort"))]
fn with_ort(args: &[String]) -> Option<Result<(), String>> {
    matches!(args[0].as_str(), "fold-shapes" | "compare" | "fp16-rescale")
        .then(|| Err("this step needs ONNX Runtime: build with --features ort".into()))
}

use model::*;
use std::process::ExitCode;

const USAGE: &str = "usage: onnx-edit prune <in.onnx> <out.onnx> <output name> [...]
       onnx-edit cut-heads <in.onnx> <out.onnx> <W> <H>
       onnx-edit prep|fold-norm|slim|s2d-stem|resize-to-conv <in.onnx> <out.onnx>
       onnx-edit npu-io <in.onnx> <out.onnx> [options]
       onnx-edit from-tflite <in.tflite> <out.onnx>
       onnx-edit litert-model <in.onnx> <out.tflite>
       onnx-edit dump <model.onnx>
       onnx-edit fold-shapes <in.onnx> <out.onnx>          (--features ort)
       onnx-edit compare <a.onnx> <b.onnx> [runs] [tol] [--inputs x.npy]  (--features ort)
       onnx-edit fp16-rescale <in.onnx> <out.onnx> <recording dir> [...]  (--features ort)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a = |i: usize| args[i].as_str();
    let int = |i: usize| {
        args[i]
            .parse::<i64>()
            .map_err(|e| format!("{}: {e}", args[i]))
    };
    let result = match (args.first().map(String::as_str), args.len()) {
        (Some("prune"), n) if n >= 4 => prune(a(1), a(2), &args[3..]),
        (Some("cut-heads"), 5) => {
            int(3).and_then(|w| int(4).and_then(|h| steps::cut_heads(a(1), a(2), w, h)))
        }
        (Some("prep"), 3) => steps::prep(a(1), a(2)),
        (Some("fold-norm"), 3) => steps::fold_norm(a(1), a(2)),
        (Some("slim"), 3) => steps::slim(a(1), a(2)),
        (Some("s2d-stem"), 3) => steps::s2d_stem(a(1), a(2)),
        (Some("resize-to-conv"), 3) => steps::resize_to_conv(a(1), a(2)),
        (Some("npu-io"), n) if n >= 3 => steps::npu_io(a(1), a(2), &args[3..]),
        (Some("from-tflite"), 3) => from_tflite::from_tflite(a(1), a(2)),
        (Some("litert-model"), 3) => to_tflite::litert_model(a(1), a(2)),
        (Some("dump"), 2) => dump(a(1)),
        (Some(_), _) => with_ort(&args).unwrap_or_else(|| Err(USAGE.into())),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("onnx-edit: {e}");
            ExitCode::FAILURE
        }
    }
}

fn prune(src: &str, dst: &str, keep: &[String]) -> Result<(), String> {
    let mut model = onnx::Model::load(src)?;
    let kept = onnx::prune_outputs(&mut model.graph, keep)?;
    model.save(dst)?;
    let mut names: Vec<&String> = keep.iter().collect();
    names.sort();
    names.dedup();
    println!("{kept} nodes kept for {names:?}: {dst}");
    Ok(())
}

fn show_value(v: &pb::Msg) -> String {
    let shape = |t: Ty| {
        let dims: Option<Vec<String>> = t.shape.map(|s| {
            s.iter()
                .map(|d| match d {
                    Dim::Val(v) => v.to_string(),
                    Dim::Param(p) => p.clone(),
                    Dim::Unknown => "?".into(),
                })
                .collect()
        });
        format!("elem {} {dims:?}", t.elem)
    };
    format!(
        "{} {}",
        v.string(V_NAME),
        Ty::of(v).map_or("untyped".into(), shape)
    )
}

fn dump(path: &str) -> Result<(), String> {
    let m = onnx::Model::load(path)?;
    let g = &m.graph;
    println!("opset {}", m.opset());
    for p in m.model.msgs(onnx::MODEL_METADATA)? {
        println!("metadata {} = {}", p.string(1), p.string(2));
    }
    g.inputs
        .iter()
        .for_each(|v| println!("input {}", show_value(v)));
    g.outputs
        .iter()
        .for_each(|v| println!("output {}", show_value(v)));
    for n in &g.nodes {
        let n = Node(n);
        let attrs: Vec<String> =
            n.0.msgs(N_ATTR)?
                .iter()
                .map(|a| {
                    let ints = varints(a, A_INTS);
                    let v = if !ints.is_empty() {
                        format!("{ints:?}")
                    } else if let Some(i) = varint(a, A_I) {
                        format!("{}", i as i64)
                    } else if a.bytes(A_S).next().is_some() {
                        a.string(A_S)
                    } else {
                        "?".into()
                    };
                    format!("{}={v}", a.string(A_NAME))
                })
                .collect();
        println!(
            "node {} [{}] {:?} -> {:?} {}",
            n.op(),
            n.name(),
            n.inputs(),
            n.outputs(),
            attrs.join(" ")
        );
    }
    for t in &g.inits {
        let t = Tensor::parse(t);
        println!("init {} type {} {:?}", t.name, t.dtype, t.dims);
    }
    g.value_info
        .iter()
        .for_each(|v| println!("vi {}", show_value(v)));
    Ok(())
}
