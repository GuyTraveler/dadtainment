//! QDQ quantization of a float ONNX model for ONNX Runtime's QNN (Hexagon
//! NPU) execution provider, for the NPU model pipeline
//! (tools/npu/build_models.sh, tools/npu/movenet/build_movenet.sh).
//!
//!   onnx-quant <in.onnx> <calib.npy> <out.onnx> [--a8]
//!              [--output-type NAME TYPE]... [--ranges FILE]
//!
//! What ONNX Runtime's Python tooling did with
//! `get_qnn_qdq_config(calibrate_method=MinMax, weight_type=QInt8,
//! weight_symmetric=True, per_channel=True)` and `quantize` (1.23.2),
//! reproduced byte for byte:
//!
//! - QNN pre-processing (unnamed nodes named qnn_preproc_node_N);
//! - min-max calibration over the float32 samples of calib.npy (one
//!   model run each; the array is read a sample at a time);
//! - 8-bit signed symmetric per-channel weights (Conv), 16-bit unsigned
//!   activations (8-bit with --a8), int32 biases, a minimum real range of
//!   0.0001, Clip/Relu folded into the producer's quantization;
//! - --output-type NAME TYPE: graph output NAME quantized as TYPE (u8,
//!   i8, u16, i16) instead, with the type conversions before it that the
//!   mixed-precision fixer adds;
//! - Q/DQ nodes and initializers with ONNX Runtime's names and order,
//!   in the com.microsoft domain when a 16-bit type is used (opset < 21).
//!
//! --ranges FILE reads the calibrated ranges from FILE if it exists and
//! writes them there otherwise (min, max as float32 bits, tensor name).
//!
//! Calibration runs ONNX Runtime's CPU execution provider with graph
//! optimizations off (ORT_DYLIB_PATH, else the engine's
//! target/onnxruntime-dml/onnxruntime.dll).
//!
//! Not ported: percentile and entropy calibration (not offered), and,
//! refused with an error rather than guessed, the Gelu / LpNormalization /
//! SpaceToDepth fusions of QNN pre-processing and the QDQ rules of ops
//! these models lack (MatMul, Gemm, Resize, Split, Gather, Where,
//! normalizations).
//!
//! The quantization logic is a port of ONNX Runtime's Python quantization
//! tool (onnxruntime/python/tools/quantization, v1.23.2; Copyright (c)
//! Microsoft Corporation, MIT License).

#[allow(dead_code)]
#[path = "../../onnx-edit/src/infer.rs"]
mod infer;
#[allow(dead_code)]
#[path = "../../onnx-edit/src/model.rs"]
mod model;
#[allow(dead_code)]
#[path = "../../onnx-edit/src/onnx.rs"]
mod onnx;
#[allow(dead_code)]
#[path = "../../onnx-edit/src/pb.rs"]
mod pb;

mod calib;
mod npy;
mod prep;
mod qdq;
mod qmath;

use model::Node;
use qmath::QType;
use std::collections::HashSet;
use std::process::ExitCode;

const USAGE: &str = "usage: onnx-quant <in.onnx> <calib.npy> <out.onnx> [--a8] \
                     [--output-type NAME u8|i8|u16|i16]... [--ranges FILE]";

struct Args {
    src: String,
    calib: String,
    dst: String,
    a8: bool,
    outputs: Vec<(String, QType)>,
    ranges: Option<String>,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut pos = Vec::new();
    let mut a = Args {
        src: String::new(),
        calib: String::new(),
        dst: String::new(),
        a8: false,
        outputs: Vec::new(),
        ranges: None,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--a8" => a.a8 = true,
            "--output-type" => {
                let (name, t) = (args.get(i + 1), args.get(i + 2));
                let (Some(name), Some(t)) = (name, t) else {
                    return Err(USAGE.into());
                };
                a.outputs.push((name.clone(), QType::parse(t)?));
                i += 2;
            }
            "--ranges" => {
                a.ranges = Some(args.get(i + 1).ok_or(USAGE)?.clone());
                i += 1;
            }
            s if s.starts_with("--") => return Err(format!("{s}: unknown option\n{USAGE}")),
            s => pos.push(s.to_string()),
        }
        i += 1;
    }
    let [src, calib, dst] = <[String; 3]>::try_from(pos).map_err(|_| USAGE.to_string())?;
    (a.src, a.calib, a.dst) = (src, calib, dst);
    Ok(a)
}

fn run(a: &Args) -> Result<(), String> {
    let mut m = onnx::Model::load(&a.src)?;
    let activation = if a.a8 { QType::U8 } else { QType::U16 };
    if prep::qnn_preprocess(&mut m)? {
        eprintln!("{}: unnamed nodes named (QNN pre-processing)", a.src);
    }
    // get_qnn_qdq_config: every op type but Cast is quantized.
    let op_types: HashSet<String> = m
        .graph
        .nodes
        .iter()
        .map(|n| Node(n).op())
        .filter(|op| op != "Cast")
        .collect();
    // quantize_static works on the shape-inferred model.
    prep::shape_infer(&mut m)?;
    let mut init = prep::Overrides::default();
    for (name, t) in &a.outputs {
        if !m
            .graph
            .outputs
            .iter()
            .any(|o| o.string(model::V_NAME) == *name)
        {
            return Err(format!("{name}: not a graph output"));
        }
        init.entry(name).quant_type = Some(*t);
    }
    let overrides = prep::qnn_overrides(&m, init, activation)?;
    let ranges = match &a.ranges {
        Some(f) if std::path::Path::new(f).exists() => calib::load_ranges(f)?,
        _ => {
            let tensors = calib::tensors_to_calibrate(&m, &op_types);
            let r = calib::min_max(&m, &tensors, &a.calib)?;
            if let Some(f) = &a.ranges {
                calib::save_ranges(f, &r)?;
            }
            r
        }
    };
    let settings = qdq::Settings {
        activation,
        weight: QType::I8,
        per_channel: true,
        weight_symmetric: true,
        activation_symmetric: false,
        min_real_range: Some(0.0001),
        op_types,
        overrides,
    };
    let q = qdq::Quantizer::new(m, settings, ranges)?.quantize_model()?;
    q.save(&a.dst)?;
    let outs: Vec<String> = a
        .outputs
        .iter()
        .map(|(n, t)| format!("{n} {t:?}"))
        .collect();
    println!(
        "{} -> {} ({} activations{})",
        a.src,
        a.dst,
        if a.a8 { "8-bit" } else { "16-bit" },
        if outs.is_empty() {
            String::new()
        } else {
            format!("; outputs {}", outs.join(", "))
        }
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args).and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("onnx-quant: {e}");
            ExitCode::FAILURE
        }
    }
}
