//! LiteRT (.tflite) model tool for the NPU model pipeline
//! (tools/npu/build_models.sh, tools/npu/movenet/build_movenet.sh).
//!
//!   tflite-io densify <in.tflite> <out.tflite>
//!       fp16 and sparse weights unpacked to dense float32 constants (the
//!       DEQUANTIZE / DENSIFY operators evaluated and removed), unused
//!       tensors and buffers dropped, a serving_default signature added.
//!       The same bytes tools/npu/densify.py (archived) wrote.
//!   tflite-io dump <model.tflite>
//!       Operators (with options), inputs, outputs and an operator count.
//!   tflite-io tensors <model.tflite>
//!       Every tensor: type, shape, buffer, name, quantization scales and
//!       zero points.
//!   tflite-io rewrite <in.tflite> <out.tflite>
//!       Read and written back unchanged (a check of the reader/writer).
//!   tflite-io equalize <in.tflite> <out.tflite> <frames.bin> [--act-alpha A]
//!                      [--prune-only] [--litert LIB] [--threads N]
//!       The Hexagon DSP model's float rewrite (tools/hexagon/equalize.py's
//!       port, `hexagon.rs`): dead channels zeroed, cross-layer weight
//!       equalization. frames.bin: `pose-eval frames bin`.
//!   tflite-io hexagon-quantize <float.tflite> <out.tflite> <frames.bin>
//!                      [--float-from N] [--litert LIB] [--threads N]
//!       Its static int8 quantization (tools/hexagon/build_model.py's port,
//!       `quantize.rs`: AI Edge Quantizer's static_wi8_ai8 recipe), uint8
//!       RGBA input, float outputs.
//! The last two run the float model on LiteRT's CPU kernels (`litert.rs`):
//! LIB is libLiteRt.dll / .so or its folder (default: $LITERT_LIB).

use std::collections::BTreeMap;
use std::process::ExitCode;
use tflite_io::{Model, Value, op_name};

const USAGE: &str = "usage: tflite-io densify <in.tflite> <out.tflite>
       tflite-io dump <model.tflite>
       tflite-io tensors <model.tflite>
       tflite-io rewrite <in.tflite> <out.tflite>
       tflite-io equalize <in.tflite> <out.tflite> <frames.bin> [--act-alpha A] [--prune-only]
                          [--litert LIB] [--threads N]
       tflite-io hexagon-quantize <float.tflite> <out.tflite> <frames.bin> [--float-from N]
                          [--litert LIB] [--threads N]";

/// Splits `--name value` / `--name=value` / `--flag` options from the
/// positional arguments.
fn options(args: &[&str]) -> (Vec<String>, BTreeMap<String, String>) {
    let mut pos = Vec::new();
    let mut opts = BTreeMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i];
        if let Some(name) = a.strip_prefix("--") {
            if let Some((k, v)) = name.split_once('=') {
                opts.insert(k.to_string(), v.to_string());
            } else if name == "prune-only" {
                opts.insert(name.to_string(), String::new());
            } else if i + 1 < args.len() {
                opts.insert(name.to_string(), args[i + 1].to_string());
                i += 1;
            } else {
                opts.insert(name.to_string(), String::new());
            }
        } else {
            pos.push(a.to_string());
        }
        i += 1;
    }
    (pos, opts)
}

fn num<T: std::str::FromStr>(opts: &BTreeMap<String, String>, k: &str, d: T) -> Result<T, String> {
    match opts.get(k) {
        Some(v) => v.parse().map_err(|_| format!("--{k}: not a number: {v}")),
        None => Ok(d),
    }
}

fn hexagon(cmd: &str, args: &[&str]) -> Result<(), String> {
    let (pos, opts) = options(args);
    let [src, dst, frames] = pos.as_slice() else {
        return Err(USAGE.into());
    };
    let lib = tflite_io::litert::lib_path(opts.get("litert").map(String::as_str))?;
    let threads = num(&opts, "threads", 8)?;
    let mut m = Model::load(src)?;
    // As the Python steps read their input (ai-edge-litert flatbuffer_utils).
    tflite_io::hexagon::compact_buffers(&mut m);
    if cmd == "equalize" {
        let o = tflite_io::hexagon::EqualizeOptions {
            prune_only: opts.contains_key("prune-only"),
            act_alpha: num(&opts, "act-alpha", 0.0)?,
            threads,
        };
        tflite_io::hexagon::equalize(&mut m, &lib, frames, &o)?;
    } else {
        let float_from = num(&opts, "float-from", usize::MAX)?;
        m = tflite_io::quantize::hexagon_model(&m, &lib, frames, float_from, threads)?;
    }
    m.save(dst)?;
    println!("{dst}");
    Ok(())
}

fn densify(src: &str, dst: &str) -> Result<(), String> {
    let mut m = Model::load(src)?;
    let r = tflite_io::densify::densify(&mut m)?;
    m.save(dst)?;
    println!(
        "{src}: replaced {} unpack ops, {} ops remain -> {dst}",
        r.replaced, r.remaining
    );
    Ok(())
}

fn dump(path: &str) -> Result<(), String> {
    let m = Model::load(path)?;
    for (si, sub) in m.subgraphs.iter().flatten().enumerate() {
        let tensors = sub.tensors.as_deref().unwrap_or(&[]);
        let desc = |i: i32| -> String {
            if i < 0 {
                return "-".into();
            }
            let t = &tensors[i as usize];
            let konst = if m.buffer_data(t.buffer).is_empty() {
                ""
            } else {
                " const"
            };
            format!(
                "{i}:{} {:?} t{}{konst}",
                t.name.as_deref().unwrap_or(""),
                t.shape.as_deref().unwrap_or(&[]),
                t.ty
            )
        };
        println!("subgraph {si} {}", sub.name.as_deref().unwrap_or(""));
        for &i in sub.inputs.iter().flatten() {
            println!("input {}", desc(i));
        }
        for &i in sub.outputs.iter().flatten() {
            println!("output {}", desc(i));
        }
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for op in sub.operators.iter().flatten() {
            let code = m.op_code(op);
            let name = op_name(code).map_or(format!("op{code}"), str::to_string);
            *counts.entry(name.clone()).or_default() += 1;
            let mut opts = String::new();
            for o in [&op.builtin_options, &op.builtin_options_2]
                .into_iter()
                .flatten()
            {
                for (f, v) in o.def.fields.iter().zip(&o.values) {
                    let v = match v {
                        Some(Value::Int(x)) => x.to_string(),
                        Some(Value::Float(x)) => x.to_string(),
                        Some(Value::Str(s)) => format!("{s:?}"),
                        Some(Value::Vec(b)) => format!("{} bytes", b.len()),
                        None => continue,
                    };
                    opts.push_str(&format!(" {}={v}", f.name));
                }
            }
            let ins: Vec<String> = op.ins().iter().map(|&i| desc(i)).collect();
            let outs: Vec<String> = op.outs().iter().map(|&i| desc(i)).collect();
            println!(
                "op {name}{opts} [{}] -> [{}]",
                ins.join(", "),
                outs.join(", ")
            );
        }
        let counts: Vec<String> = counts.iter().map(|(k, v)| format!("{k} {v}")).collect();
        println!("ops: {}", counts.join(", "));
    }
    Ok(())
}

/// One line per tensor: index, type, shape, buffer (and its size), name,
/// and every quantization scale and zero point (for comparing models).
fn tensors(path: &str) -> Result<(), String> {
    let m = Model::load(path)?;
    for (si, sub) in m.subgraphs.iter().flatten().enumerate() {
        for (i, t) in sub.tensors.iter().flatten().enumerate() {
            let mut q = String::new();
            if let Some(qp) = &t.quantization {
                if let Some(s) = &qp.scale {
                    q.push_str(&format!(" scale={s:?}"));
                }
                if let Some(z) = &qp.zero_point {
                    q.push_str(&format!(" zp={z:?}"));
                }
                if let Some(v) = &qp.min {
                    q.push_str(&format!(" min={v:?}"));
                }
                if let Some(v) = &qp.max {
                    q.push_str(&format!(" max={v:?}"));
                }
                if qp.quantized_dimension != 0 {
                    q.push_str(&format!(" dim={}", qp.quantized_dimension));
                }
            }
            println!(
                "{si}:{i} t{} {:?} b{}({}) {}{q}",
                t.ty,
                t.shape.as_deref().unwrap_or(&[]),
                t.buffer,
                m.buffer_data(t.buffer).len(),
                t.name.as_deref().unwrap_or("")
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match a.as_slice() {
        ["densify", src, dst] => densify(src, dst),
        ["dump", path] => dump(path),
        ["tensors", path] => tensors(path),
        ["rewrite", src, dst] => Model::load(src).and_then(|m| m.save(dst)),
        [cmd @ ("equalize" | "hexagon-quantize"), rest @ ..] => hexagon(cmd, rest),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tflite-io: {e}");
            ExitCode::FAILURE
        }
    }
}
