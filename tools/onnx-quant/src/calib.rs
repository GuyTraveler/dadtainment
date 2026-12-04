//! Min-max calibration (MinMaxCalibrater): the float model run by ONNX
//! Runtime on every calibration sample, with a ReduceMin and a ReduceMax
//! on each float activation; the range of a tensor is the smallest
//! minimum and the largest maximum over all samples (NaN ignored).

use crate::model::*;
use crate::npy::Npy;
use crate::onnx::Model;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor as OrtTensor;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// ONNX Runtime from ORT_DYLIB_PATH, else the engine's
/// target/onnxruntime-dml/onnxruntime.dll.
fn environment() -> Result<ort::environment::Environment, String> {
    let lib = std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/onnxruntime-dml/onnxruntime.dll")
        });
    ort::init_from(&lib)
        .map_err(|e| format!("{}: {e}", lib.display()))?
        .with_name("onnx-quant")
        .build()
        .map_err(err)
}

/// The tensors MinMaxCalibrater calibrates: float inputs and outputs of
/// the nodes of the given op types, initializers excepted.
pub fn tensors_to_calibrate(m: &Model, op_types: &HashSet<String>) -> Vec<String> {
    let g = &m.graph;
    let mut types: HashMap<String, i32> = HashMap::new();
    for v in g.value_info.iter().chain(&g.outputs).chain(&g.inputs) {
        if let Some(t) = Ty::of(v) {
            types.insert(v.string(V_NAME), t.elem);
        }
    }
    let inits: HashSet<String> = g.inits.iter().map(|t| t.string(T_NAME)).collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for n in &g.nodes {
        let n = Node(n);
        if !op_types.contains(&n.op()) {
            continue;
        }
        for t in n.inputs().into_iter().chain(n.outputs()) {
            let float = matches!(types.get(&t), Some(&e) if e == FLOAT || e == 10);
            if float && !inits.contains(&t) && seen.insert(t.clone()) {
                out.push(t);
            }
        }
    }
    out
}

/// The (min, max) of every tensor over the samples of `calib`.
pub fn min_max(
    m: &Model,
    tensors: &[String],
    calib: &str,
) -> Result<BTreeMap<String, (f32, f32)>, String> {
    let mut npy = Npy::open(calib)?;
    let mut aug = Model {
        model: m.model.clone(),
        graph: crate::onnx::Graph::parse(&m.graph.to_msg())?,
    };
    let g = &mut aug.graph;
    for t in tensors {
        for op in ["ReduceMin", "ReduceMax"] {
            let out = format!("{t}_{op}");
            g.nodes.push(node(
                op,
                &[t],
                &[&out],
                Some(&out),
                vec![("keepdims", Attr::Int(1))],
            ));
            g.outputs.push(value_info(&out, FLOAT, None));
        }
    }
    let input_name = m.graph.inputs[0].string(V_NAME);
    let env = environment()?;
    let mut session = Session::builder(&env)
        .map_err(err)?
        .with_optimization_level(GraphOptimizationLevel::Disable)
        .map_err(err)?
        .commit_from_memory(&aug.to_bytes())
        .map_err(err)?;
    let mut shape: Vec<i64> = vec![1];
    shape.extend(npy.shape[1..].iter().map(|&d| d as i64));
    let mut ranges: Vec<(f32, f32)> = vec![(f32::NAN, f32::NAN); tensors.len()];
    let mut row = Vec::new();
    for i in 0..npy.rows() {
        npy.row(i, &mut row)?;
        let x = OrtTensor::from_array((shape.clone(), std::mem::take(&mut row))).map_err(err)?;
        let outs = session
            .run(ort::inputs![input_name.as_str() => x])
            .map_err(err)?;
        for (k, t) in tensors.iter().enumerate() {
            let read = |op: &str| -> Result<f32, String> {
                let (_, d) = outs[format!("{t}_{op}").as_str()]
                    .try_extract_tensor::<f32>()
                    .map_err(err)?;
                d.first().copied().ok_or(format!("{t}: empty {op}"))
            };
            let (lo, hi) = (read("ReduceMin")?, read("ReduceMax")?);
            // numpy.nanmin / nanmax over the samples.
            let r = &mut ranges[k];
            if !lo.is_nan() && (r.0.is_nan() || lo < r.0) {
                r.0 = lo;
            }
            if !hi.is_nan() && (r.1.is_nan() || hi > r.1) {
                r.1 = hi;
            }
        }
    }
    Ok(tensors.iter().cloned().zip(ranges).collect())
}

/// Ranges as text, one tensor per line: name, min, max as float32 bits
/// (hex), so a saved calibration reloads exactly.
pub fn save_ranges(path: &str, r: &BTreeMap<String, (f32, f32)>) -> Result<(), String> {
    let text: String = r
        .iter()
        .map(|(k, (a, b))| format!("{:08x} {:08x} {k}\n", a.to_bits(), b.to_bits()))
        .collect();
    std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))
}

pub fn load_ranges(path: &str) -> Result<BTreeMap<String, (f32, f32)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = BTreeMap::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let mut parts = line.splitn(3, ' ');
        let mut bits = || -> Result<f32, String> {
            let s = parts.next().ok_or(format!("{path}: bad line {line}"))?;
            u32::from_str_radix(s, 16)
                .map(f32::from_bits)
                .map_err(|e| format!("{path}: {s}: {e}"))
        };
        let (a, b) = (bits()?, bits()?);
        let name = parts.next().ok_or(format!("{path}: bad line {line}"))?;
        out.insert(name.to_string(), (a, b));
    }
    Ok(out)
}
