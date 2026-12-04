//! ONNX models through ONNX Runtime on the CPU (the engine's
//! onnxruntime.dll, or ORT_DYLIB_PATH), as the Python scripts' runners:
//! uint8 inputs fed bytes, and outputs left quantized by `onnx-edit
//! npu-io` dequantized with the scale / zero point in the metadata.

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, Tensor, TensorElementType};
use std::path::PathBuf;

pub fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub fn environment() -> Result<ort::environment::Environment, String> {
    let lib = std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/onnxruntime-dml/onnxruntime.dll")
        });
    ort::init_from(&lib)
        .map_err(|e| format!("{}: {e}", lib.display()))?
        .with_name("pose-eval")
        .build()
        .map_err(err)
}

pub struct Output {
    pub name: String,
    pub shape: Vec<i64>,
    /// (scale, zero point) from the metadata, for raw quantized outputs.
    pub quant: Option<(f32, f32)>,
    /// Element type: b'f' float32, b'b' uint8, b'u' uint16, b'i' int16.
    pub kind: u8,
}

pub struct Model {
    session: Session,
    pub input: String,
    pub input_u8: bool,
    pub input_shape: Vec<i64>,
    pub outputs: Vec<Output>,
}

/// One output: shape, the values as float32 (dequantized), and the raw
/// bytes as the model wrote them.
pub struct Out {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
    pub raw: Vec<u8>,
}

impl Model {
    /// `threads`: intra-op threads (0: ONNX Runtime's default);
    /// `no_opt`: no graph optimizations (QDQ pairs run as written).
    pub fn open(
        env: &ort::environment::Environment,
        path: &str,
        threads: usize,
        no_opt: bool,
    ) -> Result<Model, String> {
        let mut b = Session::builder(env).map_err(err)?;
        if threads > 0 {
            b = b.with_intra_threads(threads).map_err(err)?;
        }
        if no_opt {
            b = b
                .with_optimization_level(GraphOptimizationLevel::Disable)
                .map_err(err)?;
        }
        let session = b
            .commit_from_file(path)
            .map_err(|e| format!("{path}: {e}"))?;
        let i = session.inputs().first().ok_or("no input")?;
        let input = i.name().to_string();
        let input_u8 = i.dtype().tensor_type() == Some(TensorElementType::Uint8);
        let input_shape: Vec<i64> = i
            .dtype()
            .tensor_shape()
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        let meta = session.metadata().map_err(err)?;
        let outputs = session
            .outputs()
            .iter()
            .map(|o| {
                let name = o.name().to_string();
                let num = |k: String| meta.custom(&k).and_then(|v| v.trim().parse::<f64>().ok());
                let quant = match (
                    num(format!("{name}_scale")),
                    num(format!("{name}_zero_point")),
                ) {
                    (Some(s), Some(z)) => Some((s as f32, z as f32)),
                    _ => None,
                };
                let kind = match o.dtype().tensor_type() {
                    Some(TensorElementType::Uint8) => b'b',
                    Some(TensorElementType::Uint16) => b'u',
                    Some(TensorElementType::Int16) => b'i',
                    _ => b'f',
                };
                Output {
                    shape: o
                        .dtype()
                        .tensor_shape()
                        .map(|s| s.iter().copied().collect())
                        .unwrap_or_default(),
                    name,
                    quant,
                    kind,
                }
            })
            .collect();
        drop(meta);
        Ok(Model {
            session,
            input,
            input_u8,
            input_shape,
            outputs,
        })
    }

    /// Runs on one input: float32 values, or bytes for a uint8 input.
    pub fn run(
        &mut self,
        shape: &[usize],
        f32_input: Option<&[f32]>,
        u8_input: Option<&[u8]>,
    ) -> Result<Vec<Out>, String> {
        let shape: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let value: DynValue = if self.input_u8 {
            let data = u8_input.ok_or("the model takes uint8 input")?.to_vec();
            Tensor::from_array((shape, data)).map_err(err)?.into_dyn()
        } else {
            let data = f32_input.ok_or("the model takes float input")?.to_vec();
            Tensor::from_array((shape, data)).map_err(err)?.into_dyn()
        };
        let outs = self
            .session
            .run(ort::inputs![self.input.as_str() => value])
            .map_err(err)?;
        let mut result = Vec::new();
        for o in &self.outputs {
            let v = &outs[o.name.as_str()];
            let (shape, values, raw): (Vec<usize>, Vec<f32>, Vec<u8>) =
                if let Ok((s, d)) = v.try_extract_tensor::<f32>() {
                    (
                        s.iter().map(|&d| d as usize).collect(),
                        d.to_vec(),
                        d.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    )
                } else if let Ok((s, d)) = v.try_extract_tensor::<u8>() {
                    (
                        s.iter().map(|&d| d as usize).collect(),
                        d.iter().map(|&x| x as f32).collect(),
                        d.to_vec(),
                    )
                } else if let Ok((s, d)) = v.try_extract_tensor::<u16>() {
                    (
                        s.iter().map(|&d| d as usize).collect(),
                        d.iter().map(|&x| x as f32).collect(),
                        d.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    )
                } else if let Ok((s, d)) = v.try_extract_tensor::<i16>() {
                    (
                        s.iter().map(|&d| d as usize).collect(),
                        d.iter().map(|&x| x as f32).collect(),
                        d.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    )
                } else {
                    return Err(format!("{}: output type not handled", o.name));
                };
            let values = match o.quant {
                Some((s, z)) => values.into_iter().map(|q| (q - z) * s).collect(),
                None => values,
            };
            result.push(Out { shape, values, raw });
        }
        Ok(result)
    }
}
