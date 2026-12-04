//! The Snapdragon 855/865 Hexagon DSP model's 8-bit quantization
//! (tools/hexagon/build_model.py's port): Google's AI Edge Quantizer
//! (ai-edge-quantizer 0.10.1, Apache-2.0) with its `static_wi8_ai8` recipe,
//! as that script ran it, followed by the script's own input/output edit.
//!
//! - Calibration ranges: each activation's per-frame min and max over the
//!   calibration frames, averaged (numpy's pairwise float64 mean), on
//!   LiteRT (`litert.rs`); the quantizer's own calibration only found
//!   which tensors need ranges, and every one of them was replaced by
//!   these means.
//! - Quantization (the quantizer's params_generator, its min/max uniform
//!   quantization and transformation instructions, followed for the ops
//!   of this model: CONV_2D, DEPTHWISE_CONV_2D, ADD, SUB, MUL,
//!   STRIDED_SLICE, RESIZE_BILINEAR, AVERAGE_POOL_2D; CAST stays float):
//!   activations int8 asymmetric per tensor; convolution weights int8
//!   symmetric per channel (narrow range); biases int32 at input scale x
//!   weight scale; other constants as activations; ops whose output must
//!   keep the input's scale (slice, resize, pooling) do. A constant shared
//!   by ops that need different parameters is duplicated (`_duplicated_N`)
//!   for all but its last consumer. A float tensor feeding a quantized op
//!   gets a QUANTIZE op.
//! - float_io: the uint8 RGBA input goes straight into the QUANTIZE (the
//!   CAST removed, input scale 1 / zero point 0), and each int8 output gets
//!   a DEQUANTIZE to a float tensor of the output's name.
//! The arithmetic follows numpy's float32 / float64 dtypes as the Python
//! code had them, so the model is the same bytes.

use crate::litert::{Frames, Runner};
use crate::{Buffer, Model, Operator, OperatorCode, Quantization, Tensor, op_code, tensor_type};
use std::collections::HashMap;

/// The activations' per-frame extremes, averaged over the frames:
/// (min(mean of mins, 0), max(mean of maxes, 0)), as float32.
fn ranges(
    m: &Model,
    lib: &str,
    frames_path: &str,
    threads: i32,
) -> Result<HashMap<i32, (f32, f32)>, String> {
    let sg = &m.subgraphs.as_ref().unwrap()[0];
    let tensors = sg.tensors.as_deref().unwrap_or(&[]);
    let inputs = sg.inputs.as_deref().unwrap_or(&[]);
    let watch: Vec<i32> = (0..tensors.len() as i32)
        .filter(|&i| {
            let t = &tensors[i as usize];
            t.ty == tensor_type::FLOAT32
                && t.shape.as_ref().is_some_and(|s| s.len() == 4)
                && m.buffer_data(t.buffer).is_empty()
                && !inputs.contains(&i)
        })
        .collect();
    let mut runner = Runner::new(lib, m, &watch, threads)?;
    let mut frames = Frames::open(frames_path, crate::hexagon::FRAME_BYTES)?;
    let mut lo: Vec<Vec<f64>> = vec![Vec::new(); watch.len()];
    let mut hi: Vec<Vec<f64>> = vec![Vec::new(); watch.len()];
    let mut buf = Vec::new();
    for _ in 0..frames.count {
        frames.next_into(&mut buf)?;
        runner.run(&buf)?;
        for k in 0..watch.len() {
            let v = runner.watched_f32(k);
            let mn = v.iter().fold(f32::INFINITY, |a, &x| a.min(x));
            let mx = v.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
            lo[k].push(mn as f64);
            hi[k].push(mx as f64);
        }
    }
    let mean = |v: &[f64]| (0.0 + pairwise(v)) / v.len() as f64;
    // Python's min(x, 0.0) / max(x, 0.0): x unless 0.0 is strictly smaller / larger.
    Ok(watch
        .iter()
        .enumerate()
        .map(|(k, &t)| {
            let (a, b) = (mean(&lo[k]), mean(&hi[k]));
            let a = if 0.0 < a { 0.0 } else { a };
            let b = if 0.0 > b { 0.0 } else { b };
            (t, (a as f32, b as f32))
        })
        .collect())
}

/// numpy's pairwise summation (np.add.reduce of a contiguous float64 array).
fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut s = 0.0;
        for &v in a {
            s += v;
        }
        s
    } else if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[i..] {
            s += v;
        }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// UniformQuantParams (the fields this model uses).
#[derive(Clone, Debug, PartialEq)]
struct QParams {
    num_bits: u32,
    quantized_dimension: Option<usize>,
    scale: Vec<f32>,
    zero_point: Vec<i64>,
    symmetric: bool,
    /// The quantized constant, little-endian bytes.
    quantized_data: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Trans {
    NoQuantize,
    AddQuantize,
    AddDequantize,
    QuantizeTensor,
}

/// OpToTensorParams: one op's view of a tensor (op: None for the virtual
/// input/output ops).
#[derive(Clone, Debug)]
struct OpParams {
    op: Option<usize>,
    trans: Trans,
    params: Option<QParams>,
}

#[derive(Clone, Debug, Default)]
struct TensorParams {
    producer: Option<OpParams>,
    consumers: Vec<OpParams>,
}

/// TensorQuantizationConfig: activations (int8 asymmetric per tensor) or
/// weights (int8 symmetric per channel).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Config {
    Activation,
    Weight,
}

/// numpy's `np.rint` on float32 (round half to even).
fn rint(x: f32) -> f32 {
    x.round_ties_even()
}

/// numpy's float32 -> int32 `astype` on x86-64: out-of-range values give
/// INT_MIN (cvttss2si's "integer indefinite").
fn to_i32(x: f32) -> i32 {
    if x.is_nan() || !(-2147483648.0..2147483648.0).contains(&x) {
        i32::MIN
    } else {
        x as i32
    }
}

struct Ctx<'a> {
    m: &'a Model,
    tensors: &'a [Tensor],
    qsv: HashMap<i32, (f32, f32)>,
    cache: HashMap<(u32, Config), QParams>,
    results: HashMap<i32, TensorParams>,
    conv: i32,
    dw: i32,
}

impl Ctx<'_> {
    fn content(&self, t: i32) -> Option<Vec<f32>> {
        let d = self.m.buffer_data(self.tensors[t as usize].buffer);
        (!d.is_empty()).then(|| {
            d.chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        })
    }

    fn shape(&self, t: i32) -> Vec<usize> {
        self.tensors[t as usize]
            .shape
            .iter()
            .flatten()
            .map(|&d| d as usize)
            .collect()
    }

    /// TFL_OP_TO_WEIGHT_QUANTIZED_DIM.
    fn weight_dim(&self, code: i32) -> Option<usize> {
        if code == self.conv {
            Some(0)
        } else if code == self.dw {
            Some(3)
        } else {
            None
        }
    }

    /// naive_min_max_quantize.get_tensor_quant_params.
    fn tensor_params(&self, t: i32, code: i32, cfg: Config) -> Result<QParams, String> {
        let content = self.content(t);
        let shape = self.shape(t);
        // Per-channel (weights of a convolution) or per-tensor min/max.
        let (qdim, mins, maxs): (Option<usize>, Vec<f32>, Vec<f32>) = match self.qsv.get(&t) {
            Some(&(a, b)) if content.is_none() => (None, vec![a], vec![b]),
            _ => {
                let c = content.as_ref().ok_or_else(|| {
                    format!(
                        "no calibration range for {}",
                        self.tensors[t as usize].name.as_deref().unwrap_or("")
                    )
                })?;
                // init_tensor_min_max: the op's weight granularity
                // (per channel) along the op's weight dimension, if any.
                let dim = self.weight_dim(code);
                match dim {
                    Some(d) => {
                        let n = shape[d];
                        let stride: usize = shape[d + 1..].iter().product();
                        let mut mn = vec![f32::INFINITY; n];
                        let mut mx = vec![f32::NEG_INFINITY; n];
                        for (i, &x) in c.iter().enumerate() {
                            let k = (i / stride) % n;
                            mn[k] = mn[k].min(x);
                            mx[k] = mx[k].max(x);
                        }
                        (Some(d), mn, mx)
                    }
                    None => {
                        let mn = c.iter().fold(f32::INFINITY, |a, &x| a.min(x));
                        let mx = c.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
                        (None, vec![mn], vec![mx])
                    }
                }
            }
        };
        let (scale, zp): (Vec<f32>, Vec<i64>) = match cfg {
            Config::Weight => mins
                .iter()
                .zip(&maxs)
                .map(|(&a, &b)| {
                    let bound = a.abs().max(b.abs()).max(1e-9f32);
                    (bound / 127.0f32, 0)
                })
                .unzip(),
            Config::Activation => mins
                .iter()
                .zip(&maxs)
                .map(|(&a, &b)| {
                    let bmax = b.max(0.0);
                    let bmin = a.min(0.0);
                    let bound = (bmax - bmin).max(1e-9f32);
                    let scale = bound / 255.0f32;
                    let zp = rint(-128.0f32 - bmin / scale);
                    (scale, zp as i8 as i64)
                })
                .unzip(),
        };
        // get_weight_quantized_dim: only for per-channel (weight) configs.
        let quantized_dimension = if cfg == Config::Weight { qdim } else { None };
        let quantized_data = content.map(|c| {
            let stride: usize = quantized_dimension.map_or(1, |d| shape[d + 1..].iter().product());
            let n = scale.len();
            let mut out = Vec::with_capacity(c.len());
            for (i, &x) in c.iter().enumerate() {
                let k = if n == 1 { 0 } else { (i / stride) % n };
                // ret = x / scale + zp, rounded, clipped (narrow for symmetric).
                let v = rint(x / scale[k] + zp[k] as f32);
                let v = match cfg {
                    Config::Weight => v.clamp(-127.0, 127.0),
                    Config::Activation => v.clamp(-128.0, 127.0),
                };
                out.push(v as i8 as u8);
            }
            out
        });
        Ok(QParams {
            num_bits: 8,
            quantized_dimension,
            scale,
            zero_point: zp,
            symmetric: cfg == Config::Weight,
            quantized_data,
        })
    }

    /// _get_tensor_transformation_params_wrapper (+ get_tensor_transformations
    /// for an integer op with activations quantized).
    fn materialize(
        &mut self,
        t: i32,
        op: Option<usize>,
        code: i32,
        inbound: bool,
        params: Option<QParams>,
    ) -> Result<OpParams, String> {
        let is_const = self.content(t).is_some();
        let cfg = if is_const && (code == self.conv || code == self.dw) {
            Config::Weight
        } else {
            Config::Activation
        };
        let params = match params {
            Some(p) => p,
            None => {
                let key = (self.tensors[t as usize].buffer, cfg);
                match is_const.then(|| self.cache.get(&key).cloned()).flatten() {
                    Some(p) => p,
                    None => {
                        let p = self.tensor_params(t, code, cfg)?;
                        if is_const {
                            self.cache.insert(key, p.clone());
                        }
                        p
                    }
                }
            }
        };
        let trans = match (inbound, is_const) {
            (true, true) => Trans::QuantizeTensor,
            (true, false) => Trans::AddQuantize,
            (false, _) => Trans::AddDequantize,
        };
        Ok(OpParams {
            op,
            trans,
            params: Some(params),
        })
    }

    fn add(&mut self, t: i32, inbound: bool, p: OpParams) -> Result<(), String> {
        let e = self.results.entry(t).or_default();
        if inbound {
            e.consumers.push(p);
        } else {
            if e.producer.is_some() {
                return Err("a tensor with two producers".into());
            }
            e.producer = Some(p);
        }
        Ok(())
    }

    fn no_quant(&mut self, op: Option<usize>, ins: &[i32], outs: &[i32]) -> Result<(), String> {
        let p = OpParams {
            op,
            trans: Trans::NoQuantize,
            params: None,
        };
        for &t in ins.iter().filter(|&&t| t >= 0) {
            self.add(t, true, p.clone())?;
        }
        for &t in outs.iter().filter(|&&t| t >= 0) {
            self.add(t, false, p.clone())?;
        }
        Ok(())
    }

    /// common_utils.materialize_standard_op (+ the fc_conv bias), in the
    /// order Python appends the tensors' params.
    fn standard_op(
        &mut self,
        op: Option<usize>,
        code: i32,
        ins: &[i32],
        outs: &[i32],
        same_as_input: bool,
        ignore: &[usize],
        bias: Option<usize>,
    ) -> Result<(), String> {
        let float = |c: &Ctx, t: i32| c.tensors[t as usize].ty == tensor_type::FLOAT32;
        let keep_in: Vec<(usize, i32)> = ins
            .iter()
            .enumerate()
            .filter(|&(i, &t)| t >= 0 && !ignore.contains(&i) && float(self, t))
            .map(|(i, &t)| (i, t))
            .collect();
        let keep_out: Vec<i32> = outs
            .iter()
            .copied()
            .filter(|&t| t >= 0 && float(self, t))
            .collect();
        let mut done: Vec<(i32, bool, OpParams)> = Vec::new();
        if keep_in.is_empty() && keep_out.is_empty() {
        } else if same_as_input {
            if keep_in.len() != 1 {
                return Err("same-scale op with several inputs".into());
            }
            let (_, t_in) = keep_in[0];
            let pin = self.materialize(t_in, op, code, true, None)?;
            let params = pin.params.clone();
            done.push((t_in, true, pin));
            for &t in &keep_out {
                if self.content(t).is_some() {
                    return Err("constant output".into());
                }
                let p = self.materialize(t, op, code, false, params.clone())?;
                done.push((t, false, p));
                let q = *self
                    .qsv
                    .get(&t_in)
                    .ok_or("no range for a same-scale input")?;
                self.qsv.insert(t, q);
            }
        } else {
            for &(_, t) in &keep_in {
                let p = self.materialize(t, op, code, true, None)?;
                done.push((t, true, p));
            }
            for &t in &keep_out {
                let p = self.materialize(t, op, code, false, None)?;
                done.push((t, false, p));
            }
        }
        // Ignored tensors: NO_QUANTIZE for this op.
        let noq = OpParams {
            op,
            trans: Trans::NoQuantize,
            params: None,
        };
        // _merge_materialized_tensors keeps the op's input order.
        let mut ordered: Vec<(i32, bool, OpParams)> = Vec::new();
        let mut it = done.into_iter();
        for (i, &t) in ins.iter().enumerate() {
            if t < 0 {
                continue;
            }
            if keep_in.iter().any(|&(k, _)| k == i) {
                ordered.push(it.next().unwrap());
            } else {
                // Ignored (the bias is replaced by its own params below).
                ordered.push((t, true, noq.clone()));
            }
        }
        for &t in outs.iter().filter(|&&t| t >= 0) {
            if keep_out.contains(&t) {
                ordered.push(it.next().unwrap());
            } else {
                ordered.push((t, false, noq.clone()));
            }
        }
        if let Some(b) = bias.filter(|&b| b < ins.len() && ins[b] >= 0) {
            // symmetric_quantize_bias_tensor: int32, scale input x weight.
            let tb = ins[b];
            let in_p = ordered[0]
                .2
                .params
                .clone()
                .ok_or("bias: unquantized input")?;
            let w_p = ordered[1]
                .2
                .params
                .clone()
                .ok_or("bias: unquantized weights")?;
            let content = self.content(tb).ok_or("bias is not constant")?;
            let scale: Vec<f32> = w_p.scale.iter().map(|&w| in_p.scale[0] * w).collect();
            let mut data = Vec::with_capacity(content.len() * 4);
            for (i, &x) in content.iter().enumerate() {
                let s = scale[if scale.len() == 1 { 0 } else { i }];
                let v = rint(x / s).clamp(-2147483648.0, 2147483648.0);
                data.extend_from_slice(&to_i32(v).to_le_bytes());
            }
            let n = scale.len();
            let p = QParams {
                num_bits: 32,
                quantized_dimension: (n != 1).then_some(0),
                scale,
                zero_point: vec![0; n],
                symmetric: true,
                quantized_data: Some(data),
            };
            let pos = ins[..b].iter().filter(|&&t| t >= 0).count();
            ordered[pos].2 = OpParams {
                op,
                trans: Trans::QuantizeTensor,
                params: Some(p),
            };
        }
        for (t, inbound, p) in ordered {
            self.add(t, inbound, p)?;
        }
        Ok(())
    }
}

/// tools/hexagon/build_model.py: `float_from` (ops from that index kept
/// float) is only supported past the last op (the shipped model's 999).
pub fn hexagon_model(
    src: &Model,
    lib: &str,
    frames: &str,
    float_from: usize,
    threads: i32,
) -> Result<Model, String> {
    let n_ops = src.subgraphs.as_ref().unwrap()[0]
        .operators
        .as_ref()
        .map_or(0, Vec::len);
    if float_from < n_ops {
        return Err(format!(
            "--float-from {float_from}: keeping ops float is not ported (the model has {n_ops} ops)"
        ));
    }
    let qsv = ranges(src, lib, frames, threads)?;
    let mut m = quantize(src, qsv)?;
    float_io(&mut m)?;
    Ok(m)
}

fn quantize(src: &Model, qsv: HashMap<i32, (f32, f32)>) -> Result<Model, String> {
    let sg = &src.subgraphs.as_ref().unwrap()[0];
    if src.subgraphs.as_ref().unwrap().len() != 1 {
        return Err("only single-subgraph models are supported".into());
    }
    let ops: Vec<Operator> = sg.operators.clone().unwrap_or_default();
    let tensors = sg.tensors.as_deref().unwrap_or(&[]);
    let c = |n: &str| op_code(n).unwrap();
    let mut ctx = Ctx {
        m: src,
        tensors,
        qsv,
        cache: HashMap::new(),
        results: HashMap::new(),
        conv: c("CONV_2D"),
        dw: c("DEPTHWISE_CONV_2D"),
    };
    // ParamsGenerator: the ops in order, then the virtual input and output ops.
    for (i, op) in ops.iter().enumerate() {
        let code = src.op_code(op);
        let (ins, outs) = (op.ins(), op.outs());
        match crate::op_name(code).unwrap_or("") {
            "CONV_2D" | "DEPTHWISE_CONV_2D" => {
                ctx.standard_op(Some(i), code, ins, outs, false, &[2], Some(2))?
            }
            "ADD" | "SUB" | "MUL" => ctx.standard_op(Some(i), code, ins, outs, false, &[], None)?,
            "STRIDED_SLICE" => ctx.standard_op(Some(i), code, ins, outs, true, &[1, 2, 3], None)?,
            "RESIZE_BILINEAR" => ctx.standard_op(Some(i), code, ins, outs, true, &[1], None)?,
            "AVERAGE_POOL_2D" => ctx.standard_op(Some(i), code, ins, outs, true, &[], None)?,
            "CAST" => ctx.no_quant(Some(i), ins, outs)?,
            other => return Err(format!("op {i} ({other}) is not supported by this port")),
        }
    }
    let g_in = sg.inputs.clone().unwrap_or_default();
    let g_out = sg.outputs.clone().unwrap_or_default();
    ctx.standard_op(None, -1, &[], &g_in, false, &[], None)?;
    ctx.standard_op(None, -1, &g_out, &[], false, &[], None)?;
    let results = std::mem::take(&mut ctx.results);

    // Consumers of each tensor (op ids; -1 for a graph output), as the
    // instruction generator sees them.
    let mut m = src.clone();
    let mut new_ops: Vec<(usize, Operator)> = Vec::new();
    // buffer_to_tensors order: buffers by first use, tensors in index order.
    let mut by_buffer: Vec<(u32, Vec<i32>)> = Vec::new();
    for (i, t) in tensors.iter().enumerate() {
        match by_buffer.iter_mut().find(|(b, _)| *b == t.buffer) {
            Some((_, v)) => v.push(i as i32),
            None => by_buffer.push((t.buffer, vec![i as i32])),
        }
    }
    for (b, ts) in &by_buffer {
        if *b != 0 && ts.len() > 1 {
            return Err("tensors sharing a constant buffer are not supported".into());
        }
    }
    let quant_code = add_op_code(&mut m, c("QUANTIZE"));
    for (_, ts) in &by_buffer {
        for &t in ts {
            let Some(p) = results.get(&t) else { continue };
            apply(&mut m, t, p, quant_code, &mut new_ops)?;
        }
    }
    // Inserted ops go right before their first consumer (in processing order).
    let sgm = &mut m.subgraphs.as_mut().unwrap()[0];
    let old = sgm.operators.take().unwrap_or_default();
    let mut out = Vec::with_capacity(old.len() + new_ops.len());
    for (i, op) in old.into_iter().enumerate() {
        for (at, nop) in &new_ops {
            if *at == i {
                out.push(nop.clone());
            }
        }
        out.push(op);
    }
    sgm.operators = Some(out);
    Ok(m)
}

/// transformation_utils.add_op_code.
fn add_op_code(m: &mut Model, code: i32) -> u32 {
    let codes = m.operator_codes.get_or_insert_with(Vec::new);
    if let Some(i) = codes.iter().position(|c| c.builtin_code == code) {
        return i as u32;
    }
    codes.push(OperatorCode {
        deprecated_builtin_code: 0,
        custom_code: None,
        version: 1,
        builtin_code: code,
    });
    (codes.len() - 1) as u32
}

/// quantize_tensor: the tensor's type, quantization and (constants) data.
fn quantize_tensor(m: &mut Model, t: i32, p: &QParams) {
    let buffer = m.subgraphs.as_ref().unwrap()[0].tensors.as_ref().unwrap()[t as usize].buffer;
    if buffer != 0
        && let Some(d) = &p.quantized_data
    {
        m.buffers.as_mut().unwrap()[buffer as usize].data = Some(d.clone());
    }
    let tensor = &mut m.subgraphs.as_mut().unwrap()[0].tensors.as_mut().unwrap()[t as usize];
    tensor.quantization = Some(Quantization {
        scale: Some(p.scale.clone()),
        zero_point: Some(p.zero_point.clone()),
        quantized_dimension: p.quantized_dimension.unwrap_or(0) as i32,
        ..Default::default()
    });
    tensor.ty = if p.num_bits == 32 {
        tensor_type::INT32
    } else {
        tensor_type::INT8
    };
}

/// One tensor's transformation instructions (the generator's vertical and
/// horizontal grouping, for the cases this model has), applied.
fn apply(
    m: &mut Model,
    t: i32,
    p: &TensorParams,
    quant_code: u32,
    new_ops: &mut Vec<(usize, Operator)>,
) -> Result<(), String> {
    let name = m.subgraphs.as_ref().unwrap()[0].tensors.as_ref().unwrap()[t as usize]
        .name
        .clone()
        .unwrap_or_default();
    // Horizontal groups of consumers: same first transformation and params.
    let mut groups: Vec<(Trans, Option<QParams>, Vec<Option<usize>>)> = Vec::new();
    for c in &p.consumers {
        match groups
            .iter_mut()
            .find(|(tr, pa, _)| *tr == c.trans && *pa == c.params)
        {
            Some(g) => g.2.push(c.op),
            None => groups.push((c.trans, c.params.clone(), vec![c.op])),
        }
    }
    let producer = p.producer.as_ref();
    match producer.map(|p| p.trans) {
        Some(Trans::AddDequantize) => {
            // A quantized op's output: DQ + Q with the same params cancel.
            let pp = producer.unwrap().params.clone();
            for (tr, pa, _) in &groups {
                if *tr != Trans::AddQuantize || *pa != pp {
                    return Err(format!("{name}: requantization is not supported"));
                }
            }
            quantize_tensor(m, t, pp.as_ref().unwrap());
        }
        _ => {
            let is_const = !m
                .buffer_data(
                    m.subgraphs.as_ref().unwrap()[0].tensors.as_ref().unwrap()[t as usize].buffer,
                )
                .is_empty();
            let active: Vec<_> = groups
                .iter()
                .filter(|(tr, _, _)| *tr != Trans::NoQuantize)
                .collect();
            if is_const {
                if active.iter().any(|(tr, _, _)| *tr != Trans::QuantizeTensor) {
                    return Err(format!("{name}: unexpected constant transformation"));
                }
                if groups.len() != active.len() && !active.is_empty() {
                    return Err(format!("{name}: constant both float and quantized"));
                }
                // Different params per consumer: all but the last group get
                // a duplicate tensor (and buffer) of the float constant.
                let n = active.len();
                for (k, (_, pa, cons)) in active.iter().enumerate() {
                    let target = if k + 1 < n {
                        duplicate_tensor(m, t, cons)
                    } else {
                        t
                    };
                    quantize_tensor(m, target, pa.as_ref().unwrap());
                }
            } else {
                for (tr, pa, cons) in &active {
                    if *tr != Trans::AddQuantize {
                        return Err(format!("{name}: unexpected transformation"));
                    }
                    // quant_insert: a QUANTIZE to a new "<name>_quantized".
                    let sg = &mut m.subgraphs.as_mut().unwrap()[0];
                    let tensors = sg.tensors.as_mut().unwrap();
                    let src = &tensors[t as usize];
                    let new_t = Tensor {
                        shape: src.shape.clone(),
                        ty: tensor_type::FLOAT32,
                        buffer: 0,
                        name: Some(format!("{name}_quantized")),
                        ..Default::default()
                    };
                    tensors.push(new_t);
                    let nt = (tensors.len() - 1) as i32;
                    quantize_tensor(m, nt, pa.as_ref().unwrap());
                    let sg = &mut m.subgraphs.as_mut().unwrap()[0];
                    let mut first = usize::MAX;
                    for c in cons.iter() {
                        let ci = c.ok_or("QUANTIZE before a graph output is not supported")?;
                        first = first.min(ci);
                        for x in sg.operators.as_mut().unwrap()[ci]
                            .inputs
                            .iter_mut()
                            .flatten()
                        {
                            if *x == t {
                                *x = nt;
                            }
                        }
                    }
                    new_ops.push((
                        first,
                        Operator {
                            opcode_index: quant_code,
                            inputs: Some(vec![t]),
                            outputs: Some(vec![nt]),
                            ..Default::default()
                        },
                    ));
                }
            }
        }
    }
    Ok(())
}

/// duplicate_tensor: a copy of a constant (new buffer) for these consumers.
fn duplicate_tensor(m: &mut Model, t: i32, consumers: &[Option<usize>]) -> i32 {
    let src = m.subgraphs.as_ref().unwrap()[0].tensors.as_ref().unwrap()[t as usize].clone();
    let data = m.buffer_data(src.buffer).to_vec();
    let buffers = m.buffers.get_or_insert_with(Vec::new);
    buffers.push(Buffer {
        data: Some(data),
        offset: 0,
        size: 0,
    });
    let b = (buffers.len() - 1) as u32;
    let sg = &mut m.subgraphs.as_mut().unwrap()[0];
    let tensors = sg.tensors.as_mut().unwrap();
    let nt = tensors.len() as i32;
    tensors.push(Tensor {
        shape: src.shape.clone(),
        ty: src.ty,
        buffer: b,
        name: Some(format!(
            "{}_duplicated_{nt}",
            src.name.as_deref().unwrap_or("")
        )),
        ..Default::default()
    });
    for c in consumers.iter().flatten() {
        if let Some(ins) = sg.operators.as_mut().unwrap()[*c].inputs.as_mut()
            && let Some(x) = ins.iter_mut().find(|x| **x == t)
        {
            *x = nt;
        }
    }
    nt
}

/// build_model.py's float_io: uint8 input straight into QUANTIZE; a
/// DEQUANTIZE after each 8-bit output.
fn float_io(m: &mut Model) -> Result<(), String> {
    let cast = op_code("CAST").unwrap();
    let quant = op_code("QUANTIZE").unwrap();
    let dequant = op_code("DEQUANTIZE").unwrap();
    let codes: Vec<i32> = m
        .operator_codes
        .iter()
        .flatten()
        .map(|c| (c.deprecated_builtin_code as i32).max(c.builtin_code))
        .collect();
    let sg = &mut m.subgraphs.as_mut().unwrap()[0];
    let inp = sg.inputs.as_ref().unwrap()[0];
    let ops = sg.operators.as_mut().unwrap();
    let ci = ops
        .iter()
        .position(|o| o.ins() == [inp] && codes[o.opcode_index as usize] == cast);
    if let Some(ci) = ci {
        let cast_out = ops[ci].outs()[0];
        if let Some(qi) = ops
            .iter()
            .position(|o| o.ins() == [cast_out] && codes[o.opcode_index as usize] == quant)
        {
            sg.tensors.as_mut().unwrap()[inp as usize].quantization = Some(Quantization {
                scale: Some(vec![1.0]),
                zero_point: Some(vec![0]),
                ..Default::default()
            });
            ops[qi].inputs = Some(vec![inp]);
            ops.remove(ci);
        }
    }
    let deq = match codes.iter().position(|&c| c == dequant) {
        Some(i) => i as u32,
        None => {
            let codes = m.operator_codes.get_or_insert_with(Vec::new);
            codes.push(OperatorCode {
                deprecated_builtin_code: dequant as i8,
                custom_code: None,
                version: 1,
                builtin_code: dequant,
            });
            (codes.len() - 1) as u32
        }
    };
    let outputs = m.subgraphs.as_ref().unwrap()[0]
        .outputs
        .clone()
        .unwrap_or_default();
    let mut remap: HashMap<i32, i32> = HashMap::new();
    for old in outputs.iter().copied() {
        let src = m.subgraphs.as_ref().unwrap()[0].tensors.as_ref().unwrap()[old as usize].clone();
        if src.ty == tensor_type::FLOAT32 {
            continue;
        }
        let buffers = m.buffers.get_or_insert_with(Vec::new);
        buffers.push(Buffer::default());
        let b = (buffers.len() - 1) as u32;
        let sg = &mut m.subgraphs.as_mut().unwrap()[0];
        let tensors = sg.tensors.as_mut().unwrap();
        tensors[old as usize].name =
            Some(format!("{}_quantized", src.name.as_deref().unwrap_or("")));
        tensors.push(Tensor {
            shape: src.shape.clone(),
            shape_signature: src.shape_signature.clone(),
            ty: tensor_type::FLOAT32,
            name: src.name.clone(),
            buffer: b,
            ..Default::default()
        });
        let nt = (tensors.len() - 1) as i32;
        sg.operators.as_mut().unwrap().push(Operator {
            opcode_index: deq,
            inputs: Some(vec![old]),
            outputs: Some(vec![nt]),
            ..Default::default()
        });
        remap.insert(old, nt);
    }
    let sg = &mut m.subgraphs.as_mut().unwrap()[0];
    sg.outputs = Some(outputs.iter().map(|o| *remap.get(o).unwrap_or(o)).collect());
    for sd in m.signature_defs.iter_mut().flatten() {
        for tm in sd.outputs.iter_mut().flatten() {
            if let Some(&n) = remap.get(&(tm.tensor_index as i32)) {
                tm.tensor_index = n as u32;
            }
        }
    }
    Ok(())
}
