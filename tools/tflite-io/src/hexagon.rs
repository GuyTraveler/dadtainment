//! The Snapdragon 855/865 Hexagon DSP model's float rewrite
//! (tools/hexagon/equalize.py's port): per-channel weight equalization
//! (Nagel et al. 2019, "Data-Free Quantization Through Weight
//! Equalization and Bias Correction", cross-layer scaling) on the float
//! LiteRT MoveNet heads model, after zeroing dead channels.
//!
//! TensorFlow's Hexagon delegate passes each layer's per-channel weight
//! scales to the DSP relative to the largest, floored at 1/1024; in this
//! model the largest is often a dead channel (ReLU/ReLU6 output 0 on every
//! calibration frame) with huge weights. Dead channels get weights 0 and
//! bias -1 (still always 0). Then, for each convolution P whose output
//! feeds exactly one convolution Q, channel i of P is scaled by s_i and Q's
//! weights on that channel by 1/s_i: the same function. Through a ReLU6
//! that holds while s_i times the channel's largest activation stays below
//! 6 (checked on calibration frames, with a margin); without one, any
//! positive scale is exact, and `act_alpha` evens out the channels'
//! activation ranges instead.
//!
//! The arithmetic follows the Python original's numpy dtypes (float32
//! where it stayed float32, float64 products rounded once to float32), so
//! the output is the same bytes.

use crate::litert::{Frames, Runner};
use crate::{Model, Operator, op_code};

pub const FRAME_BYTES: usize = 288 * 512 * 4;
/// Target: every channel's weight range at least this fraction of the layer's largest.
const TARGET_RATIO: f32 = 1.0 / 16.0;
/// Activations scaled through a ReLU6 stay below 6 / MARGIN.
const MARGIN: f32 = 1.5;
const RELU: i64 = 1;
const RELU6: i64 = 3;

pub struct EqualizeOptions {
    pub prune_only: bool,
    pub act_alpha: f64,
    pub threads: i32,
}

/// What ai-edge-litert's `flatbuffer_utils.read_model_from_bytearray`
/// does to a model it reads (`_compact_buffers_array`): every buffer with
/// neither data nor a size becomes buffer 0 (a fresh empty one), the
/// others keep their order. The Python steps all read models this way, so
/// their outputs have no per-tensor empty buffers.
pub fn compact_buffers(m: &mut Model) {
    let Some(old) = m.buffers.take() else {
        return;
    };
    let mut map = vec![0u32; old.len()];
    let mut buffers = vec![crate::Buffer::default()];
    for (k, b) in old.into_iter().enumerate() {
        if b.data.is_some() || b.size != 0 {
            map[k] = buffers.len() as u32;
            buffers.push(b);
        }
    }
    m.buffers = Some(buffers);
    for sg in m.subgraphs.iter_mut().flatten() {
        for t in sg.tensors.iter_mut().flatten() {
            t.buffer = map[t.buffer as usize];
        }
    }
    for md in m.metadata.iter_mut().flatten() {
        md.buffer = map[md.buffer as usize];
    }
}

/// A constant tensor's float32 values and shape.
fn arr(m: &Model, t: i32) -> (Vec<f32>, Vec<usize>) {
    let sg = &m.subgraphs.as_ref().unwrap()[0];
    let tensor = &sg.tensors.as_ref().unwrap()[t as usize];
    let data = m.buffer_data(tensor.buffer);
    let v = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let shape = tensor.shape.iter().flatten().map(|&d| d as usize).collect();
    (v, shape)
}

fn put(m: &mut Model, t: i32, v: &[f32]) {
    let buf = m.subgraphs.as_ref().unwrap()[0].tensors.as_ref().unwrap()[t as usize].buffer;
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    m.buffers.as_mut().unwrap()[buf as usize].data = Some(bytes);
}

fn fused_act(op: &Operator) -> i64 {
    op.builtin_options
        .as_ref()
        .map_or(0, |o| o.int("fused_activation_function"))
}

/// Per-channel largest |value| of a weight tensor: conv [Cout, kh, kw, Cin]
/// along axis 0, depthwise [1, kh, kw, C] along axis 3.
fn channel_range(w: &[f32], shape: &[usize], conv: bool) -> Vec<f32> {
    if conv {
        let per = w.len() / shape[0];
        (0..shape[0])
            .map(|c| {
                w[c * per..(c + 1) * per]
                    .iter()
                    .fold(0f32, |a, &x| a.max(x.abs()))
            })
            .collect()
    } else {
        let c = shape[3];
        let mut r = vec![0f32; c];
        for (i, &x) in w.iter().enumerate() {
            r[i % c] = r[i % c].max(x.abs());
        }
        r
    }
}

fn max_f32(v: &[f32]) -> f32 {
    v.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x))
}

/// numpy's `array ** alpha` for a float64 array (its fast paths for
/// exponents 1, 2 and 0.5, else C's pow).
fn powf_np(x: f64, alpha: f64) -> f64 {
    if alpha == 1.0 {
        x
    } else if alpha == 2.0 {
        x * x
    } else if alpha == 0.5 {
        x.sqrt()
    } else {
        x.powf(alpha)
    }
}

/// Channel scales, float32 or float64 as numpy had them.
enum Scales {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl Scales {
    fn get(&self, i: usize) -> f64 {
        match self {
            Scales::F32(v) => v[i] as f64,
            Scales::F64(v) => v[i],
        }
    }
    fn len(&self) -> usize {
        match self {
            Scales::F32(v) => v.len(),
            Scales::F64(v) => v.len(),
        }
    }
    /// `x * s` (or `x / s`) as numpy computes it into a float32 array.
    fn apply(&self, x: f32, i: usize, divide: bool) -> f32 {
        match self {
            Scales::F32(v) => {
                if divide {
                    x / v[i]
                } else {
                    x * v[i]
                }
            }
            Scales::F64(v) => {
                if divide {
                    (x as f64 / v[i]) as f32
                } else {
                    (x as f64 * v[i]) as f32
                }
            }
        }
    }
}

/// tools/hexagon/equalize.py: `frames` is a `pose-eval frames bin` file.
pub fn equalize(
    m: &mut Model,
    lib: &str,
    frames_path: &str,
    o: &EqualizeOptions,
) -> Result<(), String> {
    let conv = op_code("CONV_2D").unwrap();
    let dw = op_code("DEPTHWISE_CONV_2D").unwrap();
    let ops: Vec<Operator> = m.subgraphs.as_ref().unwrap()[0]
        .operators
        .clone()
        .unwrap_or_default();
    let sg_outputs: Vec<i32> = m.subgraphs.as_ref().unwrap()[0]
        .outputs
        .clone()
        .unwrap_or_default();
    // Builtin code per operator-code index (the model is edited below).
    let op_codes: Vec<i32> = m
        .operator_codes
        .iter()
        .flatten()
        .map(|c| c.code())
        .collect();
    let code = |op: &Operator| op_codes[op.opcode_index as usize];
    let mut consumers: std::collections::HashMap<i32, Vec<usize>> = Default::default();
    for (i, op) in ops.iter().enumerate() {
        for &t in op.ins() {
            consumers.entry(t).or_default().push(i);
        }
    }
    let mut pairs: Vec<(usize, usize, i64)> = Vec::new();
    for (i, p) in ops.iter().enumerate() {
        let pc = code(p);
        if pc != conv && pc != dw {
            continue;
        }
        let out = p.outs()[0];
        let users = consumers.get(&out).cloned().unwrap_or_default();
        if users.len() != 1 || sg_outputs.contains(&out) {
            continue;
        }
        let q = &ops[users[0]];
        let qc = code(q);
        if (qc != conv && qc != dw) || q.ins()[0] != out {
            continue;
        }
        let (_, qs) = arr(m, q.ins()[1]);
        if qc == conv && (qs[1], qs[2]) != (1, 1) {
            continue;
        }
        if qc == dw {
            let (_, ps) = arr(m, p.ins()[1]);
            if qs[3] != ps[if pc == conv { 0 } else { 3 }] {
                continue;
            }
        }
        pairs.push((i, users[0], fused_act(p)));
    }

    // Each convolution's per-channel largest activation over the frames.
    let mut watched: Vec<usize> = pairs.iter().map(|p| p.0).collect();
    for (i, op) in ops.iter().enumerate() {
        let c = code(op);
        if (c == conv || c == dw) && matches!(fused_act(op), RELU | RELU6) {
            watched.push(i);
        }
    }
    watched.sort();
    watched.dedup();
    let watch_tensors: Vec<i32> = watched.iter().map(|&i| ops[i].outs()[0]).collect();
    let mut runner = Runner::new(lib, m, &watch_tensors, o.threads)?;
    let mut frames = Frames::open(frames_path, FRAME_BYTES)?;
    let channels: Vec<usize> = watched
        .iter()
        .map(|&i| {
            let t = &m.subgraphs.as_ref().unwrap()[0].tensors.as_ref().unwrap()
                [ops[i].outs()[0] as usize];
            *t.shape.as_ref().unwrap().last().unwrap() as usize
        })
        .collect();
    let mut peak: Vec<Vec<f32>> = channels.iter().map(|&c| vec![0f32; c]).collect();
    let mut buf = Vec::new();
    for _ in 0..frames.count {
        frames.next_into(&mut buf)?;
        runner.run(&buf)?;
        for (k, pk) in peak.iter_mut().enumerate() {
            let c = channels[k];
            for (j, x) in runner.watched_f32(k).iter().enumerate() {
                let a = x.abs();
                if a > pk[j % c] {
                    pk[j % c] = a;
                }
            }
        }
    }
    drop(runner);
    let peak_of = |i: usize| -> &Vec<f32> { &peak[watched.iter().position(|&w| w == i).unwrap()] };

    // Dead channels: weights 0, bias -1.
    for &i in &watched {
        let p = &ops[i];
        if !matches!(fused_act(p), RELU | RELU6) || p.ins().len() < 3 || p.ins()[2] < 0 {
            continue;
        }
        let pk = peak_of(i);
        let dead: Vec<bool> = pk.iter().map(|&x| x == 0.0).collect();
        let n_dead = dead.iter().filter(|&&d| d).count();
        if n_dead == 0 {
            continue;
        }
        let (mut pw, ps) = arr(m, p.ins()[1]);
        let (mut pb, _) = arr(m, p.ins()[2]);
        if code(p) == conv {
            let per = pw.len() / ps[0];
            for (c, &d) in dead.iter().enumerate() {
                if d {
                    pw[c * per..(c + 1) * per].fill(0.0);
                }
            }
        } else {
            let c = ps[3];
            for (j, w) in pw.iter_mut().enumerate() {
                if dead[j % c] {
                    *w = 0.0;
                }
            }
        }
        for (c, &d) in dead.iter().enumerate() {
            if d {
                pb[c] = -1.0;
            }
        }
        put(m, p.ins()[1], &pw);
        put(m, p.ins()[2], &pb);
        println!("op {i}: {n_dead} of {} channels dead, zeroed", dead.len());
    }
    if o.prune_only {
        return Ok(());
    }

    for &(i, j, act) in &pairs {
        let (p, q) = (&ops[i], &ops[j]);
        let p_conv = code(p) == conv;
        let (mut pw, ps) = arr(m, p.ins()[1]);
        let rng = channel_range(&pw, &ps, p_conv);
        let rmax = max_f32(&rng);
        let top = TARGET_RATIO * rmax;
        let mut s32: Vec<f32> = rng
            .iter()
            .map(|&r| (top / r.max(1e-12f32)).max(1.0))
            .collect();
        let pk = peak_of(i);
        let s = if o.act_alpha > 0.0 && (act == 0 || act == RELU) {
            let pk64: Vec<f64> = pk.iter().map(|&x| (x as f64).max(1e-6)).collect();
            let pkmax = pk64.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x));
            let mut s: Vec<f64> = pk64
                .iter()
                .map(|&x| powf_np(pkmax / x, o.act_alpha))
                .collect();
            let rs: Vec<f64> = rng.iter().zip(&s).map(|(&r, &s)| r as f64 * s).collect();
            let rsmax = rs.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x));
            for (k, sk) in s.iter_mut().enumerate() {
                let w_ratio = rs[k] / rsmax;
                if w_ratio < 1.0 / 64.0 {
                    *sk = *sk * (1.0 / 64.0) / w_ratio.max(1e-12);
                }
                *sk = sk.clamp(1.0 / 256.0, 256.0);
            }
            Scales::F64(s)
        } else if act == RELU6 {
            for (k, sk) in s32.iter_mut().enumerate() {
                let lim = (6.0f32 / (MARGIN * pk[k].max(1e-12f32))).max(1.0);
                *sk = sk.min(lim);
            }
            Scales::F32(s32)
        } else if act != 0 && act != RELU {
            continue;
        } else {
            Scales::F32(s32)
        };
        // Dead channels keep their scale.
        let s = match s {
            Scales::F32(mut v) => {
                for (k, x) in v.iter_mut().enumerate() {
                    if pk[k] == 0.0 {
                        *x = 1.0;
                    }
                }
                Scales::F32(v)
            }
            Scales::F64(mut v) => {
                for (k, x) in v.iter_mut().enumerate() {
                    if pk[k] == 0.0 {
                        *x = 1.0;
                    }
                }
                Scales::F64(v)
            }
        };
        let n = s.len();
        if (0..n).all(|k| s.get(k) == 1.0) {
            continue;
        }
        let before = rng.iter().map(|&r| r / rmax).fold(f32::INFINITY, f32::min);
        if p_conv {
            let per = pw.len() / ps[0];
            for (idx, w) in pw.iter_mut().enumerate() {
                *w = s.apply(*w, idx / per, false);
            }
        } else {
            for (idx, w) in pw.iter_mut().enumerate() {
                *w = s.apply(*w, idx % n, false);
            }
        }
        put(m, p.ins()[1], &pw);
        if p.ins().len() > 2 && p.ins()[2] >= 0 {
            let (mut pb, _) = arr(m, p.ins()[2]);
            for (k, b) in pb.iter_mut().enumerate() {
                *b = s.apply(*b, k, false);
            }
            put(m, p.ins()[2], &pb);
        }
        // Q's input channel (1x1 conv) or channel (depthwise): axis 3.
        let (mut qw, _) = arr(m, q.ins()[1]);
        for (idx, w) in qw.iter_mut().enumerate() {
            *w = s.apply(*w, idx % n, true);
        }
        put(m, q.ins()[1], &qw);
        let (new, _) = arr(m, p.ins()[1]);
        let nr = channel_range(&new, &ps, p_conv);
        let nmax = max_f32(&nr);
        let after = nr.iter().map(|&r| r / nmax).fold(f32::INFINITY, f32::min);
        let scaled = (0..n).filter(|&k| s.get(k) != 1.0).count();
        let smin = (0..n).map(|k| s.get(k)).fold(f64::INFINITY, f64::min);
        let smax = (0..n).map(|k| s.get(k)).fold(f64::NEG_INFINITY, f64::max);
        println!(
            "op {i} -> {j}: {scaled} channels scaled (x{smin:.3}..x{smax:.3}); min channel ratio {before:.5} -> {after:.5}"
        );
    }
    Ok(())
}
