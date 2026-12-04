//! LiteRT (.tflite) to ONNX (opset 17), for the operators in the pose
//! models: MediaPipe's BlazePose detector and landmark models and MoveNet
//! MultiPose (with its in-graph decoding). The port of the pipeline's
//! tf2onnx step; the graph it makes has tf2onnx's shape, so the editing
//! steps downstream find what they expect:
//!
//! - nodes in the model's operator order, each named after its TFLite
//!   output tensor (the output keeps that name too), graph inputs and
//!   outputs named and shaped as in the TFLite model (dynamic dims from
//!   the shape signature);
//! - NHWC tensors are transposed to NCHW where an operator needs it
//!   (convolutions, pooling, Resize, DepthToSpace) and only transposed
//!   back where an operator needs NHWC (reshapes, slicing, the graph
//!   outputs); element-wise operators, Pad and Concat run in whichever
//!   layout their inputs have; where a transpose would only move size-1
//!   dims (1x1 spatial, or one channel) it is a Reshape, or nothing before
//!   a Reshape;
//! - fused activations as a separate Relu / Clip node (Relu6: Clip 0..6);
//! - SAME padding as explicit pads when the spatial size is known, else
//!   auto_pad SAME_UPPER; a 2x bilinear Resize with a constant size as
//!   scales [1, 1, 2, 2], a computed size as sizes.
//!
//! Integer tensors keep their TFLite types (int32); a Cast to int64 is
//! added where an ONNX operator needs int64 (shapes, indices, repeats).
//!
//! Checked against tf2onnx 1.17.0 on the three models: the BlazePose
//! graphs have the same nodes and operator counts, MoveNet's is identical
//! after `cut-heads` + `fold-shapes` (its decoding is laid out
//! differently), and all outputs match tf2onnx's bit for bit on the
//! calibration inputs. Node and initializer names are the TFLite ones
//! rather than tf2onnx's generated ones.

use crate::model::*;
use crate::onnx;
use crate::pb::Msg;
use std::collections::{HashMap, HashSet};
use tflite_io::schema::tensor_type as tt;
use tflite_io::{Model as Tfl, Operator, Options, op_name};

const BOOL: i32 = 9;
const FLOAT16: i32 = 10;
const DOUBLE: i32 = 11;

fn onnx_type(t: i8) -> Result<i32, String> {
    Ok(match t {
        tt::FLOAT32 => FLOAT,
        tt::FLOAT16 => FLOAT16,
        tt::INT32 => INT32,
        tt::UINT8 => UINT8,
        tt::INT64 => INT64,
        tt::BOOL => BOOL,
        tt::INT16 => INT16,
        tt::INT8 => INT8,
        tt::FLOAT64 => DOUBLE,
        tt::UINT16 => UINT16,
        _ => return Err(format!("TFLite tensor type {t} has no ONNX mapping")),
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Layout {
    Nhwc,
    Nchw,
}

/// A computed tensor: its ONNX name and layout (NCHW only for rank 4).
#[derive(Clone)]
struct Val {
    name: String,
    layout: Layout,
}

const TO_NCHW: [i64; 4] = [0, 3, 1, 2];
const TO_NHWC: [i64; 4] = [0, 2, 3, 1];

/// Permutes a rank-4 NHWC array's elements to NCHW.
fn permute_nchw(raw: &[u8], dims: &[i64], es: usize) -> (Vec<u8>, Vec<i64>) {
    let (n, h, w, c) = (
        dims[0] as usize,
        dims[1] as usize,
        dims[2] as usize,
        dims[3] as usize,
    );
    let mut out = vec![0u8; raw.len()];
    for ni in 0..n {
        for hi in 0..h {
            for wi in 0..w {
                for ci in 0..c {
                    let src = (((ni * h + hi) * w + wi) * c + ci) * es;
                    let dst = (((ni * c + ci) * h + hi) * w + wi) * es;
                    out[dst..dst + es].copy_from_slice(&raw[src..src + es]);
                }
            }
        }
    }
    (out, vec![dims[0], dims[3], dims[1], dims[2]])
}

struct Converter<'a> {
    m: &'a Tfl,
    tensors: &'a [tflite_io::Tensor],
    graph_outputs: HashSet<usize>,
    /// All dims known (no -1 in the input signatures).
    static_shapes: bool,
    nodes: Vec<Msg>,
    inits: Vec<Msg>,
    vals: HashMap<usize, Val>,
    /// Transposed copies of computed tensors, by (tensor, layout).
    transposed: HashMap<(usize, bool), String>,
    /// Initializers made from TFLite constants, by (tensor, variant).
    consts: HashMap<(usize, &'static str), String>,
    /// Int64 copies (Cast) of computed integer tensors.
    casts: HashMap<String, String>,
    used: HashSet<String>,
    counter: usize,
}

impl<'a> Converter<'a> {
    fn tensor(&self, t: usize) -> &'a tflite_io::Tensor {
        &self.tensors[t]
    }

    fn tname(&self, t: usize) -> String {
        self.tensor(t)
            .name
            .clone()
            .unwrap_or_else(|| format!("tensor_{t}"))
    }

    fn rank(&self, t: usize) -> usize {
        self.tensor(t).shape.as_ref().map_or(0, Vec::len)
    }

    fn is_const(&self, t: usize) -> bool {
        !self.m.buffer_data(self.tensor(t).buffer).is_empty()
    }

    fn dims(&self, t: usize) -> Vec<i64> {
        self.tensor(t).dims()
    }

    /// A name not used yet (base itself if free).
    fn unique(&mut self, base: &str) -> String {
        let mut name = base.to_string();
        while self.used.contains(&name) {
            self.counter += 1;
            name = format!("{base}__{}", self.counter);
        }
        self.used.insert(name.clone());
        name
    }

    fn add_init(&mut self, name: &str, dtype: i32, dims: &[i64], raw: Vec<u8>) -> String {
        let name = self.unique(name);
        self.inits.push(
            Tensor {
                name: name.clone(),
                dtype,
                dims: dims.to_vec(),
                raw,
            }
            .to_msg(),
        );
        name
    }

    fn i64_init(&mut self, base: &str, dims: &[i64], v: &[i64]) -> String {
        let raw = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.add_init(base, INT64, dims, raw)
    }

    fn f32_init(&mut self, base: &str, v: f32) -> String {
        self.add_init(base, FLOAT, &[], v.to_le_bytes().to_vec())
    }

    fn emit(
        &mut self,
        op: &str,
        ins: &[&str],
        outs: &[&str],
        name: &str,
        attrs: Vec<(&str, Attr)>,
    ) {
        self.nodes.push(node(op, ins, outs, Some(name), attrs));
    }

    /// A one-output node with a generated name; returns its output.
    fn op1(&mut self, op: &str, ins: &[&str], base: &str, attrs: Vec<(&str, Attr)>) -> String {
        let out = self.unique(&format!("{base}__{}", op.to_lowercase()));
        self.emit(op, ins, &[&out], &out.clone(), attrs);
        out
    }

    /// The constant's values as integers (int32 / int64 tensors).
    fn const_ints(&self, t: usize) -> Result<Vec<i64>, String> {
        let raw = self.m.buffer_data(self.tensor(t).buffer);
        match self.tensor(t).ty {
            tt::INT32 => Ok(raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect()),
            tt::INT64 => Ok(raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            ty => Err(format!(
                "{}: expected an integer constant, got type {ty}",
                self.tname(t)
            )),
        }
    }

    /// A constant as an initializer: as stored ("nhwc"), permuted to NCHW
    /// ("nchw"; lower ranks first broadcast to rank 4), or int64 ("i64").
    fn constant(&mut self, t: usize, variant: &'static str) -> Result<String, String> {
        if let Some(n) = self.consts.get(&(t, variant)) {
            return Ok(n.clone());
        }
        let tensor = self.tensor(t);
        let raw = self.m.buffer_data(tensor.buffer).to_vec();
        let dims = self.dims(t);
        let dtype = onnx_type(tensor.ty)?;
        let base = self.tname(t);
        let name = match variant {
            "i64" => {
                let v = self.const_ints(t)?;
                self.i64_init(&format!("{base}__i64"), &dims, &v)
            }
            "nchw" => {
                let numel: i64 = dims.iter().product();
                if dims.len() > 4 {
                    return Err(format!("{base}: rank {} constant in NCHW", dims.len()));
                }
                if numel == 1 || dims.is_empty() {
                    self.constant(t, "nhwc")?
                } else {
                    let mut d4 = vec![1i64; 4 - dims.len()];
                    d4.extend(&dims);
                    let es = tt::size(tensor.ty);
                    let (data, nd) = permute_nchw(&raw, &d4, es);
                    self.add_init(&format!("{base}__nchw"), dtype, &nd, data)
                }
            }
            _ => self.add_init(&base, dtype, &dims, raw),
        };
        self.consts.insert((t, variant), name.clone());
        Ok(name)
    }

    /// A tensor (constant or computed) in the given layout.
    fn get(&mut self, t: usize, layout: Layout) -> Result<String, String> {
        if self.is_const(t) {
            return self.constant(
                t,
                if layout == Layout::Nchw {
                    "nchw"
                } else {
                    "nhwc"
                },
            );
        }
        let v = self
            .vals
            .get(&t)
            .cloned()
            .ok_or_else(|| format!("{}: used before it is computed", self.tname(t)))?;
        if v.layout == layout || self.rank(t) != 4 {
            return Ok(v.name);
        }
        let key = (t, layout == Layout::Nchw);
        if let Some(n) = self.transposed.get(&key) {
            return Ok(n.clone());
        }
        let perm = if layout == Layout::Nchw {
            TO_NCHW
        } else {
            TO_NHWC
        };
        // A graph output transposed back to NHWC gets the TFLite name.
        let out = if layout == Layout::Nhwc && self.graph_outputs.contains(&t) {
            self.tname(t)
        } else {
            let base = format!(
                "{}__{}",
                v.name,
                if layout == Layout::Nchw {
                    "nchw"
                } else {
                    "nhwc"
                }
            );
            self.unique(&base)
        };
        if layout == Layout::Nhwc && self.trivial_transpose(t) {
            // Only size-1 dims move: the same element order, so a Reshape.
            let dims = self.dims(t);
            let shape = self.i64_init(&format!("{out}__shape"), &[4], &dims);
            self.emit(
                "Reshape",
                &[&v.name, &shape],
                &[&out],
                &format!("{out}__reshape"),
                vec![],
            );
        } else {
            let node_name = format!("{out}__transpose");
            self.emit(
                "Transpose",
                &[&v.name],
                &[&out],
                &node_name,
                vec![("perm", Attr::Ints(&perm))],
            );
        }
        self.transposed.insert(key, out.clone());
        Ok(out)
    }

    /// Whether NHWC <-> NCHW only moves size-1 dims of rank-4 tensor `t`
    /// (known shapes only): channels 1, or 1x1 spatial.
    fn trivial_transpose(&self, t: usize) -> bool {
        let d = self.dims(t);
        self.static_shapes && d.len() == 4 && (d[3] == 1 || d[1] * d[2] == 1)
    }

    /// The current layout of a computed tensor (NHWC for constants).
    fn layout(&self, t: usize) -> Layout {
        self.vals.get(&t).map_or(Layout::Nhwc, |v| v.layout)
    }

    /// An integer tensor as int64 (Cast, or an int64 constant).
    fn get_i64(&mut self, t: usize) -> Result<String, String> {
        if self.is_const(t) {
            return self.constant(t, "i64");
        }
        let name = self.get(t, Layout::Nhwc)?;
        if self.tensor(t).ty == tt::INT64 {
            return Ok(name);
        }
        if let Some(n) = self.casts.get(&name) {
            return Ok(n.clone());
        }
        let out = self.op1(
            "Cast",
            &[&name],
            &name,
            vec![("to", Attr::Int(INT64 as i64))],
        );
        self.casts.insert(name, out.clone());
        Ok(out)
    }

    /// The ONNX name for output tensor `t` produced in `layout` (the TFLite
    /// name, except for a graph output made in NCHW: that name goes to the
    /// Transpose back).
    fn out_name(&mut self, t: usize, layout: Layout) -> String {
        let base = self.tname(t);
        if layout == Layout::Nchw && self.rank(t) == 4 && self.graph_outputs.contains(&t) {
            self.unique(&format!("{base}__nchw"))
        } else {
            self.unique(&base)
        }
    }

    fn set(&mut self, t: usize, name: String, layout: Layout) {
        let layout = if self.rank(t) == 4 {
            layout
        } else {
            Layout::Nhwc
        };
        self.vals.insert(t, Val { name, layout });
    }

    /// Emits the main node of an operator with one output tensor `t` and
    /// its fused activation, if any; records the result.
    fn emit_main(
        &mut self,
        op: &str,
        ins: &[&str],
        t: usize,
        layout: Layout,
        act: i64,
        attrs: Vec<(&str, Attr)>,
    ) -> Result<(), String> {
        let node_name = self.tname(t);
        if act == 0 {
            let out = self.out_name(t, layout);
            self.emit(op, ins, &[&out], &node_name, attrs);
            self.set(t, out, layout);
            return Ok(());
        }
        let pre = if self.graph_outputs.contains(&t) {
            self.unique(&format!("{node_name}__preact"))
        } else {
            self.out_name(t, layout)
        };
        self.emit(op, ins, &[&pre], &node_name, attrs);
        let out = if self.graph_outputs.contains(&t) {
            self.out_name(t, layout)
        } else {
            self.unique(&format!("{pre}__act"))
        };
        match act {
            1 => self.emit("Relu", &[&pre], &[&out], &out.clone(), vec![]),
            2 | 3 => {
                let (lo, hi) = if act == 2 { (-1.0, 1.0) } else { (0.0, 6.0) };
                let key = if act == 2 { "relu_n1_to_1" } else { "relu6" };
                let lo_n = self.shared_f32(&format!("{key}_min"), lo);
                let hi_n = self.shared_f32(&format!("{key}_max"), hi);
                self.emit("Clip", &[&pre, &lo_n, &hi_n], &[&out], &out.clone(), vec![]);
            }
            4 => self.emit("Tanh", &[&pre], &[&out], &out.clone(), vec![]),
            a => {
                return Err(format!(
                    "{node_name}: fused activation {a} is not supported"
                ));
            }
        }
        self.set(t, out, layout);
        Ok(())
    }

    fn shared_f32(&mut self, name: &str, v: f32) -> String {
        if self.used.contains(name) {
            return name.to_string();
        }
        self.f32_init(name, v)
    }

    /// SAME padding for a window op on NCHW input `x`: explicit pads when
    /// the input's spatial size is known, else auto_pad.
    fn same_pads(&self, x: usize, k: [i64; 2], s: [i64; 2], d: [i64; 2]) -> Option<[i64; 4]> {
        if !self.static_shapes {
            return None;
        }
        let dims = self.dims(x);
        let mut pads = [0i64; 4];
        for i in 0..2 {
            let n = dims[1 + i];
            let out = (n + s[i] - 1) / s[i];
            let total = ((out - 1) * s[i] + (k[i] - 1) * d[i] + 1 - n).max(0);
            pads[i] = total / 2;
            pads[i + 2] = total - total / 2;
        }
        Some(pads)
    }

    fn convert(&mut self, op: &Operator) -> Result<(), String> {
        let code = self.m.op_code(op);
        let name = op_name(code).unwrap_or("?");
        let ins = op.ins().iter().map(|&i| i as isize).collect::<Vec<_>>();
        let outs: Vec<usize> = op.outs().iter().map(|&o| o as usize).collect();
        let opts = op.builtin_options.as_ref();
        let opt = |k: &str| opts.map_or(0, |o: &Options| o.int(k));
        let act = opt("fused_activation_function");
        let inp = |i: usize| -> Result<usize, String> {
            match ins.get(i) {
                Some(&t) if t >= 0 => Ok(t as usize),
                _ => Err(format!("{name}: missing input {i}")),
            }
        };
        let out = outs[0];
        match name {
            "CONV_2D" | "DEPTHWISE_CONV_2D" => {
                let (x, w) = (inp(0)?, inp(1)?);
                let xn = self.get(x, Layout::Nchw)?;
                let wd = self.dims(w);
                let depthwise = name == "DEPTHWISE_CONV_2D";
                let cin = self.dims(x)[3];
                let wkey = if depthwise { "dw" } else { "oihw" };
                let wn = match self.consts.get(&(w, wkey)) {
                    Some(n) => n.clone(),
                    None => {
                        if !self.is_const(w) || self.tensor(w).ty != tt::FLOAT32 {
                            return Err(format!("{name}: weights must be float32 constants"));
                        }
                        let raw = self.m.buffer_data(self.tensor(w).buffer).to_vec();
                        // [O, KH, KW, I] -> [O, I, KH, KW]; depthwise
                        // [1, KH, KW, O] -> [O, 1, KH, KW].
                        let (o, kh, kw, i) = (
                            wd[0] as usize,
                            wd[1] as usize,
                            wd[2] as usize,
                            wd[3] as usize,
                        );
                        let mut data = vec![0u8; raw.len()];
                        let (dims, idx): (
                            Vec<i64>,
                            Box<dyn Fn(usize, usize, usize, usize) -> (usize, usize)>,
                        ) = if depthwise {
                            (
                                vec![i as i64, 1, kh as i64, kw as i64],
                                Box::new(move |_a, y, x2, c| {
                                    ((y * kw + x2) * i + c, (c * kh + y) * kw + x2)
                                }),
                            )
                        } else {
                            (
                                vec![o as i64, i as i64, kh as i64, kw as i64],
                                Box::new(move |a, y, x2, c| {
                                    (
                                        ((a * kh + y) * kw + x2) * i + c,
                                        ((a * i + c) * kh + y) * kw + x2,
                                    )
                                }),
                            )
                        };
                        for a in 0..o {
                            for y in 0..kh {
                                for x2 in 0..kw {
                                    for c in 0..i {
                                        let (s, d) = idx(a, y, x2, c);
                                        data[d * 4..d * 4 + 4]
                                            .copy_from_slice(&raw[s * 4..s * 4 + 4]);
                                    }
                                }
                            }
                        }
                        let base = format!("{}__{wkey}", self.tname(w));
                        let n = self.add_init(&base, FLOAT, &dims, data);
                        self.consts.insert((w, wkey), n.clone());
                        n
                    }
                };
                let (kh, kw) = (wd[1], wd[2]);
                let ks = [kh, kw];
                let group = if depthwise { cin } else { cin / wd[3] };
                let s = [opt("stride_h"), opt("stride_w")];
                let d = [opt("dilation_h_factor"), opt("dilation_w_factor")];
                let mut inputs = vec![xn, wn];
                if let Some(&b) = ins.get(2).filter(|&&b| b >= 0) {
                    inputs.push(self.get(b as usize, Layout::Nhwc)?);
                }
                let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                let pads = (opt("padding") == 0).then(|| self.same_pads(x, [kh, kw], s, d));
                let mut attrs = vec![
                    ("strides", Attr::Ints(&s)),
                    ("dilations", Attr::Ints(&d)),
                    ("kernel_shape", Attr::Ints(&ks)),
                    ("group", Attr::Int(group)),
                ];
                let pv;
                match pads {
                    Some(Some(p)) => {
                        pv = p;
                        attrs.push(("pads", Attr::Ints(&pv)));
                    }
                    Some(None) => attrs.push(("auto_pad", Attr::Str("SAME_UPPER"))),
                    None => {}
                }
                self.emit_main("Conv", &refs, out, Layout::Nchw, act, attrs)
            }
            "MAX_POOL_2D" | "AVERAGE_POOL_2D" => {
                let x = inp(0)?;
                let xn = self.get(x, Layout::Nchw)?;
                let k = [opt("filter_height"), opt("filter_width")];
                let s = [opt("stride_h"), opt("stride_w")];
                let pads = (opt("padding") == 0).then(|| self.same_pads(x, k, s, [1, 1]));
                let mut attrs = vec![
                    ("kernel_shape", Attr::Ints(&k)),
                    ("strides", Attr::Ints(&s)),
                ];
                let pv;
                match pads {
                    Some(Some(p)) => {
                        pv = p;
                        attrs.push(("pads", Attr::Ints(&pv)));
                    }
                    Some(None) => attrs.push(("auto_pad", Attr::Str("SAME_UPPER"))),
                    None => {}
                }
                let onnx_op = if name == "MAX_POOL_2D" {
                    "MaxPool"
                } else {
                    "AveragePool"
                };
                self.emit_main(onnx_op, &[&xn], out, Layout::Nchw, act, attrs)
            }
            "DEPTH_TO_SPACE" => {
                let xn = self.get(inp(0)?, Layout::Nchw)?;
                let bs = opt("block_size");
                self.emit_main(
                    "DepthToSpace",
                    &[&xn],
                    out,
                    Layout::Nchw,
                    0,
                    vec![("blocksize", Attr::Int(bs))],
                )
            }
            "RESIZE_BILINEAR" | "RESIZE_NEAREST_NEIGHBOR" => {
                let (x, size) = (inp(0)?, inp(1)?);
                let xn = self.get(x, Layout::Nchw)?;
                let ctm = if opt("align_corners") != 0 {
                    "align_corners"
                } else if opt("half_pixel_centers") != 0 {
                    if name == "RESIZE_BILINEAR" {
                        "half_pixel"
                    } else {
                        "tf_half_pixel_for_nn"
                    }
                } else {
                    "asymmetric"
                };
                let mode = if name == "RESIZE_BILINEAR" {
                    "linear"
                } else {
                    "nearest"
                };
                let nearest = if ctm == "align_corners" && mode == "nearest" {
                    "round_prefer_ceil"
                } else {
                    "floor"
                };
                let attrs = vec![
                    ("coordinate_transformation_mode", Attr::Str(ctm)),
                    ("exclude_outside", Attr::Int(0)),
                    ("mode", Attr::Str(mode)),
                    ("nearest_mode", Attr::Str(nearest)),
                ];
                let roi = if self.used.contains("resize_roi") {
                    "resize_roi".to_string()
                } else {
                    self.add_init("resize_roi", FLOAT, &[0], vec![])
                };
                let xd = self.dims(x);
                let scales = if self.static_shapes && self.is_const(size) {
                    let sz = self.const_ints(size)?;
                    (sz[0] % xd[1] == 0 && sz[1] % xd[2] == 0)
                        .then(|| [1.0f32, 1.0, (sz[0] / xd[1]) as f32, (sz[1] / xd[2]) as f32])
                } else {
                    None
                };
                match scales {
                    Some(sc) => {
                        let key = format!("resize_scales_{}_{}", sc[2], sc[3]);
                        let sn = if self.used.contains(&key) {
                            key
                        } else {
                            let raw = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                            self.add_init(&key, FLOAT, &[4], raw)
                        };
                        self.emit_main("Resize", &[&xn, &roi, &sn], out, Layout::Nchw, 0, attrs)
                    }
                    None => {
                        // sizes = [N, C] of the input, then the given H, W.
                        let base = self.tname(out);
                        let shape = self.op1("Shape", &[&xn], &base, vec![]);
                        let (z, two) = (
                            self.i64_init(&format!("{base}__nc_start"), &[1], &[0]),
                            self.i64_init(&format!("{base}__nc_end"), &[1], &[2]),
                        );
                        let nc = self.op1("Slice", &[&shape, &z, &two], &base, vec![]);
                        let hw = self.get_i64(size)?;
                        let sizes =
                            self.op1("Concat", &[&nc, &hw], &base, vec![("axis", Attr::Int(0))]);
                        self.emit_main(
                            "Resize",
                            &[&xn, &roi, "", &sizes],
                            out,
                            Layout::Nchw,
                            0,
                            attrs,
                        )
                    }
                }
            }
            "ADD" | "SUB" | "MUL" | "DIV" | "MAXIMUM" | "MINIMUM" | "EQUAL" | "NOT_EQUAL"
            | "LESS" | "LESS_EQUAL" | "GREATER" | "GREATER_EQUAL" | "LOGICAL_AND"
            | "LOGICAL_OR" | "SELECT" | "SELECT_V2" | "FLOOR_DIV" => {
                let srcs: Vec<usize> = (0..ins.len()).map(&inp).collect::<Result<_, _>>()?;
                // NCHW when every computed input is a rank-4 NCHW tensor.
                let dynamic: Vec<usize> = srcs
                    .iter()
                    .copied()
                    .filter(|&t| !self.is_const(t))
                    .collect();
                let layout = if !dynamic.is_empty()
                    && dynamic
                        .iter()
                        .all(|&t| self.rank(t) == 4 && self.layout(t) == Layout::Nchw)
                    && srcs.iter().all(|&t| self.rank(t) <= 4)
                {
                    Layout::Nchw
                } else {
                    Layout::Nhwc
                };
                let mut names = Vec::new();
                for &t in &srcs {
                    names.push(self.get(t, layout)?);
                }
                if name == "SELECT" {
                    // SELECT (v1): a rank-1 condition picks along the first axis.
                    let (rc, rx) = (self.rank(srcs[0]), self.rank(srcs[1]));
                    if rc == 1 && rx > 1 {
                        let mut shape = vec![-1i64];
                        shape.extend(std::iter::repeat_n(1, rx - 1));
                        let base = self.tname(out);
                        let sh =
                            self.i64_init(&format!("{base}__cond_shape"), &[rx as i64], &shape);
                        names[0] = self.op1("Reshape", &[&names[0], &sh], &base, vec![]);
                    }
                }
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                if name == "FLOOR_DIV" {
                    let base = self.tname(out);
                    if self.tensor(out).ty == tt::FLOAT32 {
                        let q = self.op1("Div", &refs, &base, vec![]);
                        return self.emit_main("Floor", &[&q], out, layout, 0, vec![]);
                    }
                    // Integers: (a - mod(a, b)) / b is exact, with mod
                    // taking the divisor's sign (Python's %).
                    let r = self.op1("Mod", &refs, &base, vec![("fmod", Attr::Int(0))]);
                    let d = self.op1("Sub", &[refs[0], &r], &base, vec![]);
                    return self.emit_main("Div", &[&d, refs[1]], out, layout, 0, vec![]);
                }
                let onnx_op = match name {
                    "ADD" => "Add",
                    "SUB" => "Sub",
                    "MUL" => "Mul",
                    "DIV" => "Div",
                    "MAXIMUM" => "Max",
                    "MINIMUM" => "Min",
                    "EQUAL" => "Equal",
                    "LESS" => "Less",
                    "LESS_EQUAL" => "LessOrEqual",
                    "GREATER" => "Greater",
                    "GREATER_EQUAL" => "GreaterOrEqual",
                    "LOGICAL_AND" => "And",
                    "LOGICAL_OR" => "Or",
                    "SELECT" | "SELECT_V2" => "Where",
                    _ => {
                        // NOT_EQUAL
                        let e = self.op1("Equal", &refs, &self.tname(out), vec![]);
                        return self.emit_main("Not", &[&e], out, layout, 0, vec![]);
                    }
                };
                self.emit_main(onnx_op, &refs, out, layout, act, vec![])
            }
            "LOGISTIC" | "RELU" | "RELU6" | "TANH" | "ABS" | "EXP" | "NEG" | "SQRT"
            | "LOGICAL_NOT" | "CAST" | "FLOOR" => {
                let x = inp(0)?;
                let layout = self.layout(x);
                let xn = self.get(x, layout)?;
                match name {
                    "RELU6" => {
                        let lo = self.shared_f32("relu6_min", 0.0);
                        let hi = self.shared_f32("relu6_max", 6.0);
                        self.emit_main("Clip", &[&xn, &lo, &hi], out, layout, 0, vec![])
                    }
                    "CAST" => {
                        let to = onnx_type(self.tensor(out).ty)?;
                        self.emit_main(
                            "Cast",
                            &[&xn],
                            out,
                            layout,
                            0,
                            vec![("to", Attr::Int(to as i64))],
                        )
                    }
                    _ => {
                        let onnx_op = match name {
                            "LOGISTIC" => "Sigmoid",
                            "RELU" => "Relu",
                            "TANH" => "Tanh",
                            "ABS" => "Abs",
                            "EXP" => "Exp",
                            "NEG" => "Neg",
                            "SQRT" => "Sqrt",
                            "FLOOR" => "Floor",
                            _ => "Not",
                        };
                        self.emit_main(onnx_op, &[&xn], out, layout, 0, vec![])
                    }
                }
            }
            "PAD" | "PADV2" => {
                let (x, p) = (inp(0)?, inp(1)?);
                if !self.is_const(p) {
                    return Err(format!(
                        "{}: computed paddings are not supported",
                        self.tname(out)
                    ));
                }
                let layout = self.layout(x);
                let xn = self.get(x, layout)?;
                let pv = self.const_ints(p)?;
                let r = pv.len() / 2;
                let mut begins: Vec<i64> = (0..r).map(|i| pv[2 * i]).collect();
                let mut ends: Vec<i64> = (0..r).map(|i| pv[2 * i + 1]).collect();
                if layout == Layout::Nchw && r == 4 {
                    begins = TO_NCHW.iter().map(|&a| begins[a as usize]).collect();
                    ends = TO_NCHW.iter().map(|&a| ends[a as usize]).collect();
                }
                begins.extend(ends);
                let key = if layout == Layout::Nchw {
                    "pads_nchw"
                } else {
                    "pads"
                };
                let pads = match self.consts.get(&(p, key)) {
                    Some(n) => n.clone(),
                    None => {
                        let n = self.i64_init(
                            &format!("{}__{key}", self.tname(p)),
                            &[2 * r as i64],
                            &begins,
                        );
                        self.consts.insert((p, key), n.clone());
                        n
                    }
                };
                let mut inputs = vec![xn, pads];
                if let Some(&v) = ins.get(2).filter(|&&v| v >= 0) {
                    inputs.push(self.get(v as usize, Layout::Nhwc)?);
                }
                let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                self.emit_main(
                    "Pad",
                    &refs,
                    out,
                    layout,
                    0,
                    vec![("mode", Attr::Str("constant"))],
                )
            }
            "CONCATENATION" => {
                let srcs: Vec<usize> = (0..ins.len()).map(&inp).collect::<Result<_, _>>()?;
                let r = self.rank(out) as i64;
                let mut axis = opt("axis");
                if axis < 0 {
                    axis += r;
                }
                let layout = if r == 4
                    && srcs
                        .iter()
                        .all(|&t| self.is_const(t) || self.layout(t) == Layout::Nchw)
                {
                    Layout::Nchw
                } else {
                    Layout::Nhwc
                };
                if layout == Layout::Nchw {
                    axis = TO_NCHW.iter().position(|&a| a == axis).unwrap() as i64;
                }
                let mut names = Vec::new();
                for &t in &srcs {
                    names.push(self.get(t, layout)?);
                }
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                self.emit_main(
                    "Concat",
                    &refs,
                    out,
                    layout,
                    act,
                    vec![("axis", Attr::Int(axis))],
                )
            }
            "RESHAPE" => {
                // An NCHW tensor whose transpose would only move size-1
                // dims is reshaped as it is (the same element order).
                let x_t = inp(0)?;
                let x = if self.layout(x_t) == Layout::Nchw && self.trivial_transpose(x_t) {
                    self.vals[&x_t].name.clone()
                } else {
                    self.get(x_t, Layout::Nhwc)?
                };
                let shape = match ins.get(1).filter(|&&s| s >= 0) {
                    Some(&s) if self.rank(s as usize) == 1 || !self.is_const(s as usize) => {
                        self.get_i64(s as usize)?
                    }
                    _ => {
                        let ns: Vec<i64> = opts
                            .and_then(|o| o.ints("new_shape"))
                            .unwrap_or_default()
                            .into_iter()
                            .map(i64::from)
                            .collect();
                        let ns = if ns.is_empty() { self.dims(out) } else { ns };
                        self.i64_init(
                            &format!("{}__shape", self.tname(out)),
                            &[ns.len() as i64],
                            &ns,
                        )
                    }
                };
                self.emit_main("Reshape", &[&x, &shape], out, Layout::Nhwc, 0, vec![])
            }
            "SQUEEZE" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let dims: Vec<i64> = opts
                    .and_then(|o| o.ints("squeeze_dims"))
                    .unwrap_or_default()
                    .into_iter()
                    .map(i64::from)
                    .collect();
                if dims.is_empty() {
                    self.emit_main("Squeeze", &[&x], out, Layout::Nhwc, 0, vec![])
                } else {
                    let axes = self.i64_init(
                        &format!("{}__axes", self.tname(out)),
                        &[dims.len() as i64],
                        &dims,
                    );
                    self.emit_main("Squeeze", &[&x, &axes], out, Layout::Nhwc, 0, vec![])
                }
            }
            "EXPAND_DIMS" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let a = self.const_ints(inp(1)?)?;
                let axes = self.i64_init(&format!("{}__axes", self.tname(out)), &[1], &a[..1]);
                self.emit_main("Unsqueeze", &[&x, &axes], out, Layout::Nhwc, 0, vec![])
            }
            "PACK" => {
                let srcs: Vec<usize> = (0..ins.len()).map(&inp).collect::<Result<_, _>>()?;
                let mut axis = opt("axis");
                if axis < 0 {
                    axis += self.rank(out) as i64;
                }
                let base = self.tname(out);
                let axes = self.i64_init(&format!("{base}__axes"), &[1], &[axis]);
                let mut names = Vec::new();
                for &t in &srcs {
                    let x = self.get(t, Layout::Nhwc)?;
                    names.push(self.op1("Unsqueeze", &[&x, &axes], &base, vec![]));
                }
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                self.emit_main(
                    "Concat",
                    &refs,
                    out,
                    Layout::Nhwc,
                    0,
                    vec![("axis", Attr::Int(axis))],
                )
            }
            "UNPACK" => {
                let x_t = inp(0)?;
                let x = self.get(x_t, Layout::Nhwc)?;
                let mut axis = opt("axis");
                if axis < 0 {
                    axis += self.rank(x_t) as i64;
                }
                for (i, &o) in outs.iter().enumerate() {
                    let idx = self.i64_init(&format!("{}__index", self.tname(o)), &[], &[i as i64]);
                    self.emit_main(
                        "Gather",
                        &[&x, &idx],
                        o,
                        Layout::Nhwc,
                        0,
                        vec![("axis", Attr::Int(axis))],
                    )?;
                }
                Ok(())
            }
            "SPLIT" => {
                let (a, x_t) = (inp(0)?, inp(1)?);
                let x = self.get(x_t, Layout::Nhwc)?;
                let mut axis = self.const_ints(a)?[0];
                if axis < 0 {
                    axis += self.rank(x_t) as i64;
                }
                let names: Vec<String> = outs
                    .iter()
                    .map(|&o| self.out_name(o, Layout::Nhwc))
                    .collect();
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let node_name = self.tname(outs[0]);
                self.emit(
                    "Split",
                    &[&x],
                    &refs,
                    &node_name,
                    vec![("axis", Attr::Int(axis))],
                );
                for (&o, n) in outs.iter().zip(names) {
                    self.set(o, n, Layout::Nhwc);
                }
                Ok(())
            }
            "STRIDED_SLICE" => {
                let x_t = inp(0)?;
                let x = self.get(x_t, Layout::Nhwc)?;
                let (b, e, s) = (inp(1)?, inp(2)?, inp(3)?);
                if !(self.is_const(b) && self.is_const(e) && self.is_const(s)) {
                    return Err(format!(
                        "{}: computed slice bounds are not supported",
                        self.tname(out)
                    ));
                }
                if opt("ellipsis_mask") != 0 || opt("new_axis_mask") != 0 || opt("offset") != 0 {
                    return Err(format!(
                        "{}: ellipsis / new axis / offset slicing is not supported",
                        self.tname(out)
                    ));
                }
                let (bv, ev, sv) = (
                    self.const_ints(b)?,
                    self.const_ints(e)?,
                    self.const_ints(s)?,
                );
                let (bm, em, sm) = (opt("begin_mask"), opt("end_mask"), opt("shrink_axis_mask"));
                let (mut starts, mut ends, mut steps, mut axes, mut squeeze) =
                    (vec![], vec![], vec![], vec![], vec![]);
                for i in 0..bv.len() {
                    let bit = 1 << i;
                    let st = sv[i];
                    let (a, z, step) = if sm & bit != 0 {
                        squeeze.push(i as i64);
                        (bv[i], if bv[i] == -1 { i64::MAX } else { bv[i] + 1 }, 1)
                    } else {
                        let a = if bm & bit != 0 {
                            if st > 0 { 0 } else { i64::MAX }
                        } else {
                            bv[i]
                        };
                        let z = if em & bit != 0 {
                            if st > 0 { i64::MAX } else { i64::MIN }
                        } else {
                            ev[i]
                        };
                        (a, z, st)
                    };
                    starts.push(a);
                    ends.push(z);
                    steps.push(step);
                    axes.push(i as i64);
                }
                let base = self.tname(out);
                let n = bv.len() as i64;
                let si = self.i64_init(&format!("{base}__starts"), &[n], &starts);
                let ei = self.i64_init(&format!("{base}__ends"), &[n], &ends);
                let ai = self.i64_init(&format!("{base}__axes"), &[n], &axes);
                let ti = self.i64_init(&format!("{base}__steps"), &[n], &steps);
                if squeeze.is_empty() {
                    return self.emit_main(
                        "Slice",
                        &[&x, &si, &ei, &ai, &ti],
                        out,
                        Layout::Nhwc,
                        0,
                        vec![],
                    );
                }
                let sl = self.op1("Slice", &[&x, &si, &ei, &ai, &ti], &base, vec![]);
                let sq = self.i64_init(
                    &format!("{base}__squeeze"),
                    &[squeeze.len() as i64],
                    &squeeze,
                );
                self.emit_main("Squeeze", &[&sl, &sq], out, Layout::Nhwc, 0, vec![])
            }
            "SHAPE" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                if self.tensor(out).ty == tt::INT64 {
                    return self.emit_main("Shape", &[&x], out, Layout::Nhwc, 0, vec![]);
                }
                let s = self.op1("Shape", &[&x], &self.tname(out), vec![]);
                let to = onnx_type(self.tensor(out).ty)? as i64;
                self.emit_main(
                    "Cast",
                    &[&s],
                    out,
                    Layout::Nhwc,
                    0,
                    vec![("to", Attr::Int(to))],
                )
            }
            "TILE" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let r = self.get_i64(inp(1)?)?;
                self.emit_main("Tile", &[&x, &r], out, Layout::Nhwc, 0, vec![])
            }
            "FILL" => {
                let d = self.get_i64(inp(0)?)?;
                let v = self.get(inp(1)?, Layout::Nhwc)?;
                self.emit_main("Expand", &[&v, &d], out, Layout::Nhwc, 0, vec![])
            }
            "ZEROS_LIKE" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let base = self.tname(out);
                let s = self.op1("Shape", &[&x], &base, vec![]);
                let dtype = onnx_type(self.tensor(out).ty)?;
                let zero = Tensor {
                    name: "value".into(),
                    dtype,
                    dims: vec![1],
                    raw: vec![0; elem_size(dtype).max(1)],
                };
                let mut a = Msg::default();
                a.push_bytes(A_NAME, b"value".to_vec());
                a.push_bytes(5, zero.to_msg().to_bytes());
                a.push_varint(A_TYPE, 4);
                let o = self.out_name(out, Layout::Nhwc);
                let mut n = node("ConstantOfShape", &[&s], &[&o], Some(&base), vec![]);
                n.push_bytes(N_ATTR, a.to_bytes());
                self.nodes.push(n);
                self.set(out, o, Layout::Nhwc);
                Ok(())
            }
            "RANGE" => {
                let names: Vec<String> = (0..3)
                    .map(|i| self.get(inp(i)?, Layout::Nhwc))
                    .collect::<Result<_, _>>()?;
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                self.emit_main("Range", &refs, out, Layout::Nhwc, 0, vec![])
            }
            "SUM" | "REDUCE_PROD" | "REDUCE_MAX" | "REDUCE_MIN" | "MEAN" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let axes = self.const_ints(inp(1)?)?;
                let keep = opt("keep_dims");
                if axes.is_empty() {
                    return self.emit_main("Identity", &[&x], out, Layout::Nhwc, 0, vec![]);
                }
                let onnx_op = match name {
                    "SUM" => "ReduceSum",
                    "REDUCE_PROD" => "ReduceProd",
                    "REDUCE_MAX" => "ReduceMax",
                    "REDUCE_MIN" => "ReduceMin",
                    _ => "ReduceMean",
                };
                if onnx_op == "ReduceSum" {
                    let ai = self.i64_init(
                        &format!("{}__axes", self.tname(out)),
                        &[axes.len() as i64],
                        &axes,
                    );
                    self.emit_main(
                        onnx_op,
                        &[&x, &ai],
                        out,
                        Layout::Nhwc,
                        0,
                        vec![("keepdims", Attr::Int(keep))],
                    )
                } else {
                    self.emit_main(
                        onnx_op,
                        &[&x],
                        out,
                        Layout::Nhwc,
                        0,
                        vec![("axes", Attr::Ints(&axes)), ("keepdims", Attr::Int(keep))],
                    )
                }
            }
            "ARG_MAX" | "ARG_MIN" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let axis = self.const_ints(inp(1)?)?[0];
                let onnx_op = if name == "ARG_MAX" {
                    "ArgMax"
                } else {
                    "ArgMin"
                };
                let attrs = vec![("axis", Attr::Int(axis)), ("keepdims", Attr::Int(0))];
                if self.tensor(out).ty == tt::INT64 {
                    return self.emit_main(onnx_op, &[&x], out, Layout::Nhwc, 0, attrs);
                }
                let a = self.op1(onnx_op, &[&x], &self.tname(out), attrs);
                let to = onnx_type(self.tensor(out).ty)? as i64;
                self.emit_main(
                    "Cast",
                    &[&a],
                    out,
                    Layout::Nhwc,
                    0,
                    vec![("to", Attr::Int(to))],
                )
            }
            "TOPK_V2" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let k = self.get_i64(inp(1)?)?;
                let base = self.tname(out);
                let one = self.i64_init(&format!("{base}__k_shape"), &[1], &[1]);
                let k1 = self.op1("Reshape", &[&k, &one], &base, vec![]);
                let vals = self.out_name(outs[0], Layout::Nhwc);
                let idx = self.unique(&format!("{}__i64", self.tname(outs[1])));
                self.emit(
                    "TopK",
                    &[&x, &k1],
                    &[&vals, &idx],
                    &base,
                    vec![
                        ("axis", Attr::Int(-1)),
                        ("largest", Attr::Int(1)),
                        ("sorted", Attr::Int(1)),
                    ],
                );
                self.set(outs[0], vals, Layout::Nhwc);
                let to = onnx_type(self.tensor(outs[1]).ty)? as i64;
                self.emit_main(
                    "Cast",
                    &[&idx],
                    outs[1],
                    Layout::Nhwc,
                    0,
                    vec![("to", Attr::Int(to))],
                )
            }
            "GATHER_ND" => {
                let p = self.get(inp(0)?, Layout::Nhwc)?;
                let i = self.get_i64(inp(1)?)?;
                self.emit_main("GatherND", &[&p, &i], out, Layout::Nhwc, 0, vec![])
            }
            "GATHER" => {
                let p = self.get(inp(0)?, Layout::Nhwc)?;
                let i = self.get_i64(inp(1)?)?;
                self.emit_main(
                    "Gather",
                    &[&p, &i],
                    out,
                    Layout::Nhwc,
                    0,
                    vec![("axis", Attr::Int(opt("axis")))],
                )
            }
            "TRANSPOSE" => {
                let x = self.get(inp(0)?, Layout::Nhwc)?;
                let perm = self.const_ints(inp(1)?)?;
                self.emit_main(
                    "Transpose",
                    &[&x],
                    out,
                    Layout::Nhwc,
                    0,
                    vec![("perm", Attr::Ints(&perm))],
                )
            }
            _ => Err(format!("TFLite operator {name} ({code}) is not supported")),
        }
    }
}

/// The graph input/output value info for a TFLite tensor (dynamic dims
/// from the shape signature become symbolic).
fn io_value(c: &mut Converter, t: usize) -> Result<Msg, String> {
    let tensor = c.tensor(t);
    let dims: Vec<i64> = match &tensor.shape_signature {
        Some(s) if !s.is_empty() => s.iter().map(|&d| d as i64).collect(),
        _ => tensor.dims(),
    };
    let shape = dims
        .iter()
        .map(|&d| {
            if d < 0 {
                c.counter += 1;
                Dim::Param(format!("unk__{}", c.counter))
            } else {
                Dim::Val(d)
            }
        })
        .collect();
    let ty = Ty {
        elem: onnx_type(tensor.ty)?,
        shape: Some(shape),
    };
    let mut v = Msg::default();
    v.push_bytes(V_NAME, c.tname(t).into_bytes());
    v.push_bytes(V_TYPE, ty.to_msg().to_bytes());
    Ok(v)
}

/// Converts the TFLite model at `src` to ONNX at `dst`.
pub fn from_tflite(src: &str, dst: &str) -> Result<(), String> {
    let m = Tfl::load(src)?;
    let sub = m
        .subgraphs
        .as_ref()
        .and_then(|s| s.first())
        .ok_or("model has no subgraph")?;
    let tensors = sub.tensors.as_deref().unwrap_or(&[]);
    let inputs: Vec<usize> = sub.inputs.iter().flatten().map(|&i| i as usize).collect();
    let outputs: Vec<usize> = sub.outputs.iter().flatten().map(|&i| i as usize).collect();
    let static_shapes = inputs.iter().all(|&i| {
        tensors[i]
            .shape_signature
            .as_ref()
            .is_none_or(|s| s.iter().all(|&d| d >= 0))
    });
    let mut c = Converter {
        m: &m,
        tensors,
        graph_outputs: outputs.iter().copied().collect(),
        static_shapes,
        nodes: Vec::new(),
        inits: Vec::new(),
        vals: HashMap::new(),
        transposed: HashMap::new(),
        consts: HashMap::new(),
        casts: HashMap::new(),
        used: HashSet::new(),
        counter: 0,
    };
    let mut g = onnx::Graph::default();
    for &i in &inputs {
        let name = c.tname(i);
        c.used.insert(name.clone());
        c.vals.insert(
            i,
            Val {
                name,
                layout: Layout::Nhwc,
            },
        );
        g.inputs.push(io_value(&mut c, i)?);
    }
    for op in sub.operators.iter().flatten() {
        c.convert(op)?;
    }
    for &o in &outputs {
        let name = c.get(o, Layout::Nhwc)?;
        if name != c.tname(o) {
            let want = c.tname(o);
            c.emit("Identity", &[&name], &[&want], &want, vec![]);
        }
        g.outputs.push(io_value(&mut c, o)?);
    }
    g.nodes = std::mem::take(&mut c.nodes);
    g.inits = std::mem::take(&mut c.inits);
    let file = std::path::Path::new(src)
        .file_name()
        .map_or(src.to_string(), |f| f.to_string_lossy().into_owned());
    g.rest.push_bytes(2, file.as_bytes().to_vec());
    let mut model = Msg::default();
    model.push_varint(1, 8); // ir_version
    model.push_bytes(2, b"onnx-edit from-tflite".to_vec());
    let mut opset = Msg::default();
    opset.push_bytes(1, Vec::new());
    opset.push_varint(2, 17);
    model.push_bytes(8, opset.to_bytes());
    let out = onnx::Model { model, graph: g };
    let n_nodes = out.graph.nodes.len();
    out.save(dst)?;
    println!(
        "{src}: {} TFLite operators -> {n_nodes} ONNX nodes: {dst}",
        sub.operators.as_ref().map_or(0, Vec::len)
    );
    Ok(())
}
