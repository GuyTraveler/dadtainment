//! ONNX to LiteRT (.tflite) for the MoveNet heads twin (`litert-model`):
//! the conversion `tools/npu/movenet/litert_model.py` (archived) made with
//! onnx2tf 1.29.10 (MIT) and TensorFlow 2.21's converter (Apache-2.0), for
//! exactly the operators of that graph, laid out as their output was.
//!
//! The input becomes uint8 RGBA [1, H, W, 4] (an Android Bitmap's bytes),
//! cast to float with the alpha channel sliced off (CAST + STRIDED_SLICE,
//! as litert_model.py's ONNX edits and onnx2tf made them); the graph's NCHW
//! transposes go and every tensor is NHWC, as onnx2tf keeps them. Then, as
//! TensorFlow's converter lowered the onnx2tf graph:
//!
//! - Conv with group 1 -> CONV_2D, group = channels -> DEPTHWISE_CONV_2D,
//!   weights OIHW -> OHWI and [C,1,kh,kw] -> [1,kh,kw,C], bias added in
//!   the convolution, a following Clip(0, 6) / Relu fused as RELU6 / RELU,
//!   padding SAME (the graph's convolutions are all SAME: 1x1, or 3x3 with
//!   SAME_UPPER); a Sub of an all-zero constant disappears (x - 0);
//! - Add, Mul, Sub -> ADD, MUL, SUB; Resize (linear, half_pixel) ->
//!   RESIZE_BILINEAR half_pixel_centers; AveragePool -> AVERAGE_POOL_2D
//!   VALID.
//!
//! The constants are the ONNX initializers' bytes, transposed only, so the
//! weights are bit for bit those of the ONNX graph. The file's layout is
//! the converter's as well: tflite-io's writer lays a model out exactly as
//! the converter's flatbuffer export did. Tensor names and order follow
//! the converter's rules, worked out from its output:
//!
//! - names are onnx2tf's Keras layers (`model/tf.nn.convolution_7/
//!   convolution`, ...), numbered per kind in onnx2tf's conversion order
//!   (onnx-graphsurgeon's toposort: by depth, ties by node name); its Sub
//!   and Mul with a scalar operand first build an unused probe op (one for
//!   Sub, two for Mul) that takes a number;
//! - fused operators are named by all the layers they merged
//!   (`relu6;add;convolution;Const_N`), a repeated name gets a counter
//!   appended (`..._561`), graph outputs are `PartitionedCall:k` (k: the
//!   output's place in name order);
//! - operators run in TensorFlow's import order: the reverse post-order of
//!   a depth-first walk from the input, consumers visited in reverse name
//!   order (GetReversePostOrder with a name comparator);
//! - constants come first: the fused biases (activation-fused ones, then
//!   the rest, each in reverse operator order), the slice's strides, end
//!   and begin, the weights in reverse operator order (with the shared
//!   zero bias of the convolutions that have none after the weights of the
//!   first convolution with that many outputs), then the graph's own
//!   constants by name; one buffer per tensor.
//!
//! Two things are TensorFlow internals rather than rules of the graph:
//! the numbers of the `Const_N` constants (from TensorFlow's graph
//! tracing) and the order of the subgraph's outputs. For the MoveNet heads
//! graph they are the shipped model's (`MOVENET`); any other graph gets
//! sequential numbers and outputs in name order. The CONVERSION_METADATA
//! entry is TensorFlow 2.21's record of that conversion (versions, options,
//! a hash of its saved model), kept as it was.

use crate::model::*;
use crate::onnx;
use crate::pb;
use std::collections::HashMap;
use tflite_io::{
    Buffer, Metadata, Model, Operator, OperatorCode, Options, Quantization, SignatureDef, SubGraph,
    Tensor as TfTensor, TensorMap, Value, op_code, tensor_type,
};

/// TensorFlow's names for the MoveNet heads graph's constants: `Const_N`
/// for every Sub constant and convolution bias that stays, in onnx2tf's
/// conversion order (0: `Const`), and the subgraph's output order.
struct TfNumbering {
    consts: &'static [u32],
    outputs: &'static [&'static str],
}

const MOVENET: TfNumbering = TfNumbering {
    consts: &[
        58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 90, 38, 36, 34, 32, 30, 28, 26, 24, 22, 96, 20, 18,
        16, 14, 12, 10, 8, 6, 4, 2, 0, 150, 102, 148, 146, 144, 142, 140, 138, 136, 134, 132, 130,
        128, 126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 103, 98, 92, 86, 69, 70, 71,
        79, 62, 63, 64, 68,
    ],
    outputs: &["kpt_regress", "center", "kpt_offset", "kpt_heatmap"],
};

/// TensorFlow 2.21's CONVERSION_METADATA for the shipped twin.
const CONVERSION_METADATA: [u8; 104] = [
    0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x0e, 0x00, 0x08, 0x00, 0x04, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00,
    0x0c, 0x00, 0x08, 0x00, 0x00, 0x00, 0x07, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x18, 0x00, 0x14, 0x00, 0x10, 0x00,
    0x0c, 0x00, 0x04, 0x00, 0x0c, 0x00, 0x00, 0x00, 0xa3, 0x31, 0x88, 0x06, 0x11, 0xfc, 0x60, 0x9f,
    0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
    0x32, 0x2e, 0x32, 0x31, 0x2e, 0x30, 0x00, 0x00,
];

/// An ONNX node, plus the two the RGBA input adds in front.
struct ONode {
    op: String,
    name: String,
    ins: Vec<String>,
    outs: Vec<String>,
    msg: Option<pb::Msg>,
}

impl ONode {
    fn node(&self) -> Node<'_> {
        Node(self.msg.as_ref().expect("an ONNX node"))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Cast,
    Slice,
    Mul,
    Sub,
    Conv { dw: bool },
    Add,
    Resize,
    Pool,
}

/// What a constant is, for the converter's constant order.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    /// Fused bias of operator i.
    Bias(usize),
    /// Slice strides (0), end (1), begin (2).
    Slice(u8),
    Weight(usize),
    /// A shared zero bias.
    Zero,
    /// A TensorFlow graph constant, kept in name order.
    Graph,
}

struct Const {
    name: String,
    shape: Vec<i32>,
    ty: i8,
    data: Vec<u8>,
    role: Role,
}

enum In {
    Act(String),
    Const(usize),
    /// The shared zero bias of a convolution with this many outputs.
    Zero(i32),
}

struct TOp {
    kind: Kind,
    /// TensorFlow's name of its first node (the depth-first walk's order).
    head: String,
    ins: Vec<In>,
    /// The ONNX tensor it produces (after a fused activation).
    out: String,
    out_name: String,
    act: i64,
    options: Option<Options>,
}

/// Keras-style layer names: `base`, `base_1`, ...
#[derive(Default)]
struct Counters(HashMap<String, usize>);

impl Counters {
    fn next(&mut self, base: &str) -> String {
        let n = self.0.entry(base.to_string()).or_default();
        let name = if *n == 0 {
            base.to_string()
        } else {
            format!("{base}_{n}")
        };
        *n += 1;
        name
    }
}

fn f32s(raw: &[u8]) -> impl Iterator<Item = f32> + '_ {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
}

fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn opts(name: &str, fields: &[(&str, i64)]) -> Result<Options, String> {
    let mut o = Options::new(name)?;
    for (f, v) in fields {
        o.set(f, Value::Int(*v))?;
    }
    Ok(o)
}

/// The oldest LiteRT runtime that runs these operator versions (TensorFlow's
/// op_version.cc table, for the operators this converter makes).
fn min_runtime(codes: &[(i32, i32)]) -> String {
    let table: &[(&str, i32, &str)] = &[
        ("ADD", 1, "1.5.0"),
        ("AVERAGE_POOL_2D", 1, "1.5.0"),
        ("CAST", 1, "1.5.0"),
        ("CONV_2D", 1, "1.5.0"),
        ("DEPTHWISE_CONV_2D", 1, "1.5.0"),
        ("MUL", 1, "1.5.0"),
        ("RESIZE_BILINEAR", 3, "2.2.0"),
        ("STRIDED_SLICE", 1, "1.6.0"),
        ("SUB", 1, "1.6.0"),
    ];
    let key = |v: &str| -> Vec<u32> { v.split('.').map(|p| p.parse().unwrap_or(0)).collect() };
    codes
        .iter()
        .filter_map(|&(c, ver)| {
            table
                .iter()
                .find(|(n, v, _)| op_code(n) == Some(c) && *v == ver)
                .map(|t| t.2)
        })
        .max_by_key(|v| key(v))
        .unwrap_or("1.5.0")
        .to_string()
}

pub fn litert_model(src: &str, dst: &str) -> Result<(), String> {
    let m = onnx::Model::load(src)?;
    let g = &m.graph;
    let inits: HashMap<String, Tensor> = g
        .inits
        .iter()
        .map(|t| {
            let t = Tensor::parse(t);
            (t.name.clone(), t)
        })
        .collect();
    let mut dims: HashMap<String, Vec<i64>> = HashMap::new();
    for v in g.inputs.iter().chain(&g.outputs).chain(&g.value_info) {
        if let (_, Some(d)) = value_type(v) {
            dims.insert(v.string(V_NAME), d);
        }
    }
    let graph_in: Vec<String> = g
        .inputs
        .iter()
        .map(|v| v.string(V_NAME))
        .filter(|n| !inits.contains_key(n))
        .collect();
    let [input] = &graph_in[..] else {
        return Err("expects one graph input".into());
    };
    let in_dims = dims.get(input).cloned().unwrap_or_default();
    let (h, w) = match in_dims[..] {
        [1, h, w, 3] => (h, w),
        _ => {
            return Err(format!(
                "{input}: expects a [1, H, W, 3] input, not {in_dims:?}"
            ));
        }
    };
    let outputs: Vec<String> = g.outputs.iter().map(|v| v.string(V_NAME)).collect();
    let mut sorted_outputs = outputs.clone();
    sorted_outputs.sort();

    // litert_model.py's edits: uint8 RGBA in, cast, alpha sliced off.
    let mut nodes = vec![
        ONode {
            op: "Cast".into(),
            name: "input_cast".into(),
            ins: vec!["rgba_u8".into()],
            outs: vec!["rgba_f".into()],
            msg: None,
        },
        ONode {
            op: "Slice".into(),
            name: "drop_alpha".into(),
            ins: vec!["rgba_f".into()],
            outs: vec![input.clone()],
            msg: None,
        },
    ];
    for n in &g.nodes {
        let nd = Node(n);
        nodes.push(ONode {
            op: nd.op(),
            name: nd.name(),
            ins: nd.inputs(),
            outs: nd.outputs(),
            msg: Some(n.clone()),
        });
    }
    let producer: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .flat_map(|(i, n)| n.outs.iter().map(move |o| (o.as_str(), i)))
        .collect();
    let mut consumers: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for x in &n.ins {
            consumers.entry(x.as_str()).or_default().push(i);
        }
    }

    // onnx2tf's conversion order: onnx-graphsurgeon's toposort (depth from
    // the inputs), ties in node name order.
    let mut level = vec![0usize; nodes.len()];
    for _ in 0..nodes.len() {
        let mut changed = false;
        for i in 0..nodes.len() {
            let l = nodes[i]
                .ins
                .iter()
                .filter_map(|x| producer.get(x.as_str()))
                .map(|&p| level[p] + 1)
                .max()
                .unwrap_or(0);
            if l != level[i] {
                level[i] = l;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut conv_order: Vec<usize> = (0..nodes.len()).collect();
    conv_order.sort_by(|&a, &b| (level[a], &nodes[a].name).cmp(&(level[b], &nodes[b].name)));

    let n_convs = nodes.iter().filter(|n| n.op == "Conv").count();
    let numbering = (n_convs == 74 && sorted_outputs == MOVENET_OUTPUTS_SORTED).then_some(&MOVENET);

    let mut names = Counters::default();
    let mut const_numbers = 0usize;
    let mut next_const = || -> String {
        let n = match numbering {
            Some(t) => t
                .consts
                .get(const_numbers)
                .copied()
                .unwrap_or(1000 + const_numbers as u32),
            None => 2 * const_numbers as u32,
        };
        const_numbers += 1;
        if n == 0 {
            "Const".into()
        } else {
            format!("Const_{n}")
        }
    };

    let mut consts: Vec<Const> = Vec::new();
    let mut ops: Vec<TOp> = Vec::new();
    // ONNX tensors that are other tensors (transposes, x - 0).
    let mut alias: HashMap<String, String> = HashMap::new();
    let resolve = |alias: &HashMap<String, String>, x: &str| -> String {
        let mut x = x.to_string();
        while let Some(y) = alias.get(&x) {
            x = y.clone();
        }
        x
    };
    // Activations fused into the convolution before them.
    let mut fused: HashMap<usize, (i64, String)> = HashMap::new();
    for &i in &conv_order {
        let n = &nodes[i];
        if n.op != "Conv" {
            continue;
        }
        if let Some(c) = consumers.get(n.outs[0].as_str())
            && let [j] = c[..]
            && !outputs.contains(&n.outs[0])
        {
            let a = &nodes[j];
            let act = match a.op.as_str() {
                "Relu" => 1,
                "Clip" => {
                    let lim =
                        |k: usize| a.ins.get(k).and_then(|x| inits.get(x)).map(|t| t.f32s()[0]);
                    if lim(1) != Some(0.0) || lim(2) != Some(6.0) {
                        return Err(format!("{}: only Clip(0, 6) is supported", a.name));
                    }
                    3
                }
                _ => 0,
            };
            if act != 0 {
                fused.insert(j, (act, String::new()));
            }
        }
    }
    let act_of: HashMap<usize, usize> = nodes
        .iter()
        .enumerate()
        .filter(|(j, _)| fused.contains_key(j))
        .map(|(j, a)| (producer[a.ins[0].as_str()], j))
        .collect();
    // The act layers' names come from their own place in the order; the
    // fused operator is made when its convolution comes.
    let mut act_names: HashMap<usize, String> = HashMap::new();
    let mut pending: Vec<(usize, usize)> = Vec::new();
    let mut conv_tf: HashMap<usize, (String, String, Option<String>)> = HashMap::new();

    for &i in &conv_order {
        let n = &nodes[i];
        let op = n.op.as_str();
        let scalar_const = |x: &str| inits.get(x).filter(|t| t.dims.is_empty());
        match op {
            "Cast" => {
                let tf = format!("model/{}/Cast", names.next("tf.cast"));
                ops.push(TOp {
                    kind: Kind::Cast,
                    head: tf.clone(),
                    ins: vec![In::Act("rgba_u8".into())],
                    out: n.outs[0].clone(),
                    out_name: tf,
                    act: 0,
                    options: None,
                });
            }
            "Slice" => {
                let tf = format!("model/{}/StridedSlice", names.next("tf.strided_slice"));
                let mut ins = vec![In::Act(n.ins[0].clone())];
                for (k, v) in [(2u8, [0, 0, 0, 0]), (1, [0, 0, 0, 3]), (0, [1, 1, 1, 1])] {
                    consts.push(Const {
                        name: tf.clone(),
                        shape: vec![4],
                        ty: tensor_type::INT32,
                        data: i32s(&v),
                        role: Role::Slice(k),
                    });
                    ins.push(In::Const(consts.len() - 1));
                }
                ops.push(TOp {
                    kind: Kind::Slice,
                    head: tf.clone(),
                    ins,
                    out: n.outs[0].clone(),
                    out_name: tf,
                    act: 0,
                    options: Some(opts(
                        "StridedSliceOptions",
                        &[("begin_mask", 15), ("end_mask", 7)],
                    )?),
                });
            }
            "Sub" | "Mul" => {
                let (base, suffix) = if op == "Sub" {
                    ("tf.math.subtract", "Sub")
                } else {
                    ("tf.math.multiply", "Mul")
                };
                let c = inits
                    .get(&n.ins[1])
                    .ok_or_else(|| format!("{}: expects a constant second input", n.name))?;
                if scalar_const(&n.ins[1]).is_some() {
                    // onnx2tf's shape probe(s) for a scalar operand.
                    for _ in 0..if op == "Sub" { 1 } else { 2 } {
                        names.next(base);
                    }
                }
                let tf = format!("model/{}/{suffix}", names.next(base));
                if op == "Sub" && f32s(&c.raw).all(|v| v == 0.0) {
                    alias.insert(n.outs[0].clone(), n.ins[0].clone());
                    continue;
                }
                if !c.dims.is_empty() {
                    return Err(format!("{}: only scalar constants are supported", n.name));
                }
                let cname = if op == "Sub" {
                    next_const()
                } else {
                    format!("{tf}/y")
                };
                consts.push(Const {
                    name: cname,
                    shape: vec![],
                    ty: tensor_type::FLOAT32,
                    data: c.raw.clone(),
                    role: Role::Graph,
                });
                ops.push(TOp {
                    kind: if op == "Sub" { Kind::Sub } else { Kind::Mul },
                    head: tf.clone(),
                    ins: vec![In::Act(n.ins[0].clone()), In::Const(consts.len() - 1)],
                    out: n.outs[0].clone(),
                    out_name: tf,
                    act: 0,
                    options: Some(Options::new(if op == "Sub" {
                        "SubOptions"
                    } else {
                        "MulOptions"
                    })?),
                });
            }
            "Transpose" => {
                if n.node().ints("perm") != Some(vec![0, 3, 1, 2]) {
                    return Err(format!("{}: only the NHWC -> NCHW transpose", n.name));
                }
                alias.insert(n.outs[0].clone(), n.ins[0].clone());
            }
            "Conv" => {
                let wt = &inits[&n.ins[1]];
                let group = n.node().int("group").unwrap_or(1);
                let dw = group > 1;
                if dw && (group != wt.dims[0] || wt.dims[1] != 1) {
                    return Err(format!("{}: grouped convolution", n.name));
                }
                let conv = if dw {
                    format!(
                        "model/{}/depthwise",
                        names.next("tf.compat.v1.nn.depthwise_conv2d")
                    )
                } else {
                    format!("model/{}/convolution", names.next("tf.nn.convolution"))
                };
                let add_layer = names.next("tf.math.add");
                let add = if outputs.contains(&n.outs[0]) {
                    format!("model/{}/Add", n.outs[0])
                } else {
                    format!("model/{add_layer}/Add")
                };
                let zero = n
                    .ins
                    .get(2)
                    .and_then(|b| inits.get(b))
                    .is_none_or(|b| f32s(&b.raw).all(|v| v == 0.0));
                // A bias's Const_N comes now, in conversion order.
                let cname = (!zero).then(&mut next_const);
                conv_tf.insert(i, (conv, add, cname));
                pending.push((i, act_of.get(&i).copied().unwrap_or(usize::MAX)));
            }
            "Clip" | "Relu" => {
                let base = if op == "Clip" {
                    "tf.nn.relu6"
                } else {
                    "tf.nn.relu"
                };
                let tf = format!(
                    "model/{}/{}",
                    names.next(base),
                    if op == "Clip" { "Relu6" } else { "Relu" }
                );
                if fused.contains_key(&i) {
                    act_names.insert(i, tf);
                } else {
                    return Err(format!("{}: an activation not after a convolution", n.name));
                }
            }
            "Add" => {
                let tf = format!("model/{}/Add", names.next("tf.math.add"));
                ops.push(TOp {
                    kind: Kind::Add,
                    head: tf.clone(),
                    ins: n.ins.iter().map(|x| In::Act(x.clone())).collect(),
                    out: n.outs[0].clone(),
                    out_name: tf,
                    act: 0,
                    options: Some(Options::new("AddOptions")?),
                });
            }
            "Resize" => {
                let nd = n.node();
                if nd.str_attr("mode").as_deref() != Some("linear")
                    || nd.str_attr("coordinate_transformation_mode").as_deref()
                        != Some("half_pixel")
                {
                    return Err(format!("{}: only half-pixel bilinear Resize", n.name));
                }
                let tf = format!(
                    "model/{}/ResizeBilinear",
                    names.next("tf.compat.v1.image.resize_bilinear")
                );
                let od = &dims[&n.outs[0]];
                consts.push(Const {
                    name: format!("{tf}/size"),
                    shape: vec![2],
                    ty: tensor_type::INT32,
                    data: i32s(&[od[2] as i32, od[3] as i32]),
                    role: Role::Graph,
                });
                ops.push(TOp {
                    kind: Kind::Resize,
                    head: tf.clone(),
                    ins: vec![In::Act(n.ins[0].clone()), In::Const(consts.len() - 1)],
                    out: n.outs[0].clone(),
                    out_name: tf,
                    act: 0,
                    options: Some(opts("ResizeBilinearOptions", &[("half_pixel_centers", 1)])?),
                });
            }
            "AveragePool" => {
                let nd = n.node();
                let k = nd.ints("kernel_shape").unwrap_or_default();
                let s = nd.ints("strides").unwrap_or_else(|| vec![1, 1]);
                if nd.ints("pads").is_some_and(|p| p.iter().any(|&v| v != 0)) {
                    return Err(format!("{}: padded AveragePool", n.name));
                }
                let tf = format!("model/{}/AvgPool", names.next("tf.nn.avg_pool2d"));
                ops.push(TOp {
                    kind: Kind::Pool,
                    head: tf.clone(),
                    ins: vec![In::Act(n.ins[0].clone())],
                    out: n.outs[0].clone(),
                    out_name: tf,
                    act: 0,
                    options: Some(opts(
                        "Pool2DOptions",
                        &[
                            ("padding", 1),
                            ("stride_w", s[1]),
                            ("stride_h", s[0]),
                            ("filter_width", k[1]),
                            ("filter_height", k[0]),
                        ],
                    )?),
                });
            }
            other => return Err(format!("{}: {other} is not supported", n.name)),
        }
        // A convolution's operator is made once its activation (if any)
        // has its name: in conversion order the activation comes later.
        let ready: Vec<(usize, usize)> = pending
            .iter()
            .copied()
            .filter(|&(_, a)| a == usize::MAX || act_names.contains_key(&a))
            .collect();
        pending.retain(|p| !ready.contains(p));
        for (ci, ai) in ready {
            let n = &nodes[ci];
            let (conv, add, cname) = conv_tf[&ci].clone();
            let zero = cname.is_none();
            let act_name = act_names.get(&ai).cloned();
            let act = act_of.get(&ci).map_or(0, |a| fused[a].0);
            let wt = &inits[&n.ins[1]];
            let wd = &wt.dims;
            let w = f32s(&wt.raw).collect::<Vec<f32>>();
            let dw = matches!(n.node().int("group"), Some(g) if g > 1);
            let (shape, data): (Vec<i32>, Vec<f32>) = if dw {
                let (c, kh, kw) = (wd[0] as usize, wd[2] as usize, wd[3] as usize);
                let mut out = vec![0f32; c * kh * kw];
                for ch in 0..c {
                    for y in 0..kh * kw {
                        out[y * c + ch] = w[ch * kh * kw + y];
                    }
                }
                (vec![1, kh as i32, kw as i32, c as i32], out)
            } else {
                let (o, ci_, kh, kw) = (
                    wd[0] as usize,
                    wd[1] as usize,
                    wd[2] as usize,
                    wd[3] as usize,
                );
                let mut out = vec![0f32; o * ci_ * kh * kw];
                for a in 0..o {
                    for b in 0..ci_ {
                        for y in 0..kh * kw {
                            out[(a * kh * kw + y) * ci_ + b] = w[(a * ci_ + b) * kh * kw + y];
                        }
                    }
                }
                (vec![o as i32, kh as i32, kw as i32, ci_ as i32], out)
            };
            let cout = wd[0] as i32;
            let nd = n.node();
            let k = nd.ints("kernel_shape").unwrap_or_default();
            let strides = nd.ints("strides").unwrap_or_else(|| vec![1, 1]);
            let pads = nd.ints("pads").unwrap_or_default();
            let auto = nd.str_attr("auto_pad").unwrap_or_default();
            let same = auto == "SAME_UPPER"
                || (k == [1, 1] && pads.iter().all(|&p| p == 0))
                || (strides == [1, 1]
                    && pads.len() == 4
                    && pads
                        .iter()
                        .zip(k.iter().chain(&k))
                        .all(|(&p, &kk)| p == (kk - 1) / 2));
            if !same
                || nd
                    .ints("dilations")
                    .is_some_and(|d| d.iter().any(|&v| v != 1))
            {
                return Err(format!("{}: only SAME, undilated convolutions", n.name));
            }
            consts.push(Const {
                name: conv.clone(),
                shape,
                ty: tensor_type::FLOAT32,
                data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                role: Role::Weight(ops.len()),
            });
            let wi = consts.len() - 1;
            let (bias, out_name) = if zero {
                if act_name.is_some() {
                    return Err(format!("{}: activation without a bias", n.name));
                }
                (In::Zero(cout), conv.clone())
            } else {
                let mut full = String::new();
                if let Some(a) = &act_name {
                    full.push_str(a);
                    full.push(';');
                }
                full.push_str(&format!("{add};{conv};{}", cname.unwrap()));
                consts.push(Const {
                    name: full.clone(),
                    shape: vec![cout],
                    ty: tensor_type::FLOAT32,
                    data: inits[&n.ins[2]].raw.clone(),
                    role: Role::Bias(ops.len()),
                });
                (In::Const(consts.len() - 1), full)
            };
            let out = match act_of.get(&ci) {
                Some(&a) => nodes[a].outs[0].clone(),
                None => n.outs[0].clone(),
            };
            let mut o = if dw {
                opts(
                    "DepthwiseConv2DOptions",
                    &[
                        ("stride_w", strides[1]),
                        ("stride_h", strides[0]),
                        ("depth_multiplier", 1),
                    ],
                )?
            } else {
                opts(
                    "Conv2DOptions",
                    &[("stride_w", strides[1]), ("stride_h", strides[0])],
                )?
            };
            o.set("fused_activation_function", Value::Int(act))?;
            ops.push(TOp {
                kind: Kind::Conv { dw },
                head: conv.clone(),
                ins: vec![In::Act(n.ins[0].clone()), In::Const(wi), bias],
                out,
                out_name,
                act,
                options: Some(o),
            });
        }
    }
    if !pending.is_empty() {
        return Err("a fused activation was never reached".into());
    }

    // TensorFlow's operator order: reverse post-order of a depth-first walk
    // from the input, each node's consumers pushed in name order.
    let prod_op: HashMap<String, usize> = ops
        .iter()
        .enumerate()
        .map(|(i, o)| (o.out.clone(), i))
        .collect();
    let root = ops.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); ops.len() + 1];
    for (i, o) in ops.iter().enumerate() {
        for x in &o.ins {
            if let In::Act(x) = x {
                let x = resolve(&alias, x);
                let p = if x == "rgba_u8" {
                    root
                } else {
                    *prod_op.get(&x).ok_or_else(|| format!("{x}: no producer"))?
                };
                children[p].push(i);
            }
        }
    }
    let mut visited = vec![false; ops.len() + 1];
    let mut post = Vec::new();
    let mut stack = vec![(root, false)];
    while let Some((n, leave)) = stack.pop() {
        if leave {
            post.push(n);
            continue;
        }
        if visited[n] {
            continue;
        }
        visited[n] = true;
        stack.push((n, true));
        let mut ch = children[n].clone();
        ch.sort_by(|&a, &b| ops[a].head.cmp(&ops[b].head));
        for c in ch {
            if !visited[c] {
                stack.push((c, false));
            }
        }
    }
    let order: Vec<usize> = post.into_iter().rev().filter(|&n| n != root).collect();
    if order.len() != ops.len() {
        return Err("operators not reachable from the input".into());
    }
    let pos: HashMap<usize, usize> = order.iter().enumerate().map(|(p, &i)| (i, p)).collect();

    // The shared zero biases, at the first convolution (in operator order)
    // with that many outputs.
    let zero_shapes: Vec<i32> = ops
        .iter()
        .flat_map(|o| o.ins.iter())
        .filter_map(|x| match x {
            In::Zero(c) => Some(*c),
            _ => None,
        })
        .collect();
    let mut zero_at: HashMap<i32, usize> = HashMap::new();
    for &i in &order {
        if let Kind::Conv { dw } = ops[i].kind
            && let In::Const(w) = &ops[i].ins[1]
        {
            let s = &consts[*w].shape;
            let cout = if dw { s[3] } else { s[0] };
            if zero_shapes.contains(&cout) {
                zero_at.entry(cout).or_insert(i);
            }
        }
    }
    let mut zero_const: HashMap<i32, usize> = HashMap::new();

    // Tensor order: input, constants, operator outputs.
    let mut tensor_consts: Vec<usize> = Vec::new();
    let bias_of = |want_act: bool| -> Vec<usize> {
        let mut v: Vec<(usize, usize)> = consts
            .iter()
            .enumerate()
            .filter_map(|(ci, c)| match c.role {
                Role::Bias(op) if (ops[op].act != 0) == want_act => Some((pos[&op], ci)),
                _ => None,
            })
            .collect();
        v.sort();
        v.into_iter().rev().map(|(_, c)| c).collect()
    };
    tensor_consts.extend(bias_of(true));
    tensor_consts.extend(bias_of(false));
    for k in 0..3u8 {
        tensor_consts.extend(
            consts
                .iter()
                .enumerate()
                .filter(|(_, c)| c.role == Role::Slice(k))
                .map(|(i, _)| i),
        );
    }
    let mut front: Vec<usize> = Vec::new();
    for &i in &order {
        if let Kind::Conv { .. } = ops[i].kind {
            for (&c, &at) in &zero_at {
                if at == i {
                    consts.push(Const {
                        name: "arith.constant".into(),
                        shape: vec![c],
                        ty: tensor_type::FLOAT32,
                        data: vec![0; 4 * c as usize],
                        role: Role::Zero,
                    });
                    zero_const.insert(c, consts.len() - 1);
                    front.push(consts.len() - 1);
                }
            }
            if let In::Const(w) = ops[i].ins[1] {
                front.push(w);
            }
        }
    }
    tensor_consts.extend(front.iter().rev());
    let mut graph_consts: Vec<usize> = consts
        .iter()
        .enumerate()
        .filter(|(_, c)| c.role == Role::Graph)
        .map(|(i, _)| i)
        .collect();
    graph_consts.sort_by(|&a, &b| consts[a].name.cmp(&consts[b].name));
    tensor_consts.extend(graph_consts);
    if tensor_consts.len() != consts.len() {
        return Err("internal: constant order".into());
    }

    let mut tensors: Vec<TfTensor> = Vec::new();
    let mut buffers = vec![Buffer::default()];
    let mut taken: HashMap<String, usize> = HashMap::new();
    let mut unique = |name: &str| -> String {
        let n = taken.entry(name.to_string()).or_default();
        let out = if *n == 0 {
            name.to_string()
        } else {
            format!("{name}{n}")
        };
        *n += 1;
        out
    };
    let mut push = |tensors: &mut Vec<TfTensor>,
                    name: String,
                    shape: Vec<i32>,
                    ty: i8,
                    data: Option<Vec<u8>>|
     -> i32 {
        buffers.push(Buffer {
            data,
            ..Default::default()
        });
        tensors.push(TfTensor {
            shape: Some(shape),
            ty,
            buffer: buffers.len() as u32 - 1,
            name: Some(name),
            quantization: Some(Quantization::default()),
            has_rank: true,
            ..Default::default()
        });
        tensors.len() as i32 - 1
    };
    let in_name = unique("serving_default_rgba_u8:0");
    let t_in = push(
        &mut tensors,
        in_name,
        vec![1, h as i32, w as i32, 4],
        tensor_type::UINT8,
        None,
    );
    let mut const_tensor: HashMap<usize, i32> = HashMap::new();
    for &c in &tensor_consts {
        let k = &consts[c];
        let name = unique(&k.name);
        let t = push(
            &mut tensors,
            name,
            k.shape.clone(),
            k.ty,
            Some(k.data.clone()),
        );
        const_tensor.insert(c, t);
    }
    let mut act_tensor: HashMap<String, i32> = HashMap::new();
    act_tensor.insert("rgba_u8".into(), t_in);
    let mut codes: Vec<(i32, i32)> = Vec::new();
    let mut operators: Vec<Operator> = Vec::new();
    for &i in &order {
        let o = &ops[i];
        let (code, version) = match o.kind {
            Kind::Cast => ("CAST", 1),
            Kind::Slice => ("STRIDED_SLICE", 1),
            Kind::Mul => ("MUL", 1),
            Kind::Sub => ("SUB", 1),
            Kind::Conv { dw: false } => ("CONV_2D", 1),
            Kind::Conv { dw: true } => ("DEPTHWISE_CONV_2D", 1),
            Kind::Add => ("ADD", 1),
            Kind::Resize => ("RESIZE_BILINEAR", 3),
            Kind::Pool => ("AVERAGE_POOL_2D", 1),
        };
        let code = op_code(code).ok_or("unknown operator")?;
        let opcode_index = match codes.iter().position(|&c| c == (code, version)) {
            Some(p) => p,
            None => {
                codes.push((code, version));
                codes.len() - 1
            }
        } as u32;
        let mut ins = Vec::new();
        for x in &o.ins {
            ins.push(match x {
                In::Act(x) => *act_tensor
                    .get(&resolve(&alias, x))
                    .ok_or_else(|| format!("{x}: used before it is made"))?,
                In::Const(c) => const_tensor[c],
                In::Zero(c) => const_tensor[&zero_const[c]],
            });
        }
        let od = || {
            dims.get(&o.out)
                .ok_or_else(|| format!("{}: no shape", o.out))
        };
        // Before the transpose the ONNX tensors are NHWC, after it NCHW.
        let shape: Vec<i32> = match o.kind {
            Kind::Cast => vec![1, h as i32, w as i32, 4],
            Kind::Slice | Kind::Mul | Kind::Sub => od()?.iter().map(|&d| d as i32).collect(),
            _ => {
                let d = od()?;
                vec![d[0] as i32, d[2] as i32, d[3] as i32, d[1] as i32]
            }
        };
        let name = match outputs.iter().position(|x| *x == o.out) {
            Some(_) => format!(
                "PartitionedCall:{}",
                sorted_outputs.iter().position(|x| *x == o.out).unwrap()
            ),
            None => unique(&o.out_name),
        };
        let t = push(&mut tensors, name, shape, tensor_type::FLOAT32, None);
        act_tensor.insert(o.out.clone(), t);
        operators.push(Operator {
            opcode_index,
            inputs: Some(ins),
            outputs: Some(vec![t]),
            builtin_options: o.options.clone(),
            ..Default::default()
        });
    }
    let out_order: Vec<String> = match numbering {
        Some(t) => t.outputs.iter().map(|s| s.to_string()).collect(),
        None => sorted_outputs.clone(),
    };
    let out_idx = |n: &str| -> Result<i32, String> {
        act_tensor
            .get(n)
            .copied()
            .ok_or_else(|| format!("{n}: output not made"))
    };
    let sub_outputs = out_order
        .iter()
        .map(|n| out_idx(n))
        .collect::<Result<Vec<_>, _>>()?;
    let sig_outputs = sorted_outputs
        .iter()
        .map(|n| {
            Ok(TensorMap {
                name: Some(n.clone()),
                tensor_index: out_idx(n)? as u32,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut runtime = min_runtime(&codes).into_bytes();
    runtime.resize(16, 0);
    buffers.push(Buffer {
        data: Some(runtime),
        ..Default::default()
    });
    buffers.push(Buffer {
        data: Some(CONVERSION_METADATA.to_vec()),
        ..Default::default()
    });
    let nb = buffers.len() as u32;
    let n_ops = operators.len();
    let model = Model {
        version: 3,
        operator_codes: Some(
            codes
                .iter()
                .map(|&(c, v)| OperatorCode::builtin(c, v))
                .collect(),
        ),
        subgraphs: Some(vec![SubGraph {
            tensors: Some(tensors),
            inputs: Some(vec![t_in]),
            outputs: Some(sub_outputs),
            operators: Some(operators),
            name: Some("main".into()),
            ..Default::default()
        }]),
        description: Some("MLIR Converted.".into()),
        buffers: Some(buffers),
        metadata_buffer: None,
        metadata: Some(vec![
            Metadata {
                name: Some("min_runtime_version".into()),
                buffer: nb - 2,
            },
            Metadata {
                name: Some("CONVERSION_METADATA".into()),
                buffer: nb - 1,
            },
        ]),
        signature_defs: Some(vec![SignatureDef {
            inputs: Some(vec![TensorMap {
                name: Some("rgba_u8".into()),
                tensor_index: t_in as u32,
            }]),
            outputs: Some(sig_outputs),
            signature_key: Some("serving_default".into()),
            subgraph_index: 0,
        }]),
    };
    model.save(dst)?;
    println!(
        "{src}: {n_ops} LiteRT operators{} -> {dst}",
        if numbering.is_some() {
            " (MoveNet heads: TensorFlow's constant numbering)"
        } else {
            ""
        }
    );
    Ok(())
}

const MOVENET_OUTPUTS_SORTED: [&str; 4] = ["center", "kpt_heatmap", "kpt_offset", "kpt_regress"];
