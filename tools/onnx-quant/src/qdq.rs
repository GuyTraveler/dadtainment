//! ONNX Runtime's QDQQuantizer (onnxruntime/quantization/qdq_quantizer.py,
//! base_quantizer.py and the QDQ operator classes, 1.23.2) for the
//! static, QDQ-format case: which tensors each operator marks, the
//! scale / zero point of every activation and weight, the Q/DQ nodes and
//! initializers it adds (same names, same order), removed Clip/Relu, int32
//! biases, and the final cleanup and topological sort.

use crate::model::*;
use crate::onnx::Model;
use crate::pb::Msg;
use crate::prep::{Override, Overrides};
use crate::qmath::{self, QType};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const MS_DOMAIN: &str = "com.microsoft";
const FLOAT16: i32 = 10;

pub struct Settings {
    pub activation: QType,
    pub weight: QType,
    pub per_channel: bool,
    pub weight_symmetric: bool,
    pub activation_symmetric: bool,
    pub min_real_range: Option<f32>,
    /// The op types to quantize (every op type in the model but Cast).
    pub op_types: HashSet<String>,
    pub overrides: Overrides,
}

/// A dict in Python's insertion order.
struct OrdMap<V> {
    keys: Vec<String>,
    vals: HashMap<String, V>,
}

impl<V: Clone> OrdMap<V> {
    fn new() -> Self {
        OrdMap {
            keys: Vec::new(),
            vals: HashMap::new(),
        }
    }
    fn insert(&mut self, k: &str, v: V) {
        if self.vals.insert(k.to_string(), v).is_none() {
            self.keys.push(k.to_string());
        }
    }
    fn remove(&mut self, k: &str) {
        if self.vals.remove(k).is_some() {
            self.keys.retain(|x| x != k);
        }
    }
    fn contains(&self, k: &str) -> bool {
        self.vals.contains_key(k)
    }
    fn snapshot(&self) -> Vec<(String, V)> {
        self.keys
            .iter()
            .map(|k| (k.clone(), self.vals[k].clone()))
            .collect()
    }
    fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

#[derive(Clone)]
struct TensorInfo {
    weight: bool,
    /// (input name, node name) whose quantization parameters it shares.
    provider: Option<(String, String)>,
    axis: Option<i64>,
}

#[derive(Clone)]
struct BiasInfo {
    node: String,
    input: String,
    weight: String,
    beta: f32,
}

/// Quantization parameters; one value each unless per channel (`axis`).
#[derive(Clone, Debug)]
struct Params {
    zp: Vec<i64>,
    scale: Vec<f32>,
    qtype: QType,
    axis: Option<i64>,
}

#[derive(Clone)]
struct TensorParams {
    original: Params,
    converted: Option<Params>,
    recv: Option<BTreeSet<String>>,
}

#[derive(Clone)]
struct QValue {
    scale: String,
    zp: String,
}

#[derive(Clone)]
struct Quantized {
    original: QValue,
    converted: Option<QValue>,
    recv: Option<BTreeSet<String>>,
}

impl Quantized {
    fn for_consumer(&self, node: &str) -> &QValue {
        match (&self.converted, &self.recv) {
            (None, _) => &self.original,
            (Some(c), None) => c,
            (Some(c), Some(r)) => {
                if r.contains(node) {
                    c
                } else {
                    &self.original
                }
            }
        }
    }
}

pub struct Quantizer {
    pub m: Model,
    s: Settings,
    domain: Option<String>,
    value_types: HashMap<String, i32>,
    /// The initializers as the quantizer found them (self.initializers).
    initial_inits: HashSet<String>,
    initial_init_ranks: HashMap<String, usize>,
    ranges: BTreeMap<String, (f32, f32)>,
    params: HashMap<String, TensorParams>,
    to_quantize: OrdMap<TensorInfo>,
    bias_to_quantize: OrdMap<BiasInfo>,
    nodes_to_remove: Vec<usize>,
    receiving: HashMap<String, Vec<String>>,
    producing_dq: HashSet<String>,
    quantized: HashMap<String, Quantized>,
    init_params: HashMap<String, Params>,
}

fn qdq_node(
    op: &str,
    inputs: &[&str],
    output: &str,
    name: &str,
    axis: Option<i64>,
    domain: &Option<String>,
) -> Msg {
    let attrs = axis
        .map(|a| vec![("axis", Attr::Int(a))])
        .unwrap_or_default();
    let mut n = node(op, inputs, &[output], Some(name), attrs);
    if let Some(d) = domain {
        n.push_bytes(7, d.as_bytes().to_vec());
    }
    n
}

/// onnx.helper.make_tensor (values in float_data / int32_data).
fn make_tensor(name: &str, dtype: i32, dims: &[i64], floats: &[f32], ints: &[i64]) -> Msg {
    let mut t = Msg::default();
    dims.iter().for_each(|d| t.push_varint(T_DIMS, *d as u64));
    t.push_varint(T_TYPE, dtype as u64);
    if dtype == FLOAT {
        let b: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        t.push_bytes(T_FLOATS, b);
    } else {
        let mut b = Vec::new();
        for &v in ints {
            let mut u = v as i32 as i64 as u64;
            while u >= 0x80 {
                b.push(u as u8 | 0x80);
                u >>= 7;
            }
            b.push(u as u8);
        }
        t.push_bytes(5, b);
    }
    t.push_bytes(T_NAME, name.as_bytes().to_vec());
    t
}

/// numpy_helper.from_array.
fn from_array(name: &str, dtype: i32, dims: &[i64], raw: Vec<u8>) -> Msg {
    Tensor {
        name: name.into(),
        dtype,
        dims: dims.to_vec(),
        raw,
    }
    .to_msg()
}

fn floats_of(t: &Msg) -> Result<Vec<f32>, String> {
    let t = Tensor::parse(t);
    match t.dtype {
        FLOAT => Ok(t.f32s()),
        d => Err(format!(
            "{}: only float32 initializers are quantized (type {d})",
            t.name
        )),
    }
}

/// The values of channel `i` along `axis` (numpy take(i, axis).ravel()).
fn channel(data: &[f32], dims: &[i64], axis: usize, i: usize) -> Vec<f32> {
    let inner: usize = dims[axis + 1..].iter().product::<i64>() as usize;
    let n = dims[axis] as usize;
    let outer = data.len() / (inner * n).max(1);
    let mut out = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        let at = (o * n + i) * inner;
        out.extend_from_slice(&data[at..at + inner]);
    }
    out
}

impl Quantizer {
    pub fn new(
        m: Model,
        s: Settings,
        ranges: BTreeMap<String, (f32, f32)>,
    ) -> Result<Quantizer, String> {
        let mut value_types = HashMap::new();
        for v in m
            .graph
            .value_info
            .iter()
            .chain(&m.graph.outputs)
            .chain(&m.graph.inputs)
        {
            if let Some(t) = Ty::of(v) {
                value_types.insert(v.string(V_NAME), t.elem);
            }
        }
        let opset = m.opset();
        let mut domain = None;
        if opset < 21
            && (s.activation.is_16bit()
                || s.weight.is_16bit()
                || s.overrides.types().iter().any(|t| t.is_16bit()))
        {
            domain = Some(MS_DOMAIN.to_string());
        }
        let initial_inits = m.graph.inits.iter().map(|t| t.string(T_NAME)).collect();
        let initial_init_ranks = m
            .graph
            .inits
            .iter()
            .map(|t| (t.string(T_NAME), varints(t, T_DIMS).len()))
            .collect();
        let mut q = Quantizer {
            m,
            s,
            domain,
            value_types,
            initial_inits,
            initial_init_ranks,
            ranges,
            params: HashMap::new(),
            to_quantize: OrdMap::new(),
            bias_to_quantize: OrdMap::new(),
            nodes_to_remove: Vec::new(),
            receiving: HashMap::new(),
            producing_dq: HashSet::new(),
            quantized: HashMap::new(),
            init_params: HashMap::new(),
        };
        q.calc_graph_quant_params()?;
        Ok(q)
    }

    fn override_of(&self, name: &str) -> Override {
        self.s.overrides.get(name).cloned().unwrap_or_default()
    }

    fn should_quantize_node(&self, n: &Msg) -> bool {
        let op = Node(n).op();
        self.s.op_types.contains(&op) && op != "QuantizeLinear" && op != "DequantizeLinear"
    }

    fn input_name_to_nodes(&self) -> HashMap<String, usize> {
        let mut out: HashMap<String, usize> = HashMap::new();
        for n in &self.m.graph.nodes {
            for x in Node(n).inputs() {
                if !x.is_empty() {
                    *out.entry(x).or_default() += 1;
                }
            }
        }
        out
    }

    /// BaseQuantizer.adjust_tensor_ranges + QDQQuantizer.calc_graph_quant_params.
    fn calc_graph_quant_params(&mut self) -> Result<(), String> {
        let uses = self.input_name_to_nodes();
        for n in &self.m.graph.nodes {
            let node = Node(n);
            match node.op().as_str() {
                "Clip" | "Relu" if self.should_quantize_node(n) => {
                    let (i, o) = (node.inputs()[0].clone(), node.outputs()[0].clone());
                    if uses.get(&i) != Some(&1) {
                        continue;
                    }
                    if let (true, Some(&r)) = (self.ranges.contains_key(&i), self.ranges.get(&o)) {
                        self.ranges.insert(i, r);
                    }
                }
                "Softmax" if self.should_quantize_node(n) => {
                    self.ranges.insert(node.outputs()[0].clone(), (0.0, 1.0));
                }
                _ => {}
            }
        }
        for (name, &(lo, hi)) in &self.ranges {
            let ov = self.override_of(name);
            let original = self.calc_quant_params(lo, hi, &ov);
            let (converted, recv) = match &ov.convert {
                Some(c) => {
                    let cov = Override {
                        quant_type: Some(c.quant_type),
                        symmetric: c.symmetric,
                        ..Override::default()
                    };
                    (
                        Some(self.calc_quant_params(lo, hi, &cov)),
                        c.recv_nodes.clone(),
                    )
                }
                None => (None, None),
            };
            self.params.insert(
                name.clone(),
                TensorParams {
                    original,
                    converted,
                    recv,
                },
            );
        }
        Ok(())
    }

    fn calc_quant_params(&self, lo: f32, hi: f32, ov: &Override) -> Params {
        let qtype = ov.quant_type.unwrap_or(self.s.activation);
        let (zp, scale) = match (ov.scale, ov.zero_point) {
            (Some(s), Some(z)) => (z, s),
            _ => {
                let sym = ov.symmetric.unwrap_or(self.s.activation_symmetric);
                let (qmin, qmax) = qtype.range(sym);
                qmath::scale_zp(lo, hi, qmin, qmax, sym, self.s.min_real_range)
            }
        };
        Params {
            zp: vec![zp],
            scale: vec![scale],
            qtype,
            axis: None,
        }
    }

    fn find_init(&self, name: &str) -> Option<usize> {
        self.m
            .graph
            .inits
            .iter()
            .position(|t| t.string(T_NAME) == name)
    }

    fn add_initializer(&mut self, t: Msg) {
        if self.find_init(&t.string(T_NAME)).is_none() {
            self.m.graph.inits.push(t);
        }
    }

    fn tensor_type(&self, name: &str) -> Option<i32> {
        match self.find_init(name) {
            Some(i) => Some(varint(&self.m.graph.inits[i], T_TYPE).unwrap_or(0) as i32),
            None => self.value_types.get(name).copied(),
        }
    }

    fn quantizable(&self, name: &str) -> bool {
        matches!(self.tensor_type(name), Some(t) if t == FLOAT || t == FLOAT16)
    }

    fn mark(&mut self, name: &str, provider: Option<(String, String)>, weight: bool) {
        if !self.quantizable(name) {
            return;
        }
        let info = TensorInfo {
            weight,
            provider: provider.clone(),
            axis: None,
        };
        if provider.is_some() || !self.to_quantize.contains(name) {
            self.to_quantize.insert(name, info);
        }
    }

    fn mark_activation(&mut self, name: &str) {
        self.mark(name, None, false);
    }

    fn mark_same_as_input(&mut self, out: &str, input: &str, node: &str) {
        self.mark(out, Some((input.into(), node.into())), false);
    }

    fn is_tensor_quantized(&self, name: &str) -> bool {
        self.to_quantize.contains(name) || self.bias_to_quantize.contains(name)
    }

    fn is_graph_output(&self, name: &str) -> bool {
        self.m
            .graph
            .outputs
            .iter()
            .any(|o| o.string(V_NAME) == name)
    }

    fn is_graph_input(&self, name: &str) -> bool {
        self.m.graph.inputs.iter().any(|o| o.string(V_NAME) == name)
    }

    fn replace_input_of_all_nodes(&mut self, from: &str, to: &str) {
        for n in &mut self.m.graph.nodes {
            replace_field(n, N_INPUT, from, to);
        }
    }

    fn replace_input_of_nodes(&mut self, from: &str, to: &str, names: &BTreeSet<String>) {
        for n in &mut self.m.graph.nodes {
            if names.contains(&Node(n).name()) {
                replace_field(n, N_INPUT, from, to);
            }
        }
    }

    fn replace_output_of_all_nodes(&mut self, from: &str, to: &str) {
        for n in &mut self.m.graph.nodes {
            replace_field(n, N_OUTPUT, from, to);
        }
    }

    /// QDQQuantizer.quantize_model.
    pub fn quantize_model(mut self) -> Result<Model, String> {
        let count = self.m.graph.nodes.len();
        for i in 0..count {
            let n = self.m.graph.nodes[i].clone();
            if self.should_quantize_node(&n) {
                self.quantize_node(i)?;
                let n = &self.m.graph.nodes[i];
                let name = Node(n).name();
                for x in Node(n).inputs() {
                    self.receiving.entry(x).or_default().push(name.clone());
                }
            }
            if Node(&n).op() == "DequantizeLinear" {
                self.producing_dq.extend(Node(&n).outputs());
            }
        }
        self.init_params = self.calc_initializer_quant_params()?;
        self.adjust_weight_scales_for_bias()?;
        self.quantize_normal_tensors()?;
        self.quantize_sharing_param_tensors()?;
        self.quantize_bias_tensors()?;
        let mut remove = std::mem::take(&mut self.nodes_to_remove);
        remove.sort_unstable();
        remove.dedup();
        for i in remove.into_iter().rev() {
            self.m.graph.nodes.remove(i);
        }
        self.clean_initializers();
        set_string(&mut self.m.model, 2, "onnx.quantize");
        set_string(&mut self.m.model, 3, "0.1.0");
        if self.domain.as_deref() == Some(MS_DOMAIN) {
            self.set_opset_import(MS_DOMAIN, 1);
        }
        crate::prep::topological_sort(&mut self.m.graph)?;
        Ok(self.m)
    }

    fn set_opset_import(&mut self, domain: &str, version: u64) {
        let mut sets = self.m.model.msgs(8).unwrap_or_default();
        match sets.iter_mut().find(|o| o.string(1) == domain) {
            Some(o) => {
                o.fields.retain(|f| f.num != 2);
                o.push_varint(2, version);
            }
            None => {
                let mut o = Msg::default();
                o.push_bytes(1, domain.as_bytes().to_vec());
                o.push_varint(2, version);
                sets.push(o);
            }
        }
        self.m.model.set_repeated(8, &sets);
    }

    /// The QDQ operator classes (registry.QDQRegistry).
    fn quantize_node(&mut self, i: usize) -> Result<(), String> {
        let n = self.m.graph.nodes[i].clone();
        let node = Node(&n);
        let (op, name, ins, outs) = (node.op(), node.name(), node.inputs(), node.outputs());
        match op.as_str() {
            "Conv" | "ConvTranspose" => {
                self.mark_activation(&ins[0]);
                self.mark_activation(&outs[0]);
                let default_axis = if op == "Conv" { 0 } else { 1 };
                match self.is_tensor_per_channel(&ins[1], default_axis) {
                    Some(axis) => {
                        if let Some(t) = self.find_init(&ins[1]) {
                            let dt = varint(&self.m.graph.inits[t], T_TYPE).unwrap_or(0) as i32;
                            if dt == FLOAT || dt == FLOAT16 {
                                self.to_quantize.insert(
                                    &ins[1],
                                    TensorInfo {
                                        weight: true,
                                        provider: None,
                                        axis: Some(axis),
                                    },
                                );
                            }
                        }
                    }
                    None => self.mark(&ins[1], None, true),
                }
                if ins.len() == 3 {
                    self.quantize_bias_tensor(&name, &ins[2], &ins[0], &ins[1])?;
                }
            }
            "Clip" | "Relu" => {
                if !self.is_tensor_quantized(&ins[0]) {
                    return Ok(());
                }
                if !self.s.activation_symmetric
                    && self.try_replacing_upstream_output(&ins[0], &outs[0])?
                {
                    self.nodes_to_remove.push(i);
                } else {
                    self.mark_activation(&ins[0]);
                }
                self.mark_activation(&outs[0]);
            }
            "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze" | "AveragePool" | "Slice"
            | "TopK" | "MaxPool" => {
                if op == "MaxPool" && self.m.opset() < 12 {
                    return Ok(());
                }
                if self.is_tensor_quantized(&ins[0]) {
                    self.mark_same_as_input(&outs[0], &ins[0], &name);
                }
            }
            "Pad" => {
                for x in ins.iter().filter(|x| !x.is_empty()) {
                    self.mark_activation(x);
                }
                if self.pad_output_same_as_input(&node) {
                    self.mark_same_as_input(&outs[0], &ins[0], &name);
                } else {
                    self.mark_activation(&outs[0]);
                }
            }
            "Gemm"
            | "Resize"
            | "MatMul"
            | "Split"
            | "Gather"
            | "GatherElements"
            | "Where"
            | "InstanceNormalization"
            | "LayerNormalization"
            | "BatchNormalization" => {
                return Err(format!("{op} ({name}): its QDQ quantizer is not ported"));
            }
            _ => {
                for x in ins.iter().chain(&outs) {
                    self.mark_activation(x);
                }
            }
        }
        Ok(())
    }

    /// QDQPad._should_quantize_output_same_as_input.
    fn pad_output_same_as_input(&self, node: &Node) -> bool {
        let mode = node.str_attr("mode").unwrap_or_else(|| "constant".into());
        if matches!(mode.as_str(), "reflect" | "edge" | "wrap") {
            return true;
        }
        if mode != "constant" {
            return false;
        }
        let ins = node.inputs();
        // ONNXModel.get_tensor_type: value infos, graph inputs, graph outputs.
        let g = &self.m.graph;
        let elem = g
            .value_info
            .iter()
            .chain(&g.inputs)
            .chain(&g.outputs)
            .find(|v| v.string(V_NAME) == ins[0])
            .and_then(Ty::of)
            .map(|t| t.elem);
        let Some(elem) = elem else { return false };
        let value: Option<(i32, Vec<u8>)> = if self.m.opset() < 11 {
            // The pad value is an attribute before opset 11.
            return (elem == FLOAT || elem == FLOAT16) && node.float("value").unwrap_or(0.0) == 0.0;
        } else if ins.len() >= 3 && !ins[2].is_empty() {
            self.constant_value(&ins[2])
        } else {
            Some((elem, vec![0; 4]))
        };
        match value {
            Some((FLOAT, b)) => f32::from_le_bytes(b[..4].try_into().unwrap()) == 0.0,
            Some((FLOAT16, b)) => u16::from_le_bytes([b[0], b[1]]) & 0x7fff == 0,
            _ => false,
        }
    }

    fn constant_value(&self, name: &str) -> Option<(i32, Vec<u8>)> {
        for n in &self.m.graph.nodes {
            let node = Node(n);
            if node.op() == "Constant" && node.outputs()[0] == name {
                let t = node.attr("value")?.msg(5).ok()?;
                let t = Tensor::parse(&t);
                return Some((t.dtype, t.raw));
            }
        }
        let t = Tensor::parse(&self.m.graph.inits[self.find_init(name)?]);
        (!t.raw.is_empty()).then_some((t.dtype, t.raw))
    }

    fn is_tensor_per_channel(&self, name: &str, default_axis: i64) -> Option<i64> {
        if !self.initial_inits.contains(name) {
            return None;
        }
        if self.s.overrides.get(name).is_some() {
            // Per-tensor overrides (the only kind ported).
            return None;
        }
        if !self.s.per_channel {
            return None;
        }
        let rank = self.initial_init_ranks[name] as i64;
        let axis = if default_axis < 0 {
            default_axis + rank
        } else {
            default_axis
        };
        (axis >= 0 && axis < rank).then_some(axis)
    }

    fn quantize_bias_tensor(
        &mut self,
        node: &str,
        bias: &str,
        input: &str,
        weight: &str,
    ) -> Result<(), String> {
        if self.s.overrides.get(bias).is_some() {
            return Err(format!("{bias}: overrides on a bias are not ported"));
        }
        let Some(b) = self.find_init(bias) else {
            return Ok(());
        };
        let dt = varint(&self.m.graph.inits[b], T_TYPE).unwrap_or(0) as i32;
        if dt != FLOAT && dt != FLOAT16 {
            return Ok(());
        }
        let mut actual = bias.to_string();
        if self.bias_to_quantize.contains(bias) {
            // _dup_initializer
            let suffix = crate::prep::largest_suffix(
                self.m.graph.inits.iter().map(|t| t.string(T_NAME)),
                bias,
            ) + 1;
            actual = format!("{bias}{suffix}");
            let mut copy = self.m.graph.inits[b].clone();
            set_string(&mut copy, T_NAME, &actual);
            self.add_initializer(copy);
            let only: BTreeSet<String> = [node.to_string()].into();
            self.replace_input_of_nodes(bias, &actual, &only);
        }
        self.bias_to_quantize.insert(
            &actual,
            BiasInfo {
                node: node.into(),
                input: input.into(),
                weight: weight.into(),
                beta: 1.0,
            },
        );
        Ok(())
    }

    fn try_replacing_upstream_output(&mut self, up: &str, out: &str) -> Result<bool, String> {
        let Some(po) = self.params.get(out) else {
            return Ok(false);
        };
        if po.converted.is_some() {
            return Ok(false);
        }
        let pu = self.params.get(up).ok_or(format!("{up}: not calibrated"))?;
        if pu.converted.is_none()
            && self.input_name_to_nodes().get(up) == Some(&1)
            && !self.is_graph_output(up)
            && !self.is_graph_input(up)
        {
            self.replace_output_of_all_nodes(up, out);
            self.to_quantize.remove(up);
            return Ok(true);
        }
        Ok(false)
    }

    /// QDQQuantizer._calc_initializer_quant_params.
    fn calc_initializer_quant_params(&self) -> Result<HashMap<String, Params>, String> {
        let mut out = HashMap::new();
        for (name, info) in self.to_quantize.snapshot() {
            let Some(i) = self.find_init(&name) else {
                continue;
            };
            let t = &self.m.graph.inits[i];
            let data = floats_of(t)?;
            let dims = varints(t, T_DIMS);
            let ov = self.override_of(&name);
            let mut qtype = if info.weight {
                self.s.weight
            } else {
                self.s.activation
            };
            if let (Some(s), Some(z)) = (ov.scale, ov.zero_point) {
                qtype = ov.quant_type.unwrap_or(qtype);
                out.insert(
                    name,
                    Params {
                        zp: vec![z],
                        scale: vec![s],
                        qtype,
                        axis: None,
                    },
                );
                continue;
            }
            qtype = ov.quant_type.unwrap_or(qtype);
            let axis = info.axis;
            let sym_default = axis.is_some()
                || if info.weight {
                    self.s.weight_symmetric
                } else {
                    self.s.activation_symmetric
                };
            let sym = ov.symmetric.unwrap_or(sym_default);
            let p = match axis {
                None => {
                    let (zp, scale) =
                        qmath::data_scale_zp(&data, qtype, sym, self.s.min_real_range);
                    Params {
                        zp: vec![zp],
                        scale: vec![scale],
                        qtype,
                        axis: None,
                    }
                }
                Some(a) => {
                    let a = a as usize;
                    let (mut zp, mut scale) = (Vec::new(), Vec::new());
                    for c in 0..dims[a] as usize {
                        let (z, s) = qmath::data_scale_zp(
                            &channel(&data, &dims, a, c),
                            qtype,
                            sym,
                            self.s.min_real_range,
                        );
                        zp.push(z);
                        scale.push(s);
                    }
                    Params {
                        zp,
                        scale,
                        qtype,
                        axis: Some(a as i64),
                    }
                }
            };
            out.insert(name, p);
        }
        Ok(out)
    }

    /// _adjust_weight_quant_params_for_bias_tensors: weight scales raised
    /// where input scale x weight scale would overflow the int32 bias.
    fn adjust_weight_scales_for_bias(&mut self) -> Result<(), String> {
        for (bias, info) in self.bias_to_quantize.snapshot() {
            if !self.params.contains_key(&info.input)
                || !self.to_quantize.contains(&info.input)
                || !self.init_params.contains_key(&info.weight)
            {
                continue;
            }
            let input_scale = self.params[&info.input].clone();
            let input_scale = match (&input_scale.converted, &input_scale.recv) {
                (Some(c), None) => c.scale[0],
                (Some(c), Some(r)) if r.contains(&info.node) => c.scale[0],
                _ => input_scale.original.scale[0],
            };
            let wp = self.init_params[&info.weight].clone();
            if !matches!(wp.qtype, QType::I8 | QType::I16) || wp.zp.iter().any(|&z| z != 0) {
                continue;
            }
            let b = floats_of(&self.m.graph.inits[self.find_init(&bias).ok_or("bias gone")?])?;
            let qrange = i32::MAX as f64 - (i32::MIN as f64 + 1.0);
            let mut scale = wp.scale.clone();
            let mut updated = false;
            let mut fix = |s: &mut f32, absmax: f32| {
                // multiplicative_epsilon * (2.0 * absmax) in float32, then
                // divided by the float64 range.
                let smallest = (1.0001f32 * (2.0f32 * absmax)) as f64 / qrange;
                let candidate = input_scale as f64 * *s as f64;
                if candidate < smallest && candidate > 0.0 {
                    let ratio = smallest / candidate;
                    *s = (*s as f64 * ratio) as f32;
                    updated = true;
                }
            };
            match wp.axis {
                None => {
                    let lo = b.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
                    let hi = b.iter().copied().fold(f32::NEG_INFINITY, f32::max).max(0.0);
                    // np.minimum(bias.min(), float64 0): the float64 path.
                    let absmax = (lo as f64).abs().max((hi as f64).abs());
                    let smallest = 1.0001 * (2.0 * absmax) / qrange;
                    let candidate = input_scale as f64 * scale[0] as f64;
                    if candidate < smallest && candidate > 0.0 {
                        scale[0] = (scale[0] as f64 * (smallest / candidate)) as f32;
                        updated = true;
                    }
                }
                Some(_) => {
                    for (k, s) in scale.iter_mut().enumerate() {
                        fix(s, b[k].abs());
                    }
                }
            }
            if updated {
                self.init_params.get_mut(&info.weight).unwrap().scale = scale;
            }
        }
        Ok(())
    }

    /// _make_scale_zp_initializers: zero point, then scale.
    fn make_scale_zp(&mut self, name: &str, p: &Params, suffix: &str) -> QValue {
        let zp_name = format!("{name}_zero_point{suffix}");
        let scale_name = format!("{name}_scale{suffix}");
        let dims: Vec<i64> = match p.axis {
            Some(_) => vec![p.scale.len() as i64],
            None => vec![],
        };
        self.add_initializer(make_tensor(&zp_name, p.qtype.onnx(), &dims, &[], &p.zp));
        self.add_initializer(make_tensor(&scale_name, FLOAT, &dims, &p.scale, &[]));
        QValue {
            scale: scale_name,
            zp: zp_name,
        }
    }

    fn add_qdq_for_initializer(&mut self, name: &str) -> Result<(), String> {
        if self.quantized.contains_key(name) {
            return Ok(());
        }
        let p = self.init_params[name].clone();
        let qv = self.make_scale_zp(name, &p, "");
        let dq_out = format!("{name}_DequantizeLinear_Output");
        self.replace_input_of_all_nodes(name, &dq_out);
        // quantize_onnx_initializer
        let t = &self.m.graph.inits[self.find_init(name).ok_or("weight gone")?];
        let data = floats_of(t)?;
        let dims = varints(t, T_DIMS);
        let mut q = vec![0i64; data.len()];
        match p.axis {
            None => {
                for (k, &x) in data.iter().enumerate() {
                    q[k] = qmath::quantize(x, p.scale[0], p.zp[0], p.qtype);
                }
            }
            Some(a) => {
                let a = a as usize;
                let inner: usize = dims[a + 1..].iter().product::<i64>() as usize;
                let n = dims[a] as usize;
                for (k, &x) in data.iter().enumerate() {
                    let c = (k / inner) % n;
                    q[k] = qmath::quantize(x, p.scale[c], p.zp[c], p.qtype);
                }
            }
        }
        let raw: Vec<u8> = q.iter().flat_map(|&v| p.qtype.bytes(v)).collect();
        let qname = format!("{name}_quantized");
        self.add_initializer(from_array(&qname, p.qtype.onnx(), &dims, raw));
        let dq = qdq_node(
            "DequantizeLinear",
            &[&qname, &qv.scale, &qv.zp],
            &dq_out,
            &format!("{name}_DequantizeLinear"),
            p.axis,
            &self.domain,
        );
        self.m.graph.nodes.push(dq);
        self.quantized.insert(
            name.into(),
            Quantized {
                original: qv,
                converted: None,
                recv: None,
            },
        );
        Ok(())
    }

    fn create_q(&mut self, input: &str, output: &str, name: &str, qv: &QValue) {
        let n = qdq_node(
            "QuantizeLinear",
            &[input, &qv.scale, &qv.zp],
            output,
            name,
            None,
            &self.domain,
        );
        self.m.graph.nodes.push(n);
    }

    fn create_dq(&mut self, input: &str, output: &str, name: &str, qv: &QValue) {
        let n = qdq_node(
            "DequantizeLinear",
            &[input, &qv.scale, &qv.zp],
            output,
            name,
            None,
            &self.domain,
        );
        self.m.graph.nodes.push(n);
    }

    fn add_qdq_pair_for_activation(&mut self, t: &str, qv: &QValue) {
        let mut q_input = t.to_string();
        let mut dq_output = format!("{t}_DequantizeLinear_Output");
        if self.is_graph_output(t) {
            q_input = format!("{t}_QuantizeLinear_Input");
            dq_output = t.to_string();
            self.replace_output_of_all_nodes(t, &q_input);
        } else {
            self.replace_input_of_all_nodes(t, &dq_output);
        }
        let q_out = format!("{t}_QuantizeLinear_Output");
        self.create_q(&q_input, &q_out, &format!("{t}_QuantizeLinear"), qv);
        self.create_dq(&q_out, &dq_output, &format!("{t}_DequantizeLinear"), qv);
        self.quantized.insert(
            t.into(),
            Quantized {
                original: qv.clone(),
                converted: None,
                recv: None,
            },
        );
    }

    /// _add_qdq_ops_for_converted_activation.
    fn add_qdq_for_converted(
        &mut self,
        t: &str,
        first: &QValue,
        conv: &QValue,
        recv: Option<BTreeSet<String>>,
    ) {
        let tensor_recv: BTreeSet<String> = self
            .receiving
            .get(t)
            .map(|v| v.iter().cloned().collect())
            .unwrap_or_default();
        let (convert_recv, original_recv) = match recv {
            None => (tensor_recv.clone(), BTreeSet::new()),
            Some(r) => {
                let orig: BTreeSet<String> = tensor_recv.difference(&r).cloned().collect();
                (r, orig)
            }
        };
        let all_use_converted = convert_recv.len() == tensor_recv.len();
        let is_output = self.is_graph_output(t);
        let mut first_q_input = t.to_string();
        if is_output {
            first_q_input = format!("{t}_QuantizeLinear_Input");
            self.replace_output_of_all_nodes(t, &first_q_input);
        }
        let first_q_output = format!("{t}_QuantizeLinear_Output");
        self.create_q(
            &first_q_input,
            &first_q_output,
            &format!("{t}_QuantizeLinear"),
            first,
        );
        let mut first_dq_output = format!("{t}_DequantizeLinear_Output");
        if is_output && !all_use_converted {
            first_dq_output = t.to_string();
        }
        if !original_recv.is_empty() && first_dq_output != t {
            self.replace_input_of_nodes(t, &first_dq_output, &original_recv);
        }
        self.create_dq(
            &first_q_output,
            &first_dq_output,
            &format!("{t}_DequantizeLinear"),
            first,
        );
        let mut second_q_input = first_dq_output.clone();
        if !all_use_converted {
            second_q_input = format!("{t}_convert_QuantizeLinear_Input");
            self.create_dq(
                &first_q_output,
                &second_q_input,
                &format!("{t}_convert_clone_DequantizeLinear"),
                first,
            );
        }
        let second_q_output = format!("{t}_convert_QuantizeLinear_Output");
        self.create_q(
            &second_q_input,
            &second_q_output,
            &format!("{t}_convert_QuantizeLinear"),
            conv,
        );
        let mut second_dq_output = format!("{t}_convert_DequantizeLinear_Output");
        if is_output && all_use_converted {
            second_dq_output = t.to_string();
        }
        if !convert_recv.is_empty() && second_dq_output != t {
            self.replace_input_of_nodes(t, &second_dq_output, &convert_recv);
        }
        self.create_dq(
            &second_q_output,
            &second_dq_output,
            &format!("{t}_convert_DequantizeLinear"),
            conv,
        );
        self.quantized.insert(
            t.into(),
            Quantized {
                original: first.clone(),
                converted: Some(conv.clone()),
                recv: Some(convert_recv),
            },
        );
    }

    fn quantize_normal_tensors(&mut self) -> Result<(), String> {
        for (name, info) in self.to_quantize.snapshot() {
            if self.quantized.contains_key(&name) || info.provider.is_some() {
                continue;
            }
            if self.find_init(&name).is_some() {
                self.add_qdq_for_initializer(&name)?;
            } else {
                if self.producing_dq.contains(&name) {
                    self.to_quantize.remove(&name);
                    continue;
                }
                let tp = self.params.get(&name).cloned().ok_or(format!(
                    "{name}: no quantization parameters (not calibrated)"
                ))?;
                let first = self.make_scale_zp(&name, &tp.original, "");
                match &tp.converted {
                    None => self.add_qdq_pair_for_activation(&name, &first),
                    Some(c) => {
                        let conv = self.make_scale_zp(&name, c, "_convert");
                        self.add_qdq_for_converted(&name, &first, &conv, tp.recv.clone());
                    }
                }
            }
            self.to_quantize.remove(&name);
        }
        Ok(())
    }

    fn quantize_sharing_param_tensors(&mut self) -> Result<(), String> {
        while !self.to_quantize.is_empty() {
            let mut progress = false;
            for (name, info) in self.to_quantize.snapshot() {
                let Some((input, node)) = &info.provider else {
                    continue;
                };
                let Some(q) = self.quantized.get(input) else {
                    continue;
                };
                let qv = q.for_consumer(node).clone();
                self.to_quantize.remove(&name);
                progress = true;
                if self.find_init(&name).is_some() {
                    return Err(format!(
                        "{name}: shared quantization parameters for a weight"
                    ));
                }
                if self.producing_dq.contains(&name) {
                    return Err(format!("{name}: already quantized"));
                }
                let conv = match self
                    .params
                    .get(&name)
                    .and_then(|p| p.converted.clone().map(|c| (c, p.recv.clone())))
                {
                    Some((c, recv)) => Some((self.make_scale_zp(&name, &c, "_convert"), recv)),
                    None => None,
                };
                match conv {
                    None => self.add_qdq_pair_for_activation(&name, &qv),
                    Some((c, recv)) => self.add_qdq_for_converted(&name, &qv, &c, recv),
                }
            }
            if !progress {
                return Err(format!(
                    "tensors left without quantization parameters: {:?}",
                    self.to_quantize.keys
                ));
            }
        }
        Ok(())
    }

    /// The scale a consumer sees for a tensor, as a float32 array.
    fn tensor_scale(&self, name: &str, node: &str) -> Option<Vec<f32>> {
        let q = self.quantized.get(name)?;
        let s = &q.for_consumer(node).scale;
        floats_of(&self.m.graph.inits[self.find_init(s)?]).ok()
    }

    fn quantize_bias_tensors(&mut self) -> Result<(), String> {
        for (bias, info) in self.bias_to_quantize.snapshot() {
            if self.quantized.contains_key(&bias) {
                continue;
            }
            let ws = self
                .tensor_scale(&info.weight, &info.node)
                .ok_or(format!("{}: no weight scale for bias {bias}", info.weight))?;
            let is = self
                .tensor_scale(&info.input, &info.node)
                .ok_or(format!("{}: no input scale for bias {bias}", info.input))?;
            // input_scale * weight_scale * beta (numpy broadcasting, float32).
            let bscale: Vec<f32> = if is.len() == 1 {
                ws.iter().map(|&w| is[0] * w * info.beta).collect()
            } else if ws.len() == 1 {
                is.iter().map(|&x| x * ws[0] * info.beta).collect()
            } else {
                is.iter()
                    .zip(&ws)
                    .map(|(&x, &w)| x * w * info.beta)
                    .collect()
            };
            let bi = self.find_init(&bias).ok_or("bias gone")?;
            let bt = &self.m.graph.inits[bi];
            let data = floats_of(bt)?;
            let dims = varints(bt, T_DIMS);
            let q: Vec<i32> = data
                .iter()
                .enumerate()
                .map(|(k, &b)| {
                    qmath::quantize_bias(b, bscale[if bscale.len() == 1 { 0 } else { k }])
                })
                .collect();
            let qname = format!("{bias}_quantized");
            let raw: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.m
                .graph
                .inits
                .push(from_array(&qname, INT32, &dims, raw));
            let sname = format!("{qname}_scale");
            let sraw: Vec<u8> = bscale.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.m
                .graph
                .inits
                .push(from_array(&sname, FLOAT, &[bscale.len() as i64], sraw));
            let zname = format!("{qname}_zero_point");
            let zp = if bscale.len() > 1 {
                from_array(
                    &zname,
                    INT32,
                    &[bscale.len() as i64],
                    vec![0; 4 * bscale.len()],
                )
            } else {
                make_tensor(&zname, INT32, &[], &[], &[0])
            };
            self.m.graph.inits.push(zp);
            let axis = (bscale.len() > 1).then_some(0);
            // remove_initializer
            let removed = self.m.graph.inits.remove(bi);
            let rname = removed.string(T_NAME);
            if let Some(k) = self
                .m
                .graph
                .inputs
                .iter()
                .position(|v| v.string(V_NAME) == rname)
            {
                self.m.graph.inputs.remove(k);
            }
            let dq = qdq_node(
                "DequantizeLinear",
                &[&qname, &sname, &zname],
                &bias,
                &format!("{bias}_DequantizeLinear"),
                axis,
                &self.domain,
            );
            self.m.graph.nodes.push(dq);
            self.quantized.insert(
                bias.clone(),
                Quantized {
                    original: QValue {
                        scale: sname,
                        zp: zname,
                    },
                    converted: None,
                    recv: None,
                },
            );
        }
        Ok(())
    }

    /// _clean_initializers_helper: drops initializers nothing reads.
    fn clean_initializers(&mut self) {
        let g = &mut self.m.graph;
        let mut wanted: HashSet<String> = g
            .nodes
            .iter()
            .flat_map(|n| Node(n).inputs())
            .filter(|x| !x.is_empty())
            .collect();
        wanted.extend(
            g.outputs
                .iter()
                .map(|o| o.string(V_NAME))
                .filter(|x| !x.is_empty()),
        );
        for n in &g.nodes {
            for o in Node(n).outputs() {
                wanted.remove(&o);
            }
        }
        let mut unused = HashSet::new();
        for (i, t) in g.inits.iter().enumerate() {
            if !wanted.remove(&t.string(T_NAME)) {
                unused.insert(i);
            }
        }
        let removed: HashSet<String> = unused.iter().map(|&i| g.inits[i].string(T_NAME)).collect();
        let mut i = 0;
        g.inits.retain(|_| {
            i += 1;
            !unused.contains(&(i - 1))
        });
        g.inputs.retain(|v| !removed.contains(&v.string(V_NAME)));
    }
}

/// ONNXModel.replace_node_input / replace_node_output.
fn replace_field(n: &mut Msg, num: u32, from: &str, to: &str) {
    for f in n.fields.iter_mut().filter(|f| f.num == num) {
        if let crate::pb::Value::Bytes(b) = &mut f.value
            && b == from.as_bytes()
        {
            *b = to.as_bytes().to_vec();
        }
    }
}
