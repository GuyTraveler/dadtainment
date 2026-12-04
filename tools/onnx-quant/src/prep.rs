//! What runs before the quantizer: QNN pre-processing
//! (qnn_preprocess_model), the shape-inferred load the quantizer works
//! on (load_model_with_shape_infer), ONNXModel.topological_sort, and
//! get_qnn_qdq_config's tensor overrides (the mixed-precision fixer and
//! the QNN compatibility overrides).

use crate::model::*;
use crate::onnx::{Graph, Model};
use crate::qmath::QType;
use std::collections::{BTreeSet, HashMap, HashSet};

/// The keys onnx.helper.set_model_props writes: `first` then the model's
/// own entries (an existing key keeps the first place, with its value).
fn put_metadata_first(m: &mut Model, key: &str, value: &str) {
    let mut entries: Vec<(String, String)> = vec![(key.into(), value.into())];
    for e in m
        .model
        .msgs(crate::onnx::MODEL_METADATA)
        .unwrap_or_default()
    {
        let (k, v) = (e.string(1), e.string(2));
        match entries.iter_mut().find(|(ek, _)| *ek == k) {
            Some(slot) => slot.1 = v,
            None => entries.push((k, v)),
        }
    }
    let msgs: Vec<crate::pb::Msg> = entries
        .iter()
        .map(|(k, v)| {
            let mut e = crate::pb::Msg::default();
            e.push_bytes(1, k.as_bytes().to_vec());
            e.push_bytes(2, v.as_bytes().to_vec());
            e
        })
        .collect();
    m.model.set_repeated(crate::onnx::MODEL_METADATA, &msgs);
}

/// load_model_with_shape_infer: ONNX shape inference, then the
/// "onnx.infer" metadata entry.
pub fn shape_infer(m: &mut Model) -> Result<(), String> {
    crate::infer::infer_shapes(&mut m.graph)?;
    put_metadata_first(m, "onnx.infer", "onnxruntime.quant");
    Ok(())
}

/// qnn_preprocess_model with its defaults. Of its rewrites only the naming
/// of unnamed nodes is ported; a model the Gelu, LpNormalization or
/// SpaceToDepth fusions would change is refused. Returns whether the
/// model changed (and then it is shape-inferred and topologically sorted,
/// as the "_pre" model the Python wrote).
pub fn qnn_preprocess(m: &mut Model) -> Result<bool, String> {
    let mut work = Model {
        model: m.model.clone(),
        graph: Graph::parse(&m.graph.to_msg())?,
    };
    shape_infer(&mut work)?;
    refuse_fusions(&work.graph)?;
    let prefix = "qnn_preproc_node_";
    let mut next = largest_suffix(work.graph.nodes.iter().map(|n| Node(n).name()), prefix) + 1;
    let mut modified = false;
    for n in &mut work.graph.nodes {
        if Node(n).op() != "Constant" && Node(n).name().is_empty() {
            set_string(n, N_NAME, &format!("{prefix}{next}"));
            next += 1;
            modified = true;
        }
    }
    if modified {
        topological_sort(&mut work.graph)?;
        *m = work;
    }
    Ok(modified)
}

fn refuse_fusions(g: &Graph) -> Result<(), String> {
    let ops: HashSet<String> = g.nodes.iter().map(|n| Node(n).op()).collect();
    for (op, fusion) in [("Erf", "Gelu"), ("ReduceL2", "LpNormalization")] {
        if ops.contains(op) {
            return Err(format!(
                "the model has {op} nodes: QNN pre-processing's {fusion} fusion is not ported"
            ));
        }
    }
    // FusionSpaceToDepth: Reshape, then Transpose / Reshape alternating,
    // each the single consumer of the one before (seven nodes).
    let mut consumers: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        for x in Node(n).inputs() {
            if !x.is_empty() {
                consumers.entry(x).or_default().push(i);
            }
        }
    }
    for n in &g.nodes {
        if Node(n).op() != "Reshape" {
            continue;
        }
        let mut at = n;
        let mut chain = true;
        for want in [
            "Transpose",
            "Reshape",
            "Transpose",
            "Reshape",
            "Transpose",
            "Reshape",
        ] {
            let out = Node(at).outputs()[0].clone();
            match consumers.get(&out).map(Vec::as_slice) {
                Some([c]) if Node(&g.nodes[*c]).op() == want => at = &g.nodes[*c],
                _ => {
                    chain = false;
                    break;
                }
            }
        }
        if chain {
            return Err(
                "the model has a Reshape/Transpose chain QNN pre-processing may fuse into \
                 SpaceToDepth: that fusion is not ported"
                    .into(),
            );
        }
    }
    Ok(())
}

/// The largest integer suffix of names starting with `prefix` (-1 if none).
pub fn largest_suffix(names: impl Iterator<Item = String>, prefix: &str) -> i64 {
    names
        .filter(|n| !n.is_empty())
        .filter_map(|n| n.strip_prefix(prefix).and_then(|s| s.parse::<i64>().ok()))
        .fold(-1, i64::max)
}

/// ONNXModel.topological_sort.
pub fn topological_sort(g: &mut Graph) -> Result<(), String> {
    let n = g.nodes.len();
    let mut deps = vec![0i64; n];
    let mut deps_to_nodes: HashMap<String, Vec<usize>> = HashMap::new();
    let mut sorted: Vec<usize> = Vec::new();
    for (i, node) in g.nodes.iter().enumerate() {
        let ins: Vec<String> = Node(node)
            .inputs()
            .into_iter()
            .filter(|x| !x.is_empty())
            .collect();
        deps[i] = ins.len() as i64;
        if deps[i] == 0 {
            sorted.push(i);
            continue;
        }
        for x in ins {
            deps_to_nodes.entry(x).or_default().push(i);
        }
    }
    let mut names: Vec<String> = g
        .inits
        .iter()
        .map(|t| t.string(T_NAME))
        .chain(g.inputs.iter().map(|v| v.string(V_NAME)))
        .collect();
    names.sort();
    names.dedup();
    let release = |name: &str, sorted: &mut Vec<usize>, deps: &mut Vec<i64>| {
        if let Some(list) = deps_to_nodes.get(name) {
            for &i in list {
                deps[i] -= 1;
                if deps[i] == 0 {
                    sorted.push(i);
                }
            }
        }
    };
    for name in &names {
        release(name, &mut sorted, &mut deps);
    }
    let mut start = 0;
    while start < sorted.len() {
        for out in Node(&g.nodes[sorted[start]]).outputs() {
            release(&out, &mut sorted, &mut deps);
        }
        start += 1;
    }
    if sorted.len() != n {
        return Err("the graph is not a DAG".into());
    }
    let old = std::mem::take(&mut g.nodes);
    let mut slots: Vec<Option<crate::pb::Msg>> = old.into_iter().map(Some).collect();
    g.nodes = sorted.iter().map(|&i| slots[i].take().unwrap()).collect();
    Ok(())
}

// ---------------------------------------------------------------------
// Tensor quantization overrides (per-tensor ones: all these models use).

/// The convert part of an override: consumers (all, or `recv_nodes`)
/// receive the tensor re-quantized to another type.
#[derive(Clone, Debug, PartialEq)]
pub struct Convert {
    pub quant_type: QType,
    pub symmetric: Option<bool>,
    pub recv_nodes: Option<BTreeSet<String>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Override {
    pub quant_type: Option<QType>,
    pub symmetric: Option<bool>,
    pub scale: Option<f32>,
    pub zero_point: Option<i64>,
    pub convert: Option<Convert>,
}

/// TensorQuantOverridesHelper: overrides by tensor name, in insertion order.
#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub list: Vec<(String, Override)>,
}

impl Overrides {
    pub fn get(&self, name: &str) -> Option<&Override> {
        self.list.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut Override> {
        self.list
            .iter_mut()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }

    pub fn entry(&mut self, name: &str) -> &mut Override {
        if self.get(name).is_none() {
            self.list.push((name.to_string(), Override::default()));
        }
        self.get_mut(name).unwrap()
    }

    pub fn types(&self) -> Vec<QType> {
        let mut out = Vec::new();
        for (_, o) in &self.list {
            out.extend(o.quant_type);
            out.extend(o.convert.as_ref().map(|c| c.quant_type));
        }
        out
    }

    fn output_qtype_info(&self, name: &str, default: QType) -> TypeInfo {
        match self.get(name) {
            None => TypeInfo {
                quant_type: Some(default),
                symmetric: None,
            },
            Some(o) => TypeInfo {
                quant_type: Some(o.quant_type.unwrap_or(default)),
                symmetric: o.symmetric,
            },
        }
    }
}

/// QuantTypeInfo (per-tensor: no axis, no reduce_range).
#[derive(Clone, Copy, Debug)]
struct TypeInfo {
    quant_type: Option<QType>,
    symmetric: Option<bool>,
}

impl PartialEq for TypeInfo {
    fn eq(&self, o: &TypeInfo) -> bool {
        self.quant_type == o.quant_type
            && (self.symmetric.is_none() || o.symmetric.is_none() || self.symmetric == o.symmetric)
    }
}

impl TypeInfo {
    fn of(o: &Override, default: Option<QType>) -> TypeInfo {
        TypeInfo {
            quant_type: o.quant_type.or(default),
            symmetric: o.symmetric,
        }
    }
}

/// get_qnn_qdq_config's override processing: the mixed-precision fixer
/// (add_qtype_converts) and QnnCompatibilityOverrides. `m` is the
/// shape-inferred model.
pub fn qnn_overrides(m: &Model, mut ov: Overrides, activation: QType) -> Result<Overrides, String> {
    let g = &m.graph;
    let inits: HashMap<String, i32> = g
        .inits
        .iter()
        .map(|t| (t.string(T_NAME), varint(t, T_TYPE).unwrap_or(0) as i32))
        .collect();
    let mut elem: HashMap<String, i32> = HashMap::new();
    for v in g.value_info.iter().chain(&g.outputs).chain(&g.inputs) {
        if let Some(t) = Ty::of(v) {
            elem.insert(v.string(V_NAME), t.elem);
        }
    }
    for (name, _) in &ov.list {
        if !inits.contains_key(name) && !elem.contains_key(name) {
            return Err(format!("{name}: no such tensor in the model"));
        }
    }
    let quantizable = |t: &str| -> bool {
        let float = |e: i32| e == FLOAT || e == 10;
        match inits.get(t) {
            Some(&e) => float(e),
            None => elem.get(t).is_some_and(|&e| float(e)),
        }
    };
    let mut producers: HashMap<String, usize> = HashMap::new();
    let mut consumers: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        for x in Node(n).inputs() {
            if !x.is_empty() {
                consumers.entry(x).or_default().push(i);
            }
        }
        for o in Node(n).outputs() {
            producers.insert(o, i);
        }
    }

    if !ov.list.is_empty() {
        // MixedPrecisionTensorQuantOverridesFixer.get_desired_tensor_types
        struct Request {
            producer: Option<TypeInfo>,
            consumers: Option<(TypeInfo, BTreeSet<String>)>,
        }
        let mut reqs: Vec<(String, Request)> = Vec::new();
        let default_info = TypeInfo {
            quant_type: Some(activation),
            symmetric: Some(false),
        };
        let add =
            |reqs: &mut Vec<(String, Request)>, info: TypeInfo, ni: usize| -> Result<(), String> {
                let n = Node(&g.nodes[ni]);
                for o in n.outputs() {
                    if !quantizable(&o) {
                        continue;
                    }
                    match reqs.iter_mut().find(|(k, _)| *k == o) {
                        None => reqs.push((
                            o,
                            Request {
                                producer: Some(info),
                                consumers: None,
                            },
                        )),
                        Some((_, r)) => {
                            if r.producer.is_some_and(|p| p != info) {
                                return Err(format!("tensor {o} has multiple types"));
                            }
                            r.producer = Some(info);
                        }
                    }
                }
                for x in n.inputs() {
                    if x.is_empty() || inits.contains_key(&x) || !quantizable(&x) {
                        continue;
                    }
                    if !reqs.iter().any(|(k, _)| *k == x) {
                        reqs.push((
                            x.clone(),
                            Request {
                                producer: None,
                                consumers: None,
                            },
                        ));
                    }
                    let r = &mut reqs.iter_mut().find(|(k, _)| *k == x).unwrap().1;
                    let c = r.consumers.get_or_insert((info, BTreeSet::new()));
                    if c.0 != info {
                        return Err(format!(
                            "tensor {x} has consumers requesting different types"
                        ));
                    }
                    if n.name().is_empty() {
                        return Err(format!("a {} node has no name", n.op()));
                    }
                    c.1.insert(n.name());
                }
                Ok(())
            };
        for (name, o) in ov.list.clone() {
            if !quantizable(&name) || inits.contains_key(&name) {
                continue;
            }
            let info = TypeInfo::of(&o, Some(activation));
            if info != default_info && o.convert.is_none() {
                if let Some(&p) = producers.get(&name) {
                    add(&mut reqs, info, p)?;
                }
                for &c in consumers.get(&name).map(Vec::as_slice).unwrap_or(&[]) {
                    add(&mut reqs, info, c)?;
                }
            }
        }
        // MixedPrecisionTensorQuantOverridesFixer.apply
        let act = TypeInfo {
            quant_type: Some(activation),
            symmetric: None,
        };
        for (name, r) in reqs {
            let all: BTreeSet<String> = consumers
                .get(&name)
                .map(|c| c.iter().map(|&i| Node(&g.nodes[i]).name()).collect())
                .unwrap_or_default();
            match (r.producer, r.consumers) {
                (Some(p), None) => update_converted(&mut ov, &name, p, act, &all)?,
                (None, Some((c, names))) => {
                    let p = ov.output_qtype_info(&name, activation);
                    if p != c {
                        update_converted(&mut ov, &name, p, c, &names)?;
                    } else if !not_convert_consumers(&ov, &name, &names) {
                        return Err(format!(
                            "the override for {name} converts the type for consumers that need the original"
                        ));
                    }
                }
                (Some(p), Some((c, names))) => {
                    if p != c {
                        update_converted(&mut ov, &name, p, c, &names)?;
                    } else {
                        let original: BTreeSet<String> = all.difference(&names).cloned().collect();
                        if original.is_empty() {
                            if ov.get(&name).is_none() {
                                save(ov.entry(&name), p);
                            }
                        } else {
                            update_converted(&mut ov, &name, p, act, &original)?;
                        }
                    }
                }
                (None, None) => {
                    return Err(format!(
                        "type request for {name} has no producer or consumers"
                    ));
                }
            }
        }
    }

    // QnnCompatibilityOverrides.process_node
    for n in &g.nodes {
        let n = Node(n);
        let fixed = match n.op().as_str() {
            "MatMul" | "LayerNormalization" => {
                return Err(format!("{} nodes: not ported", n.op()));
            }
            "Sigmoid" => Some([(65536.0, 0i64), (32768.0, 0)]),
            "Tanh" => Some([(32768.0, 32768), (32768.0, 0)]),
            _ => None,
        };
        if let Some([u16_params, i16_params]) = fixed {
            let out = n.outputs()[0].clone();
            let t = ov.output_qtype_info(&out, activation).quant_type;
            let params = match t {
                Some(QType::U16) => Some(u16_params),
                Some(QType::I16) => Some(i16_params),
                _ => None,
            };
            if let Some((div, zp)) = params {
                let e = ov.entry(&out);
                e.quant_type = t;
                e.scale = Some((1.0f64 / div) as f32);
                e.zero_point = Some(zp);
            }
        }
    }
    Ok(ov)
}

fn save(o: &mut Override, t: TypeInfo) {
    o.quant_type = t.quant_type;
    if t.symmetric.is_some() {
        o.symmetric = t.symmetric;
    }
}

fn update_converted(
    ov: &mut Overrides,
    name: &str,
    producer: TypeInfo,
    consumer: TypeInfo,
    names: &BTreeSet<String>,
) -> Result<(), String> {
    if ov.get(name).is_none() {
        save(ov.entry(name), producer);
    }
    let o = ov.get_mut(name).unwrap();
    if producer != TypeInfo::of(o, None) {
        return Err(format!(
            "desired producer type for {name} differs from its override"
        ));
    }
    if !names.is_empty() {
        let c = o.convert.get_or_insert(Convert {
            quant_type: consumer.quant_type.ok_or("no consumer type")?,
            symmetric: consumer.symmetric,
            recv_nodes: None,
        });
        if Some(c.quant_type) != consumer.quant_type
            || (c.symmetric.is_some()
                && consumer.symmetric.is_some()
                && c.symmetric != consumer.symmetric)
        {
            return Err(format!(
                "desired consumer type for {name} differs from its override"
            ));
        }
        c.recv_nodes
            .get_or_insert_with(BTreeSet::new)
            .extend(names.iter().cloned());
    }
    Ok(())
}

fn not_convert_consumers(ov: &Overrides, name: &str, names: &BTreeSet<String>) -> bool {
    match ov.get(name).and_then(|o| o.convert.as_ref()) {
        None => true,
        Some(c) => match &c.recv_nodes {
            None => false,
            Some(r) => r.is_disjoint(names),
        },
    }
}
