//! Typed helpers over the raw protobuf messages: nodes, attributes,
//! tensors and value infos (field numbers from onnx.proto).

use crate::pb::{Field, Msg, Value};

// GraphProto
pub const G_NODE: u32 = 1;
pub const G_INITIALIZER: u32 = 5;
pub const G_INPUT: u32 = 11;
pub const G_OUTPUT: u32 = 12;
pub const G_VALUE_INFO: u32 = 13;
// NodeProto
pub const N_INPUT: u32 = 1;
pub const N_OUTPUT: u32 = 2;
pub const N_NAME: u32 = 3;
pub const N_OP: u32 = 4;
pub const N_ATTR: u32 = 5;
// AttributeProto
pub const A_NAME: u32 = 1;
pub const A_F: u32 = 2;
pub const A_I: u32 = 3;
pub const A_S: u32 = 4;
pub const A_INTS: u32 = 8;
pub const A_TYPE: u32 = 20;
// TensorProto
pub const T_DIMS: u32 = 1;
pub const T_TYPE: u32 = 2;
pub const T_FLOATS: u32 = 4;
pub const T_INT64S: u32 = 7;
pub const T_NAME: u32 = 8;
pub const T_RAW: u32 = 9;
// ValueInfoProto / TypeProto
pub const V_NAME: u32 = 1;
pub const V_TYPE: u32 = 2;
pub const TY_TENSOR: u32 = 1;
pub const TT_ELEM: u32 = 1;
pub const TT_SHAPE: u32 = 2;
pub const SH_DIM: u32 = 1;
pub const D_VALUE: u32 = 1;

pub const FLOAT: i32 = 1;
pub const UINT8: i32 = 2;
pub const INT8: i32 = 3;
pub const UINT16: i32 = 4;
pub const INT16: i32 = 5;
pub const INT32: i32 = 6;
pub const INT64: i32 = 7;

pub fn varint(m: &Msg, num: u32) -> Option<u64> {
    m.fields
        .iter()
        .rev()
        .find(|f| f.num == num)
        .and_then(|f| match f.value {
            Value::Varint(v) => Some(v),
            _ => None,
        })
}

pub fn varints(m: &Msg, num: u32) -> Vec<i64> {
    let mut out = Vec::new();
    for f in m.fields.iter().filter(|f| f.num == num) {
        match &f.value {
            Value::Varint(v) => out.push(*v as i64),
            Value::Bytes(b) => {
                // packed
                let mut at = 0;
                while at < b.len() {
                    let mut v = 0u64;
                    let mut shift = 0;
                    loop {
                        let byte = b[at];
                        at += 1;
                        v |= ((byte & 0x7f) as u64) << shift;
                        shift += 7;
                        if byte & 0x80 == 0 {
                            break;
                        }
                    }
                    out.push(v as i64);
                }
            }
            _ => {}
        }
    }
    out
}

pub fn set_string(m: &mut Msg, num: u32, s: &str) {
    m.fields.retain(|f| f.num != num);
    m.push_bytes(num, s.as_bytes().to_vec());
}

/// Replaces the i-th (repeated) string field `num`.
pub fn set_nth_string(m: &mut Msg, num: u32, i: usize, s: &str) {
    if let Some(f) = m.fields.iter_mut().filter(|f| f.num == num).nth(i) {
        f.value = Value::Bytes(s.as_bytes().to_vec());
    }
}

/// Renames every use of tensor `from` (inputs and outputs) in a node.
pub fn rename_in_node(node: &mut Msg, from: &str, to: &str) -> bool {
    let mut changed = false;
    for f in node
        .fields
        .iter_mut()
        .filter(|f| f.num == N_INPUT || f.num == N_OUTPUT)
    {
        if let Value::Bytes(b) = &mut f.value
            && b == from.as_bytes()
        {
            *b = to.as_bytes().to_vec();
            changed = true;
        }
    }
    changed
}

pub struct Node<'a>(pub &'a Msg);

impl Node<'_> {
    pub fn op(&self) -> String {
        self.0.string(N_OP)
    }
    pub fn name(&self) -> String {
        self.0.string(N_NAME)
    }
    pub fn inputs(&self) -> Vec<String> {
        self.0.strings(N_INPUT)
    }
    pub fn outputs(&self) -> Vec<String> {
        self.0.strings(N_OUTPUT)
    }
    pub fn attr(&self, name: &str) -> Option<Msg> {
        self.0
            .msgs(N_ATTR)
            .ok()?
            .into_iter()
            .find(|a| a.string(A_NAME) == name)
    }
    pub fn ints(&self, name: &str) -> Option<Vec<i64>> {
        self.attr(name).map(|a| varints(&a, A_INTS))
    }
    pub fn int(&self, name: &str) -> Option<i64> {
        self.attr(name)
            .and_then(|a| varint(&a, A_I))
            .map(|v| v as i64)
    }
    pub fn str_attr(&self, name: &str) -> Option<String> {
        self.attr(name).map(|a| a.string(A_S))
    }
    pub fn float(&self, name: &str) -> Option<f32> {
        self.attr(name).and_then(|a| {
            a.fields
                .iter()
                .find(|f| f.num == A_F)
                .and_then(|f| match f.value {
                    Value::Fixed32(b) => Some(f32::from_le_bytes(b)),
                    _ => None,
                })
        })
    }
}

/// An attribute as onnx.helper.make_attribute builds it.
pub enum Attr<'a> {
    Int(i64),
    Ints(&'a [i64]),
    Str(&'a str),
}

pub fn attribute(name: &str, value: Attr) -> Msg {
    let mut a = Msg::default();
    a.push_bytes(A_NAME, name.as_bytes().to_vec());
    match value {
        Attr::Int(v) => {
            a.push_varint(A_I, v as u64);
            a.push_varint(A_TYPE, 2);
        }
        Attr::Ints(vs) => {
            vs.iter().for_each(|v| a.push_varint(A_INTS, *v as u64));
            a.push_varint(A_TYPE, 7);
        }
        Attr::Str(s) => {
            a.push_bytes(A_S, s.as_bytes().to_vec());
            a.push_varint(A_TYPE, 3);
        }
    }
    a
}

/// A node as onnx.helper.make_node builds it (attributes sorted by name,
/// as make_node does with keyword arguments).
pub fn node(
    op: &str,
    inputs: &[&str],
    outputs: &[&str],
    name: Option<&str>,
    mut attrs: Vec<(&str, Attr)>,
) -> Msg {
    let mut n = Msg::default();
    inputs
        .iter()
        .for_each(|i| n.push_bytes(N_INPUT, i.as_bytes().to_vec()));
    outputs
        .iter()
        .for_each(|o| n.push_bytes(N_OUTPUT, o.as_bytes().to_vec()));
    if let Some(name) = name {
        n.push_bytes(N_NAME, name.as_bytes().to_vec());
    }
    n.push_bytes(N_OP, op.as_bytes().to_vec());
    attrs.sort_by(|a, b| a.0.cmp(b.0));
    for (k, v) in attrs {
        n.push_bytes(N_ATTR, attribute(k, v).to_bytes());
    }
    n
}

pub struct Tensor {
    pub name: String,
    pub dtype: i32,
    pub dims: Vec<i64>,
    /// Little-endian element bytes.
    pub raw: Vec<u8>,
}

pub fn elem_size(dtype: i32) -> usize {
    match dtype {
        UINT8 | INT8 => 1,
        UINT16 | INT16 => 2,
        FLOAT | INT32 => 4,
        INT64 => 8,
        11 => 8,
        _ => 0,
    }
}

impl Tensor {
    pub fn parse(m: &Msg) -> Tensor {
        let dtype = varint(m, T_TYPE).unwrap_or(0) as i32;
        let raw = match m.bytes(T_RAW).next() {
            Some(b) => b.to_vec(),
            None => match dtype {
                FLOAT => {
                    let mut out = Vec::new();
                    for f in m.fields.iter().filter(|f| f.num == T_FLOATS) {
                        match &f.value {
                            Value::Bytes(b) => out.extend(b),
                            Value::Fixed32(b) => out.extend(b),
                            _ => {}
                        }
                    }
                    out
                }
                INT64 => varints(m, T_INT64S)
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                _ => varints(m, 5)
                    .iter()
                    .flat_map(|v| (*v as i32).to_le_bytes()[..elem_size(dtype)].to_vec())
                    .collect(),
            },
        };
        Tensor {
            name: m.string(T_NAME),
            dtype,
            dims: varints(m, T_DIMS),
            raw,
        }
    }

    /// numpy_helper.from_array's layout: dims, data_type, name, raw_data.
    pub fn to_msg(&self) -> Msg {
        let mut m = Msg::default();
        self.dims
            .iter()
            .for_each(|d| m.push_varint(T_DIMS, *d as u64));
        m.push_varint(T_TYPE, self.dtype as u64);
        m.push_bytes(T_NAME, self.name.as_bytes().to_vec());
        m.push_bytes(T_RAW, self.raw.clone());
        m
    }

    pub fn f32s(&self) -> Vec<f32> {
        self.raw
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    pub fn i64s(&self) -> Vec<i64> {
        self.raw
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    pub fn from_f32(name: &str, dims: &[i64], v: &[f32]) -> Tensor {
        Tensor {
            name: name.into(),
            dtype: FLOAT,
            dims: dims.to_vec(),
            raw: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    pub fn from_i64(name: &str, dims: &[i64], v: &[i64]) -> Tensor {
        Tensor {
            name: name.into(),
            dtype: INT64,
            dims: dims.to_vec(),
            raw: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

/// A value info's element type and dims (None: no shape).
pub fn value_type(v: &Msg) -> (i32, Option<Vec<i64>>) {
    let tt = v
        .msg(V_TYPE)
        .and_then(|t| t.msg(TY_TENSOR))
        .unwrap_or_default();
    let elem = varint(&tt, TT_ELEM).unwrap_or(0) as i32;
    let shape = tt.msgs(TT_SHAPE).ok().and_then(|mut s| s.pop()).map(|s| {
        s.msgs(SH_DIM)
            .unwrap_or_default()
            .iter()
            .map(|d| varint(d, D_VALUE).map_or(-1, |v| v as i64))
            .collect()
    });
    (elem, shape)
}

/// helper.make_tensor_value_info.
pub fn value_info(name: &str, elem: i32, dims: Option<&[i64]>) -> Msg {
    let mut tt = Msg::default();
    tt.push_varint(TT_ELEM, elem as u64);
    if let Some(dims) = dims {
        let mut sh = Msg::default();
        for d in dims {
            let mut dm = Msg::default();
            dm.push_varint(D_VALUE, *d as u64);
            sh.push_bytes(SH_DIM, dm.to_bytes());
        }
        tt.push_bytes(TT_SHAPE, sh.to_bytes());
    }
    let mut ty = Msg::default();
    ty.push_bytes(TY_TENSOR, tt.to_bytes());
    let mut v = Msg::default();
    v.push_bytes(V_NAME, name.as_bytes().to_vec());
    v.push_bytes(V_TYPE, ty.to_bytes());
    v
}

/// A tensor dimension: a number, a named symbol, or unknown.
#[derive(Clone, Debug, PartialEq)]
pub enum Dim {
    Val(i64),
    Param(String),
    Unknown,
}

impl Dim {
    pub fn val(&self) -> Option<i64> {
        match self {
            Dim::Val(v) => Some(*v),
            _ => None,
        }
    }
}

/// A tensor type: element type and (maybe) shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Ty {
    pub elem: i32,
    pub shape: Option<Vec<Dim>>,
}

impl Ty {
    pub fn new(elem: i32, dims: &[i64]) -> Ty {
        Ty {
            elem,
            shape: Some(dims.iter().map(|d| Dim::Val(*d)).collect()),
        }
    }

    pub fn of(v: &Msg) -> Option<Ty> {
        let ty = v.msgs(V_TYPE).ok()?.pop()?;
        let tt = ty.msgs(TY_TENSOR).ok()?.pop()?;
        let elem = varint(&tt, TT_ELEM).unwrap_or(0) as i32;
        let shape = tt.msgs(TT_SHAPE).ok()?.pop().map(|s| {
            s.msgs(SH_DIM)
                .unwrap_or_default()
                .iter()
                .map(|d| match (varint(d, D_VALUE), d.bytes(2).next()) {
                    (Some(v), _) => Dim::Val(v as i64),
                    (None, Some(p)) => Dim::Param(String::from_utf8_lossy(p).into()),
                    _ => Dim::Unknown,
                })
                .collect()
        });
        Some(Ty { elem, shape })
    }

    /// The TypeProto.
    pub fn to_msg(&self) -> Msg {
        let mut tt = Msg::default();
        if self.elem != 0 {
            tt.push_varint(TT_ELEM, self.elem as u64);
        }
        if let Some(dims) = &self.shape {
            let mut sh = Msg::default();
            for d in dims {
                let mut dm = Msg::default();
                match d {
                    Dim::Val(v) => dm.push_varint(D_VALUE, *v as u64),
                    Dim::Param(p) => dm.push_bytes(2, p.as_bytes().to_vec()),
                    Dim::Unknown => {}
                }
                sh.push_bytes(SH_DIM, dm.to_bytes());
            }
            tt.push_bytes(TT_SHAPE, sh.to_bytes());
        }
        let mut ty = Msg::default();
        ty.push_bytes(TY_TENSOR, tt.to_bytes());
        ty
    }

    pub fn vals(&self) -> Option<Vec<i64>> {
        self.shape.as_ref()?.iter().map(Dim::val).collect()
    }
}

/// Replaces a value info's type.
pub fn set_type(v: &mut Msg, ty: &Ty) {
    v.fields.retain(|f| f.num != V_TYPE);
    v.push_bytes(V_TYPE, ty.to_msg().to_bytes());
}

/// Sets dim `i` of a value info's shape to a number.
pub fn set_dim(v: &mut Msg, i: usize, value: i64) -> Result<(), String> {
    let mut ty = Ty::of(v).ok_or("value has no type")?;
    let dims = ty.shape.as_mut().ok_or("value has no shape")?;
    *dims.get_mut(i).ok_or("no such dim")? = Dim::Val(value);
    set_type(v, &ty);
    Ok(())
}

pub fn field_bytes(num: u32, m: &Msg) -> Field {
    Field {
        num,
        value: Value::Bytes(m.to_bytes()),
    }
}
