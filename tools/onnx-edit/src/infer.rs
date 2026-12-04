//! ONNX shape inference for the operators in the pose models, with the
//! same rules (and the same blind spots) as onnx.shape_inference, so an
//! edited model gets the value infos the original pipeline wrote: one entry
//! per inferred node output, in node order; graph outputs get their type
//! filled in place. Sizes computed at run time (e.g. a Resize fed by Shape
//! arithmetic) stay unknown, as without data propagation.

use crate::model::*;
use crate::onnx::Graph;
use std::collections::HashMap;

fn dims_of(t: &Tensor) -> Vec<Dim> {
    t.dims.iter().map(|d| Dim::Val(*d)).collect()
}

/// Broadcasting of several shapes (onnx multidirectional broadcasting).
fn broadcast(shapes: &[&Vec<Dim>]) -> Result<Vec<Dim>, String> {
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let mut value = 1;
        let mut symbolic: Option<&Dim> = None;
        let mut n_symbolic = 0;
        for s in shapes {
            if i < rank - s.len() {
                continue;
            }
            let d = &s[i - (rank - s.len())];
            match d {
                Dim::Val(v) => {
                    if *v != 1 {
                        if value != *v && value != 1 {
                            return Err(format!("incompatible dimensions {value} and {v}"));
                        }
                        value = *v;
                    }
                }
                _ => {
                    if n_symbolic == 0 {
                        symbolic = Some(d);
                        n_symbolic = 1;
                    } else if param(d) != param(symbolic.unwrap()) {
                        n_symbolic += 1;
                    }
                }
            }
        }
        out.push(if value != 1 || n_symbolic == 0 {
            Dim::Val(value)
        } else if n_symbolic == 1 {
            symbolic.unwrap().clone()
        } else {
            Dim::Unknown
        });
    }
    Ok(out)
}

fn param(d: &Dim) -> &str {
    match d {
        Dim::Param(p) => p,
        _ => "",
    }
}

/// Merges an inferred type into an existing one (the existing wins where
/// it knows more).
fn merge(existing: &Ty, inferred: &Ty) -> Ty {
    let elem = if existing.elem != 0 {
        existing.elem
    } else {
        inferred.elem
    };
    let shape = match (&existing.shape, &inferred.shape) {
        (None, s) => s.clone(),
        (Some(e), None) => Some(e.clone()),
        (Some(e), Some(i)) if e.len() == i.len() => Some(
            e.iter()
                .zip(i)
                .map(|(e, i)| match (e, i) {
                    (Dim::Val(_), _) => e.clone(),
                    (_, Dim::Val(_)) => i.clone(),
                    (Dim::Param(_), _) => e.clone(),
                    _ => i.clone(),
                })
                .collect(),
        ),
        (Some(e), Some(_)) => Some(e.clone()),
    };
    Ty { elem, shape }
}

fn pool_dim(
    d: &Dim,
    k: i64,
    stride: i64,
    dil: i64,
    pads: (i64, i64),
    auto: &str,
    ceil: bool,
) -> Dim {
    let Dim::Val(n) = *d else { return Dim::Unknown };
    match auto {
        "SAME_UPPER" | "SAME_LOWER" => Dim::Val((n + stride - 1) / stride),
        "VALID" => Dim::Val((n - dil * (k - 1) - 1) / stride + 1),
        _ => {
            let eff = n + pads.0 + pads.1 - dil * (k - 1) - 1;
            let v = if ceil {
                (eff + stride - 1) / stride
            } else {
                eff / stride
            };
            Dim::Val(v + 1)
        }
    }
}

struct Ctx<'a> {
    types: HashMap<String, Ty>,
    consts: HashMap<String, Tensor>,
    g: &'a Graph,
}

impl Ctx<'_> {
    fn ty(&self, name: &str) -> Option<&Ty> {
        if name.is_empty() {
            None
        } else {
            self.types.get(name)
        }
    }

    fn ints(&self, name: &str) -> Option<Vec<i64>> {
        let t = self.consts.get(name)?;
        match t.dtype {
            INT64 => Some(t.i64s()),
            INT32 => Some(
                t.raw
                    .chunks(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                    .collect(),
            ),
            _ => None,
        }
    }

    fn floats(&self, name: &str) -> Option<Vec<f32>> {
        let t = self.consts.get(name)?;
        (t.dtype == FLOAT).then(|| t.f32s())
    }

    /// The output types of one node (None where nothing can be said).
    fn infer(&self, n: &Node) -> Result<Vec<Option<Ty>>, String> {
        let op = n.op();
        let ins = n.inputs();
        let x = ins.first().and_then(|i| self.ty(i)).cloned();
        let shape = x.as_ref().and_then(|t| t.shape.clone());
        let elem = x.as_ref().map_or(0, |t| t.elem);
        let one = |t: Option<Ty>| Ok(vec![t]);
        let with = |s: Option<Vec<Dim>>| Ok(vec![Some(Ty { elem, shape: s })]);
        match op.as_str() {
            "Relu" | "Clip" | "Sigmoid" | "Tanh" | "Identity" | "LeakyRelu" | "HardSwish"
            | "HardSigmoid" | "Abs" | "Neg" | "Exp" | "Sqrt" | "Erf" => one(x),
            "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" | "Pow" => {
                let tys: Vec<&Ty> = ins.iter().filter_map(|i| self.ty(i)).collect();
                if tys.len() != ins.len() {
                    return one(None);
                }
                let shapes: Option<Vec<&Vec<Dim>>> = tys.iter().map(|t| t.shape.as_ref()).collect();
                with(shapes.map(|s| broadcast(&s)).transpose()?)
            }
            "Cast" => {
                let to = n.int("to").ok_or("Cast without 'to'")? as i32;
                one(Some(Ty { elem: to, shape }))
            }
            "Shape" => one(shape.map(|s| Ty::new(INT64, &[s.len() as i64]))),
            "Transpose" => {
                let Some(s) = shape else { return with(None) };
                let perm = n
                    .ints("perm")
                    .unwrap_or_else(|| (0..s.len() as i64).rev().collect());
                with(Some(perm.iter().map(|&p| s[p as usize].clone()).collect()))
            }
            "Conv" | "AveragePool" | "MaxPool" => {
                let Some(s) = shape else { return with(None) };
                let w = ins
                    .get(1)
                    .and_then(|i| self.ty(i))
                    .and_then(|t| t.shape.clone());
                let spatial = s.len() - 2;
                let kernel = match n.ints("kernel_shape") {
                    Some(k) => k,
                    None => match &w {
                        Some(w) => w[2..].iter().map(|d| d.val().unwrap_or(0)).collect(),
                        None => return with(None),
                    },
                };
                let strides = n.ints("strides").unwrap_or(vec![1; spatial]);
                let dil = n.ints("dilations").unwrap_or(vec![1; spatial]);
                let pads = n.ints("pads").unwrap_or(vec![0; 2 * spatial]);
                let auto = n.str_attr("auto_pad").unwrap_or_default();
                let ceil = n.int("ceil_mode").unwrap_or(0) == 1;
                let channels = if op == "Conv" {
                    w.map_or(Dim::Unknown, |w| w[0].clone())
                } else {
                    s[1].clone()
                };
                let mut out = vec![s[0].clone(), channels];
                for i in 0..spatial {
                    out.push(pool_dim(
                        &s[2 + i],
                        kernel[i],
                        strides[i],
                        dil[i],
                        (pads[i], pads[i + spatial]),
                        &auto,
                        ceil,
                    ));
                }
                with(Some(out))
            }
            "Concat" => {
                let tys: Vec<&Ty> = ins.iter().filter_map(|i| self.ty(i)).collect();
                if tys.len() != ins.len() {
                    return one(None);
                }
                let shapes: Option<Vec<&Vec<Dim>>> = tys.iter().map(|t| t.shape.as_ref()).collect();
                let Some(shapes) = shapes else {
                    return with(None);
                };
                let rank = shapes[0].len();
                let axis = n.int("axis").unwrap_or(0);
                let axis = if axis < 0 { axis + rank as i64 } else { axis } as usize;
                let mut out = Vec::with_capacity(rank);
                for i in 0..rank {
                    if i == axis {
                        let sum: Option<i64> = shapes.iter().map(|s| s[i].val()).sum();
                        out.push(sum.map_or(Dim::Unknown, Dim::Val));
                    } else {
                        let known = shapes.iter().find_map(|s| s[i].val());
                        out.push(known.map_or_else(|| shapes[0][i].clone(), Dim::Val));
                    }
                }
                with(Some(out))
            }
            "Gather" => {
                let idx = ins
                    .get(1)
                    .and_then(|i| self.ty(i))
                    .and_then(|t| t.shape.clone());
                let (Some(s), Some(idx)) = (shape, idx) else {
                    return with(None);
                };
                let axis = n.int("axis").unwrap_or(0);
                let axis = if axis < 0 {
                    axis + s.len() as i64
                } else {
                    axis
                } as usize;
                let mut out = s[..axis].to_vec();
                out.extend(idx);
                out.extend(s[axis + 1..].iter().cloned());
                with(Some(out))
            }
            "Slice" => {
                let Some(s) = shape else { return with(None) };
                let (starts, ends) = (self.ints(&ins[1]), self.ints(&ins[2]));
                let axes = match ins.get(3).filter(|a| !a.is_empty()) {
                    Some(a) => self.ints(a),
                    None => starts.as_ref().map(|st| (0..st.len() as i64).collect()),
                };
                let steps = match ins.get(4).filter(|a| !a.is_empty()) {
                    Some(a) => self.ints(a),
                    None => starts.as_ref().map(|st| vec![1; st.len()]),
                };
                let (Some(starts), Some(ends), Some(axes), Some(steps)) =
                    (starts, ends, axes, steps)
                else {
                    return with(Some(vec![Dim::Unknown; s.len()]));
                };
                let mut out = s.clone();
                for (k, &a) in axes.iter().enumerate() {
                    let a = if a < 0 { a + s.len() as i64 } else { a } as usize;
                    let Dim::Val(len) = s[a] else {
                        out[a] = Dim::Unknown;
                        continue;
                    };
                    let step = steps[k];
                    let clamp = |v: i64, lo: i64, hi: i64| v.max(lo).min(hi);
                    let fix = |v: i64| if v < 0 { v + len } else { v };
                    let (b, e) = if step > 0 {
                        (clamp(fix(starts[k]), 0, len), clamp(fix(ends[k]), 0, len))
                    } else {
                        (
                            clamp(fix(starts[k]), 0, len - 1),
                            clamp(fix(ends[k]), -1, len - 1),
                        )
                    };
                    let size = if step > 0 {
                        (e - b + step - 1) / step
                    } else {
                        (b - e - step - 1) / -step
                    };
                    out[a] = Dim::Val(size.max(0));
                }
                with(Some(out))
            }
            "Resize" => {
                let Some(s) = shape else { return with(None) };
                if let Some(sizes) = ins.get(3).filter(|a| !a.is_empty()).map(|a| self.ints(a)) {
                    return with(Some(match sizes {
                        Some(z) => z.iter().map(|v| Dim::Val(*v)).collect(),
                        None => vec![Dim::Unknown; s.len()],
                    }));
                }
                match ins.get(2).and_then(|a| self.floats(a)) {
                    Some(sc) => with(Some(
                        s.iter()
                            .zip(&sc)
                            .map(|(d, f)| {
                                d.val().map_or(Dim::Unknown, |v| {
                                    Dim::Val((v as f32 * f).floor() as i64)
                                })
                            })
                            .collect(),
                    )),
                    None => with(Some(vec![Dim::Unknown; s.len()])),
                }
            }
            "Pad" => {
                let Some(s) = shape else { return with(None) };
                match ins.get(1).and_then(|p| self.ints(p)) {
                    Some(p) => with(Some(
                        s.iter()
                            .enumerate()
                            .map(|(i, d)| {
                                d.val()
                                    .map_or(Dim::Unknown, |v| Dim::Val(v + p[i] + p[i + s.len()]))
                            })
                            .collect(),
                    )),
                    None => with(Some(vec![Dim::Unknown; s.len()])),
                }
            }
            "DepthToSpace" | "SpaceToDepth" => {
                let Some(s) = shape else { return with(None) };
                let b = n.int("blocksize").ok_or("no blocksize")?;
                let f = |d: &Dim, up: bool| {
                    d.val()
                        .map_or(Dim::Unknown, |v| Dim::Val(if up { v * b } else { v / b }))
                };
                let d2s = op == "DepthToSpace";
                let c = s[1].val().map_or(Dim::Unknown, |v| {
                    Dim::Val(if d2s { v / (b * b) } else { v * b * b })
                });
                with(Some(vec![s[0].clone(), c, f(&s[2], d2s), f(&s[3], d2s)]))
            }
            "Reshape" => match ins.get(1).and_then(|p| self.ints(p)) {
                Some(target) => {
                    let s = shape.unwrap_or_default();
                    let total: Option<i64> = s.iter().map(Dim::val).product();
                    let mut out: Vec<Dim> = target
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| match v {
                            0 => s.get(i).cloned().unwrap_or(Dim::Unknown),
                            -1 => Dim::Unknown,
                            v => Dim::Val(v),
                        })
                        .collect();
                    if let (Some(total), Some(pos)) = (total, target.iter().position(|v| *v == -1))
                    {
                        let rest: Option<i64> = out
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != pos)
                            .map(|(_, d)| d.val())
                            .product();
                        if let Some(r) = rest.filter(|r| *r != 0) {
                            out[pos] = Dim::Val(total / r);
                        }
                    }
                    with(Some(out))
                }
                None => with(None),
            },
            "QuantizeLinear" => {
                let zp = ins
                    .get(2)
                    .and_then(|z| self.ty(z))
                    .map_or(UINT8, |t| t.elem);
                one(Some(Ty { elem: zp, shape }))
            }
            "DequantizeLinear" => one(Some(Ty { elem: FLOAT, shape })),
            _ => Err(format!("shape inference: no rule for {op}")),
        }
    }
}

/// Infers the graph's value infos (and fills in graph output types), as
/// onnx.shape_inference.infer_shapes does.
pub fn infer_shapes(g: &mut Graph) -> Result<(), String> {
    let mut ctx = Ctx {
        types: HashMap::new(),
        consts: HashMap::new(),
        g,
    };
    for t in &ctx.g.inits {
        let t = Tensor::parse(t);
        ctx.types.insert(
            t.name.clone(),
            Ty {
                elem: t.dtype,
                shape: Some(dims_of(&t)),
            },
        );
        ctx.consts.insert(t.name.clone(), t);
    }
    for v in ctx.g.inputs.iter().chain(&ctx.g.value_info) {
        if let Some(t) = Ty::of(v) {
            ctx.types.insert(v.string(V_NAME), t);
        }
    }
    // Unknown dims of inferred outputs get fresh symbols unk__0, unk__1, ...
    // (skipping names already in the graph), as ONNX's symbol table does.
    let mut taken: std::collections::HashSet<String> = std::collections::HashSet::new();
    for v in ctx
        .g
        .inputs
        .iter()
        .chain(&ctx.g.outputs)
        .chain(&ctx.g.value_info)
    {
        if let Some(Ty { shape: Some(s), .. }) = Ty::of(v) {
            taken.extend(s.into_iter().filter_map(|d| match d {
                Dim::Param(p) => Some(p),
                _ => None,
            }));
        }
    }
    let mut next_symbol = 0;
    let mut outputs: HashMap<String, Option<Ty>> = HashMap::new();
    let mut vi_new: Vec<(String, Ty)> = Vec::new();
    for n in &ctx.g.nodes {
        let n = Node(n);
        let tys = ctx
            .infer(&n)
            .map_err(|e| format!("{} ({}): {e}", n.name(), n.op()))?;
        for (name, ty) in n.outputs().into_iter().zip(tys) {
            let Some(mut ty) = ty else { continue };
            for d in ty.shape.iter_mut().flatten() {
                if *d == Dim::Unknown {
                    let symbol = loop {
                        let s = format!("unk__{next_symbol}");
                        next_symbol += 1;
                        if taken.insert(s.clone()) {
                            break s;
                        }
                    };
                    *d = Dim::Param(symbol);
                }
            }
            let merged = match ctx.types.get(&name) {
                Some(e) => merge(e, &ty),
                None => ty,
            };
            ctx.types.insert(name.clone(), merged.clone());
            if ctx.g.outputs.iter().any(|o| o.string(V_NAME) == name) {
                outputs.insert(name, Some(merged));
            } else {
                vi_new.push((name, merged));
            }
        }
    }
    for o in &mut g.outputs {
        if let Some(Some(t)) = outputs.get(&o.string(V_NAME)) {
            let merged = match Ty::of(o) {
                Some(e) => merge(&e, t),
                None => t.clone(),
            };
            set_type(o, &merged);
        }
    }
    for (name, ty) in vi_new {
        match g.value_info.iter_mut().find(|v| v.string(V_NAME) == name) {
            Some(v) => set_type(v, &ty),
            None => {
                let mut v = crate::pb::Msg::default();
                v.push_bytes(V_NAME, name.as_bytes().to_vec());
                v.push_bytes(V_TYPE, ty.to_msg().to_bytes());
                g.value_info.push(v);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcasting_follows_the_onnx_rules() {
        let a = vec![Dim::Val(1), Dim::Val(64), Dim::Val(18), Dim::Val(32)];
        let b = vec![Dim::Unknown; 4];
        let out = broadcast(&[&a, &b]).unwrap();
        assert_eq!(
            out,
            [Dim::Unknown, Dim::Val(64), Dim::Val(18), Dim::Val(32)]
        );
        assert_eq!(broadcast(&[&a, &vec![Dim::Val(32)]]).unwrap(), a);
        assert!(broadcast(&[&a, &vec![Dim::Val(3)]]).is_err());
    }

    #[test]
    fn conv_and_pool_sizes() {
        let d = Dim::Val(288);
        assert_eq!(
            pool_dim(&d, 3, 2, 1, (0, 0), "SAME_UPPER", false),
            Dim::Val(144)
        );
        assert_eq!(
            pool_dim(&Dim::Val(290), 3, 2, 1, (0, 0), "", false),
            Dim::Val(144)
        );
        assert_eq!(
            pool_dim(&Dim::Val(72), 2, 2, 1, (0, 0), "", false),
            Dim::Val(36)
        );
    }
}
