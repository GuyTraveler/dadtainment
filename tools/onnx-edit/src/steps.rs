//! The NPU pipeline's graph rewrites (see each function's comment). Each
//! one makes the same model as the step it replaced, byte for byte.

use crate::infer::infer_shapes;
use crate::model::*;
use crate::onnx::Model;
use crate::pb::Msg;
use std::collections::HashMap;

fn find_node(m: &Model, op: &str, i: usize) -> Result<(), String> {
    let got = Node(&m.graph.nodes[i]).op();
    if got != op {
        Err(format!("node {i} is {got}, expected {op}"))
    } else {
        Ok(())
    }
}

fn remove_attrs(n: &mut Msg, names: &[&str]) {
    n.fields.retain(|f| {
        f.num != N_ATTR
            || !match &f.value {
                crate::pb::Value::Bytes(b) => Msg::parse(b)
                    .map(|a| names.contains(&a.string(A_NAME).as_str()))
                    .unwrap_or(false),
                _ => false,
            }
    });
}

fn add_attr(n: &mut Msg, name: &str, v: Attr) {
    n.push_bytes(N_ATTR, attribute(name, v).to_bytes());
}

fn shape_vals(m: &Model, name: &str) -> Option<Vec<i64>> {
    let g = &m.graph;
    g.value_info
        .iter()
        .chain(&g.inputs)
        .chain(&g.outputs)
        .find(|v| v.string(V_NAME) == name)
        .and_then(Ty::of)?
        .vals()
}

fn op_counts(m: &Model) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for n in &m.graph.nodes {
        let op = Node(n).op();
        match counts.iter_mut().find(|(o, _)| *o == op) {
            Some(c) => c.1 += 1,
            None => counts.push((op, 1)),
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1));
    counts
        .iter()
        .map(|(o, c)| format!("{o} {c}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn output_shapes(m: &Model) -> String {
    m.graph
        .outputs
        .iter()
        .map(|o| {
            format!(
                "{} {:?}",
                o.string(V_NAME),
                Ty::of(o).and_then(|t| t.vals()).unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Cuts the MoveNet MultiPose graph (from-tflite output) after its six head
/// convolutions and fixes the input size, so everything left for the NPU
/// is plain convolution. Outputs (NCHW, raw logits / regressions at
/// stride 4): center, box_scale, box_offset, kpt_heatmap, kpt_offset,
/// kpt_regress.
pub fn cut_heads(src: &str, dst: &str, w: i64, h: i64) -> Result<(), String> {
    let mut m = Model::load(src)?;
    let g = &mut m.graph;
    set_dim(&mut g.inputs[0], 1, h)?;
    set_dim(&mut g.inputs[0], 2, w)?;
    let heads = [
        ("center", "center_0/conv2d_4/"),
        ("box_scale", "box_scale_0/conv2d_5/"),
        ("box_offset", "box_offset_0/conv2d_6/"),
        ("kpt_heatmap", "kpt_heatmap_0/conv2d_7/"),
        ("kpt_offset", "kpt_offset_0/conv2d_9/"),
        ("kpt_regress", "kpt_regress_0/conv2d_8/"),
    ];
    let mut outs: Vec<(&str, String)> = Vec::new();
    for n in &g.nodes {
        let n = Node(n);
        if n.op() != "Conv" {
            continue;
        }
        for (k, prefix) in heads {
            if n.name().starts_with(prefix) {
                let t = n.outputs()[0].clone();
                match outs.iter_mut().find(|(o, _)| *o == k) {
                    Some(e) => e.1 = t,
                    None => outs.push((k, t)),
                }
            }
        }
    }
    if outs.len() != 6 {
        return Err(format!("found {} of the 6 head convolutions", outs.len()));
    }
    for (k, t) in &outs {
        g.rename(t, k);
    }
    g.outputs = heads
        .iter()
        .map(|(k, _)| value_info(k, FLOAT, None))
        .collect();
    let producers: HashMap<String, usize> = g
        .nodes
        .iter()
        .enumerate()
        .flat_map(|(i, n)| n.strings(N_OUTPUT).into_iter().map(move |o| (o, i)))
        .collect();
    let mut needed = vec![false; g.nodes.len()];
    let mut frontier: Vec<String> = heads.iter().map(|(k, _)| k.to_string()).collect();
    while let Some(t) = frontier.pop() {
        let Some(&i) = producers.get(&t) else {
            continue;
        };
        if needed[i] {
            continue;
        }
        needed[i] = true;
        frontier.extend(
            g.nodes[i]
                .strings(N_INPUT)
                .into_iter()
                .filter(|s| !s.is_empty()),
        );
    }
    let mut i = 0;
    g.nodes.retain(|_| {
        i += 1;
        needed[i - 1]
    });
    g.drop_unused_inits();
    g.value_info.clear();
    infer_shapes(g)?;
    m.save(dst)?;
    println!("{dst} [{}] [{}]", op_counts(&m), output_shapes(&m));
    Ok(())
}

/// Prepares the folded MoveNet head graph for the shared NPU tools: the
/// uint8 input + Cast becomes a float input (values 0..255), and each
/// Resize given by output sizes exactly 2x its input becomes a Resize with
/// scales [1, 1, 2, 2].
pub fn prep(src: &str, dst: &str) -> Result<(), String> {
    let mut m = Model::load(src)?;
    infer_shapes(&mut m.graph)?;
    let inp = m.graph.inputs[0].string(V_NAME);
    let ci = m
        .graph
        .nodes
        .iter()
        .position(|n| Node(n).op() == "Cast" && Node(n).inputs().first() == Some(&inp))
        .ok_or("no Cast on the input")?;
    let cast_out = Node(&m.graph.nodes[ci]).outputs()[0].clone();
    for n in &mut m.graph.nodes {
        for f in n.fields.iter_mut().filter(|f| f.num == N_INPUT) {
            if let crate::pb::Value::Bytes(b) = &mut f.value
                && *b == cast_out.as_bytes()
            {
                *b = inp.as_bytes().to_vec();
            }
        }
    }
    m.graph.nodes.remove(ci);
    let mut ty = Ty::of(&m.graph.inputs[0]).ok_or("input has no type")?;
    ty.elem = FLOAT;
    set_type(&mut m.graph.inputs[0], &ty);

    let init_names: Vec<String> = m.graph.inits.iter().map(|t| t.string(T_NAME)).collect();
    m.graph
        .inits
        .push(Tensor::from_f32("resize_x2_scales", &[4], &[1.0, 1.0, 2.0, 2.0]).to_msg());
    let mut fixed = 0;
    for i in 0..m.graph.nodes.len() {
        let n = Node(&m.graph.nodes[i]);
        let ins = n.inputs();
        if n.op() != "Resize" || ins.len() < 4 || !init_names.contains(&ins[3]) {
            continue;
        }
        let size = m.graph.init(&ins[3]).ok_or("no sizes")?.i64s();
        let s = shape_vals(&m, &ins[0]).ok_or("Resize input shape unknown")?;
        if size != [s[0], s[1], 2 * s[2], 2 * s[3]] {
            return Err(format!(
                "Resize {} is not 2x: {size:?} from {s:?}",
                n.name()
            ));
        }
        let node = &mut m.graph.nodes[i];
        set_nth_string(node, N_INPUT, 2, "resize_x2_scales");
        let at = node
            .fields
            .iter()
            .enumerate()
            .filter(|(_, f)| f.num == N_INPUT)
            .nth(3)
            .map(|(k, _)| k)
            .unwrap();
        node.fields.remove(at);
        fixed += 1;
    }
    m.graph.drop_unused_inits();
    m.graph.value_info.clear();
    infer_shapes(&mut m.graph)?;
    m.save(dst)?;
    println!("{dst}: float input, {fixed} Resize nodes now scale x2");
    Ok(())
}

/// Sums like NumPy's pairwise summation (blocks of 8, split above 128).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// Folds MoveNet's input normalization (x * s - 1 on raw 0..255 pixels:
/// Sub 0, Mul s, Sub 1) into the first convolution, exactly:
/// conv(W, x * s - 1) + b = conv(W * s, x) + (b - sum(W)). The first conv
/// pads SAME_UPPER with zeros in normalized space, i.e. raw value 1 / s; an
/// explicit Pad with that constant then a VALID conv keeps the border exact.
pub fn fold_norm(src: &str, dst: &str) -> Result<(), String> {
    let mut m = Model::load(src)?;
    infer_shapes(&mut m.graph)?;
    for (i, op) in ["Sub", "Mul", "Sub", "Transpose", "Conv"]
        .iter()
        .enumerate()
    {
        find_node(&m, op, i)?;
    }
    let ins = |i: usize| Node(&m.graph.nodes[i]).inputs();
    let (sub0, mul, sub1, tr, conv) = (ins(0), ins(1), ins(2), ins(3), ins(4));
    let arr = |name: &str| {
        m.graph
            .init(name)
            .map(|t| t.f32s())
            .ok_or(format!("no initializer {name}"))
    };
    if arr(&sub0[1])?.iter().any(|v| *v != 0.0) || arr(&sub1[1])? != [1.0] {
        return Err("unexpected normalization constants".into());
    }
    let s = arr(&mul[1])?[0] as f64;
    let x = m.graph.inputs[0].string(V_NAME);
    let shape = shape_vals(&m, &x).ok_or("input shape unknown")?;
    let conv_node = Node(&m.graph.nodes[4]);
    if conv_node.ints("strides") != Some(vec![2, 2]) || shape[1] % 2 != 0 || shape[2] % 2 != 0 {
        return Err("expects a stride-2 first conv on an even-sized input".into());
    }
    let wt = m.graph.init(&conv[1]).ok_or("no conv weight")?;
    let b = arr(&conv[2])?;
    let w: Vec<f64> = wt.f32s().iter().map(|v| *v as f64).collect();
    let per = w.len() / b.len();
    let new_w: Vec<f32> = w.iter().map(|v| (v * s) as f32).collect();
    let new_b: Vec<f32> = b
        .iter()
        .enumerate()
        .map(|(o, bv)| (*bv as f64 - pairwise_sum(&w[o * per..(o + 1) * per])) as f32)
        .collect();
    let (w_name, b_name) = (conv[1].clone(), conv[2].clone());
    let b_dims = m.graph.init(&b_name).unwrap().dims;
    m.graph
        .set_init(&Tensor::from_f32(&w_name, &wt.dims, &new_w));
    m.graph
        .set_init(&Tensor::from_f32(&b_name, &b_dims, &new_b));
    m.graph
        .inits
        .push(Tensor::from_i64("fold_pads", &[8], &[0, 0, 0, 0, 0, 0, 1, 1]).to_msg());
    m.graph
        .inits
        .push(Tensor::from_f32("fold_pad_value", &[], &[(1.0 / s) as f32]).to_msg());
    {
        let c = &mut m.graph.nodes[4];
        remove_attrs(c, &["auto_pad"]);
        add_attr(c, "pads", Attr::Ints(&[0, 0, 0, 0]));
        set_nth_string(c, N_INPUT, 0, "fold_padded");
    }
    let tr_out = Node(&m.graph.nodes[3]).outputs()[0].clone();
    let pad = node(
        "Pad",
        &[&tr_out, "fold_pads", "fold_pad_value"],
        &["fold_padded"],
        Some("fold_pad"),
        vec![("mode", Attr::Str("constant"))],
    );
    let _ = tr;
    set_nth_string(&mut m.graph.nodes[3], N_INPUT, 0, &x);
    m.graph.nodes.drain(0..3);
    m.graph.nodes.insert(1, pad);
    m.graph.drop_unused_inits();
    m.graph.value_info.clear();
    infer_shapes(&mut m.graph)?;
    m.save(dst)?;
    println!(
        "{dst}: normalization (scale {}) folded into the first conv",
        crate::repr::float(s)
    );
    Ok(())
}

/// Shrinks the MoveNet head outputs before quantization: kpt_regress is
/// average-pooled 2x2 to stride 8 (the decoder reads it at (cy // 2, cx //
/// 2), relative to the pooled cell's centre).
pub fn slim(src: &str, dst: &str) -> Result<(), String> {
    let mut m = Model::load(src)?;
    let g = &mut m.graph;
    for n in &mut g.nodes {
        for f in n.fields.iter_mut().filter(|f| f.num == N_OUTPUT) {
            if let crate::pb::Value::Bytes(b) = &mut f.value
                && *b == b"kpt_regress"
            {
                *b = b"kpt_regress_s4".to_vec();
            }
        }
    }
    g.nodes.push(node(
        "AveragePool",
        &["kpt_regress_s4"],
        &["kpt_regress"],
        Some("regress_pool"),
        vec![
            ("kernel_shape", Attr::Ints(&[2, 2])),
            ("strides", Attr::Ints(&[2, 2])),
        ],
    ));
    g.value_info.clear();
    let out = g
        .outputs
        .iter_mut()
        .find(|o| o.string(V_NAME) == "kpt_regress")
        .ok_or("no kpt_regress output")?;
    let mut ty = Ty::of(out).ok_or("output has no type")?;
    ty.shape = None;
    set_type(out, &ty);
    infer_shapes(g)?;
    m.save(dst)?;
    println!("{dst} [{}]", output_shapes(&m));
    Ok(())
}

/// Rewrites MoveNet's first conv (3x3, stride 2, on 3 channels, after the
/// folded-normalization Pad) as SpaceToDepth(2) + a 2x2 stride-1 conv on 16
/// channels, and makes the input RGBA (the alpha weights are zero). Exact:
/// taps ky = 0, 1, 2 map to block offsets (0,0), (0,1), (1,0); the unused
/// 4th tap gets weight 0.
pub fn s2d_stem(src: &str, dst: &str) -> Result<(), String> {
    let mut m = Model::load(src)?;
    for (i, op) in ["Transpose", "Pad", "Conv"].iter().enumerate() {
        find_node(&m, op, i)?;
    }
    let ty = Ty::of(&m.graph.inputs[0])
        .and_then(|t| t.vals())
        .ok_or("input shape unknown")?;
    if ty[3] != 3 {
        return Err("expects a 3-channel NHWC input".into());
    }
    set_dim(&mut m.graph.inputs[0], 3, 4)?;
    let conv = Node(&m.graph.nodes[2]).inputs();
    let wt = m.graph.init(&conv[1]).ok_or("no conv weight")?;
    let (o, c) = (wt.dims[0] as usize, wt.dims[1] as usize);
    let w = wt.f32s();
    let c4 = 4;
    let mut w2 = vec![0.0f32; o * 4 * c4 * 4];
    for oo in 0..o {
        for ky in 0..3 {
            let (dy, by) = (ky / 2, ky % 2);
            for kx in 0..3 {
                let (dx, bx) = (kx / 2, kx % 2);
                for ch in 0..c {
                    let v = w[((oo * c + ch) * 3 + ky) * 3 + kx];
                    let ci = (by * 2 + bx) * c4 + ch;
                    w2[((oo * 4 * c4 + ci) * 2 + dy) * 2 + dx] = v;
                }
            }
        }
    }
    m.graph.set_init(&Tensor::from_f32(
        &conv[1],
        &[o as i64, (4 * c4) as i64, 2, 2],
        &w2,
    ));
    m.graph
        .inits
        .push(Tensor::from_i64("s2d_pads", &[8], &[0, 0, 0, 0, 0, 0, 2, 2]).to_msg());
    set_nth_string(&mut m.graph.nodes[1], N_INPUT, 1, "s2d_pads");
    let pad_out = Node(&m.graph.nodes[1]).outputs()[0].clone();
    let s2d = node(
        "SpaceToDepth",
        &[&pad_out],
        &["s2d_out"],
        Some("stem_s2d"),
        vec![("blocksize", Attr::Int(2))],
    );
    let c = &mut m.graph.nodes[2];
    set_nth_string(c, N_INPUT, 0, "s2d_out");
    remove_attrs(c, &["strides", "kernel_shape", "pads"]);
    add_attr(c, "strides", Attr::Ints(&[1, 1]));
    add_attr(c, "kernel_shape", Attr::Ints(&[2, 2]));
    add_attr(c, "pads", Attr::Ints(&[0, 0, 0, 0]));
    m.graph.nodes.insert(2, s2d);
    m.graph.value_info.clear();
    infer_shapes(&mut m.graph)?;
    m.save(dst)?;
    println!("{dst} stem as SpaceToDepth + 2x2 conv, RGBA input");
    Ok(())
}

/// Replaces each 2x bilinear Resize (half_pixel) with an exactly equivalent
/// chain the QNN EP handles: nearest 2x upsample (channel tiling +
/// DepthToSpace), edge padding from Slice + Concat (first/last row and
/// column repeated), and a fixed depthwise 3x3 blur [1/4, 1/2, 1/4]^2.
/// Any other Resize is an error.
pub fn resize_to_conv(src: &str, dst: &str) -> Result<(), String> {
    let mut m = Model::load(src)?;
    infer_shapes(&mut m.graph)?;
    let k1 = [0.25f32, 0.5, 0.25];
    let old = std::mem::take(&mut m.graph.nodes);
    let mut new_nodes = Vec::new();
    let mut replaced = 0;
    for msg in old {
        let n = Node(&msg);
        if n.op() != "Resize" {
            new_nodes.push(msg);
            continue;
        }
        let ins = n.inputs();
        let scales = ins.get(2).and_then(|s| m.graph.init(s)).map(|t| t.f32s());
        let mode = n.str_attr("mode").unwrap_or("nearest".into());
        let ctm = n
            .str_attr("coordinate_transformation_mode")
            .unwrap_or("half_pixel".into());
        if scales.as_deref() != Some(&[1.0, 1.0, 2.0, 2.0][..])
            || mode != "linear"
            || ctm != "half_pixel"
        {
            return Err(format!(
                "{}: unsupported Resize (scales {scales:?}, mode {mode}, {ctm})",
                n.name()
            ));
        }
        let (x, y) = (ins[0].clone(), n.outputs()[0].clone());
        let c = shape_vals(&m, &x).ok_or("Resize input shape unknown")?[1];
        let p = format!("r2c_{replaced}_");
        let pn = |s: &str| format!("{p}{s}");
        let mut kernel = Vec::with_capacity(c as usize * 9);
        for _ in 0..c {
            for a in k1 {
                for b in k1 {
                    kernel.push(a * b);
                }
            }
        }
        m.graph
            .inits
            .push(Tensor::from_f32(&pn("k"), &[c, 1, 3, 3], &kernel).to_msg());
        let consts: [(&str, i64); 6] = [
            ("first", 0),
            ("second", 1),
            ("last", -1),
            ("end", 1 << 62),
            ("h", 2),
            ("w", 3),
        ];
        for (k, v) in consts {
            m.graph
                .inits
                .push(Tensor::from_i64(&pn(k), &[1], &[v]).to_msg());
        }
        new_nodes.push(node(
            "Concat",
            &[&x, &x, &x, &x],
            &[&pn("tiled")],
            None,
            vec![("axis", Attr::Int(1))],
        ));
        new_nodes.push(node(
            "DepthToSpace",
            &[&pn("tiled")],
            &[&pn("nearest")],
            None,
            vec![("blocksize", Attr::Int(2)), ("mode", Attr::Str("DCR"))],
        ));
        let mut src_t = pn("nearest");
        for (axis, axis_i) in [("w", 3), ("h", 2)] {
            let (s0, s1, cat) = (
                pn(&format!("{axis}0")),
                pn(&format!("{axis}1")),
                pn(&format!("{axis}pad")),
            );
            new_nodes.push(node(
                "Slice",
                &[&src_t, &pn("first"), &pn("second"), &pn(axis)],
                &[&s0],
                None,
                vec![],
            ));
            new_nodes.push(node(
                "Slice",
                &[&src_t, &pn("last"), &pn("end"), &pn(axis)],
                &[&s1],
                None,
                vec![],
            ));
            new_nodes.push(node(
                "Concat",
                &[&s0, &src_t, &s1],
                &[&cat],
                None,
                vec![("axis", Attr::Int(axis_i))],
            ));
            src_t = cat;
        }
        new_nodes.push(node(
            "Conv",
            &[&src_t, &pn("k")],
            &[&y],
            None,
            vec![
                ("group", Attr::Int(c)),
                ("kernel_shape", Attr::Ints(&[3, 3])),
            ],
        ));
        replaced += 1;
    }
    m.graph.nodes = new_nodes;
    m.graph.drop_unused_inits();
    m.save(dst)?;
    println!("replaced {replaced} Resize nodes: {dst}");
    Ok(())
}

/// Evaluates a number like "1/255", "1/127.5" or "0.5".
fn parse_number(s: &str) -> Result<f64, String> {
    let num = |t: &str| t.trim().parse::<f64>().map_err(|e| format!("{s}: {e}"));
    match s.split_once('/') {
        Some((a, b)) => Ok(num(a)? / num(b)?),
        None => num(s),
    }
}

/// I/O changes to a quantized (QDQ) model that cut the data moved per NPU
/// call (see the usage text).
pub fn npu_io(src: &str, dst: &str, args: &[String]) -> Result<(), String> {
    let mut m = Model::load(src)?;
    let opt = |name: &str, n: usize| -> Option<&[String]> {
        let i = args.iter().position(|a| a == name)?;
        args.get(i + 1..i + 1 + n)
    };
    if let Some(u8in) = opt("--u8-input", 2) {
        let scale = parse_number(&u8in[0])?;
        let zp: u8 = u8in[1].parse().map_err(|e| format!("zero point: {e}"))?;
        let old = m.graph.inputs.remove(0);
        let dims = Ty::of(&old)
            .and_then(|t| t.vals())
            .ok_or("input shape unknown")?;
        let old_name = old.string(V_NAME);
        let new_name = format!("{old_name}_u8");
        m.graph
            .inits
            .push(Tensor::from_f32(&format!("{new_name}_scale"), &[], &[scale as f32]).to_msg());
        let zp_t = Tensor {
            name: format!("{new_name}_zp"),
            dtype: UINT8,
            dims: vec![],
            raw: vec![zp],
        };
        m.graph.inits.push(zp_t.to_msg());
        let dq = node(
            "DequantizeLinear",
            &[
                &new_name,
                &format!("{new_name}_scale"),
                &format!("{new_name}_zp"),
            ],
            &[&old_name],
            Some(&format!("{new_name}_dq")),
            vec![],
        );
        m.graph.nodes.insert(0, dq);
        m.graph
            .inputs
            .insert(0, value_info(&new_name, UINT8, Some(&dims)));
    }
    if args.iter().any(|a| a == "--rgba-input") {
        let dims = Ty::of(&m.graph.inputs[0])
            .and_then(|t| t.vals())
            .ok_or("input shape unknown")?;
        if dims[3] != 3 {
            return Err("expects an NHWC RGB input".into());
        }
        set_dim(&mut m.graph.inputs[0], 3, 4)?;
        let conv = m.graph.index_of_op("Conv").ok_or("no Conv")?;
        let wq = Node(&m.graph.nodes[conv]).inputs()[1].clone();
        let producer = m
            .graph
            .nodes
            .iter()
            .find(|n| Node(n).outputs().contains(&wq))
            .ok_or("no weight producer")?;
        let w_name = Node(producer).inputs()[0].clone();
        let w = m.graph.init(&w_name).ok_or("no quantized weight")?;
        if w.dims[1] != 3 {
            return Err(format!("first conv weight {:?}", w.dims));
        }
        let size = elem_size(w.dtype);
        let (o, rest) = (w.dims[0] as usize, (w.dims[2] * w.dims[3]) as usize * size);
        let mut raw = Vec::with_capacity(w.raw.len() / 3 * 4);
        for oo in 0..o {
            raw.extend(&w.raw[oo * 3 * rest..(oo + 1) * 3 * rest]);
            raw.extend(std::iter::repeat_n(0u8, rest));
        }
        let dims = vec![w.dims[0], 4, w.dims[2], w.dims[3]];
        m.graph.set_init(&Tensor {
            name: w_name,
            dtype: w.dtype,
            dims,
            raw,
        });
        m.graph.value_info.clear();
    }
    let raw_outputs: Vec<&String> = args
        .windows(2)
        .filter(|w| w[0] == "--raw-output")
        .map(|w| &w[1])
        .collect();
    for name in raw_outputs {
        let di = m
            .graph
            .nodes
            .iter()
            .position(|n| Node(n).op() == "DequantizeLinear" && Node(n).outputs().contains(name))
            .ok_or(format!("no DequantizeLinear makes {name}"))?;
        let dq = m.graph.nodes.remove(di);
        let ins = Node(&dq).inputs();
        let (q_out, scale_name, zp_name) = (&ins[0], &ins[1], &ins[2]);
        let zp = m.graph.init(zp_name).ok_or("no zero point")?;
        let oi = m
            .graph
            .outputs
            .iter()
            .position(|o| o.string(V_NAME) == *name)
            .ok_or("no such output")?;
        let dims = Ty::of(&m.graph.outputs[oi])
            .and_then(|t| t.vals())
            .ok_or("output shape unknown")?;
        m.graph.outputs.remove(oi);
        m.graph.rename(q_out, name);
        m.graph
            .outputs
            .push(value_info(name, zp.dtype, Some(&dims)));
        let scale = m.graph.init(scale_name).ok_or("no scale")?.f32s()[0] as f64;
        let zp_value: i64 = match zp.dtype {
            UINT8 => zp.raw[0] as i64,
            INT8 => zp.raw[0] as i8 as i64,
            UINT16 => u16::from_le_bytes([zp.raw[0], zp.raw[1]]) as i64,
            INT16 => i16::from_le_bytes([zp.raw[0], zp.raw[1]]) as i64,
            t => return Err(format!("zero point type {t}")),
        };
        m.set_metadata(&format!("{name}_scale"), &crate::repr::float(scale));
        m.set_metadata(&format!("{name}_zero_point"), &zp_value.to_string());
    }
    if let Some(b) = opt("--batch", 1) {
        let n: i64 = b[0].parse().map_err(|e| format!("--batch: {e}"))?;
        for v in m.graph.inputs.iter_mut().chain(m.graph.outputs.iter_mut()) {
            set_dim(v, 0, n)?;
        }
        for i in 0..m.graph.nodes.len() {
            let nd = Node(&m.graph.nodes[i]);
            if nd.op() == "Reshape"
                && let Some(mut t) = m.graph.init(&nd.inputs()[1])
            {
                let mut shape = t.i64s();
                shape[0] = n;
                t = Tensor::from_i64(&t.name, &t.dims, &shape);
                m.graph.set_init(&t);
            }
        }
        m.graph.value_info.clear();
    }
    m.save(dst)?;
    let io = |vs: &[Msg]| {
        vs.iter()
            .map(|v| {
                format!(
                    "({}, {})",
                    v.string(V_NAME),
                    Ty::of(v).map_or(0, |t| t.elem)
                )
            })
            .collect::<Vec<_>>()
    };
    println!(
        "{src} -> {dst}: inputs {:?} outputs {:?}",
        io(&m.graph.inputs),
        io(&m.graph.outputs)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Undoes npu_io on a shipped model (input DequantizeLinear out, RGBA
    /// back to RGB, output DequantizeLinears back, metadata dropped), runs
    /// npu_io again with the pipeline's options and expects the shipped
    /// bytes.
    fn remake(file: &str, scale: &str, rgba: bool, outs: &[&str]) {
        let shipped = format!(
            "{}/../../app/src/qnn/assets/{file}",
            env!("CARGO_MANIFEST_DIR")
        );
        let Ok(want) = std::fs::read(&shipped) else {
            return;
        };
        let mut m = Model::load(&shipped).unwrap();
        let g = &mut m.graph;
        let dq = g.nodes.remove(0);
        let input = Node(&dq).outputs()[0].clone();
        let mut dims = Ty::of(&g.inputs[0]).unwrap().vals().unwrap();
        if rgba {
            dims[3] = 3;
            let conv = g.index_of_op("Conv").unwrap();
            let wq = Node(&g.nodes[conv]).inputs()[1].clone();
            let p = g
                .nodes
                .iter()
                .find(|n| Node(n).outputs().contains(&wq))
                .unwrap();
            let w = g.init(&Node(p).inputs()[0]).unwrap();
            let rest = (w.dims[2] * w.dims[3]) as usize * elem_size(w.dtype);
            let raw: Vec<u8> = w
                .raw
                .chunks(4 * rest)
                .flat_map(|c| c[..3 * rest].to_vec())
                .collect();
            let dims = vec![w.dims[0], 3, w.dims[2], w.dims[3]];
            g.set_init(&Tensor {
                name: w.name,
                dtype: w.dtype,
                dims,
                raw,
            });
        }
        g.inputs[0] = value_info(&input, FLOAT, Some(&dims));
        let n = g.inits.len();
        g.inits.truncate(n - 2);
        for &name in outs {
            let q = g
                .nodes
                .iter()
                .find(|n| Node(n).op() == "QuantizeLinear" && Node(n).outputs()[0] == name)
                .unwrap();
            let qi = Node(q).inputs();
            let q_out = format!("{name}_QuantizeLinear_Output");
            g.rename(name, &q_out);
            g.nodes.push(node(
                "DequantizeLinear",
                &[&q_out, &qi[1], &qi[2]],
                &[name],
                Some(&format!("{name}_dq")),
                vec![],
            ));
            let o = g
                .outputs
                .iter_mut()
                .find(|o| o.string(V_NAME) == name)
                .unwrap();
            let d = Ty::of(o).unwrap().vals().unwrap();
            *o = value_info(name, FLOAT, Some(&d));
        }
        let meta: Vec<Msg> = m
            .model
            .msgs(crate::onnx::MODEL_METADATA)
            .unwrap()
            .into_iter()
            .take(1)
            .collect();
        m.model.set_repeated(crate::onnx::MODEL_METADATA, &meta);
        let dir = std::env::temp_dir();
        let (src, dst) = (dir.join("npu_io_q.onnx"), dir.join("npu_io_out.onnx"));
        m.save(src.to_str().unwrap()).unwrap();
        let mut args: Vec<String> = ["--u8-input", scale, "0"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        if rgba {
            args.push("--rgba-input".into());
        }
        for name in outs {
            args.extend(["--raw-output".to_string(), name.to_string()]);
        }
        npu_io(src.to_str().unwrap(), dst.to_str().unwrap(), &args).unwrap();
        let got = std::fs::read(&dst).unwrap();
        let _ = (std::fs::remove_file(src), std::fs::remove_file(dst));
        assert!(got == want, "npu_io output differs from {file}");
    }

    #[test]
    fn npu_io_remakes_the_shipped_models() {
        let movenet = ["center", "kpt_heatmap", "kpt_offset", "kpt_regress"];
        remake("movenet_multipose_512x288.onnx", "1", false, &movenet);
        remake("pose_landmarks_w8a16.onnx", "1/255", true, &["Identity_3"]);
    }

    #[test]
    fn pairwise_sum_matches_simple_sums_on_exact_values() {
        let a: Vec<f64> = (0..300).map(|i| i as f64).collect();
        assert_eq!(pairwise_sum(&a), 44850.0);
        assert_eq!(pairwise_sum(&a[..27]), 351.0);
        assert_eq!(pairwise_sum(&[]), 0.0);
    }

    #[test]
    fn numbers_parse_like_the_command_line_always_took_them() {
        assert_eq!(parse_number("1/255").unwrap(), 1.0 / 255.0);
        assert_eq!(parse_number("1").unwrap(), 1.0);
        assert!(parse_number("x").is_err());
    }
}
