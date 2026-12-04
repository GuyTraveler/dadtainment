//! The steps that need ONNX Runtime itself (built with `--features ort`;
//! the engine's onnxruntime.dll, or ORT_DYLIB_PATH):
//!
//! - fold-shapes: ONNX Runtime's basic graph optimizations (constant
//!   folding, Shape of static dims) on a batch-1 model, then shape
//!   inference, so the QNN EP sees static Resize sizes.
//! - compare: runs two models on the same fixed pseudo-random inputs and
//!   reports how far their outputs are apart.

use crate::model::*;
use crate::onnx::Model;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, Tensor, TensorElementType};
use std::path::PathBuf;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn environment() -> Result<ort::environment::Environment, String> {
    let lib = std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/onnxruntime-dml/onnxruntime.dll")
        });
    ort::init_from(&lib)
        .map_err(|e| format!("{}: {e}", lib.display()))?
        .with_name("onnx-edit")
        .build()
        .map_err(err)
}

pub fn fold_shapes(src: &str, dst: &str) -> Result<(), String> {
    let mut m = Model::load(src)?;
    set_dim(&mut m.graph.inputs[0], 0, 1)?;
    let tmp = format!("{dst}.tmp.onnx");
    m.save(&tmp)?;
    let env = environment()?;
    let session = Session::builder(&env)
        .map_err(err)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(err)?
        .with_optimized_model_path(dst)
        .map_err(err)?
        .commit_from_file(&tmp);
    let _ = std::fs::remove_file(&tmp);
    drop(session.map_err(err)?);
    let mut m = Model::load(dst)?;
    // The DirectML build of ONNX Runtime also lists its own operator
    // domain; no node uses it, and the CPU build doesn't write it.
    let used: std::collections::HashSet<String> =
        m.graph.nodes.iter().map(|n| n.string(7)).collect();
    let opsets: Vec<crate::pb::Msg> = m
        .model
        .msgs(8)?
        .into_iter()
        .filter(|o| o.string(1) != "com.microsoft.dml" || used.contains("com.microsoft.dml"))
        .collect();
    m.model.set_repeated(8, &opsets);
    crate::infer::infer_shapes(&mut m.graph)?;
    m.save(dst)?;
    let outs: Vec<String> = m
        .graph
        .outputs
        .iter()
        .map(|o| {
            format!(
                "{} {:?}",
                o.string(V_NAME),
                Ty::of(o).and_then(|t| t.vals()).unwrap_or_default()
            )
        })
        .collect();
    println!(
        "{dst}: {} nodes; outputs {}",
        m.graph.nodes.len(),
        outs.join(", ")
    );
    Ok(())
}

/// A small xorshift generator for repeatable inputs.
struct Xs(u64);

impl Xs {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn input_values(session: &Session, seed: u64) -> Result<Vec<(String, DynValue)>, String> {
    let mut rng = Xs(seed.max(1));
    let mut out = Vec::new();
    for i in session.inputs() {
        let shape: Vec<i64> = i
            .dtype()
            .tensor_shape()
            .ok_or("non-tensor input")?
            .iter()
            .map(|d| (*d).max(1))
            .collect();
        let n: i64 = shape.iter().product();
        let v: DynValue = match i.dtype().tensor_type() {
            Some(TensorElementType::Float32) => {
                let data: Vec<f32> = (0..n).map(|_| (rng.next() * 255.0).round()).collect();
                Tensor::from_array((shape, data)).map_err(err)?.into_dyn()
            }
            Some(TensorElementType::Uint8) => {
                let data: Vec<u8> = (0..n).map(|_| (rng.next() * 255.0).round() as u8).collect();
                Tensor::from_array((shape, data)).map_err(err)?.into_dyn()
            }
            t => return Err(format!("input type {t:?}")),
        };
        out.push((i.name().to_string(), v));
    }
    Ok(out)
}

fn output_floats(v: &DynValue) -> Result<Vec<f64>, String> {
    if let Ok((_, d)) = v.try_extract_tensor::<f32>() {
        return Ok(d.iter().map(|x| *x as f64).collect());
    }
    if let Ok((_, d)) = v.try_extract_tensor::<u8>() {
        return Ok(d.iter().map(|x| *x as f64).collect());
    }
    if let Ok((_, d)) = v.try_extract_tensor::<u16>() {
        return Ok(d.iter().map(|x| *x as f64).collect());
    }
    if let Ok((_, d)) = v.try_extract_tensor::<i16>() {
        return Ok(d.iter().map(|x| *x as f64).collect());
    }
    Err("output type not handled".into())
}

/// Samples from a float32 C-order .npy of model inputs ([N, ...]),
/// read one at a time.
struct NpySamples {
    file: std::fs::File,
    data_at: u64,
    shape: Vec<usize>,
}

impl NpySamples {
    fn open(path: &str) -> Result<NpySamples, String> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut pre = [0u8; 12];
        file.read_exact(&mut pre)
            .map_err(|e| format!("{path}: {e}"))?;
        if &pre[..6] != b"\x93NUMPY" {
            return Err(format!("{path}: not a .npy file"));
        }
        let (hlen, at) = if pre[6] == 1 {
            (u16::from_le_bytes([pre[8], pre[9]]) as usize, 10)
        } else {
            (
                u32::from_le_bytes(pre[8..12].try_into().unwrap()) as usize,
                12,
            )
        };
        let mut header = vec![0u8; at + hlen];
        use std::io::Seek;
        file.seek(std::io::SeekFrom::Start(0)).map_err(err)?;
        file.read_exact(&mut header).map_err(err)?;
        let h = String::from_utf8_lossy(&header[at..]).into_owned();
        if !h.contains("'<f4'") || h.contains("'fortran_order': True") {
            return Err(format!("{path}: expected a C-order float32 array ({h})"));
        }
        let dims = h
            .split("'shape': (")
            .nth(1)
            .and_then(|s| s.split(')').next())
            .ok_or(format!("{path}: no shape in header"))?;
        let shape = dims
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().map_err(err))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(NpySamples {
            file,
            data_at: (at + hlen) as u64,
            shape,
        })
    }

    fn sample(&mut self, i: usize) -> Result<Vec<f32>, String> {
        use std::io::{Read, Seek};
        let per: usize = self.shape[1..].iter().product();
        self.file
            .seek(std::io::SeekFrom::Start(
                self.data_at + (i * per * 4) as u64,
            ))
            .map_err(err)?;
        let mut b = vec![0u8; per * 4];
        self.file.read_exact(&mut b).map_err(err)?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

/// A model's input from one .npy sample (NHWC): dynamic dims from the
/// sample, the alpha channel dropped for a 3-channel input, rounded for a
/// uint8 input.
fn npy_input(
    session: &Session,
    shape: &[usize],
    x: &[f32],
) -> Result<Vec<(String, DynValue)>, String> {
    let i = session.inputs().first().ok_or("model has no input")?;
    let want: Vec<i64> = i
        .dtype()
        .tensor_shape()
        .ok_or("non-tensor input")?
        .iter()
        .copied()
        .collect();
    let have = &shape[1..];
    if want.len() != have.len() + 1 {
        return Err(format!(
            "input rank {} vs sample rank {}",
            want.len(),
            have.len() + 1
        ));
    }
    let mut dims: Vec<i64> = vec![1];
    for (k, &h) in have.iter().enumerate() {
        let w = want[k + 1];
        dims.push(if w < 0 { h as i64 } else { w });
    }
    let (c_have, c_want) = (*have.last().unwrap(), *dims.last().unwrap() as usize);
    let data: Vec<f32> = if c_have == c_want {
        x.to_vec()
    } else if c_have == 4 && c_want == 3 {
        x.chunks_exact(4).flat_map(|p| p[..3].to_vec()).collect()
    } else {
        return Err(format!(
            "{c_have} channels in the samples, the model takes {c_want}"
        ));
    };
    let v: DynValue = match i.dtype().tensor_type() {
        Some(TensorElementType::Float32) => {
            Tensor::from_array((dims, data)).map_err(err)?.into_dyn()
        }
        Some(TensorElementType::Uint8) => {
            let d: Vec<u8> = data
                .iter()
                .map(|v| v.round().clamp(0.0, 255.0) as u8)
                .collect();
            Tensor::from_array((dims, d)).map_err(err)?.into_dyn()
        }
        t => return Err(format!("input type {t:?}")),
    };
    Ok(vec![(i.name().to_string(), v)])
}

/// Runs both models on `runs` inputs (seeds 1.., or samples spread over
/// `inputs`) and prints, per output, the largest difference and the largest
/// value; Err if any output differs by more than `tol`.
pub fn compare(a: &str, b: &str, runs: u64, tol: f64, inputs: Option<&str>) -> Result<(), String> {
    let mut samples = inputs.map(NpySamples::open).transpose()?;
    let env = environment()?;
    let open = |p: &str| -> Result<Session, String> {
        Session::builder(&env)
            .map_err(err)?
            .with_intra_threads(2)
            .map_err(err)?
            .commit_from_file(p)
            .map_err(|e| format!("{p}: {e}"))
    };
    let (mut sa, mut sb) = (open(a)?, open(b)?);
    let names: Vec<String> = sa.outputs().iter().map(|o| o.name().to_string()).collect();
    let mut worst = vec![0f64; names.len()];
    let mut largest = vec![0f64; names.len()];
    for seed in 1..=runs {
        let (ia, ib) = match samples.as_mut() {
            Some(s) => {
                let i = ((seed - 1) as usize * s.shape[0]) / runs as usize;
                let x = s.sample(i)?;
                (npy_input(&sa, &s.shape, &x)?, npy_input(&sb, &s.shape, &x)?)
            }
            None => (input_values(&sa, seed)?, input_values(&sb, seed)?),
        };
        let oa = sa.run(ia).map_err(err)?;
        let ob = sb.run(ib).map_err(err)?;
        for (k, name) in names.iter().enumerate() {
            let va = output_floats(&oa[name.as_str()])?;
            let vb = output_floats(ob.get(name).ok_or(format!("{b} has no output {name}"))?)?;
            if va.len() != vb.len() {
                return Err(format!("{name}: {} vs {} values", va.len(), vb.len()));
            }
            let d = va
                .iter()
                .zip(&vb)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            worst[k] = worst[k].max(d);
            largest[k] = va.iter().fold(largest[k], |m, x| m.max(x.abs()));
        }
    }
    let mut ok = true;
    for ((name, d), l) in names.iter().zip(&worst).zip(&largest) {
        println!("{name}: largest difference {d:e} over {runs} inputs (largest value {l:e})");
        ok &= *d <= tol;
    }
    if ok {
        Ok(())
    } else {
        Err(format!("outputs differ by more than {tol:e}"))
    }
}

/// The `frame_*.jpg` files of a recording, sorted by name.
fn frame_files(dir: &std::path::Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("frame_") && n.ends_with(".jpg"))
        })
        .collect();
    files.sort();
    Ok(files)
}

/// fp16-rescale: where a depthwise conv feeds exactly one 1x1 conv (no
/// activation between, as in MoveNet's separable convs), divides the
/// depthwise weights and bias by a power of two and multiplies the 1x1
/// weights by it, until every such activation stays below 256 on a few
/// frames of each recording: the same function, without the ~1400 and
/// ~4600 activations that overflowed a float16 GPU's kernels.
/// The model: float, a [1, H, W, 3] input of raw 0..255 RGB.
pub fn fp16_rescale(src: &str, dst: &str, recs: &[String]) -> Result<(), String> {
    const LIMIT: f64 = 256.0;
    const FRAMES: usize = 8;
    let mut m = Model::load(src)?;
    let g = &m.graph;
    let dims = Ty::of(&g.inputs[0])
        .and_then(|t| t.vals())
        .ok_or("the input has no static shape")?;
    let (h, w) = (dims[1] as usize, dims[2] as usize);
    let group = |n: &Node| n.int("group").unwrap_or(1);
    let mut consumers: std::collections::HashMap<String, Vec<usize>> = Default::default();
    for (i, n) in g.nodes.iter().enumerate() {
        for x in Node(n).inputs() {
            consumers.entry(x).or_default().push(i);
        }
    }
    // Depthwise conv -> 1x1 conv pairs: (depthwise node, 1x1 node).
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        let n = Node(n);
        if n.op() != "Conv" || group(&n) == 1 {
            continue;
        }
        let c = consumers.get(&n.outputs()[0]).cloned().unwrap_or_default();
        if c.len() != 1 {
            continue;
        }
        let q = Node(&g.nodes[c[0]]);
        if q.op() != "Conv" || group(&q) != 1 {
            continue;
        }
        let wt = g
            .init(&q.inputs()[1])
            .ok_or("1x1 conv weights are not an initializer")?;
        if wt.dims.len() != 4 || wt.dims[2..] != [1, 1] {
            continue;
        }
        pairs.push((i, c[0]));
    }
    // Their outputs' range over a few frames of each recording.
    let names: Vec<String> = pairs
        .iter()
        .map(|&(d, _)| Node(&g.nodes[d]).outputs()[0].clone())
        .collect();
    let mut probe = Model::load(src)?;
    for n in &names {
        probe.graph.outputs.push(value_info(n, FLOAT, None));
    }
    let tmp = format!("{dst}.probe.onnx");
    probe.save(&tmp)?;
    let env = environment()?;
    let session = Session::builder(&env).map_err(err)?.commit_from_file(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let mut session = session.map_err(err)?;
    let input = session.inputs()[0].name().to_string();
    let mut peak = vec![0f64; names.len()];
    for r in recs {
        let files = frame_files(std::path::Path::new(r))?;
        let step = (files.len() / FRAMES).max(1);
        for f in files.iter().step_by(step).take(FRAMES) {
            let img = crate::image::resize_area(&crate::image::read_rgb(f)?, w, h);
            let x: Vec<f32> = img.data.iter().map(|&b| b as f32).collect();
            let v = Tensor::from_array((vec![1i64, h as i64, w as i64, 3], x)).map_err(err)?;
            let outs = session
                .run(ort::inputs![input.as_str() => v])
                .map_err(err)?;
            for (k, n) in names.iter().enumerate() {
                let (_, d) = outs[n.as_str()].try_extract_tensor::<f32>().map_err(err)?;
                let top = d.iter().fold(0f32, |a, &b| a.max(b.abs()));
                peak[k] = peak[k].max(top as f64);
            }
        }
    }
    drop(session);
    for (k, &(d, p)) in pairs.iter().enumerate() {
        let top = peak[k];
        if top <= LIMIT {
            continue;
        }
        let f = 2f64.powf((top / LIMIT).log2().ceil());
        let (dn, pn) = (Node(&m.graph.nodes[d]), Node(&m.graph.nodes[p]));
        let (di, pi) = (dn.inputs(), pn.inputs());
        let mut scaled = vec![(di[1].clone(), 1.0 / f)];
        if di.len() > 2 && !di[2].is_empty() {
            scaled.push((di[2].clone(), 1.0 / f));
        }
        scaled.push((pi[1].clone(), f));
        for (name, s) in scaled {
            let mut t = m
                .graph
                .init(&name)
                .ok_or_else(|| format!("{name}: not an initializer"))?;
            let v: Vec<f32> = t.f32s().iter().map(|&x| x * s as f32).collect();
            t = crate::model::Tensor::from_f32(&name, &t.dims, &v);
            m.graph.set_init(&t);
        }
        let out = &names[k];
        let tail: String = out
            .chars()
            .rev()
            .take(60)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        println!("{tail}: max {top:.0}, scaled 1/{f:.0}");
    }
    m.save(dst)
}
