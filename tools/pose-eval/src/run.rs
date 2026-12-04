//! The subcommands that run models (ONNX Runtime): BlazePose and MoveNet
//! over recordings, and MoveNet head dumps for the qnn-dsp-probe.

use crate::blazepose::{BlazePose, Confirm, DET, LMK};
use crate::decode::{self, Head, Heads};
use crate::image;
use crate::nprng::Pcg64;
use crate::ortrun::{Model, environment};
use crate::rec;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub struct BlazeOptions {
    pub mode: Confirm,
    pub poses: usize,
    pub every: usize,
    pub refine: bool,
    pub nearest: bool,
    pub half: bool,
    pub tiles: i64,
    pub calib: Option<String>,
    pub calib_n: usize,
    /// run-blazepose-quad: frames already upright, its own log line.
    pub quad: bool,
}

/// run-blazepose / run-blazepose-quad: the pipeline over a recording,
/// results to `out`, optionally calibration inputs (calib/det.npy,
/// calib/lmk.npy: `calib_n` of each, picked as numpy's default_rng(0)).
pub fn run_blazepose(
    rec_dir: &Path,
    det: &str,
    lmk: &str,
    out: &Path,
    o: &BlazeOptions,
) -> Result<(), String> {
    for m in [det, lmk] {
        if !m.ends_with(".onnx") {
            return Err(format!("{m}: only ONNX models (.tflite needs LiteRT)"));
        }
    }
    let env = environment()?;
    let mut dm = Model::open(&env, det, 0, false)?;
    let mut lm = Model::open(&env, lmk, 0, false)?;
    let mut pipe = BlazePose::new(&mut dm, &mut lm, o.refine)?;
    pipe.confirm = o.mode;
    pipe.num_poses = o.poses;
    pipe.nearest = o.nearest;
    pipe.tiles = o.tiles;
    // Inputs go to temporary files next to the calibration output (the
    // crops of a long recording do not fit in memory).
    let tmp = o.calib.as_ref().map(|d| Path::new(d).join(".inputs"));
    if let (Some(dir), Some(t)) = (&o.calib, &tmp) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
        let open = |n: &str| -> Result<std::io::BufWriter<std::fs::File>, String> {
            let p = t.with_extension(n);
            Ok(std::io::BufWriter::new(
                std::fs::File::create(&p).map_err(|e| format!("{}: {e}", p.display()))?,
            ))
        };
        pipe.calib = Some((open("det")?, open("lmk")?));
    }
    let rows = rec::frames(rec_dir)?;
    let mut text = String::new();
    for (n, row) in rows.iter().enumerate() {
        if n % o.every != 0 {
            continue;
        }
        let mut img = if o.quad {
            image::read_rgb(&rec::frame_path(rec_dir, row.index))?
        } else {
            rec::upright_rgb(rec_dir, row)?
        };
        if o.half {
            // A 640x360 camera stream.
            img = image::resize_area(&img, img.width / 2, img.height / 2);
        }
        let poses = pipe.process(&img)?;
        text.push_str(&rec::result_line(row.index, &poses));
    }
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    if o.quad {
        println!("detector ran {} times", pipe.detector_runs);
    } else {
        println!(
            "detector ran on {} of {} frames",
            pipe.detector_runs,
            rows.len() / o.every
        );
    }
    let counts = pipe.calib_counts;
    let files = pipe.calib.take();
    if let (Some(dir), Some(t), Some((mut fd, mut fl))) = (&o.calib, &tmp, files) {
        fd.flush().map_err(|e| e.to_string())?;
        fl.flush().map_err(|e| e.to_string())?;
        drop((fd, fl));
        let mut rng = Pcg64::new(0);
        let det_size = DET * DET * 3 * 4;
        let lmk_size = LMK * LMK * 3;
        for (name, count, size, shape) in [
            ("det", counts.0, det_size, [DET, DET, 3]),
            ("lmk", counts.1, lmk_size, [LMK, LMK, 3]),
        ] {
            let k = o.calib_n.min(count);
            let pick = rng.choice(count, k);
            let src = t.with_extension(name);
            let mut f = std::fs::File::open(&src).map_err(|e| format!("{}: {e}", src.display()))?;
            let mut data = Vec::with_capacity(k * DET.max(LMK).pow(2) * 3 * 4);
            let mut buf = vec![0u8; size];
            for i in pick {
                f.seek(SeekFrom::Start((i * size) as u64))
                    .map_err(|e| e.to_string())?;
                f.read_exact(&mut buf).map_err(|e| e.to_string())?;
                if name == "det" {
                    data.extend_from_slice(&buf);
                } else {
                    // Crops were kept as bytes; the model input is /255.
                    for &b in &buf {
                        data.extend_from_slice(&(b as f32 / 255.0).to_le_bytes());
                    }
                }
            }
            drop(f);
            let _ = std::fs::remove_file(&src);
            let path = Path::new(dir).join(format!("{name}.npy"));
            rec::save_npy(&path, "<f4", &[k, shape[0], shape[1], shape[2]], &data)?;
            println!("saved {k} {name} calibration inputs");
        }
    }
    Ok(())
}

/// The four MoveNet heads from a model's outputs (by name for the ONNX
/// head models; by shape for NHWC LiteRT-style outputs).
fn heads_of(
    names: &[String],
    outs: Vec<(Vec<usize>, Vec<f32>)>,
    nhwc: bool,
) -> Result<Heads, String> {
    let mut by: std::collections::HashMap<String, Head> = std::collections::HashMap::new();
    for (name, (shape, values)) in names.iter().zip(outs) {
        if shape.len() != 4 {
            return Err(format!("{name}: shape {shape:?}"));
        }
        let head = if nhwc {
            let (h, w, c) = (shape[1], shape[2], shape[3]);
            let mut data = vec![0f32; c * h * w];
            for y in 0..h {
                for x in 0..w {
                    for k in 0..c {
                        data[(k * h + y) * w + x] = values[(y * w + x) * c + k];
                    }
                }
            }
            Head { c, h, w, data }
        } else {
            Head {
                c: shape[1],
                h: shape[2],
                w: shape[3],
                data: values,
            }
        };
        by.insert(name.clone(), head);
    }
    let mut take = |n: &str| by.remove(n).ok_or_else(|| format!("no {n} head"));
    Ok(Heads {
        center: take("center")?,
        heatmap: take("kpt_heatmap")?,
        offset: take("kpt_offset")?,
        regress: take("kpt_regress")?,
    })
}

/// run-movenet: a MoveNet head model plus the CPU decode over a
/// recording, as results in the 33-landmark layout.
#[allow(clippy::too_many_arguments)]
pub fn run_movenet(
    model: &str,
    rec_dir: &Path,
    out: &Path,
    min_score: f32,
    max_poses: usize,
    bias: Option<&Path>,
    window: Option<i64>,
    prescale: Option<(usize, usize)>,
) -> Result<(), String> {
    let env = environment()?;
    let mut m = Model::open(&env, model, 8, false)?;
    let s = &m.input_shape;
    if s.len() != 4 {
        return Err(format!("{model}: input shape {s:?}"));
    }
    let (h, w, c) = (s[1] as usize, s[2] as usize, s[3] as usize);
    let names: Vec<String> = m.outputs.iter().map(|o| o.name.clone()).collect();
    let bias: Vec<(usize, f64, f64)> = match bias {
        Some(p) => parse_bias(p)?,
        None => Vec::new(),
    };
    let rows = rec::frames(rec_dir)?;
    let mut text = String::new();
    let mut t_dec = 0f64;
    for row in &rows {
        let img = rec::upright_rgb(rec_dir, row)?;
        let img = match prescale {
            // The phone's path: the camera size first, then bilinear.
            Some((pw, ph)) => image::resize_linear(&image::resize_area(&img, pw, ph), w, h),
            None => image::resize_area(&img, w, h),
        };
        let img = if c == 4 { image::with_alpha(&img) } else { img };
        let f: Vec<f32> = img.data.iter().map(|&b| b as f32).collect();
        let outs = m.run(&[1, h, w, c], Some(&f), Some(&img.data))?;
        let heads = heads_of(
            &names,
            outs.into_iter().map(|o| (o.shape, o.values)).collect(),
            false,
        )?;
        let t0 = std::time::Instant::now();
        let people = decode::decode(&heads, 6, window, false);
        t_dec += t0.elapsed().as_secs_f64();
        let mut poses = Vec::new();
        for (score, kp) in people {
            if score < min_score || poses.len() >= max_poses {
                continue;
            }
            poses.push(decode::to_blazepose(&kp, &bias, w as f64 / h as f64));
        }
        text.push_str(&rec::result_line(row.index, &poses));
    }
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    println!(
        "{} frames, decode {:.1} ms/frame",
        rows.len(),
        1000.0 * t_dec / rows.len().max(1) as f64
    );
    Ok(())
}

/// fit-offsets JSON {"joint": [bx, by], ...}.
fn parse_bias(p: &Path) -> Result<Vec<(usize, f64, f64)>, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut out = Vec::new();
    let mut rest = text.as_str();
    while let Some(q) = rest.find('"') {
        let r = &rest[q + 1..];
        let e = r.find('"').ok_or("bad JSON")?;
        let joint: usize = r[..e].parse().map_err(|_| "bad joint")?;
        let r = &r[e + 1..];
        let (a, b) = (
            r.find('[').ok_or("bad JSON")?,
            r.find(']').ok_or("bad JSON")?,
        );
        let v: Vec<f64> = r[a + 1..b]
            .split(',')
            .map(|s| s.trim().parse::<f64>().map_err(|_| "bad number"))
            .collect::<Result<_, _>>()?;
        if v.len() != 2 {
            return Err("bad JSON pair".into());
        }
        out.push((joint, v[0], v[1]));
        rest = &r[b + 1..];
    }
    Ok(out)
}

/// heads ref: a model on the desktop over frames.bin (uint8 RGBA
/// 288x512 frames), its outputs dumped back to back as the probe does.
/// No graph optimizations: the quantize/dequantize pairs run as written,
/// an exact simulation of the quantized graph.
pub fn heads_ref(model: &str, frames: &Path, out: &Path) -> Result<(), String> {
    if !model.ends_with(".onnx") {
        return Err(format!(
            "{model}: only ONNX models run on the desktop; for the float LiteRT model use its \
             ONNX twin (tools/pose_onnx/movenet_multipose_512x288.onnx)"
        ));
    }
    let env = environment()?;
    let mut m = Model::open(&env, model, 0, true)?;
    // RGBA models take the frames as they are; RGB ones (the float twin)
    // without the alpha channel.
    let c = m.input_shape.last().copied().unwrap_or(4).max(1) as usize;
    let x = std::fs::read(frames).map_err(|e| format!("{}: {e}", frames.display()))?;
    let per = 288 * 512 * 4;
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?,
    );
    let n = x.len() / per;
    for i in 0..n {
        let rgba = &x[i * per..(i + 1) * per];
        let frame: Vec<u8> = if c == 4 {
            rgba.to_vec()
        } else {
            rgba.chunks_exact(4).flat_map(|p| p[..c].to_vec()).collect()
        };
        let fl: Vec<f32> = frame.iter().map(|&b| b as f32).collect();
        for o in m.run(&[1, 288, 512, c], Some(&fl), Some(&frame))? {
            f.write_all(&o.raw).map_err(|e| e.to_string())?;
        }
    }
    f.flush().map_err(|e| e.to_string())?;
    println!("{} {n} frames", out.display());
    Ok(())
}

/// A dump's layout from its model: per output (name, bytes per value,
/// shape, NHWC?, scale, zero point, signed?).
struct Layout {
    name: String,
    size: usize,
    shape: Vec<usize>,
    nhwc: bool,
    scale: f32,
    zero: f32,
    kind: u8,
}

fn layout(model: &str, env: &ort::environment::Environment) -> Result<Vec<Layout>, String> {
    if model.ends_with(".tflite") {
        // LiteRT dumps: the outputs in interpreter order, NHWC float32,
        // named by shape.
        return crate::tflite::outputs(model)?
            .into_iter()
            .map(|t| {
                if t.ty != 0 || t.shape.len() != 4 {
                    return Err(format!("{model}: output {} is not NHWC float32", t.name));
                }
                let c = t.shape[3];
                let name = match c {
                    1 => "center",
                    17 => "kpt_heatmap",
                    _ if t.shape[1] == 72 => "kpt_offset",
                    _ => "kpt_regress",
                };
                Ok(Layout {
                    name: name.into(),
                    size: 4,
                    shape: t.shape,
                    nhwc: true,
                    scale: 1.0,
                    zero: 0.0,
                    kind: b'f',
                })
            })
            .collect();
    }
    let m = Model::open(env, model, 1, true)?;
    Ok(m.outputs
        .iter()
        .map(|o| {
            let kind = o.kind;
            let (scale, zero) = o.quant.unwrap_or((1.0, 0.0));
            Layout {
                name: o.name.clone(),
                size: match kind {
                    b'f' => 4,
                    b'b' => 1,
                    _ => 2,
                },
                shape: o.shape.iter().map(|&d| d.max(1) as usize).collect(),
                nhwc: false,
                scale,
                zero,
                kind,
            }
        })
        .collect())
}

fn load_dump(lay: &[Layout], path: &Path) -> Result<Vec<Heads>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let sizes: Vec<usize> = lay
        .iter()
        .map(|l| l.shape.iter().product::<usize>() * l.size)
        .collect();
    let per: usize = sizes.iter().sum();
    let mut frames = Vec::new();
    for f in 0..raw.len() / per {
        let mut pos = f * per;
        let mut outs = Vec::new();
        for (l, &size) in lay.iter().zip(&sizes) {
            let b = &raw[pos..pos + size];
            pos += size;
            let vals: Vec<f32> = match l.kind {
                b'f' => b
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                b'b' => b.iter().map(|&v| v as f32).collect(),
                b'u' => b
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]) as f32)
                    .collect(),
                _ => b
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)
                    .collect(),
            };
            let vals = vals.into_iter().map(|a| (a - l.zero) * l.scale).collect();
            outs.push((l.shape.clone(), vals));
        }
        let names: Vec<String> = lay.iter().map(|l| l.name.clone()).collect();
        frames.push(heads_of(&names, outs, lay.first().is_some_and(|l| l.nhwc))?);
    }
    Ok(frames)
}

fn sqnr(a: &[f64], b: &[f64]) -> f64 {
    let s: f64 = a.iter().map(|x| x * x).sum();
    let n: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    10.0 * (s / n.max(1e-12)).log10()
}

/// People as the app decodes them (window 8, score >= 0.2, at most 4):
/// 17 keypoints (x, y) in units of the frame height.
fn people(h: &Heads) -> Vec<[[f64; 2]; 17]> {
    let mut out = Vec::new();
    for (score, kp) in decode::decode(h, 6, Some(8), true) {
        if score >= 0.2 && out.len() < 4 {
            out.push(kp.map(|p| [p[1] as f64 * (512.0 / 288.0), p[0] as f64]));
        }
    }
    out
}

/// heads score: per test dump, agreement with the reference dump.
pub fn heads_score(
    ref_model: &str,
    ref_dump: &Path,
    pairs: &[(String, String)],
) -> Result<(), String> {
    let env = environment()?;
    let r = load_dump(&layout(ref_model, &env)?, ref_dump)?;
    for (tm, tp) in pairs {
        let t = load_dump(&layout(tm, &env)?, Path::new(tp))?;
        let n = r.len().min(t.len());
        let pick = |h: &Heads, k: usize| -> Vec<f64> {
            let head = [&h.center, &h.heatmap, &h.offset, &h.regress][k];
            head.data.iter().map(|&v| v as f64).collect()
        };
        let db: Vec<f64> = (0..4)
            .map(|k| {
                let a: Vec<f64> = r[..n].iter().flat_map(|f| pick(f, k)).collect();
                let b: Vec<f64> = t[..n].iter().flat_map(|f| pick(f, k)).collect();
                sqnr(&a, &b)
            })
            .collect();
        let mut logit = 0f64;
        for i in 0..n {
            for k in 0..2 {
                for (a, b) in pick(&r[i], k).iter().zip(pick(&t[i], k)) {
                    logit = logit.max((a - b).abs());
                }
            }
        }
        let (mut dists, mut found_r, mut found_t) = (Vec::new(), 0, 0);
        for i in 0..n {
            let (pr, pt) = (people(&r[i]), people(&t[i]));
            found_r += pr.len();
            found_t += pt.len();
            let centre =
                |q: &[[f64; 2]; 17]| [(q[11][0] + q[12][0]) / 2.0, (q[11][1] + q[12][1]) / 2.0];
            let len = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
            for p in &pr {
                if pt.is_empty() {
                    continue;
                }
                let q = pt
                    .iter()
                    .min_by(|a, b| len(centre(a), centre(p)).total_cmp(&len(centre(b), centre(p))))
                    .unwrap();
                let sh = [(p[5][0] + p[6][0]) / 2.0, (p[5][1] + p[6][1]) / 2.0];
                let tl = len(sh, centre(p)).max(1e-3);
                if len(centre(q), centre(p)) / tl > 0.5 {
                    continue;
                }
                for j in 0..17 {
                    dists.push(len(q[j], p[j]) / tl);
                }
            }
        }
        let d = if dists.is_empty() {
            vec![f64::NAN]
        } else {
            dists
        };
        let mut s = d.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| {
            // numpy's linear percentile.
            let pos = p / 100.0 * (s.len() - 1) as f64;
            let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
            s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
        };
        let pck = 100.0 * d.iter().filter(|&&x| x < 0.1).count() as f64 / d.len() as f64;
        println!(
            "{}: SQNR c/hm/off/reg {:.1}/{:.1}/{:.1}/{:.1} dB, max logit diff {:.2}, people {found_t}/{found_r}, \
             joint dist median {:.3} p95 {:.3}, PCK@0.1 {pck:.1}% ({} joints, {n} frames)",
            Path::new(tp)
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default(),
            db[0],
            db[1],
            db[2],
            db[3],
            logit,
            pct(50.0),
            pct(95.0),
            d.len(),
        );
    }
    Ok(())
}
