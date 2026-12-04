//! Model inputs from recordings: test frames for the qnn-dsp-probe,
//! calibration arrays, and the synthetic four-player recording.

use crate::image::{self, Img};
use crate::rec::{self, Frame};
use std::collections::BTreeMap;
use std::path::Path;

/// A frame as the phone's camera path makes it: the upright camera frame
/// area-scaled to 640x360, then bilinear to 512x288, RGBA.
fn phone_frame(rec_dir: &Path, f: &Frame) -> Result<Img, String> {
    let img = rec::upright_rgb(rec_dir, f)?;
    let img = image::resize_area(&img, 640, 360);
    Ok(image::with_alpha(&image::resize_linear(&img, 512, 288)))
}

/// `n` evenly spaced frames, shifted by `offset` (0..1) of the spacing.
fn spaced(rows: &[Frame], n: usize, offset: f64) -> Vec<&Frame> {
    let step = rows.len() as f64 / n as f64;
    (0..n)
        .map(|k| &rows[(rows.len() - 1).min(((k as f64 + offset) * step) as usize)])
        .collect()
}

/// frames bin|npy: uint8 RGBA frames back to back, or float32 NHWC .npy.
pub fn frames(
    kind: &str,
    out: &Path,
    n: usize,
    offset: f64,
    recs: &[String],
) -> Result<(), String> {
    let mut data = Vec::new();
    let mut count = 0;
    for r in recs {
        let dir = Path::new(r);
        let rows = rec::frames(dir)?;
        for f in spaced(&rows, n, offset) {
            data.extend_from_slice(&phone_frame(dir, f)?.data);
            count += 1;
        }
    }
    match kind {
        "bin" => std::fs::write(out, &data).map_err(|e| format!("{}: {e}", out.display()))?,
        "npy" => {
            let f: Vec<f32> = data.iter().map(|&b| b as f32).collect();
            rec::save_npy(out, "<f4", &[count, 288, 512, 4], &rec::f32_bytes(&f))?;
        }
        _ => return Err(format!("{kind}: bin or npy")),
    }
    println!("{} ({count}, 288, 512, 4)", out.display());
    Ok(())
}

/// calib: every (len / n)-th frame, upright, area-scaled to WxH, float32
/// NHWC 0..255 (+ alpha 255 with `rgba`).
pub fn calib(
    out: &Path,
    w: usize,
    h: usize,
    n: usize,
    recs: &[String],
    rgba: bool,
) -> Result<(), String> {
    let mut data: Vec<f32> = Vec::new();
    let mut count = 0;
    for r in recs {
        let dir = Path::new(r);
        let rows = rec::frames(dir)?;
        let step = (rows.len() / n).max(1);
        for f in rows.iter().step_by(step).take(n) {
            let img = image::resize_area(&rec::upright_rgb(dir, f)?, w, h);
            let img = if rgba { image::with_alpha(&img) } else { img };
            data.extend(img.data.iter().map(|&b| b as f32));
            count += 1;
        }
    }
    let c = if rgba { 4 } else { 3 };
    rec::save_npy(out, "<f4", &[count, h, w, c], &rec::f32_bytes(&data))?;
    println!("{} ({count}, {h}, {w}, {c})", out.display());
    Ok(())
}

/// make-quad: four 320-px strips side by side, each centred on the player
/// at a different moment of a one-player recording (the hips from the
/// reference), with the reference poses mapped into the strips.
pub fn make_quad(
    src: &Path,
    reference: &Path,
    out: &Path,
    first: u32,
    count: u32,
) -> Result<(), String> {
    const W: usize = 1280;
    const H: usize = 720;
    const STRIP: usize = 320;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let rows: BTreeMap<u32, Frame> = rec::frames(src)?
        .into_iter()
        .map(|f| (f.index, f))
        .collect();
    let refs: BTreeMap<u32, [f32; 99]> = rec::load_results(reference, false)?
        .into_iter()
        .filter_map(|(k, v)| v.first().map(|p| (k, *p)))
        .collect();
    let offsets = [0, count / 4, count / 2, 3 * count / 4];
    let mut centre: BTreeMap<usize, i64> = BTreeMap::new();
    let mut frames_csv = String::from("index,timestamp_ms,rotation,width,height\r\n");
    let mut ref_csv = String::new();
    for i in 0..count {
        let mut canvas = Img::new(W, H, 3);
        let mut poses: Vec<[f32; 99]> = Vec::new();
        for (strip, &off) in offsets.iter().enumerate() {
            let idx = first + (i + off) % count;
            let row = rows
                .get(&idx)
                .ok_or_else(|| format!("frame {idx} not in frames.csv"))?;
            let img = rec::upright_rgb(src, row)?;
            let p = refs.get(&idx);
            let cx = match p {
                Some(p) => ((p[69] + p[72]) / 2.0 * W as f32) as i64,
                None => *centre.get(&strip).unwrap_or(&(W as i64 / 2)),
            };
            centre.insert(strip, cx);
            let x0 = (cx - STRIP as i64 / 2).clamp(0, (W - STRIP) as i64) as usize;
            for y in 0..H {
                let d = (y * W + strip * STRIP) * 3;
                let s = (y * img.width + x0) * 3;
                canvas.data[d..d + STRIP * 3].copy_from_slice(&img.data[s..s + STRIP * 3]);
            }
            if let Some(p) = p {
                let mut q = *p;
                for j in 0..33 {
                    let px = q[3 * j] * W as f32 - x0 as f32;
                    if !(px >= 0.0 && px < STRIP as f32) {
                        q[3 * j + 2] = 0.0;
                    }
                    q[3 * j] = (px + (strip * STRIP) as f32) / W as f32;
                }
                poses.push(q);
            }
        }
        let path = out.join(format!("frame_{i:05}.jpg"));
        std::fs::write(&path, crate::jpegenc::encode_rgb(&canvas, 90))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        frames_csv.push_str(&format!("{i},{},0,{W},{H}\r\n", i * 33));
        ref_csv.push_str(&rec::result_line(i, &poses));
    }
    let write =
        |name: &str, s: &str| std::fs::write(out.join(name), s).map_err(|e| format!("{name}: {e}"));
    write("frames.csv", &frames_csv)?;
    write("quad_reference.csv", &ref_csv)?;
    println!("{count} four-player frames -> {}", out.display());
    Ok(())
}
