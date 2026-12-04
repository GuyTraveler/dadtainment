//! Recordings (the app's FrameRecorder output: frames.csv + frame_NNNNN.jpg),
//! results files (frame_index,pose_count,33*[x,y,vis] per line) and .npy
//! arrays.

use crate::image::{self, Img};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// One row of frames.csv.
#[derive(Clone, Debug)]
pub struct Frame {
    pub index: u32,
    pub timestamp_ms: i64,
    pub rotation: u32,
}

pub fn frames(rec: &Path) -> Result<Vec<Frame>, String> {
    let path = rec.join("frames.csv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").split(',').collect();
    let col = |name: &str| {
        header
            .iter()
            .position(|h| h.trim() == name)
            .ok_or_else(|| format!("{}: no {name} column", path.display()))
    };
    let (ci, ct, cr) = (col("index")?, col("timestamp_ms")?, col("rotation")?);
    let mut out = Vec::new();
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').collect();
        let num = |i: usize| -> Result<i64, String> {
            f.get(i)
                .and_then(|s| s.trim().parse::<i64>().ok())
                .ok_or_else(|| format!("{}: bad line {line:?}", path.display()))
        };
        out.push(Frame {
            index: num(ci)? as u32,
            timestamp_ms: num(ct)?,
            rotation: num(cr)? as u32,
        });
    }
    Ok(out)
}

pub fn frame_path(rec: &Path, index: u32) -> PathBuf {
    rec.join(format!("frame_{index:05}.jpg"))
}

/// A recorded frame, upright, RGB.
pub fn upright_rgb(rec: &Path, f: &Frame) -> Result<Img, String> {
    let img = image::read_rgb(&frame_path(rec, f.index))?;
    Ok(image::rotate_cw(&img, f.rotation))
}

/// Python's `f"{v:.5f}"` of a float32 (formatted from its exact value).
pub fn f5(v: f32) -> String {
    format!("{:.5}", v as f64)
}

/// A results line as Python's csv.writer writes it.
pub fn result_line(index: u32, poses: &[[f32; 99]]) -> String {
    let mut s = format!("{index},{}", poses.len());
    for p in poses {
        for v in p {
            s.push(',');
            s.push_str(&f5(*v));
        }
    }
    s.push_str("\r\n");
    s
}

/// A results file: frame index -> poses (each 33 x [x, y, vis]);
/// `first_only` keeps a frame's first line (multi-player scoring),
/// otherwise the last wins.
pub fn load_results(
    path: &Path,
    first_only: bool,
) -> Result<BTreeMap<u32, Vec<[f32; 99]>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 2 || line.trim().is_empty() {
            continue;
        }
        let bad = || {
            format!(
                "{}: bad line {:?}",
                path.display(),
                &line[..line.len().min(60)]
            )
        };
        let idx: u32 = f[0].trim().parse().map_err(|_| bad())?;
        let n: usize = f[1].trim().parse().map_err(|_| bad())?;
        let mut poses = Vec::with_capacity(n);
        for p in 0..n {
            let mut a = [0f32; 99];
            for (k, v) in a.iter_mut().enumerate() {
                *v = f
                    .get(2 + p * 99 + k)
                    .and_then(|s| s.trim().parse().ok())
                    .ok_or_else(bad)?;
            }
            poses.push(a);
        }
        if first_only {
            out.entry(idx).or_insert(poses);
        } else {
            out.insert(idx, poses);
        }
    }
    Ok(out)
}

/// Writes a .npy (version 1.0) as numpy 2's np.save: little-endian, C order.
pub fn save_npy(path: &Path, descr: &str, shape: &[usize], data: &[u8]) -> Result<(), String> {
    let dims = match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    // Room for the first axis to grow to 21 digits, then padding to 64.
    if let Some(first) = shape.first() {
        header.push_str(&" ".repeat(21usize.saturating_sub(first.to_string().len())));
    }
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat(64 - total % 64));
    header.push('\n');
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?,
    );
    let mut head = b"\x93NUMPY\x01\x00".to_vec();
    head.extend_from_slice(&(header.len() as u16).to_le_bytes());
    head.extend_from_slice(header.as_bytes());
    f.write_all(&head)
        .and_then(|_| f.write_all(data))
        .and_then(|_| f.flush())
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn npy_headers_are_numpys() {
        // np.save of a (454, 224, 224, 3) float32 array: a 118-byte header.
        let dir = std::env::temp_dir().join("pose-eval-npy-test.npy");
        super::save_npy(&dir, "<f4", &[454, 224, 224, 3], &[]).unwrap();
        let b = std::fs::read(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);
        assert_eq!(b.len(), 128);
        assert_eq!(&b[8..10], &118u16.to_le_bytes());
        assert!(b.starts_with(b"\x93NUMPY\x01\x00v\x00{'descr': '<f4', 'fortran_order': False, 'shape': (454, 224, 224, 3), }"));
        assert_eq!(b[127], b'\n');
    }
}
