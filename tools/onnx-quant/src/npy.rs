//! A float32 .npy array read one row (calibration sample) at a time, so
//! a large calibration array is never in memory as a whole.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

pub struct Npy {
    file: File,
    data_start: u64,
    /// The shape, the first dimension being the number of samples.
    pub shape: Vec<usize>,
}

impl Npy {
    pub fn open(path: &str) -> Result<Npy, String> {
        let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut pre = [0u8; 10];
        file.read_exact(&mut pre)
            .map_err(|e| format!("{path}: {e}"))?;
        if &pre[..6] != b"\x93NUMPY" {
            return Err(format!("{path}: not a .npy file"));
        }
        let (len, start) = if pre[6] == 1 {
            (u16::from_le_bytes([pre[8], pre[9]]) as usize, 10u64)
        } else {
            let mut more = [0u8; 2];
            file.read_exact(&mut more)
                .map_err(|e| format!("{path}: {e}"))?;
            (
                u32::from_le_bytes([pre[8], pre[9], more[0], more[1]]) as usize,
                12u64,
            )
        };
        let mut header = vec![0u8; len];
        file.read_exact(&mut header)
            .map_err(|e| format!("{path}: {e}"))?;
        let header = String::from_utf8_lossy(&header).into_owned();
        let field = |key: &str| -> Option<String> {
            let at = header.find(&format!("'{key}':"))? + key.len() + 3;
            Some(header[at..].trim_start().to_string())
        };
        let descr = field("descr").ok_or(format!("{path}: no descr"))?;
        if !descr.starts_with("'<f4'") {
            return Err(format!(
                "{path}: only little-endian float32 arrays are read"
            ));
        }
        if field("fortran_order").is_some_and(|f| f.starts_with("True")) {
            return Err(format!("{path}: Fortran-order arrays are not read"));
        }
        let shape = field("shape").ok_or(format!("{path}: no shape"))?;
        let inner = &shape[1..shape.find(')').ok_or(format!("{path}: bad shape"))?];
        let shape = inner
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().map_err(|e| format!("{path}: {s}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        if shape.is_empty() {
            return Err(format!("{path}: a 0-d array has no samples"));
        }
        Ok(Npy {
            file,
            data_start: start + len as u64,
            shape,
        })
    }

    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    /// Values per row.
    pub fn row_len(&self) -> usize {
        self.shape[1..].iter().product()
    }

    /// Row `i` as float32 values.
    pub fn row(&mut self, i: usize, out: &mut Vec<f32>) -> Result<(), String> {
        let n = self.row_len();
        let mut bytes = vec![0u8; n * 4];
        self.file
            .seek(SeekFrom::Start(self.data_start + (i * n * 4) as u64))
            .and_then(|_| self.file.read_exact(&mut bytes))
            .map_err(|e| format!("row {i}: {e}"))?;
        out.clear();
        out.extend(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())),
        );
        Ok(())
    }
}
