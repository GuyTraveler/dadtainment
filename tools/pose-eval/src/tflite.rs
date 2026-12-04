//! Just enough of a LiteRT (.tflite) flatbuffer reader for a model's
//! output tensors: shape, element type and name, in the interpreter's
//! output order (the first subgraph's outputs).

pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    /// TensorType: 0 float32, 1 float16, 3 uint8, 7 int16, 9 int8, ...
    pub ty: u8,
}

struct Fb<'a>(&'a [u8]);

impl Fb<'_> {
    fn u32(&self, at: usize) -> Result<u32, String> {
        self.0
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .ok_or_else(|| "truncated flatbuffer".into())
    }

    fn u16(&self, at: usize) -> Result<u16, String> {
        self.0
            .get(at..at + 2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .ok_or_else(|| "truncated flatbuffer".into())
    }

    /// Position of field `i` of the table at `t` (None: absent).
    fn field(&self, t: usize, i: usize) -> Result<Option<usize>, String> {
        let vt = (t as i64 - self.u32(t)? as i32 as i64) as usize;
        let vt_len = self.u16(vt)? as usize;
        if 4 + 2 * i >= vt_len {
            return Ok(None);
        }
        let off = self.u16(vt + 4 + 2 * i)? as usize;
        Ok((off != 0).then_some(t + off))
    }

    /// The table, vector or string an offset field points to.
    fn deref(&self, t: usize, i: usize) -> Result<Option<usize>, String> {
        Ok(match self.field(t, i)? {
            Some(p) => Some(p + self.u32(p)? as usize),
            None => None,
        })
    }

    /// A vector's (length, first element position).
    fn vector(&self, t: usize, i: usize) -> Result<(usize, usize), String> {
        Ok(match self.deref(t, i)? {
            Some(v) => (self.u32(v)? as usize, v + 4),
            None => (0, 0),
        })
    }

    fn table_at(&self, elem: usize) -> Result<usize, String> {
        Ok(elem + self.u32(elem)? as usize)
    }
}

/// The model's output tensors.
pub fn outputs(path: &str) -> Result<Vec<Tensor>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let fb = Fb(&bytes);
    let model = fb.u32(0)? as usize;
    let (n_sub, subs) = fb.vector(model, 2)?;
    if n_sub == 0 {
        return Err(format!("{path}: no subgraph"));
    }
    let sg = fb.table_at(subs)?;
    let (n_t, tensors) = fb.vector(sg, 0)?;
    let (n_out, outs) = fb.vector(sg, 2)?;
    let mut result = Vec::new();
    for k in 0..n_out {
        let ti = fb.u32(outs + 4 * k)? as usize;
        if ti >= n_t {
            return Err(format!("{path}: bad output tensor index"));
        }
        let t = fb.table_at(tensors + 4 * ti)?;
        let (n_dims, dims) = fb.vector(t, 0)?;
        let shape = (0..n_dims)
            .map(|d| fb.u32(dims + 4 * d).map(|v| v as usize))
            .collect::<Result<_, _>>()?;
        let ty = match fb.field(t, 1)? {
            Some(p) => *bytes.get(p).ok_or("truncated flatbuffer")?,
            None => 0,
        };
        let name = match fb.deref(t, 3)? {
            Some(s) => {
                let n = fb.u32(s)? as usize;
                String::from_utf8_lossy(bytes.get(s + 4..s + 4 + n).ok_or("truncated flatbuffer")?)
                    .into_owned()
            }
            None => String::new(),
        };
        result.push(Tensor { name, shape, ty });
    }
    Ok(result)
}
