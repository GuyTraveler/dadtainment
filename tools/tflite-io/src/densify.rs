//! Unpacks a model's compressed constants for the converters and
//! quantizers downstream (the port of tools/npu/densify.py, same bytes):
//!
//! - every DEQUANTIZE (float16 weights) and DENSIFY (sparse weights)
//!   operator is evaluated once and replaced by its dense float32 result
//!   as a constant;
//! - tensors and buffers nothing uses any more (the original float16 /
//!   sparse weights) are dropped, the rest renumbered in order;
//! - a `serving_default` signature naming the subgraph's inputs and
//!   outputs replaces any signatures (ai-edge-quantizer requires one).
//!
//! Only the first subgraph is processed, as by the Python original (whose
//! metadata buffer indices are not renumbered either; the pose models
//! have no metadata).

use crate::fb::Result;
use crate::schema::{
    Buffer, DIM_DENSE, Model, SignatureDef, Sparsity, Tensor, TensorMap, tensor_type,
};
use std::collections::{BTreeSet, HashMap};

const DEQUANTIZE: i32 = 6;
const DENSIFY: i32 = 124;

/// What `densify` did.
pub struct Report {
    pub replaced: usize,
    pub remaining: usize,
}

/// IEEE half to single precision (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalize.
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// A constant or computed tensor value: element type and raw bytes.
#[derive(Clone)]
struct Data {
    ty: i8,
    bytes: Vec<u8>,
}

impl Data {
    /// numpy's astype(float32) of the value.
    fn to_f32(&self) -> Result<Vec<u8>> {
        let es = tensor_type::size(self.ty);
        let conv = |c: &[u8]| -> Result<f32> {
            Ok(match self.ty {
                tensor_type::FLOAT32 => f32::from_le_bytes(c.try_into().unwrap()),
                tensor_type::FLOAT16 => f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())),
                tensor_type::INT8 => c[0] as i8 as f32,
                tensor_type::UINT8 => c[0] as f32,
                tensor_type::INT16 => i16::from_le_bytes(c.try_into().unwrap()) as f32,
                tensor_type::INT32 => i32::from_le_bytes(c.try_into().unwrap()) as f32,
                t => return Err(format!("cannot unpack tensor type {t}")),
            })
        };
        let mut out = Vec::with_capacity(self.bytes.len() / es.max(1) * 4);
        for c in self.bytes.chunks_exact(es) {
            out.extend_from_slice(&conv(c)?.to_le_bytes());
        }
        Ok(out)
    }
}

/// TFLite's FormatConverter::SparseToDense: the dense tensor (row major,
/// zeros elsewhere) from the sparse values and their dimension metadata.
fn sparse_to_dense(shape: &[i64], sp: &Sparsity, values: &[u8], es: usize) -> Result<Vec<u8>> {
    let order: Vec<usize> = sp
        .traversal_order
        .iter()
        .flatten()
        .map(|&d| d as usize)
        .collect();
    let block_map: Vec<usize> = sp.block_map.iter().flatten().map(|&d| d as usize).collect();
    let dims = sp.dim_metadata.as_deref().unwrap_or(&[]);
    let rank = shape.len();
    if order.len() != dims.len() || order.len() < rank {
        return Err("inconsistent sparsity parameters".into());
    }
    let mut block_size = vec![0usize; block_map.len()];
    let mut block_dim = 0;
    for i in 0..rank {
        if block_dim < block_map.len() && block_map[block_dim] == i {
            let orig_dim = order[rank + block_dim];
            block_size[block_dim] = dims[orig_dim].dense_size as usize;
            block_dim += 1;
        }
    }
    let total: usize = shape.iter().product::<i64>() as usize;
    let mut dense = vec![0u8; total * es];
    struct Walk<'a> {
        shape: &'a [i64],
        order: &'a [usize],
        block_map: &'a [usize],
        block_size: &'a [usize],
        dims: &'a [crate::schema::DimensionMetadata],
        segs: Vec<Vec<i64>>,
        idxs: Vec<Vec<i64>>,
        values: &'a [u8],
        es: usize,
        src: usize,
        dense: &'a mut [u8],
    }
    impl Walk<'_> {
        fn populate(&mut self, indices: &mut [usize], level: usize, prev: usize) -> Result<()> {
            let rank = self.shape.len();
            if level == indices.len() {
                let mut orig = vec![0usize; rank];
                for i in 0..rank {
                    orig[self.order[i]] = indices[i];
                }
                for i in rank..indices.len() {
                    let b = self.order[i] - rank;
                    let d = self.block_map[b];
                    orig[d] = orig[d] * self.block_size[b] + indices[i];
                }
                let mut flat = 0usize;
                for (d, &n) in self.shape.iter().enumerate() {
                    flat = flat * n as usize + orig[d];
                }
                let es = self.es;
                let v = self
                    .values
                    .get(self.src * es..(self.src + 1) * es)
                    .ok_or("sparse tensor has too few values")?;
                self.dense
                    .get_mut(flat * es..(flat + 1) * es)
                    .ok_or("sparse index out of range")?
                    .copy_from_slice(v);
                self.src += 1;
                return Ok(());
            }
            let dm = &self.dims[level];
            if dm.format == DIM_DENSE {
                let n = dm.dense_size as usize;
                for i in 0..n {
                    indices[level] = i;
                    self.populate(indices, level + 1, prev * n + i)?;
                }
            } else if prev + 1 < self.segs[level].len() {
                let (a, b) = (self.segs[level][prev], self.segs[level][prev + 1]);
                for i in a..b {
                    let i = i as usize;
                    if i < self.idxs[level].len() {
                        indices[level] = self.idxs[level][i] as usize;
                        self.populate(indices, level + 1, i)?;
                    }
                }
            }
            Ok(())
        }
    }
    let segs = dims
        .iter()
        .map(|d| {
            d.array_segments
                .as_ref()
                .map(|v| v.values())
                .unwrap_or_default()
        })
        .collect();
    let idxs = dims
        .iter()
        .map(|d| {
            d.array_indices
                .as_ref()
                .map(|v| v.values())
                .unwrap_or_default()
        })
        .collect();
    let mut w = Walk {
        shape,
        order: &order,
        block_map: &block_map,
        block_size: &block_size,
        dims,
        segs,
        idxs,
        values,
        es,
        src: 0,
        dense: &mut dense,
    };
    let mut indices = vec![0usize; order.len()];
    w.populate(&mut indices, 0, 0)?;
    Ok(dense)
}

/// Densifies a model in place (see the module docs).
pub fn densify(model: &mut Model) -> Result<Report> {
    let codes: Vec<i32> = model
        .operator_codes
        .iter()
        .flatten()
        .map(|c| c.code())
        .collect();
    let mut buffers = model.buffers.take().unwrap_or_default();
    let sub = model
        .subgraphs
        .as_mut()
        .and_then(|s| s.first_mut())
        .ok_or("model has no subgraph")?;
    let mut tensors = sub.tensors.take().unwrap_or_default();
    let ops = sub.operators.take().unwrap_or_default();

    // The values the interpreter computes for the unpack operators.
    let mut computed: HashMap<usize, Data> = HashMap::new();
    fn value(
        computed: &HashMap<usize, Data>,
        tensors: &[Tensor],
        buffers: &[Buffer],
        t: usize,
    ) -> Result<Data> {
        if let Some(d) = computed.get(&t) {
            return Ok(d.clone());
        }
        let tensor = &tensors[t];
        let bytes = buffers
            .get(tensor.buffer as usize)
            .and_then(|b| b.data.clone())
            .filter(|d| !d.is_empty())
            .ok_or_else(|| format!("tensor {t} is not a constant"))?;
        Ok(Data {
            ty: tensor.ty,
            bytes,
        })
    }
    let mut kept = Vec::new();
    let mut replaced = 0;
    for op in ops {
        let code = codes.get(op.opcode_index as usize).copied().unwrap_or(-1);
        if code != DEQUANTIZE && code != DENSIFY {
            kept.push(op);
            continue;
        }
        let (i, o) = (op.ins()[0] as usize, op.outs()[0] as usize);
        let input = value(&computed, &tensors, &buffers, i)?;
        let out = if code == DEQUANTIZE {
            if input.ty != tensor_type::FLOAT16 {
                return Err(format!(
                    "DEQUANTIZE of tensor type {} is not supported",
                    input.ty
                ));
            }
            Data {
                ty: tensor_type::FLOAT32,
                bytes: input.to_f32()?,
            }
        } else {
            let sp = tensors[i]
                .sparsity
                .as_ref()
                .ok_or("DENSIFY input is not sparse")?;
            let es = tensor_type::size(input.ty);
            let dense = sparse_to_dense(&tensors[o].dims(), sp, &input.bytes, es)?;
            Data {
                ty: input.ty,
                bytes: dense,
            }
        };
        buffers.push(Buffer {
            data: Some(out.to_f32()?),
            ..Default::default()
        });
        let t = &mut tensors[o];
        t.buffer = (buffers.len() - 1) as u32;
        t.ty = tensor_type::FLOAT32;
        computed.insert(o, out);
        replaced += 1;
    }

    // Drop what nothing uses; keep the order of the rest.
    let ins = sub.inputs.take().unwrap_or_default();
    let outs = sub.outputs.take().unwrap_or_default();
    let mut used: BTreeSet<i32> = ins.iter().chain(&outs).copied().collect();
    for op in &kept {
        used.extend(op.ins().iter().filter(|&&i| i >= 0));
        used.extend(op.outs());
    }
    let remap: HashMap<i32, i32> = used
        .iter()
        .enumerate()
        .map(|(new, &old)| (old, new as i32))
        .collect();
    let mut new_tensors: Vec<Tensor> = Vec::with_capacity(used.len());
    for &old in &used {
        new_tensors.push(std::mem::take(&mut tensors[old as usize]));
    }
    let map = |v: &[i32]| -> Vec<i32> {
        v.iter()
            .map(|i| if *i >= 0 { remap[i] } else { *i })
            .collect()
    };
    for op in &mut kept {
        op.inputs = Some(map(op.ins()));
        op.outputs = Some(map(op.outs()));
    }
    let ins = map(&ins);
    let outs = map(&outs);
    let used_buffers: BTreeSet<u32> = new_tensors.iter().map(|t| t.buffer).chain([0]).collect();
    let bremap: HashMap<u32, u32> = used_buffers
        .iter()
        .enumerate()
        .map(|(new, &old)| (old, new as u32))
        .collect();
    let mut new_buffers = Vec::with_capacity(used_buffers.len());
    for &b in &used_buffers {
        new_buffers.push(std::mem::take(&mut buffers[b as usize]));
    }
    for t in &mut new_tensors {
        t.buffer = bremap[&t.buffer];
    }

    let tensor_map = |v: &[i32]| -> Vec<TensorMap> {
        v.iter()
            .map(|&i| TensorMap {
                name: new_tensors[i as usize].name.clone(),
                tensor_index: i as u32,
            })
            .collect()
    };
    let sig = SignatureDef {
        inputs: Some(tensor_map(&ins)),
        outputs: Some(tensor_map(&outs)),
        signature_key: Some("serving_default".into()),
        subgraph_index: 0,
    };
    let remaining = kept.len();
    sub.tensors = Some(new_tensors);
    sub.operators = Some(kept);
    sub.inputs = Some(ins);
    sub.outputs = Some(outs);
    model.buffers = Some(new_buffers);
    model.signature_defs = Some(vec![sig]);
    Ok(Report {
        replaced,
        remaining,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{DimensionMetadata, IndexVector};

    #[test]
    fn halves_convert_exactly() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn csr_rows_fill_a_dense_matrix() {
        // [[0, 1, 0], [2, 0, 3]] as dense rows, sparse columns.
        let sp = Sparsity {
            traversal_order: Some(vec![0, 1]),
            block_map: Some(vec![]),
            dim_metadata: Some(vec![
                DimensionMetadata {
                    format: DIM_DENSE,
                    dense_size: 2,
                    ..Default::default()
                },
                DimensionMetadata {
                    format: crate::schema::DIM_SPARSE_CSR,
                    dense_size: 0,
                    array_segments: Some(IndexVector::Int32(Some(vec![0, 1, 3]))),
                    array_indices: Some(IndexVector::Uint8(Some(vec![1, 0, 2]))),
                },
            ]),
        };
        let dense = sparse_to_dense(&[2, 3], &sp, &[1, 2, 3], 1).unwrap();
        assert_eq!(dense, [0, 1, 0, 2, 0, 3]);
    }
}
