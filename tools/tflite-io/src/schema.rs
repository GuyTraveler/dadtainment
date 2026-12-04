//! The model tables of TensorFlow Lite's schema.fbs (the subset the pose
//! models use: everything but external buffers and variant tensors), read
//! into plain structs and written back in the layout of the Python object
//! API. `Option` marks what the file may leave out: absent and empty
//! vectors are kept apart, so a model round-trips byte for byte.

use crate::fb::{Builder, Result, Scalar, Table};
use crate::options::Options;

pub mod tensor_type {
    pub const FLOAT32: i8 = 0;
    pub const FLOAT16: i8 = 1;
    pub const INT32: i8 = 2;
    pub const UINT8: i8 = 3;
    pub const INT64: i8 = 4;
    pub const STRING: i8 = 5;
    pub const BOOL: i8 = 6;
    pub const INT16: i8 = 7;
    pub const INT8: i8 = 9;
    pub const FLOAT64: i8 = 10;
    pub const UINT64: i8 = 12;
    pub const UINT32: i8 = 15;
    pub const UINT16: i8 = 16;

    /// Bytes per element (0: not a fixed-size type).
    pub fn size(t: i8) -> usize {
        match t {
            BOOL | UINT8 | INT8 => 1,
            FLOAT16 | INT16 | UINT16 => 2,
            FLOAT32 | INT32 | UINT32 => 4,
            INT64 | FLOAT64 | UINT64 => 8,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub version: u32,
    pub operator_codes: Option<Vec<OperatorCode>>,
    pub subgraphs: Option<Vec<SubGraph>>,
    pub description: Option<String>,
    pub buffers: Option<Vec<Buffer>>,
    pub metadata_buffer: Option<Vec<i32>>,
    pub metadata: Option<Vec<Metadata>>,
    pub signature_defs: Option<Vec<SignatureDef>>,
}

#[derive(Clone, Debug)]
pub struct OperatorCode {
    pub deprecated_builtin_code: i8,
    pub custom_code: Option<String>,
    pub version: i32,
    pub builtin_code: i32,
}

impl Default for OperatorCode {
    fn default() -> Self {
        OperatorCode {
            deprecated_builtin_code: 0,
            custom_code: None,
            version: 1,
            builtin_code: 0,
        }
    }
}

impl OperatorCode {
    /// A builtin operator's code, as the runtime reads it (the larger of
    /// the old int8 field and the newer int32 one).
    pub fn code(&self) -> i32 {
        self.builtin_code.max(self.deprecated_builtin_code as i32)
    }

    /// A builtin operator, written as current converters do (codes above
    /// 127 keep the placeholder 127 in the old field).
    pub fn builtin(code: i32, version: i32) -> OperatorCode {
        OperatorCode {
            deprecated_builtin_code: code.min(127) as i8,
            custom_code: None,
            version,
            builtin_code: code,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SubGraph {
    pub tensors: Option<Vec<Tensor>>,
    pub inputs: Option<Vec<i32>>,
    pub outputs: Option<Vec<i32>>,
    pub operators: Option<Vec<Operator>>,
    pub name: Option<String>,
    pub debug_metadata_index: i32,
}

impl Default for SubGraph {
    fn default() -> Self {
        SubGraph {
            tensors: None,
            inputs: None,
            outputs: None,
            operators: None,
            name: None,
            debug_metadata_index: -1,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Tensor {
    pub shape: Option<Vec<i32>>,
    /// A `tensor_type` value.
    pub ty: i8,
    /// Index into `Model::buffers` (0: no data).
    pub buffer: u32,
    pub name: Option<String>,
    pub quantization: Option<Quantization>,
    pub is_variable: bool,
    pub sparsity: Option<Sparsity>,
    pub shape_signature: Option<Vec<i32>>,
    pub has_rank: bool,
    pub external_buffer: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Quantization {
    pub min: Option<Vec<f32>>,
    pub max: Option<Vec<f32>>,
    pub scale: Option<Vec<f32>>,
    pub zero_point: Option<Vec<i64>>,
    /// CustomQuantization's bytes (union type 1); other detail types are
    /// not supported.
    pub custom: Option<Option<Vec<u8>>>,
    pub quantized_dimension: i32,
}

#[derive(Clone, Debug, Default)]
pub struct Sparsity {
    pub traversal_order: Option<Vec<i32>>,
    pub block_map: Option<Vec<i32>>,
    pub dim_metadata: Option<Vec<DimensionMetadata>>,
}

pub const DIM_DENSE: i8 = 0;
pub const DIM_SPARSE_CSR: i8 = 1;

#[derive(Clone, Debug, Default)]
pub struct DimensionMetadata {
    /// `DIM_DENSE` or `DIM_SPARSE_CSR`.
    pub format: i8,
    pub dense_size: i32,
    pub array_segments: Option<IndexVector>,
    pub array_indices: Option<IndexVector>,
}

/// SparseIndexVector: the values vector of an Int32Vector (type 1),
/// Uint16Vector (2) or Uint8Vector (3) table.
#[derive(Clone, Debug)]
pub enum IndexVector {
    Int32(Option<Vec<i32>>),
    Uint16(Option<Vec<u16>>),
    Uint8(Option<Vec<u8>>),
}

impl IndexVector {
    fn code(&self) -> u8 {
        match self {
            IndexVector::Int32(_) => 1,
            IndexVector::Uint16(_) => 2,
            IndexVector::Uint8(_) => 3,
        }
    }

    pub fn values(&self) -> Vec<i64> {
        match self {
            IndexVector::Int32(v) => v.iter().flatten().map(|&x| x as i64).collect(),
            IndexVector::Uint16(v) => v.iter().flatten().map(|&x| x as i64).collect(),
            IndexVector::Uint8(v) => v.iter().flatten().map(|&x| x as i64).collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Operator {
    pub opcode_index: u32,
    pub inputs: Option<Vec<i32>>,
    pub outputs: Option<Vec<i32>>,
    pub builtin_options: Option<Options>,
    pub custom_options: Option<Vec<u8>>,
    pub custom_options_format: i8,
    pub mutating_variable_inputs: Option<Vec<bool>>,
    pub intermediates: Option<Vec<i32>>,
    pub large_custom_options_offset: u64,
    pub large_custom_options_size: u64,
    pub builtin_options_2: Option<Options>,
    pub debug_metadata_index: i32,
}

impl Default for Operator {
    fn default() -> Self {
        Operator {
            opcode_index: 0,
            inputs: None,
            outputs: None,
            builtin_options: None,
            custom_options: None,
            custom_options_format: 0,
            mutating_variable_inputs: None,
            intermediates: None,
            large_custom_options_offset: 0,
            large_custom_options_size: 0,
            builtin_options_2: None,
            debug_metadata_index: -1,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Buffer {
    pub data: Option<Vec<u8>>,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Metadata {
    pub name: Option<String>,
    pub buffer: u32,
}

#[derive(Clone, Debug, Default)]
pub struct SignatureDef {
    pub inputs: Option<Vec<TensorMap>>,
    pub outputs: Option<Vec<TensorMap>>,
    pub signature_key: Option<String>,
    pub subgraph_index: u32,
}

#[derive(Clone, Debug, Default)]
pub struct TensorMap {
    pub name: Option<String>,
    pub tensor_index: u32,
}

fn list<T>(t: &Table, slot: u16, f: impl Fn(Table) -> Result<T>) -> Result<Option<Vec<T>>> {
    t.tables(slot)?
        .map(|v| v.into_iter().map(f).collect())
        .transpose()
}

fn unsupported(t: &Table, slot: u16, what: &str) -> Result<()> {
    if t.table(slot)?.is_some() {
        return Err(format!("{what} are not supported"));
    }
    Ok(())
}

impl Model {
    /// Reads a .tflite file's bytes.
    pub fn parse(buf: &[u8]) -> Result<Model> {
        if buf.len() < 8 || &buf[4..8] != b"TFL3" {
            return Err("not a TFLite model (no TFL3 identifier)".into());
        }
        let t = Table::root(buf)?;
        unsupported(&t, 8, "external buffer groups")?;
        unsupported(&t, 9, "external buffers")?;
        Ok(Model {
            version: t.u32(0, 0)?,
            operator_codes: list(&t, 1, |c| {
                Ok(OperatorCode {
                    deprecated_builtin_code: c.i8(0, 0)?,
                    custom_code: c.string(1)?,
                    version: c.i32(2, 1)?,
                    builtin_code: c.i32(3, 0)?,
                })
            })?,
            subgraphs: list(&t, 2, SubGraph::read)?,
            description: t.string(3)?,
            buffers: list(&t, 4, |b| {
                Ok(Buffer {
                    data: b.bytes(0, 1)?.map(<[u8]>::to_vec),
                    offset: b.u64(1, 0)?,
                    size: b.u64(2, 0)?,
                })
            })?,
            metadata_buffer: t.vec(5)?,
            metadata: list(&t, 6, |m| {
                Ok(Metadata {
                    name: m.string(0)?,
                    buffer: m.u32(1, 0)?,
                })
            })?,
            signature_defs: list(&t, 7, |s| {
                let maps = |slot| {
                    list(&s, slot, |m| {
                        Ok(TensorMap {
                            name: m.string(0)?,
                            tensor_index: m.u32(1, 0)?,
                        })
                    })
                };
                Ok(SignatureDef {
                    inputs: maps(0)?,
                    outputs: maps(1)?,
                    signature_key: s.string(2)?,
                    subgraph_index: s.u32(4, 0)?,
                })
            })?,
        })
    }

    pub fn load(path: &str) -> Result<Model> {
        let buf = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Model::parse(&buf).map_err(|e| format!("{path}: {e}"))
    }

    /// The flatbuffer, laid out as the Python object API writes it.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Builder::new();
        let codes = self.operator_codes.as_ref().map(|v| {
            let offs: Vec<u32> = v
                .iter()
                .map(|c| {
                    let cc = c.custom_code.as_ref().map(|s| b.create_string(s));
                    b.start_object(4);
                    b.add_scalar(
                        0,
                        &c.deprecated_builtin_code.to_le_bytes(),
                        c.deprecated_builtin_code == 0,
                    );
                    b.add_offset(1, cc.unwrap_or(0));
                    b.add_scalar(2, &c.version.to_le_bytes(), c.version == 1);
                    b.add_scalar(3, &c.builtin_code.to_le_bytes(), c.builtin_code == 0);
                    b.end_object()
                })
                .collect();
            b.create_offsets(&offs)
        });
        let subgraphs = self.subgraphs.as_ref().map(|v| {
            let offs: Vec<u32> = v.iter().map(|s| s.write(&mut b)).collect();
            b.create_offsets(&offs)
        });
        let description = self.description.as_ref().map(|s| b.create_string(s));
        let buffers = self.buffers.as_ref().map(|v| {
            let offs: Vec<u32> = v
                .iter()
                .map(|buf| {
                    let data = buf.data.as_ref().map(|d| b.create_vector(1, d));
                    b.start_object(3);
                    b.add_offset(0, data.unwrap_or(0));
                    b.add_scalar(1, &buf.offset.to_le_bytes(), buf.offset == 0);
                    b.add_scalar(2, &buf.size.to_le_bytes(), buf.size == 0);
                    b.end_object()
                })
                .collect();
            b.create_offsets(&offs)
        });
        let metadata_buffer = self.metadata_buffer.as_ref().map(|v| b.create_scalars(v));
        let metadata = self.metadata.as_ref().map(|v| {
            let offs: Vec<u32> = v
                .iter()
                .map(|m| {
                    let name = m.name.as_ref().map(|s| b.create_string(s));
                    b.start_object(2);
                    b.add_offset(0, name.unwrap_or(0));
                    b.add_scalar(1, &m.buffer.to_le_bytes(), m.buffer == 0);
                    b.end_object()
                })
                .collect();
            b.create_offsets(&offs)
        });
        let sigs = self.signature_defs.as_ref().map(|v| {
            let offs: Vec<u32> = v.iter().map(|s| s.write(&mut b)).collect();
            b.create_offsets(&offs)
        });
        b.start_object(10);
        b.add_scalar(0, &self.version.to_le_bytes(), self.version == 0);
        for (slot, off) in [
            (1, codes),
            (2, subgraphs),
            (3, description),
            (4, buffers),
            (5, metadata_buffer),
            (6, metadata),
            (7, sigs),
        ] {
            b.add_offset(slot, off.unwrap_or(0));
        }
        let root = b.end_object();
        b.finish(root, Some(b"TFL3"))
    }

    pub fn save(&self, path: &str) -> Result<()> {
        std::fs::write(path, self.to_bytes()).map_err(|e| format!("{path}: {e}"))
    }

    /// The builtin operator code of an operator.
    pub fn op_code(&self, op: &Operator) -> i32 {
        self.operator_codes
            .as_ref()
            .and_then(|c| c.get(op.opcode_index as usize))
            .map_or(-1, OperatorCode::code)
    }

    /// A buffer's bytes (empty if it has none).
    pub fn buffer_data(&self, i: u32) -> &[u8] {
        self.buffers
            .as_ref()
            .and_then(|b| b.get(i as usize))
            .and_then(|b| b.data.as_deref())
            .unwrap_or(&[])
    }
}

fn opt_vec<T: Scalar>(b: &mut Builder, v: &Option<Vec<T>>) -> u32 {
    v.as_ref().map_or(0, |v| b.create_scalars(v))
}

impl SubGraph {
    fn read(t: Table) -> Result<SubGraph> {
        Ok(SubGraph {
            tensors: list(&t, 0, Tensor::read)?,
            inputs: t.vec(1)?,
            outputs: t.vec(2)?,
            operators: list(&t, 3, Operator::read)?,
            name: t.string(4)?,
            debug_metadata_index: t.i32(5, -1)?,
        })
    }

    fn write(&self, b: &mut Builder) -> u32 {
        let tensors = self.tensors.as_ref().map(|v| {
            let offs: Vec<u32> = v.iter().map(|t| t.write(b)).collect();
            b.create_offsets(&offs)
        });
        let inputs = opt_vec(b, &self.inputs);
        let outputs = opt_vec(b, &self.outputs);
        let operators = self.operators.as_ref().map(|v| {
            let offs: Vec<u32> = v.iter().map(|o| o.write(b)).collect();
            b.create_offsets(&offs)
        });
        let name = self.name.as_ref().map_or(0, |s| b.create_string(s));
        b.start_object(6);
        b.add_offset(0, tensors.unwrap_or(0));
        b.add_offset(1, inputs);
        b.add_offset(2, outputs);
        b.add_offset(3, operators.unwrap_or(0));
        b.add_offset(4, name);
        let d = self.debug_metadata_index;
        b.add_scalar(5, &d.to_le_bytes(), d == -1);
        b.end_object()
    }
}

impl Tensor {
    fn read(t: Table) -> Result<Tensor> {
        unsupported(&t, 9, "variant tensors")?;
        Ok(Tensor {
            shape: t.vec(0)?,
            ty: t.i8(1, 0)?,
            buffer: t.u32(2, 0)?,
            name: t.string(3)?,
            quantization: t.table(4)?.map(Quantization::read).transpose()?,
            is_variable: t.bool(5)?,
            sparsity: t.table(6)?.map(Sparsity::read).transpose()?,
            shape_signature: t.vec(7)?,
            has_rank: t.bool(8)?,
            external_buffer: t.u32(10, 0)?,
        })
    }

    fn write(&self, b: &mut Builder) -> u32 {
        let shape = opt_vec(b, &self.shape);
        let name = self.name.as_ref().map_or(0, |s| b.create_string(s));
        let quant = self.quantization.as_ref().map_or(0, |q| q.write(b));
        let sparsity = self.sparsity.as_ref().map_or(0, |s| s.write(b));
        let sig = opt_vec(b, &self.shape_signature);
        b.start_object(11);
        b.add_offset(0, shape);
        b.add_scalar(1, &self.ty.to_le_bytes(), self.ty == 0);
        b.add_scalar(2, &self.buffer.to_le_bytes(), self.buffer == 0);
        b.add_offset(3, name);
        b.add_offset(4, quant);
        b.add_scalar(5, &[self.is_variable as u8], !self.is_variable);
        b.add_offset(6, sparsity);
        b.add_offset(7, sig);
        b.add_scalar(8, &[self.has_rank as u8], !self.has_rank);
        let e = self.external_buffer;
        b.add_scalar(10, &e.to_le_bytes(), e == 0);
        b.end_object()
    }

    /// The shape's dims (empty for a scalar or an unknown shape).
    pub fn dims(&self) -> Vec<i64> {
        self.shape.iter().flatten().map(|&d| d as i64).collect()
    }
}

impl Quantization {
    fn read(t: Table) -> Result<Quantization> {
        let details = t.u8(4, 0)?;
        let custom = match details {
            0 => None,
            1 => Some(
                t.table(5)?
                    .map(|c| c.bytes(0, 1).map(|v| v.map(<[u8]>::to_vec)))
                    .transpose()?
                    .flatten(),
            ),
            d => return Err(format!("quantization details type {d} is not supported")),
        };
        Ok(Quantization {
            min: t.vec(0)?,
            max: t.vec(1)?,
            scale: t.vec(2)?,
            zero_point: t.vec(3)?,
            custom,
            quantized_dimension: t.i32(6, 0)?,
        })
    }

    fn write(&self, b: &mut Builder) -> u32 {
        let min = opt_vec(b, &self.min);
        let max = opt_vec(b, &self.max);
        let scale = opt_vec(b, &self.scale);
        let zp = opt_vec(b, &self.zero_point);
        let details = self.custom.as_ref().map(|c| {
            let v = c.as_ref().map_or(0, |c| b.create_vector(1, c));
            b.start_object(1);
            b.add_offset(0, v);
            b.end_object()
        });
        b.start_object(7);
        b.add_offset(0, min);
        b.add_offset(1, max);
        b.add_offset(2, scale);
        b.add_offset(3, zp);
        b.add_scalar(4, &[1], details.is_none());
        b.add_offset(5, details.unwrap_or(0));
        let q = self.quantized_dimension;
        b.add_scalar(6, &q.to_le_bytes(), q == 0);
        b.end_object()
    }
}

impl IndexVector {
    fn read(code: u8, t: Option<Table>) -> Result<Option<IndexVector>> {
        let Some(t) = t else { return Ok(None) };
        Ok(Some(match code {
            1 => IndexVector::Int32(t.vec(0)?),
            2 => IndexVector::Uint16(t.vec(0)?),
            3 => IndexVector::Uint8(t.vec(0)?),
            _ => return Ok(None),
        }))
    }

    fn write(&self, b: &mut Builder) -> u32 {
        let v = match self {
            IndexVector::Int32(v) => opt_vec(b, v),
            IndexVector::Uint16(v) => opt_vec(b, v),
            IndexVector::Uint8(v) => opt_vec(b, v),
        };
        b.start_object(1);
        b.add_offset(0, v);
        b.end_object()
    }
}

impl Sparsity {
    fn read(t: Table) -> Result<Sparsity> {
        Ok(Sparsity {
            traversal_order: t.vec(0)?,
            block_map: t.vec(1)?,
            dim_metadata: list(&t, 2, |d| {
                Ok(DimensionMetadata {
                    format: d.i8(0, 0)?,
                    dense_size: d.i32(1, 0)?,
                    array_segments: IndexVector::read(d.u8(2, 0)?, d.table(3)?)?,
                    array_indices: IndexVector::read(d.u8(4, 0)?, d.table(5)?)?,
                })
            })?,
        })
    }

    fn write(&self, b: &mut Builder) -> u32 {
        let order = opt_vec(b, &self.traversal_order);
        let map = opt_vec(b, &self.block_map);
        let dims = self.dim_metadata.as_ref().map(|v| {
            let offs: Vec<u32> = v
                .iter()
                .map(|d| {
                    let seg = d.array_segments.as_ref().map_or(0, |s| s.write(b));
                    let idx = d.array_indices.as_ref().map_or(0, |s| s.write(b));
                    let segc = d.array_segments.as_ref().map_or(0, IndexVector::code);
                    let idxc = d.array_indices.as_ref().map_or(0, IndexVector::code);
                    b.start_object(6);
                    b.add_scalar(0, &d.format.to_le_bytes(), d.format == 0);
                    b.add_scalar(1, &d.dense_size.to_le_bytes(), d.dense_size == 0);
                    b.add_scalar(2, &[segc], segc == 0);
                    b.add_offset(3, seg);
                    b.add_scalar(4, &[idxc], idxc == 0);
                    b.add_offset(5, idx);
                    b.end_object()
                })
                .collect();
            b.create_offsets(&offs)
        });
        b.start_object(3);
        b.add_offset(0, order);
        b.add_offset(1, map);
        b.add_offset(2, dims.unwrap_or(0));
        b.end_object()
    }
}

impl Operator {
    fn read(t: Table) -> Result<Operator> {
        let options = |ty_slot: u16, slot: u16, union: u8| -> Result<Option<Options>> {
            let code = t.u8(ty_slot, 0)?;
            if code == 0 {
                return Ok(None);
            }
            let def = Options::def_of(union, code)?;
            t.table(slot)?.map(|o| Options::read(def, o)).transpose()
        };
        Ok(Operator {
            opcode_index: t.u32(0, 0)?,
            inputs: t.vec(1)?,
            outputs: t.vec(2)?,
            builtin_options: options(3, 4, 1)?,
            custom_options: t.bytes(5, 1)?.map(<[u8]>::to_vec),
            custom_options_format: t.i8(6, 0)?,
            mutating_variable_inputs: t.vec(7)?,
            intermediates: t.vec(8)?,
            large_custom_options_offset: t.u64(9, 0)?,
            large_custom_options_size: t.u64(10, 0)?,
            builtin_options_2: options(11, 12, 2)?,
            debug_metadata_index: t.i32(13, -1)?,
        })
    }

    fn write(&self, b: &mut Builder) -> u32 {
        let inputs = opt_vec(b, &self.inputs);
        let outputs = opt_vec(b, &self.outputs);
        let opts = self.builtin_options.as_ref().map_or(0, |o| o.write(b));
        let custom = self
            .custom_options
            .as_ref()
            .map_or(0, |c| b.create_vector(1, c));
        let mutating = opt_vec(b, &self.mutating_variable_inputs);
        let inter = opt_vec(b, &self.intermediates);
        let opts2 = self.builtin_options_2.as_ref().map_or(0, |o| o.write(b));
        let code = |o: &Option<Options>| o.as_ref().map_or(0, |o| o.def.code);
        b.start_object(14);
        b.add_scalar(0, &self.opcode_index.to_le_bytes(), self.opcode_index == 0);
        b.add_offset(1, inputs);
        b.add_offset(2, outputs);
        let c1 = code(&self.builtin_options);
        b.add_scalar(3, &[c1], c1 == 0);
        b.add_offset(4, opts);
        b.add_offset(5, custom);
        let f = self.custom_options_format;
        b.add_scalar(6, &f.to_le_bytes(), f == 0);
        b.add_offset(7, mutating);
        b.add_offset(8, inter);
        let (lo, ls) = (
            self.large_custom_options_offset,
            self.large_custom_options_size,
        );
        b.add_scalar(9, &lo.to_le_bytes(), lo == 0);
        b.add_scalar(10, &ls.to_le_bytes(), ls == 0);
        let c2 = code(&self.builtin_options_2);
        b.add_scalar(11, &[c2], c2 == 0);
        b.add_offset(12, opts2);
        let d = self.debug_metadata_index;
        b.add_scalar(13, &d.to_le_bytes(), d == -1);
        b.end_object()
    }

    /// Input tensor indices (-1: an omitted optional input).
    pub fn ins(&self) -> &[i32] {
        self.inputs.as_deref().unwrap_or(&[])
    }

    pub fn outs(&self) -> &[i32] {
        self.outputs.as_deref().unwrap_or(&[])
    }
}

impl SignatureDef {
    fn write(&self, b: &mut Builder) -> u32 {
        let mut maps = |v: &Option<Vec<TensorMap>>| {
            v.as_ref().map(|v| {
                let offs: Vec<u32> = v
                    .iter()
                    .map(|m| {
                        let name = m.name.as_ref().map_or(0, |s| b.create_string(s));
                        b.start_object(2);
                        b.add_offset(0, name);
                        b.add_scalar(1, &m.tensor_index.to_le_bytes(), m.tensor_index == 0);
                        b.end_object()
                    })
                    .collect();
                b.create_offsets(&offs)
            })
        };
        let inputs = maps(&self.inputs);
        let outputs = maps(&self.outputs);
        let key = self
            .signature_key
            .as_ref()
            .map_or(0, |s| b.create_string(s));
        b.start_object(5);
        b.add_offset(0, inputs.unwrap_or(0));
        b.add_offset(1, outputs.unwrap_or(0));
        b.add_offset(2, key);
        let s = self.subgraph_index;
        b.add_scalar(4, &s.to_le_bytes(), s == 0);
        b.end_object()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Value;

    #[test]
    fn a_model_built_here_reads_back() {
        let mut opts = Options::new("Conv2DOptions").unwrap();
        opts.set("stride_w", Value::Int(2))
            .unwrap()
            .set("stride_h", Value::Int(2))
            .unwrap()
            .set("padding", Value::Int(1))
            .unwrap();
        let weights: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let m = Model {
            version: 3,
            operator_codes: Some(vec![OperatorCode::builtin(3, 1)]),
            subgraphs: Some(vec![SubGraph {
                tensors: Some(vec![
                    Tensor {
                        shape: Some(vec![1, 4, 4, 1]),
                        name: Some("x".into()),
                        ..Default::default()
                    },
                    Tensor {
                        shape: Some(vec![2, 1, 1, 1]),
                        buffer: 1,
                        name: Some("w".into()),
                        ..Default::default()
                    },
                    Tensor {
                        shape: Some(vec![1, 2, 2, 2]),
                        name: Some("y".into()),
                        quantization: Some(Quantization {
                            scale: Some(vec![0.5]),
                            zero_point: Some(vec![3]),
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                ]),
                inputs: Some(vec![0]),
                outputs: Some(vec![2]),
                operators: Some(vec![Operator {
                    inputs: Some(vec![0, 1, -1]),
                    outputs: Some(vec![2]),
                    builtin_options: Some(opts),
                    ..Default::default()
                }]),
                name: Some("main".into()),
                ..Default::default()
            }]),
            buffers: Some(vec![
                Buffer::default(),
                Buffer {
                    data: Some(weights.clone()),
                    ..Default::default()
                },
            ]),
            ..Default::default()
        };
        let bytes = m.to_bytes();
        let r = Model::parse(&bytes).unwrap();
        assert_eq!(r.to_bytes(), bytes);
        let sub = &r.subgraphs.as_ref().unwrap()[0];
        let op = &sub.operators.as_ref().unwrap()[0];
        assert_eq!(r.op_code(op), 3);
        assert_eq!(op.ins(), [0, 1, -1]);
        let o = op.builtin_options.as_ref().unwrap();
        assert_eq!(
            (
                o.int("stride_w"),
                o.int("padding"),
                o.int("dilation_w_factor")
            ),
            (2, 1, 1)
        );
        let t = &sub.tensors.as_ref().unwrap()[2];
        assert_eq!(t.quantization.as_ref().unwrap().zero_point, Some(vec![3]));
        assert_eq!(r.buffer_data(1), &weights[..]);
        assert_eq!(sub.name.as_deref(), Some("main"));
    }
}
