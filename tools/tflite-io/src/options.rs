//! Operator options (the `BuiltinOptions` and `BuiltinOptions2` unions):
//! one generic table type driven by the schema's field list
//! (`options_schema.rs`), with typed accessors by field name.

use crate::fb::{Builder, Result, Table};
use crate::options_schema::OPTIONS;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    Str,
    /// A vector of scalars of this many bytes each.
    Vec(usize),
}

impl Kind {
    fn size(self) -> usize {
        match self {
            Kind::Bool | Kind::I8 | Kind::U8 => 1,
            Kind::I16 | Kind::U16 => 2,
            Kind::I32 | Kind::U32 | Kind::F32 => 4,
            _ => 8,
        }
    }
}

pub struct FieldDef {
    pub slot: u16,
    pub kind: Kind,
    pub default: f64,
    pub name: &'static str,
}

pub struct TableDef {
    /// 1: BuiltinOptions, 2: BuiltinOptions2.
    pub union: u8,
    /// The union type code.
    pub code: u8,
    pub name: &'static str,
    pub num_fields: u16,
    pub fields: &'static [FieldDef],
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Any integer or bool field (unsigned 64-bit values as their bits).
    Int(i64),
    Float(f64),
    Str(String),
    /// A vector's raw little-endian bytes.
    Vec(Vec<u8>),
}

/// One options table: its schema and a value per field (None: absent).
#[derive(Clone, Debug)]
pub struct Options {
    pub def: &'static TableDef,
    pub values: Vec<Option<Value>>,
}

impl std::fmt::Debug for TableDef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

impl Options {
    /// Empty options of the named table (e.g. "Conv2DOptions").
    pub fn new(name: &str) -> Result<Options> {
        let def = OPTIONS
            .iter()
            .find(|d| d.name == name)
            .ok_or_else(|| format!("no options table {name}"))?;
        Ok(Options {
            def,
            values: vec![None; def.fields.len()],
        })
    }

    /// The union member with this type code (1: BuiltinOptions, 2:
    /// BuiltinOptions2).
    pub fn def_of(union: u8, code: u8) -> Result<&'static TableDef> {
        OPTIONS
            .iter()
            .find(|d| d.union == union && d.code == code)
            .ok_or_else(|| format!("unknown options type {code} (union {union})"))
    }

    pub fn read(def: &'static TableDef, t: Table) -> Result<Options> {
        let mut values = Vec::with_capacity(def.fields.len());
        for f in def.fields {
            let s = f.slot;
            values.push(match f.kind {
                Kind::Bool | Kind::U8 => t.scalar::<1>(s)?.map(|b| Value::Int(b[0] as i64)),
                Kind::I8 => t.scalar::<1>(s)?.map(|b| Value::Int(b[0] as i8 as i64)),
                Kind::I16 => t
                    .scalar(s)?
                    .map(|b| Value::Int(i16::from_le_bytes(b) as i64)),
                Kind::U16 => t
                    .scalar(s)?
                    .map(|b| Value::Int(u16::from_le_bytes(b) as i64)),
                Kind::I32 => t
                    .scalar(s)?
                    .map(|b| Value::Int(i32::from_le_bytes(b) as i64)),
                Kind::U32 => t
                    .scalar(s)?
                    .map(|b| Value::Int(u32::from_le_bytes(b) as i64)),
                Kind::I64 | Kind::U64 => t.scalar(s)?.map(|b| Value::Int(i64::from_le_bytes(b))),
                Kind::F32 => t
                    .scalar(s)?
                    .map(|b| Value::Float(f32::from_le_bytes(b) as f64)),
                Kind::F64 => t.scalar(s)?.map(|b| Value::Float(f64::from_le_bytes(b))),
                Kind::Str => t.string(s)?.map(Value::Str),
                Kind::Vec(n) => t.bytes(s, n)?.map(|b| Value::Vec(b.to_vec())),
            });
        }
        Ok(Options { def, values })
    }

    /// Writes the table as the Python object API's `Pack` does: strings and
    /// vectors first, then the fields in schema order, defaults left out.
    pub fn write(&self, b: &mut Builder) -> u32 {
        let mut offs = vec![0u32; self.values.len()];
        for (i, (f, v)) in self.def.fields.iter().zip(&self.values).enumerate() {
            offs[i] = match (f.kind, v) {
                (Kind::Str, Some(Value::Str(s))) => b.create_string(s),
                (Kind::Vec(n), Some(Value::Vec(d))) => b.create_vector(n, d),
                _ => 0,
            };
        }
        b.start_object(self.def.num_fields as usize);
        for (i, (f, v)) in self.def.fields.iter().zip(&self.values).enumerate() {
            match (f.kind, v) {
                (Kind::Str | Kind::Vec(_), _) => b.add_offset(f.slot, offs[i]),
                (k, Some(Value::Int(x))) => {
                    let le = x.to_le_bytes();
                    b.add_scalar(f.slot, &le[..k.size()], *x as f64 == f.default)
                }
                (Kind::F32, Some(Value::Float(x))) => {
                    b.add_scalar(f.slot, &(*x as f32).to_le_bytes(), *x == f.default)
                }
                (_, Some(Value::Float(x))) => {
                    b.add_scalar(f.slot, &x.to_le_bytes(), *x == f.default)
                }
                _ => {}
            }
        }
        b.end_object()
    }

    fn index(&self, name: &str) -> Option<usize> {
        self.def.fields.iter().position(|f| f.name == name)
    }

    /// An integer or bool field (its default when absent; 0 if the table
    /// has no such field).
    pub fn int(&self, name: &str) -> i64 {
        match self.index(name) {
            Some(i) => match &self.values[i] {
                Some(Value::Int(v)) => *v,
                _ => self.def.fields[i].default as i64,
            },
            None => 0,
        }
    }

    pub fn float(&self, name: &str) -> f64 {
        match self.index(name) {
            Some(i) => match &self.values[i] {
                Some(Value::Float(v)) => *v,
                _ => self.def.fields[i].default,
            },
            None => 0.0,
        }
    }

    pub fn bool(&self, name: &str) -> bool {
        self.int(name) != 0
    }

    /// An int32 vector field (None: absent).
    pub fn ints(&self, name: &str) -> Option<Vec<i32>> {
        match self.index(name).and_then(|i| self.values[i].as_ref()) {
            Some(Value::Vec(b)) => Some(
                b.chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Sets a field; an error if the table has no such field or the value
    /// does not fit its kind.
    pub fn set(&mut self, name: &str, v: Value) -> Result<&mut Self> {
        let i = self
            .index(name)
            .ok_or_else(|| format!("{} has no field {name}", self.def.name))?;
        let ok = matches!(
            (self.def.fields[i].kind, &v),
            (Kind::Str, Value::Str(_))
                | (Kind::Vec(_), Value::Vec(_))
                | (Kind::F32 | Kind::F64, Value::Float(_))
        ) || !matches!(
            self.def.fields[i].kind,
            Kind::Str | Kind::Vec(_) | Kind::F32 | Kind::F64
        ) && matches!(v, Value::Int(_));
        if !ok {
            return Err(format!("{}.{name}: wrong value kind", self.def.name));
        }
        self.values[i] = Some(v);
        Ok(self)
    }
}
