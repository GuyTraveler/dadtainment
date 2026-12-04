//! FlatBuffers primitives: a bounds-checked table reader, and a builder
//! that lays data out exactly as the `flatbuffers` Python package (25.x)
//! does, so a model read and written here comes out byte for byte as the
//! Python object API (`ModelT.InitFromObj` + `Pack`) writes it.

use std::collections::HashMap;

pub type Result<T> = std::result::Result<T, String>;

fn truncated() -> String {
    "truncated or malformed flatbuffer".into()
}

/// A table in a flatbuffer.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    buf: &'a [u8],
    pos: usize,
}

fn read<const N: usize>(buf: &[u8], at: usize) -> Result<[u8; N]> {
    buf.get(at..at + N)
        .map(|b| b.try_into().unwrap())
        .ok_or_else(truncated)
}

fn u32_at(buf: &[u8], at: usize) -> Result<u32> {
    read::<4>(buf, at).map(u32::from_le_bytes)
}

impl<'a> Table<'a> {
    /// The root table of a finished buffer.
    pub fn root(buf: &'a [u8]) -> Result<Table<'a>> {
        let pos = u32_at(buf, 0)? as usize;
        Ok(Table { buf, pos })
    }

    /// Where field `slot` is stored (None: absent, i.e. default).
    fn field(&self, slot: u16) -> Result<Option<usize>> {
        let soff = i32::from_le_bytes(read::<4>(self.buf, self.pos)?) as i64;
        let vt = usize::try_from(self.pos as i64 - soff).map_err(|_| truncated())?;
        let vt_len = u16::from_le_bytes(read::<2>(self.buf, vt)?) as usize;
        let at = 4 + 2 * slot as usize;
        if at + 2 > vt_len {
            return Ok(None);
        }
        let off = u16::from_le_bytes(read::<2>(self.buf, vt + at)?) as usize;
        Ok((off != 0).then_some(self.pos + off))
    }

    /// A scalar field's little-endian bytes (None: absent).
    pub fn scalar<const N: usize>(&self, slot: u16) -> Result<Option<[u8; N]>> {
        match self.field(slot)? {
            Some(p) => read::<N>(self.buf, p).map(Some),
            None => Ok(None),
        }
    }

    pub fn u8(&self, slot: u16, default: u8) -> Result<u8> {
        Ok(self.scalar::<1>(slot)?.map_or(default, |b| b[0]))
    }
    pub fn i8(&self, slot: u16, default: i8) -> Result<i8> {
        Ok(self.scalar::<1>(slot)?.map_or(default, |b| b[0] as i8))
    }
    pub fn bool(&self, slot: u16) -> Result<bool> {
        Ok(self.u8(slot, 0)? != 0)
    }
    pub fn i32(&self, slot: u16, default: i32) -> Result<i32> {
        Ok(self.scalar(slot)?.map_or(default, i32::from_le_bytes))
    }
    pub fn u32(&self, slot: u16, default: u32) -> Result<u32> {
        Ok(self.scalar(slot)?.map_or(default, u32::from_le_bytes))
    }
    pub fn u64(&self, slot: u16, default: u64) -> Result<u64> {
        Ok(self.scalar(slot)?.map_or(default, u64::from_le_bytes))
    }

    /// Where the object an offset field points to starts.
    fn deref(&self, slot: u16) -> Result<Option<usize>> {
        match self.field(slot)? {
            Some(p) => Ok(Some(p + u32_at(self.buf, p)? as usize)),
            None => Ok(None),
        }
    }

    /// A sub-table.
    pub fn table(&self, slot: u16) -> Result<Option<Table<'a>>> {
        Ok(self.deref(slot)?.map(|pos| Table { buf: self.buf, pos }))
    }

    /// A vector of scalars as its raw bytes (`elem` bytes per element).
    pub fn bytes(&self, slot: u16, elem: usize) -> Result<Option<&'a [u8]>> {
        let Some(v) = self.deref(slot)? else {
            return Ok(None);
        };
        let n = u32_at(self.buf, v)? as usize;
        self.buf
            .get(v + 4..v + 4 + n * elem)
            .map(Some)
            .ok_or_else(truncated)
    }

    /// A string (raw bytes, no terminator).
    pub fn string(&self, slot: u16) -> Result<Option<String>> {
        Ok(self
            .bytes(slot, 1)?
            .map(|b| String::from_utf8_lossy(b).into_owned()))
    }

    /// A vector of tables.
    pub fn tables(&self, slot: u16) -> Result<Option<Vec<Table<'a>>>> {
        let Some(v) = self.deref(slot)? else {
            return Ok(None);
        };
        let n = u32_at(self.buf, v)? as usize;
        (0..n)
            .map(|i| {
                let e = v + 4 + 4 * i;
                Ok(Table {
                    buf: self.buf,
                    pos: e + u32_at(self.buf, e)? as usize,
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// A vector of scalars, decoded.
    pub fn vec<T: Scalar>(&self, slot: u16) -> Result<Option<Vec<T>>> {
        Ok(self
            .bytes(slot, T::SIZE)?
            .map(|b| b.chunks_exact(T::SIZE).map(T::from_le).collect()))
    }
}

/// A fixed-size little-endian number in a flatbuffer.
pub trait Scalar: Copy {
    const SIZE: usize;
    fn from_le(b: &[u8]) -> Self;
    fn put_le(self, out: &mut Vec<u8>);
}

macro_rules! scalar {
    ($($t:ty),*) => {$(
        impl Scalar for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            fn from_le(b: &[u8]) -> Self {
                <$t>::from_le_bytes(b.try_into().unwrap())
            }
            fn put_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}
scalar!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

impl Scalar for bool {
    const SIZE: usize = 1;
    fn from_le(b: &[u8]) -> Self {
        b[0] != 0
    }
    fn put_le(self, out: &mut Vec<u8>) {
        out.push(self as u8);
    }
}

/// Little-endian bytes of a slice of scalars.
pub fn le_bytes<T: Scalar>(v: &[T]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * T::SIZE);
    v.iter().for_each(|x| x.put_le(&mut out));
    out
}

/// Builds a flatbuffer back to front, as the Python `flatbuffers.Builder`
/// does: the same alignment padding, vtable layout (trailing absent
/// fields trimmed) and vtable sharing.
pub struct Builder {
    /// The bytes written so far, last byte of the buffer first.
    rev: Vec<u8>,
    minalign: usize,
    vtable: Vec<u32>,
    object_end: u32,
    vtables: HashMap<Vec<u32>, u32>,
    nested: bool,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Builder {
        Builder {
            rev: Vec::new(),
            minalign: 1,
            vtable: Vec::new(),
            object_end: 0,
            vtables: HashMap::new(),
            nested: false,
        }
    }

    /// Bytes written so far: an object's offset counted from the end.
    pub fn offset(&self) -> u32 {
        self.rev.len() as u32
    }

    fn pad(&mut self, n: usize) {
        self.rev.resize(self.rev.len() + n, 0);
    }

    /// Pads so that `size` is aligned after `additional` more bytes.
    fn prep(&mut self, size: usize, additional: usize) {
        self.minalign = self.minalign.max(size);
        let align = (!(self.rev.len() + additional)).wrapping_add(1) & (size - 1);
        self.pad(align);
    }

    /// Writes bytes (in buffer order) in front of what is there.
    fn place(&mut self, b: &[u8]) {
        self.rev.extend(b.iter().rev());
    }

    fn prepend(&mut self, b: &[u8]) {
        self.prep(b.len(), 0);
        self.place(b);
    }

    fn prepend_uoffset(&mut self, off: u32) {
        self.prep(4, 0);
        assert!(off <= self.offset(), "flatbuffers: offset arithmetic error");
        let rel = self.offset() - off + 4;
        self.place(&rel.to_le_bytes());
    }

    pub fn start_object(&mut self, num_fields: usize) {
        assert!(!self.nested, "flatbuffers: nested object");
        self.vtable = vec![0; num_fields];
        self.object_end = self.offset();
        self.nested = true;
    }

    /// A scalar field, left out when it equals the default (as the Python
    /// builder's `Prepend*Slot`).
    pub fn add_scalar(&mut self, slot: u16, le: &[u8], is_default: bool) {
        if !is_default {
            self.prepend(le);
            self.vtable[slot as usize] = self.offset();
        }
    }

    /// An offset field (a string, vector or table made earlier).
    pub fn add_offset(&mut self, slot: u16, off: u32) {
        if off != 0 {
            self.prepend_uoffset(off);
            self.vtable[slot as usize] = self.offset();
        }
    }

    pub fn end_object(&mut self) -> u32 {
        assert!(self.nested, "flatbuffers: end_object without start_object");
        self.nested = false;
        // The vtable offset slot, filled in below.
        self.prep(4, 0);
        self.place(&0i32.to_le_bytes());
        let object = self.offset();
        let mut key = Vec::new();
        let mut trim = true;
        for &e in self.vtable.iter().rev() {
            if e == 0 {
                if trim {
                    continue;
                }
                key.push(0);
            } else {
                key.push(object - e);
                trim = false;
            }
        }
        let size = object - self.object_end;
        key.push(size);
        let soffset = match self.vtables.get(&key) {
            Some(&vt) => vt as i64 - object as i64,
            None => {
                let mut trailing = 0;
                let mut trim = true;
                let fields = std::mem::take(&mut self.vtable);
                for &e in fields.iter().rev() {
                    let off = if e == 0 {
                        if trim {
                            trailing += 1;
                            continue;
                        }
                        0
                    } else {
                        trim = false;
                        object - e
                    };
                    self.prepend(&(off as u16).to_le_bytes());
                }
                self.prepend(&(size as u16).to_le_bytes());
                let vbytes = (fields.len() - trailing + 2) * 2;
                self.prepend(&(vbytes as u16).to_le_bytes());
                let at = self.offset();
                self.vtables.insert(key, at);
                at as i64 - object as i64
            }
        };
        let b = (soffset as i32).to_le_bytes();
        for (i, byte) in b.iter().enumerate() {
            self.rev[object as usize - 1 - i] = *byte;
        }
        self.vtable.clear();
        object
    }

    /// A vector of scalars from its raw little-endian bytes (Python's
    /// `CreateNumpyVector`: aligned to the element size).
    pub fn create_vector(&mut self, elem: usize, data: &[u8]) -> u32 {
        assert!(!self.nested, "flatbuffers: nested vector");
        let n = data.len() / elem;
        self.prep(4, data.len());
        self.prep(elem, data.len());
        self.place(data);
        self.place(&(n as u32).to_le_bytes());
        self.offset()
    }

    pub fn create_scalars<T: Scalar>(&mut self, v: &[T]) -> u32 {
        self.create_vector(T::SIZE, &le_bytes(v))
    }

    pub fn create_string(&mut self, s: &str) -> u32 {
        assert!(!self.nested, "flatbuffers: nested string");
        let b = s.as_bytes();
        self.prep(4, b.len() + 1);
        self.place(&[0]);
        self.place(b);
        self.place(&(b.len() as u32).to_le_bytes());
        self.offset()
    }

    /// A vector of tables made earlier.
    pub fn create_offsets(&mut self, offs: &[u32]) -> u32 {
        assert!(!self.nested, "flatbuffers: nested vector");
        self.prep(4, 4 * offs.len());
        self.prep(4, 4 * offs.len());
        for &o in offs.iter().rev() {
            self.prepend_uoffset(o);
        }
        self.place(&(offs.len() as u32).to_le_bytes());
        self.offset()
    }

    /// Finishes the buffer with its root table and file identifier.
    pub fn finish(mut self, root: u32, ident: Option<&[u8; 4]>) -> Vec<u8> {
        let prep = if ident.is_some() { 8 } else { 4 };
        self.prep(self.minalign, prep);
        if let Some(id) = ident {
            self.prep(4, 4);
            self.place(id);
        }
        self.prepend_uoffset(root);
        self.rev.reverse();
        self.rev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_read_back() {
        let mut b = Builder::new();
        let s = b.create_string("hi");
        let v = b.create_scalars(&[1i32, -2, 3]);
        let mut objs = Vec::new();
        for x in [7i32, 9] {
            b.start_object(3);
            b.add_scalar(0, &x.to_le_bytes(), false);
            b.add_offset(1, s);
            b.add_offset(2, v);
            objs.push(b.end_object());
        }
        let list = b.create_offsets(&objs);
        b.start_object(1);
        b.add_offset(0, list);
        let root = b.end_object();
        let buf = b.finish(root, Some(b"TEST"));
        assert_eq!(&buf[4..8], b"TEST");
        let r = Table::root(&buf).unwrap();
        let items = r.tables(0).unwrap().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[1].i32(0, 0).unwrap(), 9);
        assert_eq!(items[0].string(1).unwrap().as_deref(), Some("hi"));
        assert_eq!(items[0].vec::<i32>(2).unwrap().unwrap(), [1, -2, 3]);
    }
}
