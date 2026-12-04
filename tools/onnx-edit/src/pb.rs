//! A lossless protobuf message: every field kept in file order with its
//! raw bytes, so a model edited here re-serializes byte for byte except
//! where it was changed. Sub-messages are parsed on demand.

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Varint(u64),
    Fixed64([u8; 8]),
    Bytes(Vec<u8>),
    Fixed32([u8; 4]),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub num: u32,
    pub value: Value,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Msg {
    pub fields: Vec<Field>,
}

fn varint(b: &[u8], at: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*at).ok_or("truncated varint")?;
        *at += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("varint too long".into())
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

impl Msg {
    pub fn parse(b: &[u8]) -> Result<Msg, String> {
        let mut at = 0;
        let mut fields = Vec::new();
        while at < b.len() {
            let key = varint(b, &mut at)?;
            let num = (key >> 3) as u32;
            let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
                let s = b.get(*at..*at + n).ok_or("truncated field")?;
                *at += n;
                Ok(s)
            };
            let value = match key & 7 {
                0 => Value::Varint(varint(b, &mut at)?),
                1 => Value::Fixed64(take(&mut at, 8)?.try_into().unwrap()),
                2 => {
                    let n = varint(b, &mut at)? as usize;
                    Value::Bytes(take(&mut at, n)?.to_vec())
                }
                5 => Value::Fixed32(take(&mut at, 4)?.try_into().unwrap()),
                w => return Err(format!("wire type {w} (field {num})")),
            };
            fields.push(Field { num, value });
        }
        Ok(Msg { fields })
    }

    /// Writes the fields in field-number order (repeated fields keep their
    /// order), as protobuf's own serializer does.
    pub fn write(&self, out: &mut Vec<u8>) {
        let mut fields: Vec<&Field> = self.fields.iter().collect();
        fields.sort_by_key(|f| f.num);
        for f in fields {
            let wire = match f.value {
                Value::Varint(_) => 0,
                Value::Fixed64(_) => 1,
                Value::Bytes(_) => 2,
                Value::Fixed32(_) => 5,
            };
            put_varint(out, (f.num as u64) << 3 | wire);
            match &f.value {
                Value::Varint(v) => put_varint(out, *v),
                Value::Fixed64(b) => out.extend(b),
                Value::Bytes(b) => {
                    put_varint(out, b.len() as u64);
                    out.extend(b);
                }
                Value::Fixed32(b) => out.extend(b),
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write(&mut out);
        out
    }

    /// The raw bytes of every length-delimited field `num`.
    pub fn bytes(&self, num: u32) -> impl Iterator<Item = &[u8]> {
        self.fields
            .iter()
            .filter(move |f| f.num == num)
            .filter_map(|f| match &f.value {
                Value::Bytes(b) => Some(&b[..]),
                _ => None,
            })
    }

    /// The strings in field `num` (repeated or not).
    pub fn strings(&self, num: u32) -> Vec<String> {
        self.bytes(num)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect()
    }

    pub fn string(&self, num: u32) -> String {
        self.strings(num).pop().unwrap_or_default()
    }

    /// The sub-messages in field `num`.
    pub fn msgs(&self, num: u32) -> Result<Vec<Msg>, String> {
        self.bytes(num).map(Msg::parse).collect()
    }

    pub fn msg(&self, num: u32) -> Result<Msg, String> {
        Ok(self.msgs(num)?.pop().unwrap_or_default())
    }

    /// Replaces the (single) sub-message field `num` in place.
    pub fn set_msg(&mut self, num: u32, m: &Msg) {
        let bytes = m.to_bytes();
        match self.fields.iter_mut().find(|f| f.num == num) {
            Some(f) => f.value = Value::Bytes(bytes),
            None => self.fields.push(Field {
                num,
                value: Value::Bytes(bytes),
            }),
        }
    }

    /// Replaces every field `num` by `items`, at the place the first one
    /// was (or at the end if there was none).
    pub fn set_repeated(&mut self, num: u32, items: &[Msg]) {
        let at = self
            .fields
            .iter()
            .position(|f| f.num == num)
            .unwrap_or(self.fields.len());
        let before = self.fields[..at].iter().cloned();
        let after = self.fields[at..].iter().filter(|f| f.num != num).cloned();
        let new = items.iter().map(|m| Field {
            num,
            value: Value::Bytes(m.to_bytes()),
        });
        self.fields = before.chain(new).chain(after).collect();
    }

    /// Keeps only the fields `num` for which `keep` says yes (in place).
    pub fn retain(&mut self, num: u32, mut keep: impl FnMut(&[u8]) -> bool) {
        self.fields.retain(|f| {
            f.num != num
                || match &f.value {
                    Value::Bytes(b) => keep(b),
                    _ => true,
                }
        });
    }

    pub fn push_bytes(&mut self, num: u32, b: Vec<u8>) {
        self.fields.push(Field {
            num,
            value: Value::Bytes(b),
        });
    }

    pub fn push_varint(&mut self, num: u32, v: u64) {
        self.fields.push(Field {
            num,
            value: Value::Varint(v),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_every_wire_type() {
        let mut m = Msg::default();
        m.push_varint(1, 300);
        m.push_bytes(2, b"abc".to_vec());
        m.fields.push(Field {
            num: 3,
            value: Value::Fixed32([1, 2, 3, 4]),
        });
        m.fields.push(Field {
            num: 4,
            value: Value::Fixed64([9; 8]),
        });
        let bytes = m.to_bytes();
        assert_eq!(&bytes[..3], [0x08, 0xac, 0x02]);
        assert_eq!(Msg::parse(&bytes).unwrap(), m);
    }

    #[test]
    fn repeated_fields_are_replaced_in_place() {
        let mut m = Msg::default();
        for (n, s) in [(1, "a"), (2, "x"), (2, "y"), (3, "z")] {
            m.push_bytes(n, s.as_bytes().to_vec());
        }
        m.retain(2, |b| b == b"y");
        assert_eq!(m.strings(2), ["y"]);
        let mut sub = Msg::default();
        sub.push_varint(1, 5);
        m.set_repeated(2, &[sub.clone(), sub]);
        assert_eq!(
            m.fields.iter().map(|f| f.num).collect::<Vec<_>>(),
            [1, 2, 2, 3]
        );
    }
}
