//! A minimal zip writer (and a reader of its central directory, for
//! `--list`). Entries are deflated (level 6) or stored; the headers use the
//! same versions, flags and attributes the packer always wrote. Every entry
//! gets one fixed timestamp (1980-01-01 00:00) so that packing the same
//! files twice gives the same bytes.

pub const STORED: u16 = 0;
pub const DEFLATED: u16 = 8;

/// Unix mode bits in the high half (a regular file, rw for all, as packs
/// made on Windows always carried).
pub const FILE_ATTR: u32 = 0o100666 << 16;
pub const WRITTEN_ATTR: u32 = 0o600 << 16;

const DOS_TIME: u16 = 0;
const DOS_DATE: u16 = 1 << 5 | 1; // 1980-01-01
const VERSION: u8 = 20;

struct Central {
    name: Vec<u8>,
    flags: u16,
    method: u16,
    crc: u32,
    csize: u32,
    size: u32,
    attr: u32,
    offset: u32,
}

#[derive(Default)]
pub struct ZipWriter {
    out: Vec<u8>,
    entries: Vec<Central>,
}

fn u16le(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn u32le(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

impl ZipWriter {
    pub fn add(&mut self, name: &str, data: &[u8], method: u16, attr: u32) -> Result<(), String> {
        let packed;
        let body = match method {
            DEFLATED => {
                packed = miniz_oxide::deflate::compress_to_vec(data, 6);
                &packed[..]
            }
            _ => data,
        };
        let size = u32::try_from(data.len()).map_err(|_| format!("{name}: over 4 GB"))?;
        let entry = Central {
            name: name.as_bytes().to_vec(),
            flags: if name.is_ascii() { 0 } else { 0x800 },
            method,
            crc: crc32(data),
            csize: body.len() as u32,
            size,
            attr,
            offset: u32::try_from(self.out.len()).map_err(|_| "package over 4 GB")?,
        };
        let o = &mut self.out;
        o.extend_from_slice(b"PK\x03\x04");
        o.extend_from_slice(&[VERSION, 0]);
        u16le(o, entry.flags);
        u16le(o, method);
        u16le(o, DOS_TIME);
        u16le(o, DOS_DATE);
        u32le(o, entry.crc);
        u32le(o, entry.csize);
        u32le(o, entry.size);
        u16le(o, entry.name.len() as u16);
        u16le(o, 0);
        o.extend_from_slice(&entry.name);
        o.extend_from_slice(body);
        self.entries.push(entry);
        Ok(())
    }

    pub fn finish(mut self) -> Vec<u8> {
        let start = self.out.len() as u32;
        let o = &mut self.out;
        for e in &self.entries {
            o.extend_from_slice(b"PK\x01\x02");
            // made by: version 2.0, MS-DOS host; needed: 2.0
            o.extend_from_slice(&[VERSION, 0, VERSION, 0]);
            u16le(o, e.flags);
            u16le(o, e.method);
            u16le(o, DOS_TIME);
            u16le(o, DOS_DATE);
            u32le(o, e.crc);
            u32le(o, e.csize);
            u32le(o, e.size);
            u16le(o, e.name.len() as u16);
            u16le(o, 0); // extra
            u16le(o, 0); // comment
            u16le(o, 0); // disk
            u16le(o, 0); // internal attributes
            u32le(o, e.attr);
            u32le(o, e.offset);
            o.extend_from_slice(&e.name);
        }
        let size = o.len() as u32 - start;
        o.extend_from_slice(b"PK\x05\x06");
        u16le(o, 0);
        u16le(o, 0);
        u16le(o, self.entries.len() as u16);
        u16le(o, self.entries.len() as u16);
        u32le(o, size);
        u32le(o, start);
        u16le(o, 0);
        self.out
    }
}

pub fn crc32(data: &[u8]) -> u32 {
    const fn table() -> [u32; 256] {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    }
    static TABLE: [u32; 256] = table();
    !data.iter().fold(!0u32, |c, &b| {
        TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8)
    })
}

/// One central-directory record, as `--list` prints it.
pub struct Listed {
    pub name: String,
    pub method: u16,
    pub crc: u32,
    pub csize: u32,
    pub size: u32,
    pub time: u16,
    pub date: u16,
    pub attr: u32,
    pub made_by: u16,
    pub needed: u16,
    pub flags: u16,
    pub data: Vec<u8>,
}

/// Reads every entry through the central directory and unpacks its data.
pub fn read(bytes: &[u8]) -> Result<Vec<Listed>, String> {
    let rd16 = |at: usize| -> Result<u16, String> {
        Ok(u16::from_le_bytes(
            bytes
                .get(at..at + 2)
                .ok_or("truncated zip")?
                .try_into()
                .unwrap(),
        ))
    };
    let rd32 = |at: usize| -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            bytes
                .get(at..at + 4)
                .ok_or("truncated zip")?
                .try_into()
                .unwrap(),
        ))
    };
    let end = (0..bytes.len().saturating_sub(21))
        .rev()
        .find(|&i| bytes[i..].starts_with(b"PK\x05\x06"))
        .ok_or("no end of central directory")?;
    let count = rd16(end + 10)? as usize;
    let mut at = rd32(end + 16)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if !bytes[at..].starts_with(b"PK\x01\x02") {
            return Err("bad central directory".into());
        }
        let (nlen, xlen, clen) = (
            rd16(at + 28)? as usize,
            rd16(at + 30)? as usize,
            rd16(at + 32)? as usize,
        );
        let name =
            String::from_utf8_lossy(bytes.get(at + 46..at + 46 + nlen).ok_or("truncated zip")?)
                .into_owned();
        let (method, csize, size) = (rd16(at + 10)?, rd32(at + 20)?, rd32(at + 24)?);
        let local = rd32(at + 42)? as usize;
        let body_at = local + 30 + rd16(local + 26)? as usize + rd16(local + 28)? as usize;
        let body = bytes
            .get(body_at..body_at + csize as usize)
            .ok_or("truncated entry")?;
        let data = match method {
            STORED => body.to_vec(),
            DEFLATED => miniz_oxide::inflate::decompress_to_vec(body)
                .map_err(|e| format!("{name}: {e:?}"))?,
            m => return Err(format!("{name}: compression method {m}")),
        };
        out.push(Listed {
            name,
            method,
            crc: rd32(at + 16)?,
            csize,
            size,
            time: rd16(at + 12)?,
            date: rd16(at + 14)?,
            attr: rd32(at + 38)?,
            made_by: rd16(at + 4)?,
            needed: rd16(at + 6)?,
            flags: rd16(at + 8)?,
            data,
        });
        at += 46 + nlen + xlen + clen;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn written_entries_read_back() {
        let mut z = ZipWriter::default();
        let text = b"hello hello hello hello".repeat(50);
        z.add("manifest.json", &text, DEFLATED, WRITTEN_ATTR)
            .unwrap();
        z.add("dir/caf\u{e9}.png", b"\x89PNG", STORED, FILE_ATTR)
            .unwrap();
        let bytes = z.finish();
        let listed = read(&bytes).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].data, text);
        assert!(listed[0].csize < listed[0].size);
        assert_eq!(listed[0].crc, crc32(&text));
        assert_eq!(listed[1].name, "dir/caf\u{e9}.png");
        assert_eq!(listed[1].flags, 0x800);
        assert_eq!(listed[1].data, b"\x89PNG");
    }
}
