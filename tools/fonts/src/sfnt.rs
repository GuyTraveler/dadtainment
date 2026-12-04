//! Rewrites a TrueType font with new glyph outlines: glyf, loca (long),
//! hmtx (left side bearings), head (bounding box, checksum), hhea and maxp
//! (recalculated), name (renamed); the hinting tables are dropped and every
//! other table is copied as it is.

const DROP: [&[u8; 4]; 7] = [
    b"fpgm", b"prep", b"cvt ", b"hdmx", b"LTSH", b"VDMX", b"gasp",
];

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_be_bytes());
}

fn checksum(b: &[u8]) -> u32 {
    b.chunks(4).fold(0u32, |s, c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        s.wrapping_add(u32::from_be_bytes(w))
    })
}

/// The tables of a font, in directory order.
fn tables(font: &[u8]) -> Result<Vec<([u8; 4], Vec<u8>)>, String> {
    let n = u16_at(font, 4) as usize;
    (0..n)
        .map(|i| {
            let r = 12 + i * 16;
            let tag: [u8; 4] = font[r..r + 4].try_into().unwrap();
            let (off, len) = (u32_at(font, r + 8) as usize, u32_at(font, r + 12) as usize);
            let data = font
                .get(off..off + len)
                .ok_or("table outside the file")?
                .to_vec();
            Ok((tag, data))
        })
        .collect()
}

struct Bounds {
    x_min: i16,
    y_min: i16,
    x_max: i16,
    y_max: i16,
}

fn bounds(contours: &[Vec<[i32; 2]>]) -> Bounds {
    let pts = contours.iter().flatten();
    let f = |sel: fn(&[i32; 2]) -> i32, max: bool| {
        let it = pts.clone().map(sel);
        (if max { it.max() } else { it.min() }).unwrap_or(0) as i16
    };
    Bounds {
        x_min: f(|p| p[0], false),
        y_min: f(|p| p[1], false),
        x_max: f(|p| p[0], true),
        y_max: f(|p| p[1], true),
    }
}

/// A simple glyph: all points on the curve.
fn simple_glyph(contours: &[Vec<[i32; 2]>], b: &Bounds) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((contours.len() as i16).to_be_bytes());
    for v in [b.x_min, b.y_min, b.x_max, b.y_max] {
        out.extend(v.to_be_bytes());
    }
    let mut end = 0u16;
    for c in contours {
        end += c.len() as u16;
        out.extend((end - 1).to_be_bytes());
    }
    out.extend(0u16.to_be_bytes()); // no instructions
    let pts: Vec<[i32; 2]> = contours.iter().flatten().copied().collect();
    let mut deltas = Vec::with_capacity(pts.len());
    let mut prev = [0, 0];
    for p in &pts {
        deltas.push([p[0] - prev[0], p[1] - prev[1]]);
        prev = *p;
    }
    // Flags: on curve; short x/y (1 byte, sign in the "same" bit); or same.
    let flag = |d: i32, short: u8, same: u8| -> u8 {
        if d == 0 {
            same
        } else if d.abs() < 256 {
            short | if d > 0 { same } else { 0 }
        } else {
            0
        }
    };
    for d in &deltas {
        out.push(1 | flag(d[0], 0x02, 0x10) | flag(d[1], 0x04, 0x20));
    }
    for axis in 0..2 {
        for d in &deltas {
            let v = d[axis];
            if v == 0 {
                continue;
            }
            if v.abs() < 256 {
                out.push(v.unsigned_abs() as u8);
            } else {
                out.extend((v as i16).to_be_bytes());
            }
        }
    }
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

fn name_table(old: &[u8], names: &[(u16, String)]) -> Vec<u8> {
    let count = u16_at(old, 2) as usize;
    let storage = u16_at(old, 4) as usize;
    let mut records: Vec<([u16; 4], Vec<u8>)> = (0..count)
        .map(|i| {
            let r = 6 + i * 12;
            let ids = [
                u16_at(old, r),
                u16_at(old, r + 2),
                u16_at(old, r + 4),
                u16_at(old, r + 6),
            ];
            let (len, off) = (u16_at(old, r + 8) as usize, u16_at(old, r + 10) as usize);
            (ids, old[storage + off..storage + off + len].to_vec())
        })
        .collect();
    for (ids, data) in &mut records {
        if let Some((_, s)) = names.iter().find(|(id, _)| *id == ids[3]) {
            *data = match ids[0] {
                0 | 3 => s.encode_utf16().flat_map(|u| u.to_be_bytes()).collect(),
                _ => s.bytes().collect(),
            };
        }
    }
    let mut out = Vec::new();
    out.extend(0u16.to_be_bytes());
    out.extend((records.len() as u16).to_be_bytes());
    out.extend((6 + records.len() as u16 * 12).to_be_bytes());
    let mut pool: Vec<u8> = Vec::new();
    for (ids, data) in &records {
        ids.iter().for_each(|v| out.extend(v.to_be_bytes()));
        let off = match pool.windows(data.len().max(1)).position(|w| w == &data[..]) {
            Some(o) if !data.is_empty() => o,
            _ => {
                pool.extend(data);
                pool.len() - data.len()
            }
        };
        out.extend((data.len() as u16).to_be_bytes());
        out.extend((off as u16).to_be_bytes());
    }
    out.extend(pool);
    out
}

/// The font with `glyphs[i]` (Some: new contours; None: kept as it was,
/// i.e. empty) and the given names.
pub fn rebuild(
    font: &[u8],
    glyphs: &[Option<Vec<Vec<[i32; 2]>>>],
    names: &[(u16, String)],
) -> Result<Vec<u8>, String> {
    let mut tabs = tables(font)?;
    tabs.retain(|(t, _)| !DROP.contains(&t));
    let get = |tabs: &[([u8; 4], Vec<u8>)], tag: &[u8; 4]| {
        tabs.iter()
            .position(|(t, _)| t == tag)
            .ok_or(format!("no {} table", String::from_utf8_lossy(tag)))
    };
    let head_i = get(&tabs, b"head")?;
    let n_glyphs = u16_at(&tabs[get(&tabs, b"maxp")?].1, 4) as usize;
    let long_loca = u16_at(&tabs[head_i].1, 50) == 1;
    let (old_loca, old_glyf) = (&tabs[get(&tabs, b"loca")?].1, &tabs[get(&tabs, b"glyf")?].1);
    let loca_at = |i: usize| {
        if long_loca {
            u32_at(old_loca, i * 4) as usize
        } else {
            u16_at(old_loca, i * 2) as usize * 2
        }
    };

    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    let mut bboxes: Vec<Option<Bounds>> = Vec::new();
    let (mut max_points, mut max_contours) = (0, 0);
    for (i, g) in glyphs.iter().enumerate().take(n_glyphs) {
        loca.extend((glyf.len() as u32).to_be_bytes());
        match g {
            Some(c) if !c.is_empty() => {
                let b = bounds(c);
                glyf.extend(simple_glyph(c, &b));
                max_points = max_points.max(c.iter().map(Vec::len).sum::<usize>());
                max_contours = max_contours.max(c.len());
                bboxes.push(Some(b));
            }
            Some(_) => bboxes.push(None),
            None => {
                let raw = &old_glyf[loca_at(i)..loca_at(i + 1)];
                if !raw.is_empty() {
                    return Err(format!("glyph {i} has an outline that was not converted"));
                }
                bboxes.push(None);
            }
        }
    }
    loca.extend((glyf.len() as u32).to_be_bytes());

    // hmtx: new left side bearings; hhea extremes.
    let hhea_i = get(&tabs, b"hhea")?;
    let n_hm = u16_at(&tabs[hhea_i].1, 34) as usize;
    let hmtx_i = get(&tabs, b"hmtx")?;
    let mut hmtx = tabs[hmtx_i].1.clone();
    let (mut min_lsb, mut min_rsb, mut max_extent, mut max_adv) =
        (i32::MAX, i32::MAX, i32::MIN, 0u16);
    for (i, b) in bboxes.iter().enumerate() {
        let adv = u16_at(&hmtx, 4 * i.min(n_hm - 1));
        max_adv = max_adv.max(adv);
        let at = if i < n_hm {
            4 * i + 2
        } else {
            4 * n_hm + 2 * (i - n_hm)
        };
        if let Some(b) = b {
            put16(&mut hmtx, at, b.x_min as u16);
            let (lsb, w) = (b.x_min as i32, b.x_max as i32 - b.x_min as i32);
            min_lsb = min_lsb.min(lsb);
            min_rsb = min_rsb.min(adv as i32 - lsb - w);
            max_extent = max_extent.max(lsb + w);
        }
    }
    tabs[hmtx_i].1 = hmtx;
    let hhea = &mut tabs[hhea_i].1;
    put16(hhea, 10, max_adv);
    put16(hhea, 12, min_lsb as i16 as u16);
    put16(hhea, 14, min_rsb as i16 as u16);
    put16(hhea, 16, max_extent as i16 as u16);

    let maxp_i = get(&tabs, b"maxp")?;
    let maxp = &mut tabs[maxp_i].1;
    if maxp.len() >= 32 {
        put16(maxp, 6, max_points as u16);
        put16(maxp, 8, max_contours as u16);
        for at in [10, 12, 28, 30] {
            put16(maxp, at, 0); // no composite glyphs any more
        }
    }

    let all = bboxes.iter().flatten();
    let head = &mut tabs[head_i].1;
    let ext = |f: fn(&Bounds) -> i16, max: bool| {
        let it = all.clone().map(f);
        (if max { it.max() } else { it.min() }).unwrap_or(0) as u16
    };
    put16(head, 36, ext(|b| b.x_min, false));
    put16(head, 38, ext(|b| b.y_min, false));
    put16(head, 40, ext(|b| b.x_max, true));
    put16(head, 42, ext(|b| b.y_max, true));
    put16(head, 50, 1);
    head[8..12].copy_from_slice(&[0; 4]);

    let name_i = get(&tabs, b"name")?;
    tabs[name_i].1 = name_table(&tabs[name_i].1, names);
    let glyf_i = get(&tabs, b"glyf")?;
    tabs[glyf_i].1 = glyf;
    let loca_i = get(&tabs, b"loca")?;
    tabs[loca_i].1 = loca;

    tabs.sort_by(|a, b| a.0.cmp(&b.0));
    let n = tabs.len() as u16;
    let mut out = Vec::new();
    out.extend(0x0001_0000u32.to_be_bytes());
    out.extend(n.to_be_bytes());
    let pow = 1u16 << (15 - n.leading_zeros());
    out.extend((pow * 16).to_be_bytes());
    out.extend((pow.trailing_zeros() as u16).to_be_bytes());
    out.extend((n * 16 - pow * 16).to_be_bytes());
    let mut offset = 12 + 16 * tabs.len();
    let mut body = Vec::new();
    for (tag, data) in &tabs {
        out.extend(tag);
        out.extend(checksum(data).to_be_bytes());
        out.extend((offset as u32).to_be_bytes());
        out.extend((data.len() as u32).to_be_bytes());
        body.extend(data);
        while body.len() % 4 != 0 {
            body.push(0);
        }
        offset = 12 + 16 * tabs.len() + body.len();
    }
    out.extend(body);
    let adjust = 0xB1B0_AFBAu32.wrapping_sub(checksum(&out));
    let head_at = 12 + 16 * tabs.iter().position(|(t, _)| t == b"head").unwrap();
    let head_off = u32_at(&out, head_at + 8) as usize;
    out[head_off + 8..head_off + 12].copy_from_slice(&adjust.to_be_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksums_pad_with_zeros() {
        assert_eq!(checksum(&[0, 0, 0, 1, 0, 0, 0, 2]), 3);
        assert_eq!(checksum(&[1]), 0x0100_0000);
    }

    #[test]
    fn a_glyph_encodes_its_points() {
        let c = vec![vec![[0, 0], [0, 300], [10, 300]]];
        let g = simple_glyph(&c, &bounds(&c));
        assert_eq!(&g[..2], &1i16.to_be_bytes());
        assert_eq!(u16_at(&g, 10), 2); // last point index
        assert_eq!(g.len() % 4, 0);
    }
}
