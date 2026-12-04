//! A baseline JPEG decoder with libjpeg-turbo's arithmetic (OpenCV's
//! `cv2.imread`): the integer "islow" IDCT, "fancy" (triangle) chroma
//! upsampling with replicated edges, and its YCbCr -> RGB tables, so the
//! decoded pixels are the same bytes. (zune-jpeg, the engine's decoder,
//! differs from it by up to 4 levels.)
//!
//! Baseline Huffman only (SOF0/SOF1), 8-bit, 1 or 3 components, any
//! sampling factors whose chroma is full or half size (the recordings are
//! 4:2:0); restart markers are handled. Anything else is an error.

pub struct Decoded {
    pub width: usize,
    pub height: usize,
    /// RGB, 3 bytes per pixel.
    pub rgb: Vec<u8>,
}

#[derive(Clone, Default)]
struct Huffman {
    /// (code length, code) -> symbol, as canonical tables.
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    vals: Vec<u8>,
}

impl Huffman {
    fn new(counts: &[u8; 16], vals: Vec<u8>) -> Huffman {
        let mut h = Huffman {
            vals,
            ..Default::default()
        };
        let mut code = 0i32;
        let mut k = 0i32;
        for l in 1..=16 {
            let n = counts[l - 1] as i32;
            if n > 0 {
                h.valptr[l] = k;
                h.mincode[l] = code;
                code += n;
                k += n;
                h.maxcode[l] = code - 1;
            } else {
                h.maxcode[l] = -1;
            }
            code <<= 1;
        }
        h.maxcode[17] = i32::MAX;
        h
    }
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u32,
    n: u32,
}

impl Bits<'_> {
    fn fill(&mut self) {
        while self.n <= 24 {
            let mut b = 0u8;
            if self.pos < self.data.len() {
                b = self.data[self.pos];
                if b == 0xFF {
                    let next = self.data.get(self.pos + 1).copied().unwrap_or(0);
                    if next == 0 {
                        self.pos += 2;
                    } else {
                        // A marker: feed zeros (as libjpeg does).
                        b = 0;
                    }
                } else {
                    self.pos += 1;
                }
            }
            self.acc |= (b as u32) << (24 - self.n);
            self.n += 8;
        }
    }

    fn bits(&mut self, k: u32) -> i32 {
        if k == 0 {
            return 0;
        }
        self.fill();
        let v = self.acc >> (32 - k);
        self.acc <<= k;
        self.n -= k;
        v as i32
    }

    fn decode(&mut self, h: &Huffman) -> Result<u8, String> {
        let mut code = self.bits(1);
        let mut l = 1;
        while code > h.maxcode[l] {
            code = (code << 1) | self.bits(1);
            l += 1;
            if l > 16 {
                return Err("bad Huffman code".into());
            }
        }
        Ok(h.vals[(h.valptr[l] + code - h.mincode[l]) as usize])
    }

    /// Skips to the byte after the next RSTn marker.
    fn restart(&mut self) {
        self.acc = 0;
        self.n = 0;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
                self.pos += 2;
                return;
            }
            self.pos += 1;
        }
    }
}

fn extend(v: i32, s: u32) -> i32 {
    if s == 0 {
        0
    } else if v < (1 << (s - 1)) {
        v - (1 << s) + 1
    } else {
        v
    }
}

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    td: usize,
    ta: usize,
    /// Plane in samples, padded to whole MCUs.
    stride: usize,
    plane: Vec<u8>,
    pred: i32,
}

fn range_limit(v: i64) -> u8 {
    // libjpeg's post-IDCT table: the value masked to 10 bits (wrapping),
    // then centred and clamped.
    let m = (v & 1023) as i32;
    let s = if m >= 512 { m - 1024 } else { m };
    (s + 128).clamp(0, 255) as u8
}

/// jpeg_idct_islow (jidctint.c), coefficients in natural order, already
/// dequantized.
fn idct_islow(c: &[i32; 64], out: &mut [u8], stride: usize) {
    const CB: i64 = 13;
    const P1: i64 = 2;
    let fix = |x: i64| x;
    let (f0298, f0390, f0541, f0765, f0899, f1175, f1501, f1847, f1961, f2053, f2562, f3072) = (
        fix(2446),
        fix(3196),
        fix(4433),
        fix(6270),
        fix(7373),
        fix(9633),
        fix(12299),
        fix(15137),
        fix(16069),
        fix(16819),
        fix(20995),
        fix(25172),
    );
    let descale = |x: i64, n: i64| (x + (1 << (n - 1))) >> n;
    let mut ws = [0i64; 64];
    for col in 0..8 {
        let g = |r: usize| c[r * 8 + col] as i64;
        if (1..8).all(|r| g(r) == 0) {
            let dc = g(0) << P1;
            for r in 0..8 {
                ws[r * 8 + col] = dc;
            }
            continue;
        }
        let (z2, z3) = (g(2), g(6));
        let z1 = (z2 + z3) * f0541;
        let tmp2 = z1 + z3 * -f1847;
        let tmp3 = z1 + z2 * f0765;
        let (z2, z3) = (g(0), g(4));
        let tmp0 = (z2 + z3) << CB;
        let tmp1 = (z2 - z3) << CB;
        let (t10, t13, t11, t12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);
        let (o0, o1, o2, o3) = odd(g(7), g(5), g(3), g(1));
        let d = |x: i64| descale(x, CB - P1);
        ws[col] = d(t10 + o3);
        ws[7 * 8 + col] = d(t10 - o3);
        ws[8 + col] = d(t11 + o2);
        ws[6 * 8 + col] = d(t11 - o2);
        ws[2 * 8 + col] = d(t12 + o1);
        ws[5 * 8 + col] = d(t12 - o1);
        ws[3 * 8 + col] = d(t13 + o0);
        ws[4 * 8 + col] = d(t13 - o0);
    }
    fn odd(t0: i64, t1: i64, t2: i64, t3: i64) -> (i64, i64, i64, i64) {
        let z1 = t0 + t3;
        let z2 = t1 + t2;
        let z3 = t0 + t2;
        let z4 = t1 + t3;
        let z5 = (z3 + z4) * 9633;
        let t0 = t0 * 2446;
        let t1 = t1 * 16819;
        let t2 = t2 * 25172;
        let t3 = t3 * 12299;
        let z1 = z1 * -7373;
        let z2 = z2 * -20995;
        let z3 = z3 * -16069 + z5;
        let z4 = z4 * -3196 + z5;
        (t0 + z1 + z3, t1 + z2 + z4, t2 + z2 + z3, t3 + z1 + z4)
    }
    let _ = (
        f0298, f0390, f0899, f1175, f1501, f1961, f2053, f2562, f3072,
    );
    for row in 0..8 {
        let w = &ws[row * 8..row * 8 + 8];
        let o = &mut out[row * stride..row * stride + 8];
        let z2 = w[2];
        let z3 = w[6];
        let z1 = (z2 + z3) * f0541;
        let tmp2 = z1 + z3 * -f1847;
        let tmp3 = z1 + z2 * f0765;
        let tmp0 = (w[0] + w[4]) << CB;
        let tmp1 = (w[0] - w[4]) << CB;
        let (t10, t13, t11, t12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);
        let (o0, o1, o2, o3) = odd(w[7], w[5], w[3], w[1]);
        let d = |x: i64| range_limit(descale(x, CB + P1 + 3));
        o[0] = d(t10 + o3);
        o[7] = d(t10 - o3);
        o[1] = d(t11 + o2);
        o[6] = d(t11 - o2);
        o[2] = d(t12 + o1);
        o[5] = d(t12 - o1);
        o[3] = d(t13 + o0);
        o[4] = d(t13 - o0);
    }
}

fn u16be(b: &[u8], i: usize) -> usize {
    ((b[i] as usize) << 8) | b[i + 1] as usize
}

pub fn decode(data: &[u8]) -> Result<Decoded, String> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err("not a JPEG".into());
    }
    let mut qt = [[0i32; 64]; 4];
    let mut dc: [Huffman; 4] = Default::default();
    let mut ac: [Huffman; 4] = Default::default();
    let mut comps: Vec<Component> = Vec::new();
    let (mut width, mut height) = (0usize, 0usize);
    let mut restart = 0usize;
    let mut i = 2;
    loop {
        if i + 4 > data.len() {
            return Err("truncated".into());
        }
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        let m = data[i + 1];
        if m == 0xFF || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            i += if m == 0xFF { 1 } else { 2 };
            continue;
        }
        let len = u16be(data, i + 2);
        let seg = &data[i + 4..i + 2 + len];
        match m {
            0xDB => {
                let mut p = 0;
                while p < seg.len() {
                    let (pq, tq) = (seg[p] >> 4, (seg[p] & 15) as usize);
                    p += 1;
                    for k in 0..64 {
                        qt[tq][ZIGZAG[k]] = if pq == 0 {
                            seg[p + k] as i32
                        } else {
                            u16be(seg, p + 2 * k) as i32
                        };
                    }
                    p += if pq == 0 { 64 } else { 128 };
                }
            }
            0xC4 => {
                let mut p = 0;
                while p < seg.len() {
                    let (tc, th) = (seg[p] >> 4, (seg[p] & 15) as usize);
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[p + 1..p + 17]);
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    let vals = seg[p + 17..p + 17 + n].to_vec();
                    let h = Huffman::new(&counts, vals);
                    if tc == 0 {
                        dc[th] = h;
                    } else {
                        ac[th] = h;
                    }
                    p += 17 + n;
                }
            }
            0xC0 | 0xC1 => {
                if seg[0] != 8 {
                    return Err("only 8-bit JPEGs".into());
                }
                height = u16be(seg, 1);
                width = u16be(seg, 3);
                for k in 0..seg[5] as usize {
                    let s = &seg[6 + 3 * k..9 + 3 * k];
                    comps.push(Component {
                        id: s[0],
                        h: (s[1] >> 4) as usize,
                        v: (s[1] & 15) as usize,
                        tq: s[2] as usize,
                        td: 0,
                        ta: 0,
                        stride: 0,
                        plane: Vec::new(),
                        pred: 0,
                    });
                }
            }
            0xC2 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err("only baseline JPEGs".into());
            }
            0xDD => restart = u16be(seg, 0),
            0xDA => {
                let ns = seg[0] as usize;
                if ns != comps.len() {
                    return Err("only single-scan JPEGs".into());
                }
                for k in 0..ns {
                    let c = comps
                        .iter_mut()
                        .find(|c| c.id == seg[1 + 2 * k])
                        .ok_or("bad scan component")?;
                    c.td = (seg[2 + 2 * k] >> 4) as usize;
                    c.ta = (seg[2 + 2 * k] & 15) as usize;
                }
                let start = i + 2 + len;
                return finish(&data[start..], width, height, comps, &qt, &dc, &ac, restart);
            }
            0xD9 => return Err("no image".into()),
            _ => {}
        }
        i += 2 + len;
    }
}

#[allow(clippy::too_many_arguments)]
fn finish(
    scan: &[u8],
    width: usize,
    height: usize,
    mut comps: Vec<Component>,
    qt: &[[i32; 64]; 4],
    dc: &[Huffman; 4],
    ac: &[Huffman; 4],
    restart: usize,
) -> Result<Decoded, String> {
    if comps.len() != 1 && comps.len() != 3 {
        return Err("only grey or YCbCr JPEGs".into());
    }
    let hmax = comps.iter().map(|c| c.h).max().unwrap();
    let vmax = comps.iter().map(|c| c.v).max().unwrap();
    let mcux = width.div_ceil(8 * hmax);
    let mcuy = height.div_ceil(8 * vmax);
    for c in comps.iter_mut() {
        c.stride = mcux * c.h * 8;
        c.plane = vec![0; c.stride * mcuy * c.v * 8];
    }
    let single = comps.len() == 1;
    let mut bits = Bits {
        data: scan,
        pos: 0,
        acc: 0,
        n: 0,
    };
    let (bw, bh) = if single {
        (width.div_ceil(8), height.div_ceil(8))
    } else {
        (mcux, mcuy)
    };
    let mut coef = [0i32; 64];
    let mut count = 0usize;
    for my in 0..bh {
        for mx in 0..bw {
            if restart > 0 && count > 0 && count % restart == 0 {
                bits.restart();
                comps.iter_mut().for_each(|c| c.pred = 0);
            }
            count += 1;
            for c in comps.iter_mut() {
                let (nh, nv) = if single { (1, 1) } else { (c.h, c.v) };
                for by in 0..nv {
                    for bx in 0..nh {
                        coef.fill(0);
                        let s = bits.decode(&dc[c.td])? as u32;
                        let diff = extend(bits.bits(s), s);
                        c.pred += diff;
                        coef[0] = c.pred * qt[c.tq][0];
                        let mut k = 1;
                        while k < 64 {
                            let rs = bits.decode(&ac[c.ta])?;
                            let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
                            if s == 0 {
                                if r == 15 {
                                    k += 16;
                                    continue;
                                }
                                break;
                            }
                            k += r;
                            if k > 63 {
                                return Err("bad AC run".into());
                            }
                            let z = ZIGZAG[k];
                            coef[z] = extend(bits.bits(s), s) * qt[c.tq][z];
                            k += 1;
                        }
                        let x0 = (mx * nh + bx) * 8;
                        let y0 = (my * nv + by) * 8;
                        let stride = c.stride;
                        idct_islow(&coef, &mut c.plane[y0 * stride + x0..], stride);
                    }
                }
            }
        }
    }
    let mut rgb = vec![0u8; width * height * 3];
    if single {
        let c = &comps[0];
        for y in 0..height {
            for x in 0..width {
                let v = c.plane[y * c.stride + x];
                rgb[(y * width + x) * 3..(y * width + x) * 3 + 3].fill(v);
            }
        }
        return Ok(Decoded { width, height, rgb });
    }
    // Upsample chroma to full size.
    let full: Vec<Vec<u8>> = comps
        .iter()
        .map(|c| upsample(c, width, height, hmax, vmax))
        .collect::<Result<_, _>>()?;
    // ycc_rgb_convert (jdcolor.c) tables.
    const ONE_HALF: i64 = 1 << 15;
    let fix = |x: f64| (x * 65536.0 + 0.5) as i64;
    let mut cr_r = [0i32; 256];
    let mut cb_b = [0i32; 256];
    let mut cr_g = [0i64; 256];
    let mut cb_g = [0i64; 256];
    for i in 0..256 {
        let x = i as i64 - 128;
        cr_r[i] = ((fix(1.40200) * x + ONE_HALF) >> 16) as i32;
        cb_b[i] = ((fix(1.77200) * x + ONE_HALF) >> 16) as i32;
        cr_g[i] = -fix(0.71414) * x;
        cb_g[i] = -fix(0.34414) * x + ONE_HALF;
    }
    let clamp = |v: i32| v.clamp(0, 255) as u8;
    for p in 0..width * height {
        let y = full[0][p] as i32;
        let cb = full[1][p] as usize;
        let cr = full[2][p] as usize;
        rgb[p * 3] = clamp(y + cr_r[cr]);
        rgb[p * 3 + 1] = clamp(y + ((cb_g[cb] + cr_g[cr]) >> 16) as i32);
        rgb[p * 3 + 2] = clamp(y + cb_b[cb]);
    }
    Ok(Decoded { width, height, rgb })
}

/// One component at full size (width x height), as libjpeg-turbo's
/// upsamplers: full size copied; h2v1 / h2v2 "fancy" triangle filters with
/// the edge rows and columns replicated.
fn upsample(
    c: &Component,
    width: usize,
    height: usize,
    hmax: usize,
    vmax: usize,
) -> Result<Vec<u8>, String> {
    let dw = (width * c.h).div_ceil(hmax);
    let dh = (height * c.v).div_ceil(vmax);
    let at = |x: usize, y: usize| c.plane[y * c.stride + x] as i32;
    let mut out = vec![0u8; width * height];
    match (hmax / c.h, vmax / c.v) {
        (1, 1) => {
            for y in 0..height {
                out[y * width..(y + 1) * width]
                    .copy_from_slice(&c.plane[y * c.stride..y * c.stride + width]);
            }
        }
        (2, 1) => {
            for y in 0..height {
                let row: Vec<i32> = (0..dw).map(|x| at(x, y)).collect();
                let o = fancy_row(&row);
                out[y * width..(y + 1) * width].copy_from_slice(&o[..width]);
            }
        }
        (2, 2) => {
            for r in 0..dh {
                for (v, ny) in [(0, r.saturating_sub(1)), (1, (r + 1).min(dh - 1))] {
                    let y = 2 * r + v;
                    if y >= height {
                        continue;
                    }
                    let sums: Vec<i32> = (0..dw).map(|x| at(x, r) * 3 + at(x, ny)).collect();
                    let o = fancy2(&sums);
                    out[y * width..(y + 1) * width].copy_from_slice(&o[..width]);
                }
            }
        }
        _ => return Err("unsupported chroma subsampling".into()),
    }
    Ok(out)
}

/// h2v1_fancy_upsample on one row (4:2:2 chroma).
fn fancy_row(row: &[i32]) -> Vec<u8> {
    let n = row.len();
    let mut o = Vec::with_capacity(2 * n);
    if n == 1 {
        return vec![row[0] as u8, row[0] as u8];
    }
    o.push(row[0] as u8);
    o.push(((row[0] * 3 + row[1] + 2) >> 2) as u8);
    for x in 1..n - 1 {
        let t = row[x] * 3;
        o.push(((t + row[x - 1] + 1) >> 2) as u8);
        o.push(((t + row[x + 1] + 2) >> 2) as u8);
    }
    o.push(((row[n - 1] * 3 + row[n - 2] + 1) >> 2) as u8);
    o.push(row[n - 1] as u8);
    o
}

/// h2v2_fancy_upsample's horizontal pass over column sums (3 * near row +
/// far row).
fn fancy2(s: &[i32]) -> Vec<u8> {
    let n = s.len();
    let mut o = Vec::with_capacity(2 * n);
    o.push(((s[0] * 4 + 8) >> 4) as u8);
    o.push(((s[0] * 3 + s.get(1).copied().unwrap_or(s[0]) + 7) >> 4) as u8);
    for x in 1..n.saturating_sub(1) {
        o.push(((s[x] * 3 + s[x - 1] + 8) >> 4) as u8);
        o.push(((s[x] * 3 + s[x + 1] + 7) >> 4) as u8);
    }
    if n > 1 {
        o.push(((s[n - 1] * 3 + s[n - 2] + 8) >> 4) as u8);
        o.push(((s[n - 1] * 4 + 7) >> 4) as u8);
    }
    o
}
