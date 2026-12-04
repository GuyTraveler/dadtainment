//! A baseline JPEG encoder with libjpeg-turbo's defaults and arithmetic
//! (`cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, q])`): JFIF header,
//! 4:2:0 YCbCr, the standard quantization tables scaled to the quality,
//! the standard Huffman tables, the integer "islow" forward DCT and
//! libjpeg-turbo's reciprocal quantization, so the files are the same
//! bytes. Image sides must be multiples of 16.

use crate::image::Img;

const LUMA_Q: [u32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA_Q: [u32; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// Code and length per symbol (jdhuff's canonical codes).
fn codes(bits: &[u8; 16], vals: &[u8]) -> [(u32, u32); 256] {
    let mut out = [(0u32, 0u32); 256];
    let mut code = 0u32;
    let mut k = 0;
    for (l, &n) in bits.iter().enumerate() {
        for _ in 0..n {
            out[vals[k] as usize] = (code, l as u32 + 1);
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
    out
}

/// jpeg_quality_scaling + jpeg_add_quant_table (force_baseline).
fn scaled(base: &[u32; 64], quality: u32) -> [u32; 64] {
    let q = quality.clamp(1, 100);
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    std::array::from_fn(|i| ((base[i] * scale + 50) / 100).clamp(1, 255))
}

/// compute_reciprocal for divisor 8*q (16-bit DCTELEM): (recip, corr, r).
fn reciprocal(divisor: u32) -> (u32, u32, u32) {
    let b = 31 - divisor.leading_zeros();
    let mut r = 16 + b;
    let mut fq = (1u32 << r) / divisor;
    let fr = (1u32 << r) % divisor;
    let mut c = divisor / 2;
    if fr == 0 {
        fq >>= 1;
        r -= 1;
    } else if fr <= divisor / 2 {
        c += 1;
    } else {
        fq += 1;
    }
    (fq, c, r)
}

/// jpeg_fdct_islow (jfdctint.c): output scaled up by 8.
fn fdct(d: &mut [i32; 64]) {
    const CB: i32 = 13;
    const P1: i32 = 2;
    let descale = |x: i64, n: i32| ((x + (1 << (n - 1))) >> n) as i32;
    let pass = |d: &mut [i32; 64], at: &dyn Fn(usize, usize) -> usize, first: bool| {
        for line in 0..8 {
            let g = |k: usize| d[at(line, k)] as i64;
            let tmp0 = g(0) + g(7);
            let tmp7 = g(0) - g(7);
            let tmp1 = g(1) + g(6);
            let tmp6 = g(1) - g(6);
            let tmp2 = g(2) + g(5);
            let tmp5 = g(2) - g(5);
            let tmp3 = g(3) + g(4);
            let tmp4 = g(3) - g(4);
            let tmp10 = tmp0 + tmp3;
            let tmp13 = tmp0 - tmp3;
            let tmp11 = tmp1 + tmp2;
            let tmp12 = tmp1 - tmp2;
            let (n_even, n_odd) = if first { (0, CB - P1) } else { (P1, CB + P1) };
            let o0 = if first {
                ((tmp10 + tmp11) << P1) as i32
            } else {
                descale(tmp10 + tmp11, n_even)
            };
            let o4 = if first {
                ((tmp10 - tmp11) << P1) as i32
            } else {
                descale(tmp10 - tmp11, n_even)
            };
            let z1 = (tmp12 + tmp13) * 4433;
            let o2 = descale(z1 + tmp13 * 6270, n_odd);
            let o6 = descale(z1 + tmp12 * -15137, n_odd);
            let z1 = tmp4 + tmp7;
            let z2 = tmp5 + tmp6;
            let z3 = tmp4 + tmp6;
            let z4 = tmp5 + tmp7;
            let z5 = (z3 + z4) * 9633;
            let tmp4 = tmp4 * 2446;
            let tmp5 = tmp5 * 16819;
            let tmp6 = tmp6 * 25172;
            let tmp7 = tmp7 * 12299;
            let z1 = z1 * -7373;
            let z2 = z2 * -20995;
            let z3 = z3 * -16069 + z5;
            let z4 = z4 * -3196 + z5;
            let o7 = descale(tmp4 + z1 + z3, n_odd);
            let o5 = descale(tmp5 + z2 + z4, n_odd);
            let o3 = descale(tmp6 + z2 + z3, n_odd);
            let o1 = descale(tmp7 + z1 + z4, n_odd);
            for (k, v) in [o0, o1, o2, o3, o4, o5, o6, o7].into_iter().enumerate() {
                // DCTELEM is 16 bits in SIMD builds.
                d[at(line, k)] = v as i16 as i32;
            }
        }
    };
    pass(d, &|row, k| row * 8 + k, true);
    pass(d, &|col, k| k * 8 + col, false);
}

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, code: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.acc = (self.acc << len) | (code as u64 & ((1u64 << len) - 1));
        self.n += len;
        while self.n >= 8 {
            let b = (self.acc >> (self.n - 8)) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
            self.n -= 8;
        }
    }

    fn flush(&mut self) {
        self.put(0x7F, 7);
        self.acc = 0;
        self.n = 0;
    }
}

fn nbits(v: u32) -> u32 {
    32 - v.leading_zeros()
}

struct Table {
    divisors: [(u32, u32, u32); 64],
    dc: [(u32, u32); 256],
    ac: [(u32, u32); 256],
}

fn encode_block(w: &mut BitWriter, block: &[u8], stride: usize, t: &Table, last_dc: &mut i32) {
    let mut d = [0i32; 64];
    for y in 0..8 {
        for x in 0..8 {
            d[y * 8 + x] = block[y * stride + x] as i32 - 128;
        }
    }
    fdct(&mut d);
    let mut q = [0i32; 64];
    for i in 0..64 {
        let (recip, corr, r) = t.divisors[i];
        let v = d[i];
        let a = ((v.unsigned_abs() + corr) * recip) >> r;
        q[i] = if v < 0 { -(a as i32) } else { a as i32 };
    }
    let emit = |w: &mut BitWriter, (code, len): (u32, u32), v: i32| {
        w.put(code, len);
        let (mut a, mut b) = (v, v);
        if a < 0 {
            a = -a;
            b -= 1;
        }
        let n = nbits(a as u32);
        if n > 0 {
            w.put(b as u32, n);
        }
    };
    let diff = q[0] - *last_dc;
    *last_dc = q[0];
    emit(w, t.dc[nbits(diff.unsigned_abs()) as usize], diff);
    let mut run = 0;
    for &z in &ZIGZAG[1..] {
        let v = q[z];
        if v == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            let (c, l) = t.ac[0xF0];
            w.put(c, l);
            run -= 16;
        }
        let n = nbits(v.unsigned_abs());
        emit(w, t.ac[((run << 4) + n) as usize], v);
        run = 0;
    }
    if run > 0 {
        let (c, l) = t.ac[0];
        w.put(c, l);
    }
}

/// Encodes an RGB image as cv2.imwrite does at the given quality.
pub fn encode_rgb(img: &Img, quality: u32) -> Vec<u8> {
    assert!(img.channels == 3 && img.width % 16 == 0 && img.height % 16 == 0);
    let (w, h) = (img.width, img.height);
    let qy = scaled(&LUMA_Q, quality);
    let qc = scaled(&CHROMA_Q, quality);
    // rgb_ycc_convert (jccolor.c).
    let fix = |x: f64| (x * 65536.0 + 0.5) as i64;
    const HALF: i64 = 1 << 15;
    const OFF: i64 = 128 << 16;
    let mut y = vec![0u8; w * h];
    let mut cb = vec![0u8; w * h];
    let mut cr = vec![0u8; w * h];
    for (i, p) in img.data.chunks_exact(3).enumerate() {
        let (r, g, b) = (p[0] as i64, p[1] as i64, p[2] as i64);
        y[i] = ((fix(0.29900) * r + fix(0.58700) * g + fix(0.11400) * b + HALF) >> 16) as u8;
        cb[i] =
            ((-fix(0.16874) * r + -fix(0.33126) * g + fix(0.5) * b + OFF + HALF - 1) >> 16) as u8;
        cr[i] =
            ((fix(0.5) * r + OFF + HALF - 1 + -fix(0.41869) * g + -fix(0.08131) * b) >> 16) as u8;
    }
    // h2v2_downsample: 2x2 means, rounding bias alternating 1, 2.
    let (cw, ch) = (w / 2, h / 2);
    let down = |p: &[u8]| -> Vec<u8> {
        let mut o = vec![0u8; cw * ch];
        for oy in 0..ch {
            let mut bias = 1u32;
            for ox in 0..cw {
                let s = |dx: usize, dy: usize| p[(2 * oy + dy) * w + 2 * ox + dx] as u32;
                o[oy * cw + ox] = ((s(0, 0) + s(1, 0) + s(0, 1) + s(1, 1) + bias) >> 2) as u8;
                bias ^= 3;
            }
        }
        o
    };
    let (cb, cr) = (down(&cb), down(&cr));
    let luma = Table {
        divisors: std::array::from_fn(|i| reciprocal(qy[i] * 8)),
        dc: codes(&DC_LUMA_BITS, &DC_VALS),
        ac: codes(&AC_LUMA_BITS, &AC_LUMA_VALS),
    };
    let chroma = Table {
        divisors: std::array::from_fn(|i| reciprocal(qc[i] * 8)),
        dc: codes(&DC_CHROMA_BITS, &DC_VALS),
        ac: codes(&AC_CHROMA_BITS, &AC_CHROMA_VALS),
    };
    let mut o: Vec<u8> = vec![0xFF, 0xD8];
    o.extend_from_slice(&[
        0xFF, 0xE0, 0, 16, b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
    ]);
    for (id, t) in [(0u8, &qy), (1, &qc)] {
        o.extend_from_slice(&[0xFF, 0xDB, 0, 67, id]);
        o.extend(ZIGZAG.iter().map(|&z| t[z] as u8));
    }
    o.extend_from_slice(&[0xFF, 0xC0, 0, 17, 8]);
    o.extend_from_slice(&(h as u16).to_be_bytes());
    o.extend_from_slice(&(w as u16).to_be_bytes());
    o.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    for (class, bits, vals) in [
        (0x00u8, &DC_LUMA_BITS, &DC_VALS[..]),
        (0x10, &AC_LUMA_BITS, &AC_LUMA_VALS[..]),
        (0x01, &DC_CHROMA_BITS, &DC_VALS[..]),
        (0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS[..]),
    ] {
        let n: usize = bits.iter().map(|&b| b as usize).sum();
        o.extend_from_slice(&[0xFF, 0xC4]);
        o.extend_from_slice(&((3 + 16 + n) as u16).to_be_bytes());
        o.push(class);
        o.extend_from_slice(bits);
        o.extend_from_slice(&vals[..n]);
    }
    o.extend_from_slice(&[0xFF, 0xDA, 0, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);
    let mut bw = BitWriter {
        out: o,
        acc: 0,
        n: 0,
    };
    let (mut dy, mut dcb, mut dcr) = (0, 0, 0);
    for my in 0..h / 16 {
        for mx in 0..w / 16 {
            for (bx, by) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let at = (my * 16 + by * 8) * w + mx * 16 + bx * 8;
                encode_block(&mut bw, &y[at..], w, &luma, &mut dy);
            }
            let at = my * 8 * cw + mx * 8;
            encode_block(&mut bw, &cb[at..], cw, &chroma, &mut dcb);
            encode_block(&mut bw, &cr[at..], cw, &chroma, &mut dcr);
        }
    }
    bw.flush();
    let mut o = bw.out;
    o.extend_from_slice(&[0xFF, 0xD9]);
    o
}
