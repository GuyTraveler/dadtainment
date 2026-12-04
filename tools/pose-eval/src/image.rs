//! Recorded frames as the pipeline's Python scripts read them with
//! OpenCV: JPEG decoding, the rotation to upright, and OpenCV's own
//! `resize` (INTER_AREA, INTER_LINEAR) and `warpAffine` (INTER_LINEAR,
//! constant border) arithmetic on 8-bit images, so calibration data and
//! test frames come out with the same bytes.
//!
//! (Also used by tools/onnx-edit's fp16-rescale through a `#[path]` module.)

#![allow(dead_code)]

/// An 8-bit image, `channels` interleaved bytes per pixel.
#[derive(Clone, Debug, PartialEq)]
pub struct Img {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

impl Img {
    pub fn new(width: usize, height: usize, channels: usize) -> Img {
        Img {
            width,
            height,
            channels,
            data: vec![0; width * height * channels],
        }
    }

    fn row(&self, y: usize) -> &[u8] {
        let s = self.width * self.channels;
        &self.data[y * s..(y + 1) * s]
    }
}

/// Decodes a JPEG file to RGB (libjpeg-turbo's arithmetic, as `cv2.imread`).
pub fn read_rgb(path: &std::path::Path) -> Result<Img, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let d = crate::jpeg::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Img {
        width: d.width,
        height: d.height,
        channels: 3,
        data: d.rgb,
    })
}

/// Swaps the first and third channel (RGB <-> BGR).
pub fn swap_rb(img: &mut Img) {
    let c = img.channels;
    for p in img.data.chunks_exact_mut(c) {
        p.swap(0, 2);
    }
}

/// Rotates clockwise by 90, 180 or 270 degrees (anything else: unchanged),
/// as `cv2.rotate` with ROTATE_90_CLOCKWISE / ROTATE_180 /
/// ROTATE_90_COUNTERCLOCKWISE.
pub fn rotate_cw(img: &Img, degrees: u32) -> Img {
    let (w, h, c) = (img.width, img.height, img.channels);
    let (ow, oh) = match degrees {
        90 | 270 => (h, w),
        180 => (w, h),
        _ => return img.clone(),
    };
    let mut out = Img::new(ow, oh, c);
    for y in 0..oh {
        for x in 0..ow {
            let (sx, sy) = match degrees {
                90 => (y, h - 1 - x),
                180 => (w - 1 - x, h - 1 - y),
                _ => (w - 1 - y, x),
            };
            let s = (sy * w + sx) * c;
            let d = (y * ow + x) * c;
            out.data[d..d + c].copy_from_slice(&img.data[s..s + c]);
        }
    }
    out
}

/// Appends an opaque alpha channel (RGB -> RGBA, alpha 255).
pub fn with_alpha(img: &Img) -> Img {
    let mut out = Img::new(img.width, img.height, img.channels + 1);
    for (d, s) in out
        .data
        .chunks_exact_mut(img.channels + 1)
        .zip(img.data.chunks_exact(img.channels))
    {
        d[..img.channels].copy_from_slice(s);
        d[img.channels] = 255;
    }
    out
}

/// `cvRound`: to nearest, ties to even (the SSE conversion OpenCV uses).
fn round_even(v: f64) -> i64 {
    v.round_ties_even() as i64
}

fn sat_u8(v: i64) -> u8 {
    v.clamp(0, 255) as u8
}

/// `cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)` (downscaling).
pub fn resize_area(img: &Img, dw: usize, dh: usize) -> Img {
    let (sw, sh, cn) = (img.width, img.height, img.channels);
    if dw == sw && dh == sh {
        return img.clone();
    }
    let scale_x = 1.0 / (dw as f64 / sw as f64);
    let scale_y = 1.0 / (dh as f64 / sh as f64);
    assert!(
        scale_x >= 1.0 && scale_y >= 1.0,
        "INTER_AREA here only shrinks"
    );
    let ix = scale_x as i64;
    let iy = scale_y as i64;
    let exact =
        (scale_x - ix as f64).abs() < f64::EPSILON && (scale_y - iy as f64).abs() < f64::EPSILON;
    if exact {
        return area_fast(img, dw, dh, ix as usize, iy as usize);
    }
    // resizeArea_<uchar, float>: per-axis weight tables, float sums.
    let xtab = area_tab(sw, dw, cn, scale_x);
    let ytab = area_tab(sh, dh, 1, scale_y);
    let width = dw * cn;
    let mut out = Img::new(dw, dh, cn);
    let mut buf = vec![0f32; width];
    let mut sum = vec![0f32; width];
    let mut prev_dy = ytab[0].0;
    for &(dy, sy, beta) in &ytab {
        let s = img.row(sy);
        buf.iter_mut().for_each(|b| *b = 0.0);
        for &(dxn, sxn, alpha) in &xtab {
            for k in 0..cn {
                buf[dxn + k] += s[sxn + k] as f32 * alpha;
            }
        }
        if dy != prev_dy {
            let d = &mut out.data[prev_dy * width..(prev_dy + 1) * width];
            for x in 0..width {
                d[x] = sat_u8(round_even(sum[x] as f64));
                sum[x] = beta * buf[x];
            }
            prev_dy = dy;
        } else {
            for x in 0..width {
                sum[x] += beta * buf[x];
            }
        }
    }
    let d = &mut out.data[prev_dy * width..(prev_dy + 1) * width];
    for x in 0..width {
        d[x] = sat_u8(round_even(sum[x] as f64));
    }
    out
}

/// computeResizeAreaTab: (destination offset, source offset, weight).
fn area_tab(ssize: usize, dsize: usize, cn: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut tab = Vec::new();
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(ssize as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push((
                dx * cn,
                (sx1 - 1) as usize * cn,
                ((sx1 as f64 - fsx1) / cell) as f32,
            ));
        }
        for sx in sx1..sx2 {
            tab.push((dx * cn, sx as usize * cn, (1.0 / cell) as f32));
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            let a = (fsx2 - sx2 as f64).min(1.0).min(cell) / cell;
            tab.push((dx * cn, sx2 as usize * cn, a as f32));
        }
    }
    tab
}

/// resizeAreaFast_: integer factors. 2x2 rounds half up (OpenCV's SIMD and
/// scalar paths both use (sum + 2) >> 2); other factors sum * (1 / area).
fn area_fast(img: &Img, dw: usize, dh: usize, sx: usize, sy: usize) -> Img {
    let cn = img.channels;
    let mut out = Img::new(dw, dh, cn);
    let area = sx * sy;
    let scale = 1.0f32 / area as f32;
    for y in 0..dh {
        for x in 0..dw {
            for k in 0..cn {
                let mut s = 0i32;
                for j in 0..sy {
                    let r = img.row(y * sy + j);
                    for i in 0..sx {
                        s += r[(x * sx + i) * cn + k] as i32;
                    }
                }
                out.data[(y * dw + x) * cn + k] = if sx == 2 && sy == 2 && cn != 2 {
                    ((s + 2) >> 2) as u8
                } else {
                    sat_u8(round_even((s as f32 * scale) as f64))
                };
            }
        }
    }
    out
}

/// One axis of OpenCV's bilinear resize: (source index, fixed-point
/// weights scaled by 2048) per destination index.
fn linear_tab(ssize: usize, dsize: usize) -> Vec<(usize, [i32; 2])> {
    let scale = 1.0 / (dsize as f64 / ssize as f64);
    (0..dsize)
        .map(|d| {
            let mut fx = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let mut sx = fx.floor() as i64;
            fx -= sx as f32;
            if sx < 0 {
                fx = 0.0;
                sx = 0;
            }
            if sx >= ssize as i64 - 1 {
                fx = 0.0;
                sx = ssize as i64 - 1;
            }
            let a0 = round_even(((1.0f32 - fx) * 2048.0) as f64).clamp(-32768, 32767) as i32;
            let a1 = round_even((fx * 2048.0) as f64).clamp(-32768, 32767) as i32;
            (sx as usize, [a0, a1])
        })
        .collect()
}

/// `cv2.resize(img, (dw, dh), interpolation=cv2.INTER_LINEAR)` on 8-bit
/// images: fixed-point weights, and the vertical pass as OpenCV's SIMD
/// kernel rounds it (VResizeLinearVec_32s8u). An exact 2x shrink is
/// INTER_AREA, as in OpenCV.
pub fn resize_linear(img: &Img, dw: usize, dh: usize) -> Img {
    let (sw, sh, cn) = (img.width, img.height, img.channels);
    if dw * 2 == sw && dh * 2 == sh {
        return resize_area(img, dw, dh);
    }
    let xt = linear_tab(sw, dw);
    let yt = linear_tab(sh, dh);
    // Horizontal pass, every source row: S0[sx]*a0 + S0[sx+cn]*a1.
    let width = dw * cn;
    let hrow = |y: usize| -> Vec<i32> {
        let r = img.row(y);
        let mut o = vec![0i32; width];
        for (x, &(sx, a)) in xt.iter().enumerate() {
            for k in 0..cn {
                let p0 = r[sx * cn + k] as i32;
                let p1 = if sx + 1 < sw {
                    r[(sx + 1) * cn + k] as i32
                } else {
                    0
                };
                o[x * cn + k] = if a[1] == 0 {
                    p0 * 2048
                } else {
                    p0 * a[0] + p1 * a[1]
                };
            }
        }
        o
    };
    let mut out = Img::new(dw, dh, cn);
    let mut cache: Vec<Option<Vec<i32>>> = vec![None; sh];
    let simd_width = width - width % 16;
    for (y, &(sy, b)) in yt.iter().enumerate() {
        let sy1 = (sy + 1).min(sh - 1);
        for r in [sy, sy1] {
            if cache[r].is_none() {
                cache[r] = Some(hrow(r));
            }
        }
        let (s0, s1) = (cache[sy].as_ref().unwrap(), cache[sy1].as_ref().unwrap());
        let (b0, b1) = if b[1] == 0 { (2048, 0) } else { (b[0], b[1]) };
        let d = &mut out.data[y * width..(y + 1) * width];
        for x in 0..width {
            d[x] = if x < simd_width {
                // v_mul_hi(v_pack(S >> 4), b), saturating add, rshr_pack_u<2>.
                let m0 = (((s0[x] >> 4).clamp(-32768, 32767)) * b0) >> 16;
                let m1 = (((s1[x] >> 4).clamp(-32768, 32767)) * b1) >> 16;
                let s = (m0 + m1).clamp(-32768, 32767);
                sat_u8(((s + 2) >> 2) as i64)
            } else {
                sat_u8(((s0[x] as i64 * b0 as i64 + s1[x] as i64 * b1 as i64) + (1 << 21)) >> 22)
            };
        }
        // Rows no later output needs.
        if y + 1 < dh {
            let next = yt[y + 1].0;
            for r in cache.iter_mut().take(next) {
                *r = None;
            }
        }
    }
    out
}

/// `warp_affine_inv` with INTER_NEAREST (OpenCV 5): float32 coordinates by fused
/// multiply-add, rounded to the nearest pixel (ties to even).
pub fn warp_affine_inv_nearest(img: &Img, m: &[f64; 6], dw: usize, dh: usize) -> Img {
    let mf: [f32; 6] = m.map(|v| v as f32);
    let (sw, sh, cn) = (img.width as i64, img.height as i64, img.channels);
    let mut out = Img::new(dw, dh, cn);
    for y in 0..dh {
        let mx = y as f32 * mf[1] + mf[2];
        let my = y as f32 * mf[4] + mf[5];
        for x in 0..dw {
            let ix = mf[0].mul_add(x as f32, mx).round_ties_even() as i64;
            let iy = mf[3].mul_add(x as f32, my).round_ties_even() as i64;
            if ix >= 0 && iy >= 0 && ix < sw && iy < sh {
                let s = (iy as usize * img.width + ix as usize) * cn;
                let d = (y * dw + x) * cn;
                out.data[d..d + cn].copy_from_slice(&img.data[s..s + cn]);
            }
        }
    }
    out
}

/// `cv2.warpAffine(img, m, (dw, dh), flags=INTER_LINEAR | WARP_INVERSE_MAP,
/// borderMode=BORDER_CONSTANT, borderValue=0)` as OpenCV 5 computes it
/// (its SIMD warp kernels): `m` (destination -> source pixels) in float32,
/// source coordinates by fused multiply-add, bilinear interpolation in
/// float32 as two lerps along x and one along y (each a fused
/// multiply-add), rounded to nearest even; outside pixels are 0.
pub fn warp_affine_inv(img: &Img, m: &[f64; 6], dw: usize, dh: usize) -> Img {
    let mf: [f32; 6] = m.map(|v| v as f32);
    let (sw, sh, cn) = (img.width as i64, img.height as i64, img.channels);
    let mut out = Img::new(dw, dh, cn);
    for y in 0..dh {
        let mx = y as f32 * mf[1] + mf[2];
        let my = y as f32 * mf[4] + mf[5];
        for x in 0..dw {
            let sx = mf[0].mul_add(x as f32, mx);
            let sy = mf[3].mul_add(x as f32, my);
            let (ix, iy) = (sx.floor(), sy.floor());
            let (alpha, beta) = (sx - ix, sy - iy);
            let (ix, iy) = (ix as i64, iy as i64);
            let px = |xi: i64, yi: i64, k: usize| -> f32 {
                if xi >= 0 && yi >= 0 && xi < sw && yi < sh {
                    img.data[(yi as usize * img.width + xi as usize) * cn + k] as f32
                } else {
                    0.0
                }
            };
            let d = (y * dw + x) * cn;
            for k in 0..cn {
                let (p00, p01) = (px(ix, iy, k), px(ix + 1, iy, k));
                let (p10, p11) = (px(ix, iy + 1, k), px(ix + 1, iy + 1, k));
                let v0 = alpha.mul_add(p01 - p00, p00);
                let v1 = alpha.mul_add(p11 - p10, p10);
                let v = beta.mul_add(v1 - v0, v0);
                out.data[d + k] = v.round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}
