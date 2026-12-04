//! Pixels for the Rust pose pipeline (rustpipe/): the camera's YUV frames
//! as RGBA, their mean brightness for the exposure loop, and each player's
//! colours for their avatar (a port of LookSampler.java).

use super::looks::LOOK_FLOATS;

/// One YUV_420_888 frame as the camera delivered it (any plane layout:
/// planar or semi-planar, padded rows).
pub struct Yuv<'a> {
    pub width: usize,
    pub height: usize,
    pub y: &'a [u8],
    pub y_stride: usize,
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub uv_stride: usize,
    /// Bytes between neighbouring chroma samples (1 planar, 2 semi-planar).
    pub uv_pixel: usize,
}

/// YUV -> RGBA (BT.601 limited range, the coefficients CameraX's libyuv
/// conversion uses for its RGBA frames), into a packed `width * 4` buffer.
pub fn yuv_to_rgba(f: &Yuv, out: &mut Vec<u8>) {
    out.resize(f.width * f.height * 4, 0);
    if !yuv_to_rgba_simd(f, out) {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            bevy::log::warn!(
                "camera frames: no SIMD conversion for this layout (uv_pixel {}), using the slower loop",
                f.uv_pixel
            );
        }
        yuv_to_rgba_scalar(f, out);
    }
}

/// The camera's usual layout, semi-planar chroma (VU as NV21 or UV as
/// NV12, told apart by where the planes start), through the `yuv` crate's
/// SIMD (NEON) conversion: ~0.5 ms a 640x360 frame on the S21 FE, against
/// ~3 ms for the scalar loop. False when the layout is another one.
fn yuv_to_rgba_simd(f: &Yuv, out: &mut [u8]) -> bool {
    use yuv::{YuvBiPlanarImage, YuvConversionMode, YuvRange, YuvStandardMatrix};
    if f.uv_pixel != 2 || f.width % 2 == 1 || f.height % 2 == 1 {
        return false;
    }
    let (u, v) = (f.u.as_ptr() as usize, f.v.as_ptr() as usize);
    let (nv21, uv_plane) = if v + 1 == u {
        (true, f.v)
    } else if u + 1 == v {
        (false, f.u)
    } else {
        return false;
    };
    let image = YuvBiPlanarImage {
        y_plane: f.y,
        y_stride: f.y_stride as u32,
        uv_plane,
        uv_stride: f.uv_stride as u32,
        width: f.width as u32,
        height: f.height as u32,
    };
    let stride = (f.width * 4) as u32;
    let (range, matrix, mode) = (
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Fast,
    );
    let done = if nv21 {
        yuv::yuv_nv21_to_rgba(&image, out, stride, range, matrix, mode)
    } else {
        yuv::yuv_nv12_to_rgba(&image, out, stride, range, matrix, mode)
    };
    done.is_ok()
}

/// Any layout, one pair of pixels at a time.
fn yuv_to_rgba_scalar(f: &Yuv, out: &mut [u8]) {
    // Fixed point, 6 fractional bits: Y scale 1.164 * 64 (in 1/256 steps),
    // chroma 1.596, 0.391, 0.813, 2.018 times 64.
    const YG: i32 = 19072;
    const VR: i32 = 102;
    const UG: i32 = 25;
    const VG: i32 = 52;
    const UB: i32 = 129;
    // Two pixels at a time (they share one chroma sample), over slices cut
    // to exact lengths so the loop has no bounds checks: ~5x faster than
    // indexing per pixel on the phone, where this runs every frame.
    let (w, pairs) = (f.width, f.width / 2);
    for (row, o) in out.chunks_exact_mut(w * 4).enumerate().take(f.height) {
        let yr = &f.y[row * f.y_stride..][..pairs * 2];
        let cr = (row / 2) * f.uv_stride;
        let us = &f.u[cr..];
        let vs = &f.v[cr..];
        for (k, (ys, px)) in yr.chunks_exact(2).zip(o.chunks_exact_mut(8)).enumerate() {
            let c = k * f.uv_pixel;
            let (u, v) = (us[c] as i32 - 128, vs[c] as i32 - 128);
            let (r, g, b) = (VR * v, -UG * u - VG * v, UB * u);
            for (y, p) in ys.iter().zip(px.chunks_exact_mut(4)) {
                put(p, *y, r, g, b);
            }
        }
        // An odd width's last pixel.
        if w % 2 == 1 {
            let c = pairs * f.uv_pixel;
            let (u, v) = (us[c] as i32 - 128, vs[c] as i32 - 128);
            put(
                &mut o[(w - 1) * 4..],
                f.y[row * f.y_stride + w - 1],
                VR * v,
                -UG * u - VG * v,
                UB * u,
            );
        }
    }

    fn put(p: &mut [u8], y: u8, r: i32, g: i32, b: i32) {
        let y1 = ((y as i32 - 16) * YG) >> 8;
        p[0] = ((y1 + r) >> 6).clamp(0, 255) as u8;
        p[1] = ((y1 + g) >> 6).clamp(0, 255) as u8;
        p[2] = ((y1 + b) >> 6).clamp(0, 255) as u8;
        p[3] = 255;
    }
}

/// Mean luma (0-255) of a sparse 16x9 grid of an RGBA frame
/// (LatencyExposure.meanLuma).
pub fn mean_luma(rgba: &[u8], w: usize, h: usize) -> f64 {
    let mut sum = 0.0;
    for gy in 1..=9 {
        for gx in 1..=16 {
            let (x, y) = (gx * (w - 1) / 17, gy * (h - 1) / 10);
            let p = &rgba[(y * w + x) * 4..];
            sum += 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
        }
    }
    sum / (16.0 * 9.0)
}

const LANDMARKS: usize = 33;
const VISIBLE: f32 = 0.5;
const NOSE: usize = 0;
const L_SHOULDER: usize = 11;
const R_SHOULDER: usize = 12;
const L_ELBOW: usize = 13;
const R_ELBOW: usize = 14;
const L_WRIST: usize = 15;
const R_WRIST: usize = 16;
const L_HIP: usize = 23;
const R_HIP: usize = 24;
const L_KNEE: usize = 25;
const R_KNEE: usize = 26;
const L_ANKLE: usize = 27;
const R_ANKLE: usize = 28;

/// Each person's colours (looks.rs): shirt, trousers, skin, hair, forearms,
/// shins, between the thighs, beside the neck, a few pixels per region,
/// medians only. `rgba` is the raw frame (`w` x `h`, packed) needing
/// `rotation` (0 or 180) to be upright; `poses` are upright normalized
/// `[x, y, visibility]` x 33 per person. LOOK_FLOATS per person out.
pub struct LookSampler {
    r: Vec<u8>,
    g: Vec<u8>,
    b: Vec<u8>,
}

impl Default for LookSampler {
    fn default() -> Self {
        LookSampler {
            r: Vec::with_capacity(64),
            g: Vec::with_capacity(64),
            b: Vec::with_capacity(64),
        }
    }
}

impl LookSampler {
    pub fn sample(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        rotation: u32,
        poses: &[f32],
        count: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; count * LOOK_FLOATS];
        let (uw, uh) = (w as f32, h as f32);
        let flip = rotation == 180;
        for p in 0..count {
            let base = p * LANDMARKS * 3;
            let o = p * LOOK_FLOATS;
            let joint = |i: usize| -> Option<(f32, f32)> {
                let k = base + i * 3;
                (poses[k + 2] >= VISIBLE).then(|| (poses[k], poses[k + 1]))
            };
            let (Some(ls), Some(rs), Some(lh), Some(rh)) = (
                joint(L_SHOULDER),
                joint(R_SHOULDER),
                joint(L_HIP),
                joint(R_HIP),
            ) else {
                continue;
            };
            let (sx, sy) = ((ls.0 + rs.0) * 0.5 * uw, (ls.1 + rs.1) * 0.5 * uh);
            let (hx, hy) = ((lh.0 + rh.0) * 0.5 * uw, (lh.1 + rh.1) * 0.5 * uh);
            let torso = (((sx - hx) as f64).hypot((sy - hy) as f64)) as f32;
            let shoulders =
                ((((ls.0 - rs.0) * uw) as f64).hypot(((ls.1 - rs.1) * uh) as f64)) as f32;
            if torso < 8.0 {
                continue;
            }
            let mut mask = 0u32;
            let mut s = Grid {
                s: self,
                rgba,
                w,
                h,
                flip,
            };
            // Shirt: a 5x5 grid over the middle of the torso.
            s.clear();
            s.grid(
                (sx + hx) * 0.5,
                (sy + hy) * 0.5,
                shoulders * 0.25,
                torso * 0.2,
                5,
            );
            if s.median(&mut out[o..o + 3]) {
                mask |= 1;
            }
            // Trousers: the middle of each thigh.
            s.clear();
            for (a, b) in [(L_HIP, L_KNEE), (R_HIP, R_KNEE)] {
                if let (Some(hp), Some(k)) = (joint(a), joint(b)) {
                    s.grid(
                        (hp.0 + k.0) * 0.5 * uw,
                        (hp.1 + k.1) * 0.5 * uh,
                        torso * 0.06,
                        torso * 0.12,
                        3,
                    );
                }
            }
            if s.median(&mut out[o + 3..o + 6]) {
                mask |= 2;
            }
            // Forearms and shins (bare: short sleeves, shorts or a skirt).
            for (segments, half_w, half_h, at, bit) in [
                ([(L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)], 0.03, 0.06, 12, 16),
                ([(L_KNEE, L_ANKLE), (R_KNEE, R_ANKLE)], 0.04, 0.08, 15, 32),
            ] {
                s.clear();
                let mut any = false;
                for (a, b) in segments {
                    if let (Some(pa), Some(pb)) = (joint(a), joint(b)) {
                        s.grid(
                            (pa.0 + pb.0) * 0.5 * uw,
                            (pa.1 + pb.1) * 0.5 * uh,
                            torso * half_w,
                            torso * half_h,
                            3,
                        );
                        any = true;
                    }
                }
                if any && s.median(&mut out[o + at..o + at + 3]) {
                    mask |= bit;
                }
            }
            // Between the thighs, a little above the knees (a skirt).
            if let (Some(lk), Some(rk)) = (joint(L_KNEE), joint(R_KNEE)) {
                s.clear();
                let bx = ((lh.0 + rh.0) * 0.3 + (lk.0 + rk.0) * 0.2) * uw;
                let by = ((lh.1 + rh.1) * 0.3 + (lk.1 + rk.1) * 0.2) * uh;
                s.grid(bx, by, torso * 0.03, torso * 0.05, 3);
                if s.median(&mut out[o + 18..o + 21]) {
                    mask |= 64;
                }
            }
            // Beside the neck, just above the shoulders (long hair).
            s.clear();
            for side in [-1.0f32, 1.0] {
                s.grid(
                    sx + side * shoulders * 0.28,
                    sy - torso * 0.1,
                    torso * 0.04,
                    torso * 0.04,
                    3,
                );
            }
            if s.median(&mut out[o + 21..o + 24]) {
                mask |= 128;
            }
            if let Some(nose) = joint(NOSE) {
                let (nx, ny) = (nose.0 * uw, nose.1 * uh);
                // Skin: the face around the nose.
                s.clear();
                s.grid(nx, ny + torso * 0.04, torso * 0.07, torso * 0.06, 3);
                if s.median(&mut out[o + 6..o + 9]) {
                    mask |= 4;
                }
                // Hair: above the face.
                s.clear();
                s.grid(nx, ny - torso * 0.3, torso * 0.08, torso * 0.04, 3);
                if s.median(&mut out[o + 9..o + 12]) {
                    mask |= 8;
                }
            }
            out[o + LOOK_FLOATS - 1] = mask as f32;
        }
        out
    }
}

/// Pixel collection over one frame.
struct Grid<'s, 'f> {
    s: &'s mut LookSampler,
    rgba: &'f [u8],
    w: usize,
    h: usize,
    flip: bool,
}

impl Grid<'_, '_> {
    fn clear(&mut self) {
        self.s.r.clear();
        self.s.g.clear();
        self.s.b.clear();
    }

    /// A size x size grid of pixels around an upright point.
    fn grid(&mut self, cx: f32, cy: f32, half_w: f32, half_h: f32, size: usize) {
        for j in 0..size {
            for i in 0..size {
                let mut px = cx + half_w * (2.0 * i as f32 / (size - 1) as f32 - 1.0);
                let mut py = cy + half_h * (2.0 * j as f32 / (size - 1) as f32 - 1.0);
                if self.flip {
                    px = self.w as f32 - px;
                    py = self.h as f32 - py;
                }
                // Truncation toward zero, like Java's (int).
                let (x, y) = (px as i32, py as i32);
                if x < 0
                    || y < 0
                    || x >= self.w as i32
                    || y >= self.h as i32
                    || self.s.r.len() >= 64
                {
                    continue;
                }
                let p = &self.rgba[(y as usize * self.w + x as usize) * 4..];
                self.s.r.push(p[0]);
                self.s.g.push(p[1]);
                self.s.b.push(p[2]);
            }
        }
    }

    /// Per-channel medians of the collected pixels; false if too few.
    fn median(&mut self, out: &mut [f32]) -> bool {
        let n = self.s.r.len();
        if n < 3 {
            return false;
        }
        for (k, c) in [&mut self.s.r, &mut self.s.g, &mut self.s.b]
            .into_iter()
            .enumerate()
        {
            let mut v = c.clone();
            v.sort_unstable();
            out[k] = v[n / 2] as f32 / 255.0;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuv_grey_and_colours() {
        // 2x2 frame, semi-planar: mid grey, then a saturated red chroma.
        let y = [126u8, 126, 126, 126];
        let uv = [128u8, 128];
        let f = Yuv {
            width: 2,
            height: 2,
            y: &y,
            y_stride: 2,
            u: &uv[0..],
            v: &uv[1..],
            uv_stride: 2,
            uv_pixel: 2,
        };
        let mut out = Vec::new();
        yuv_to_rgba(&f, &mut out);
        assert!(
            out[0].abs_diff(128) <= 1 && out[1].abs_diff(128) <= 1 && out[2].abs_diff(128) <= 1,
            "{:?}",
            &out[..4]
        );
        let (u, v) = ([90u8], [240u8]);
        let f = Yuv {
            width: 1,
            height: 1,
            y: &[81],
            y_stride: 1,
            u: &u,
            v: &v,
            uv_stride: 1,
            uv_pixel: 1,
        };
        yuv_to_rgba(&f, &mut out);
        // BT.601 red (255, 0, 0) is Y 81, U 90, V 240.
        assert!(
            out[0] >= 250 && out[1] <= 5 && out[2] <= 5,
            "{:?}",
            &out[..4]
        );
    }

    #[test]
    fn pairwise_conversion_matches_the_per_pixel_formula() {
        const SIMD_TOLERANCE: u8 = 8;
        // A 640x360 semi-planar frame of pseudo-random bytes, with padded
        // rows, against the plain per-pixel formula.
        let (w, h, stride) = (640, 360, 704);
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) as u8
        };
        let y: Vec<u8> = (0..stride * h).map(|_| next()).collect();
        let uv: Vec<u8> = (0..stride * h / 2).map(|_| next()).collect();
        let f = Yuv {
            width: w,
            height: h,
            y: &y,
            y_stride: stride,
            u: &uv,
            v: &uv[1..],
            uv_stride: stride,
            uv_pixel: 2,
        };
        let mut out = vec![0u8; w * h * 4];
        yuv_to_rgba_scalar(&f, &mut out);
        // The SIMD path (NV12 here, then NV21) agrees within rounding.
        let mut simd = vec![0u8; w * h * 4];
        assert!(
            yuv_to_rgba_simd(&f, &mut simd),
            "the semi-planar layout takes the SIMD path"
        );
        // Fast mode has libyuv's precision (what CameraX gave the Java
        // path): a few levels off the exact formula at most.
        let max12 = simd
            .iter()
            .zip(&out)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        eprintln!("NV12 SIMD vs scalar: max difference {max12}");
        assert!(max12 <= SIMD_TOLERANCE, "NV12 SIMD vs scalar: {max12}");
        let nv21 = Yuv {
            u: &uv[1..],
            v: &uv,
            ..f
        };
        let mut scalar21 = vec![0u8; w * h * 4];
        yuv_to_rgba_scalar(&nv21, &mut scalar21);
        assert!(yuv_to_rgba_simd(&nv21, &mut simd));
        let max21 = simd
            .iter()
            .zip(&scalar21)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(max21 <= SIMD_TOLERANCE, "NV21 SIMD vs scalar: {max21}");
        for row in 0..h {
            for col in 0..w {
                let y1 = ((y[row * stride + col] as i32 - 16) * 19072) >> 8;
                let c = (row / 2) * stride + (col / 2) * 2;
                let (u, v) = (uv[c] as i32 - 128, uv[c + 1] as i32 - 128);
                let want = [
                    ((y1 + 102 * v) >> 6).clamp(0, 255) as u8,
                    ((y1 - 25 * u - 52 * v) >> 6).clamp(0, 255) as u8,
                    ((y1 + 129 * u) >> 6).clamp(0, 255) as u8,
                    255,
                ];
                let i = (row * w + col) * 4;
                assert_eq!(out[i..i + 4], want, "pixel {col},{row}");
            }
        }
    }

    #[test]
    fn samples_a_shirt_colour() {
        let (w, h) = (64, 64);
        let mut rgba = vec![0u8; w * h * 4];
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[200, 30, 40, 255]);
        }
        let mut pose = vec![0.0f32; 99];
        for (i, x, y) in [
            (11, 0.4, 0.3),
            (12, 0.6, 0.3),
            (23, 0.42, 0.7),
            (24, 0.58, 0.7),
        ] {
            pose[i * 3] = x;
            pose[i * 3 + 1] = y;
            pose[i * 3 + 2] = 1.0;
        }
        let out = LookSampler::default().sample(&rgba, w, h, 180, &pose, 1);
        assert_eq!(out[LOOK_FLOATS - 1] as u32 & 1, 1);
        assert!((out[0] - 200.0 / 255.0).abs() < 1e-6);
    }
}
