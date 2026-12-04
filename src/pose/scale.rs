//! Camera frame -> pose model input on the CPU, for the 4:5 downscale the
//! MoveNet engine needs (640x360 camera frames, 512x288 model input).
//!
//! Bilinear with half-pixel centres (what Android's filtered
//! Canvas.drawBitmap and ONNX Resize do) maps each 5-pixel run of the source
//! onto 4 output pixels with fixed weights, per axis:
//!
//!   out0 = (7 s0 + 1 s1) / 8      out2 = (3 s2 + 5 s3) / 8
//!   out1 = (5 s1 + 3 s2) / 8      out3 = (1 s3 + 7 s4) / 8
//!
//! so it is exact integer arithmetic with one rounding at the end. Java's
//! Canvas took ~2.5 ms a frame for this on the phone; this is a fraction of
//! that, and turning the frame 180 degrees (the phone standing the other way
//! up) costs nothing extra: the output is written in reverse.

/// Weights in eighths: output k of a 5-pixel run = a * s[i] + b * s[i + 1].
const TAPS: [(usize, u16, u16); 4] = [(0, 7, 1), (1, 5, 3), (2, 3, 5), (3, 1, 7)];

/// Scales an RGBA image down by 4/5 in both directions (`sw`, `sh` must be
/// multiples of 5), optionally turned 180 degrees. `rows` is scratch space
/// (resized as needed). Returns false (and writes nothing) on bad sizes.
pub fn downscale_4_5(
    src: &[u8],
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    flip: bool,
    rows: &mut Vec<u16>,
) -> bool {
    if !sw.is_multiple_of(5) || !sh.is_multiple_of(5) || src.len() < sw * sh * 4 {
        return false;
    }
    let (dw, dh) = (sw / 5 * 4, sh / 5 * 4);
    if dst.len() < dw * dh * 4 {
        return false;
    }
    let row_len = sw * 4;
    // One vertically blended source-width row (values x8) per output row.
    rows.resize(row_len, 0);
    let out_row = dw * 4;
    for dy in 0..dh {
        let (k, a, b) = TAPS[dy % 4];
        let sy = dy / 4 * 5 + k;
        let r0 = &src[sy * row_len..(sy + 1) * row_len];
        let r1 = &src[(sy + 1) * row_len..(sy + 2) * row_len];
        for ((v, &p0), &p1) in rows.iter_mut().zip(r0).zip(r1) {
            *v = a * p0 as u16 + b * p1 as u16;
        }
        // Horizontally, 5 source pixels -> 4; values x64, rounded once.
        let line = if flip { dh - 1 - dy } else { dy };
        let out = &mut dst[line * out_row..(line + 1) * out_row];
        // Fixed-size chunks: no bounds checks in blend_run.
        let runs = rows.as_chunks::<20>().0;
        if flip {
            // Turned 180 degrees: the row's pixels in reverse order (each
            // pixel's RGBA bytes stay in order).
            for (run, block) in runs
                .iter()
                .zip(out.as_chunks_mut::<16>().0.iter_mut().rev())
            {
                blend_run(run, block, true);
            }
        } else {
            for (run, block) in runs.iter().zip(out.as_chunks_mut::<16>().0) {
                blend_run(run, block, false);
            }
        }
    }
    true
}

/// 5 vertically blended pixels (x8) -> 4 output pixels, in reverse order if
/// `reverse`.
#[inline(always)]
fn blend_run(run: &[u16; 20], block: &mut [u8; 16], reverse: bool) {
    for (j, &(k, a, b)) in TAPS.iter().enumerate() {
        let o = if reverse { (3 - j) * 4 } else { j * 4 };
        for c in 0..4 {
            block[o + c] = ((a * run[k * 4 + c] + b * run[(k + 1) * 4 + c] + 32) >> 6) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Float bilinear, half-pixel centres, as the reference.
    fn reference(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
        let mut out = vec![0u8; dw * dh * 4];
        let tap = |d: usize, s: usize, dn: usize| {
            let x = ((d as f32 + 0.5) * s as f32 / dn as f32 - 0.5).max(0.0);
            let x0 = (x.floor() as usize).min(s - 1);
            (x0, (x0 + 1).min(s - 1), x - x0 as f32)
        };
        for dy in 0..dh {
            let (y0, y1, fy) = tap(dy, sh, dh);
            for dx in 0..dw {
                let (x0, x1, fx) = tap(dx, sw, dw);
                for c in 0..4 {
                    let p = |x: usize, y: usize| src[(y * sw + x) * 4 + c] as f32;
                    let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
                    let bottom = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
                    out[(dy * dw + dx) * 4 + c] = (top * (1.0 - fy) + bottom * fy).round() as u8;
                }
            }
        }
        out
    }

    #[test]
    fn matches_bilinear_and_flips() {
        let (sw, sh) = (40, 25);
        let src: Vec<u8> = (0..sw * sh * 4)
            .map(|i| ((i * 37 + i / 7 * 11) % 256) as u8)
            .collect();
        let (dw, dh) = (32, 20);
        let mut rows = Vec::new();
        let mut out = vec![0u8; dw * dh * 4];
        assert!(downscale_4_5(&src, sw, sh, &mut out, false, &mut rows));
        let want = reference(&src, sw, sh, dw, dh);
        let worst = out
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(worst <= 1, "max difference {worst}");

        let mut flipped = vec![0u8; dw * dh * 4];
        assert!(downscale_4_5(&src, sw, sh, &mut flipped, true, &mut rows));
        for p in 0..dw * dh {
            let q = dw * dh - 1 - p;
            assert_eq!(flipped[p * 4..p * 4 + 4], out[q * 4..q * 4 + 4]);
        }
    }

    #[test]
    fn rejects_bad_sizes() {
        let mut rows = Vec::new();
        assert!(!downscale_4_5(
            &[0; 16],
            2,
            2,
            &mut [0; 16],
            false,
            &mut rows
        ));
        assert!(!downscale_4_5(
            &[0; 100],
            5,
            5,
            &mut [0; 8],
            false,
            &mut rows
        ));
    }
}
