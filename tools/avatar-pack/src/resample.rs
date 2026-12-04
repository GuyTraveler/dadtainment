//! Lanczos (a = 3) image resampling for 8-bit RGB, separable: a horizontal
//! pass, then a vertical one, each with fixed-point weights (22 fraction
//! bits) and 8-bit results in between. This is the classic integer
//! convolution resizer, so the textures come out the same as they always
//! have.

const PRECISION_BITS: u32 = 32 - 8 - 2;
const SUPPORT: f64 = 3.0;

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * std::f64::consts::PI;
    x.sin() / x
}

fn lanczos(x: f64) -> f64 {
    if (-SUPPORT..SUPPORT).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Per output pixel: the first input pixel, the count, and the weights.
fn coefficients(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = SUPPORT * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let ss = 1.0 / filterscale;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut k: Vec<f64> = (0..xmax)
            .map(|x| lanczos((x as f64 + xmin as f64 - center + 0.5) * ss))
            .collect();
        let ww: f64 = k.iter().sum();
        if ww != 0.0 {
            k.iter_mut().for_each(|w| *w /= ww);
        }
        for (x, w) in k.iter().enumerate() {
            let fixed = w * (1u32 << PRECISION_BITS) as f64;
            kk[xx * ksize + x] = if *w < 0.0 {
                (fixed - 0.5) as i32
            } else {
                (fixed + 0.5) as i32
            };
        }
        bounds.push((xmin, xmax));
    }
    (ksize, bounds, kk)
}

fn clip8(ss: i32) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Resizes `rgb` (`w` x `h`, 3 bytes a pixel) to `ow` x `oh`.
pub fn resize(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let round = 1i32 << (PRECISION_BITS - 1);
    let (kx, xb, xk) = coefficients(w, ow);
    let mut tmp = vec![0u8; ow * h * 3];
    for y in 0..h {
        for (xx, &(xmin, xmax)) in xb.iter().enumerate() {
            let k = &xk[xx * kx..];
            for c in 0..3 {
                let mut ss = round;
                for x in 0..xmax {
                    ss += rgb[(y * w + x + xmin) * 3 + c] as i32 * k[x];
                }
                tmp[(y * ow + xx) * 3 + c] = clip8(ss);
            }
        }
    }
    let (ky, yb, yk) = coefficients(h, oh);
    let mut out = vec![0u8; ow * oh * 3];
    for (yy, &(ymin, ymax)) in yb.iter().enumerate() {
        let k = &yk[yy * ky..];
        for i in 0..ow * 3 {
            let mut ss = round;
            for y in 0..ymax {
                ss += tmp[(y + ymin) * ow * 3 + i] as i32 * k[y];
            }
            out[yy * ow * 3 + i] = clip8(ss);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_colour_stays_flat() {
        let img: Vec<u8> = std::iter::repeat_n([200u8, 30, 90], 64 * 64)
            .flatten()
            .collect();
        let out = resize(&img, 64, 64, 16, 16);
        assert!(out.chunks(3).all(|p| p == [200, 30, 90]));
    }

    #[test]
    fn weights_sum_to_one_in_fixed_point() {
        let (ksize, bounds, kk) = coefficients(2048, 512);
        for (i, &(_, n)) in bounds.iter().enumerate() {
            let sum: i32 = kk[i * ksize..i * ksize + n].iter().sum();
            assert!((sum - (1 << PRECISION_BITS)).abs() < 16, "{sum}");
        }
    }
}
