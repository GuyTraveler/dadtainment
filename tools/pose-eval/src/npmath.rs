//! numpy's float32 `np.exp` (its AVX2/AVX-512 kernel: Cody-Waite range
//! reduction, a rational minimax approximation, fused multiply-adds), so
//! sigmoids computed here round as the Python pipeline's did.

/// np.exp on a float32 (x86-64 with FMA, numpy 2.x). The constants are
/// numpy's literals, as written there.
#[allow(clippy::excessive_precision)]
pub fn exp_f32(x: f32) -> f32 {
    const XMAX: f32 = 88.72283935546875;
    const XMIN: f32 = -103.972_084;
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= XMAX {
        return f32::INFINITY;
    }
    if x <= XMIN {
        return 0.0;
    }
    const C1: f32 = -6.931_457_52e-1;
    const C2: f32 = -1.428_606_77e-6;
    const P0: f32 = 9.999_999_999_980_870_924_916e-1;
    const P1: f32 = 7.257_664_613_233_124_478_488e-1;
    const P2: f32 = 2.473_615_434_895_520_810_817e-1;
    const P3: f32 = 5.114_512_081_637_298_353_406e-2;
    const P4: f32 = 6.757_896_990_527_504_603_057e-3;
    const P5: f32 = 5.082_762_527_590_693_718_096e-4;
    const Q0: f32 = 1.0;
    const Q1: f32 = -2.742_335_390_411_667_452_936e-1;
    const Q2: f32 = 2.159_509_375_685_829_852_307e-2;
    const MAGIC: f32 = 12_582_912.0;
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    let q = x.mul_add(LOG2E, MAGIC) - MAGIC;
    let mut r = q.mul_add(C1, x);
    r = q.mul_add(C2, r);
    r = q.mul_add(0.0, r);
    let mut num = P5.mul_add(r, P4);
    num = num.mul_add(r, P3);
    num = num.mul_add(r, P2);
    num = num.mul_add(r, P1);
    num = num.mul_add(r, P0);
    let mut den = Q2.mul_add(r, Q1);
    den = den.mul_add(r, Q0);
    let poly = num / den;
    // poly * 2^q by adding q to the exponent bits (denormals: split).
    let qi = q as i32;
    if q <= -125.0 {
        let diff = -(q - -125.0);
        let two = (1i32 << (diff.round_ties_even() as i32)) as f32;
        let p = f32::from_bits((poly.to_bits() as i32).wrapping_add(-125 << 23) as u32);
        return p / two;
    }
    f32::from_bits((poly.to_bits() as i32).wrapping_add(qi << 23) as u32)
}

/// numpy's float32 `1 / (1 + np.exp(-x))`.
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + exp_f32(-x))
}

#[cfg(test)]
mod tests {
    #[test]
    fn exp_rounds_as_numpy() {
        // Values np.exp gave (float32, numpy 2.2.6, AVX2): one that a plain
        // multiply before rounding the quadrant got wrong, and simple ones.
        assert_eq!(
            super::exp_f32(42.62855).to_bits(),
            3.2609544e18f32.to_bits()
        );
        assert_eq!(super::exp_f32(0.0), 1.0);
        assert_eq!(super::exp_f32(-200.0), 0.0);
        assert_eq!(super::exp_f32(100.0), f32::INFINITY);
    }
}
