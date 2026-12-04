//! Scale / zero point arithmetic, step for step as ONNX Runtime's
//! quantization tool (onnxruntime/quantization/quant_utils.py, 1.23.2)
//! does it in numpy: float32 ranges, the scale divided out in float64
//! and rounded to float32, round-half-to-even everywhere.

use crate::model::{INT8, INT16, UINT8, UINT16};

/// A quantized integer type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QType {
    U8,
    I8,
    U16,
    I16,
}

impl QType {
    pub fn parse(s: &str) -> Result<QType, String> {
        Ok(match s {
            "u8" | "uint8" => QType::U8,
            "i8" | "int8" => QType::I8,
            "u16" | "uint16" => QType::U16,
            "i16" | "int16" => QType::I16,
            _ => return Err(format!("{s}: not a quantized type (u8, i8, u16, i16)")),
        })
    }

    /// The ONNX TensorProto element type.
    pub fn onnx(self) -> i32 {
        match self {
            QType::U8 => UINT8,
            QType::I8 => INT8,
            QType::U16 => UINT16,
            QType::I16 => INT16,
        }
    }

    pub fn is_16bit(self) -> bool {
        matches!(self, QType::U16 | QType::I16)
    }

    /// The representable range (ONNX_INT_TYPE_RANGE).
    pub fn full_range(self) -> (i64, i64) {
        match self {
            QType::U8 => (0, 255),
            QType::I8 => (-128, 127),
            QType::U16 => (0, 65535),
            QType::I16 => (-32768, 32767),
        }
    }

    /// get_qmin_qmax_for_qType (without reduce_range).
    pub fn range(self, symmetric: bool) -> (i64, i64) {
        if !symmetric {
            return self.full_range();
        }
        match self {
            QType::U8 => (0, 254),
            QType::I8 => (-127, 127),
            QType::U16 => (0, 65534),
            QType::I16 => (-32767, 32767),
        }
    }

    /// Little-endian bytes of a quantized value.
    pub fn bytes(self, v: i64) -> Vec<u8> {
        match self {
            QType::U8 => vec![v as u8],
            QType::I8 => vec![v as i8 as u8],
            QType::U16 => (v as u16).to_le_bytes().to_vec(),
            QType::I16 => (v as i16).to_le_bytes().to_vec(),
        }
    }
}

/// compute_scale_zp: the zero point and scale mapping [rmin, rmax]
/// (widened to include 0, to `min_real_range`, and made symmetric if
/// asked) onto [qmin, qmax].
pub fn scale_zp(
    rmin: f32,
    rmax: f32,
    qmin: i64,
    qmax: i64,
    symmetric: bool,
    min_real_range: Option<f32>,
) -> (i64, f32) {
    // numpy.minimum / numpy.maximum (NaN propagates).
    let mut rmin = if rmin.is_nan() || rmin < 0.0 {
        rmin
    } else {
        0.0
    };
    let mut rmax = if rmax.is_nan() || rmax > 0.0 {
        rmax
    } else {
        0.0
    };
    if let Some(m) = min_real_range {
        // Python's max(rmax, rmin + m): rmax unless the other is larger.
        let widened = rmin + m;
        if widened > rmax {
            rmax = widened;
        }
    }
    if symmetric {
        let absmax = {
            let (a, b) = (rmin.abs(), rmax.abs());
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.max(b)
            }
        };
        rmin = -absmax;
        rmax = absmax;
    }
    let dr = (rmax - rmin) as f64;
    let dq = qmax as f64 - qmin as f64;
    let scale = dr / dq;
    if scale < f32::MIN_POSITIVE as f64 {
        return (0, 1.0);
    }
    let zp = if symmetric {
        ((qmin + qmax) as f64 / 2.0).round_ties_even()
    } else {
        (qmin as f64 - rmin as f64 / scale).round_ties_even()
    };
    (zp as i64, scale as f32)
}

/// compute_data_quant_params on a flat float32 array.
pub fn data_scale_zp(
    data: &[f32],
    qtype: QType,
    symmetric: bool,
    min_real_range: Option<f32>,
) -> (i64, f32) {
    if data.is_empty() {
        return (0, 1.0);
    }
    let (qmin, qmax) = qtype.range(symmetric);
    scale_zp(
        nan_fold(data, |a, b| a < b),
        nan_fold(data, |a, b| a > b),
        qmin,
        qmax,
        symmetric,
        min_real_range,
    )
}

/// numpy's min / max: NaN if any value is NaN.
fn nan_fold(data: &[f32], better: impl Fn(f32, f32) -> bool) -> f32 {
    let mut out = data[0];
    for &x in data {
        if x.is_nan() {
            return f32::NAN;
        }
        if better(x, out) {
            out = x;
        }
    }
    out
}

/// quantize_nparray: round(x / scale) + zero point in float32, clipped
/// to the type's full range.
pub fn quantize(x: f32, scale: f32, zp: i64, qtype: QType) -> i64 {
    let (lo, hi) = qtype.full_range();
    let v = (x / scale).round_ties_even() + zp as f32;
    v.clamp(lo as f32, hi as f32) as i64
}

/// The int32 bias value: round(bias / scale) in float64, clipped.
pub fn quantize_bias(b: f32, scale: f32) -> i32 {
    let v = (b as f64 / scale as f64).round_ties_even();
    v.clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_int8_weights() {
        // absmax 1.27 over 254 steps; zero point 0.
        let (zp, s) = data_scale_zp(&[-1.27, 0.5], QType::I8, true, Some(1e-4));
        assert_eq!(zp, 0);
        assert_eq!(s, (2.54f32 as f64 / 254.0) as f32);
        assert_eq!(quantize(-1.27, s, zp, QType::I8), -127);
    }

    #[test]
    fn asymmetric_uint16_activations() {
        let (zp, s) = scale_zp(-1.0, 3.0, 0, 65535, false, Some(1e-4));
        assert_eq!(s, (4.0f64 / 65535.0) as f32);
        assert_eq!(zp, (1.0f64 / (4.0f64 / 65535.0)).round_ties_even() as i64);
        // A range narrower than the minimum is widened from rmin.
        let (zp, s) = scale_zp(0.0, 0.0, 0, 65535, false, Some(1e-4));
        assert_eq!((zp, s), (0, (1e-4f32 as f64 / 65535.0) as f32));
    }

    #[test]
    fn rounding_is_half_to_even() {
        assert_eq!(quantize(2.5, 1.0, 0, QType::U8), 2);
        assert_eq!(quantize(3.5, 1.0, 0, QType::U8), 4);
        assert_eq!(quantize(-300.0, 1.0, 0, QType::I8), -128);
        assert_eq!(quantize_bias(5.0, 2.0), 2);
    }
}
