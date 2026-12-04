//! MoveNet MultiPose decoding: the model's four quantized heads -> poses.
//!
//! The NPU model (tools/npu/movenet) is cut after its head convolutions; the
//! CenterNet-style decoding that followed in Google's graph runs here:
//! person centres are 3x3 peaks of the centre heatmap, each keypoint starts
//! from the centre's regressed offset and snaps to the keypoint heatmap
//! (weighted by inverse distance), then gets the sub-cell offset. A port of
//! MoveNetEngine.decode (Java) that gives bit-identical results (the same
//! float operations in the same order; tested against dumps of the Java
//! decoder).
//!
//! Poses come out in BlazePose's 33-landmark layout as `[x, y, visibility]`
//! per landmark, upright normalized; landmarks MoveNet lacks stay zero.

/// COCO keypoints.
pub const KEYPOINTS: usize = 17;
/// Floats per pose: 33 landmarks x (x, y, visibility).
pub const POSE_FLOATS: usize = 33 * 3;
const CENTER_THRESHOLD: f32 = 0.1;
const MIN_PERSON_SCORE: f32 = 0.2;
pub(crate) const MAX_CANDIDATES: usize = 6;
/// Keypoint search radius around the regressed position, in heatmap cells.
pub(crate) const WINDOW: i32 = 8;
pub(crate) const DIST_OFFSET: f32 = 1.8;

/// COCO keypoint -> BlazePose landmark index.
pub(crate) const TO_BLAZEPOSE: [usize; KEYPOINTS] = [
    0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
];

/// BlazePose landmark -> (x, y) offset in torso lengths, x divided by the
/// frame's aspect ratio (CocoPose.java; fitted by tools/pose-eval: fit-offsets).
const JOINT_OFFSETS: [(usize, f32, f32); 13] = [
    (0, -0.005233, -0.022141),
    (11, -0.003704, -0.042692),
    (12, -0.030557, -0.044667),
    (13, -0.010332, -0.026039),
    (14, -0.022186, -0.024536),
    (15, -0.025353, -0.019571),
    (16, -0.013128, -0.019250),
    (23, 0.017314, -0.053299),
    (24, -0.004606, -0.050590),
    (25, 0.006435, -0.020032),
    (26, 0.001005, -0.021455),
    (27, 0.003291, -0.004370),
    (28, -0.002884, -0.006553),
];

/// A head's quantization: real value = (q - zero) * scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quant {
    pub scale: f32,
    pub zero: i32,
}

/// Lookup tables from a quantized byte to its value.
fn lut(q: Quant, sigmoid: bool) -> [f32; 256] {
    std::array::from_fn(|i| {
        let v = (i as i32 - q.zero) as f32 * q.scale;
        if sigmoid {
            (1.0 / (1.0 + (-(v as f64)).exp())) as f32
        } else {
            v
        }
    })
}

/// The decoder for one model's output shapes and quantization.
pub struct Decoder {
    grid_w: usize,
    grid_h: usize,
    reg_w: usize,
    reg_h: usize,
    center_sigmoid: [f32; 256],
    heatmap_sigmoid: [f32; 256],
    offset_value: [f32; 256],
    regress_value: [f32; 256],
    /// Smallest quantized centre value above CENTER_THRESHOLD (256: none).
    center_min: u16,
}

/// The four heads, NCHW uint8, as the model wrote them.
pub struct Heads<'a> {
    pub center: &'a [u8],
    pub heatmap: &'a [u8],
    pub offset: &'a [u8],
    pub regress: &'a [u8],
}

impl Decoder {
    /// `grid` = the centre heatmap's (width, height); `reg` = the pooled
    /// regression head's; quantization of centre, heatmap, offset, regress.
    pub fn new(
        grid: (usize, usize),
        reg: (usize, usize),
        center: Quant,
        heatmap: Quant,
        offset: Quant,
        regress: Quant,
    ) -> Result<Decoder, String> {
        if reg.1 * 2 < grid.1 || reg.0 * 2 < grid.0 {
            return Err(
                "the decoder expects the regression head pooled 2x (tools/onnx-edit slim)".into(),
            );
        }
        let center_sigmoid = lut(center, true);
        let mut center_min = 256u16;
        let mut q = 255i32;
        while q >= 0 && center_sigmoid[q as usize] > CENTER_THRESHOLD {
            center_min = q as u16;
            q -= 1;
        }
        Ok(Decoder {
            grid_w: grid.0,
            grid_h: grid.1,
            reg_w: reg.0,
            reg_h: reg.1,
            center_sigmoid,
            heatmap_sigmoid: lut(heatmap, true),
            offset_value: lut(offset, false),
            regress_value: lut(regress, false),
            center_min,
        })
    }

    /// Up to `max_poses` people, strongest first; `aspect` is the upright
    /// frame's width / height.
    pub fn decode(&self, h: &Heads, max_poses: usize, aspect: f32) -> Vec<[f32; POSE_FLOATS]> {
        let (gw, gh) = (self.grid_w, self.grid_h);
        // Person centres: 3x3 local maxima of the centre heatmap.
        let mut peaks: Vec<(u8, usize, usize)> = Vec::new();
        for y in 0..gh {
            for x in 0..gw {
                let v = h.center[y * gw + x];
                if (v as u16) < self.center_min || !self.is_peak(h.center, v, y, x) {
                    continue;
                }
                peaks.push((v, y, x));
            }
        }
        // Stable, like Java's List.sort: equal peaks keep scan order.
        peaks.sort_by(|a, b| b.0.cmp(&a.0));
        let mut poses = Vec::new();
        for &(v, y, x) in peaks.iter().take(MAX_CANDIDATES) {
            if poses.len() >= max_poses {
                break;
            }
            if self.center_sigmoid[v as usize] < MIN_PERSON_SCORE {
                break;
            }
            poses.push(self.person(h, y, x, aspect));
        }
        poses
    }

    /// 3x3 local maximum; ties go to the first cell in scan order (on the
    /// 8-bit centre map neighbouring cells often share the top value).
    fn is_peak(&self, center: &[u8], v: u8, y: usize, x: usize) -> bool {
        let (gw, gh) = (self.grid_w as i32, self.grid_h as i32);
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let (yy, xx) = (y as i32 + dy, x as i32 + dx);
                if yy < 0 || yy >= gh || xx < 0 || xx >= gw || (dy == 0 && dx == 0) {
                    continue;
                }
                let n = center[(yy * gw + xx) as usize];
                let earlier = dy < 0 || (dy == 0 && dx < 0);
                if n > v || (earlier && n == v) {
                    return false;
                }
            }
        }
        true
    }

    fn person(&self, h: &Heads, cy: usize, cx: usize, aspect: f32) -> [f32; POSE_FLOATS] {
        let (gw, gh, rw, rh) = (self.grid_w, self.grid_h, self.reg_w, self.reg_h);
        let at = |b: &[u8], ch: usize, y: usize, x: usize, hh: usize, ww: usize| {
            b[(ch * hh + y) * ww + x]
        };
        let mut pose = [0.0f32; POSE_FLOATS];
        // The regression is pooled 2x: read its cell, relative to the cell's centre.
        let (ry0, rx0) = ((cy / 2).min(rh - 1), (cx / 2).min(rw - 1));
        let (by, bx) = ((2 * ry0) as f32 + 0.5, (2 * rx0) as f32 + 0.5);
        for k in 0..KEYPOINTS {
            let ry = by + self.regress_value[at(h.regress, 2 * k, ry0, rx0, rh, rw) as usize];
            let rx = bx + self.regress_value[at(h.regress, 2 * k + 1, ry0, rx0, rh, rw) as usize];
            // Round half to even, like the reference decoder (Python round).
            let (cy0, cx0) = (ry.round_ties_even() as i32, rx.round_ties_even() as i32);
            let y0 = (cy0 - WINDOW).clamp(0, gh as i32 - 1);
            let y1 = (cy0 + WINDOW + 1).clamp(y0 + 1, gh as i32);
            let x0 = (cx0 - WINDOW).clamp(0, gw as i32 - 1);
            let x1 = (cx0 + WINDOW + 1).clamp(x0 + 1, gw as i32);
            let mut best = -1.0f32;
            let (mut iy, mut ix) = (y0 as usize, x0 as usize);
            let plane = k * gh * gw;
            for y in y0..y1 {
                let dy2 = (y as f32 - ry) * (y as f32 - ry);
                let row = plane + y as usize * gw;
                for x in x0..x1 {
                    let d = ((dy2 + (x as f32 - rx) * (x as f32 - rx)) as f64).sqrt() as f32;
                    let w = self.heatmap_sigmoid[h.heatmap[row + x as usize] as usize]
                        / (d + DIST_OFFSET);
                    if w > best {
                        best = w;
                        iy = y as usize;
                        ix = x as usize;
                    }
                }
            }
            let y = iy as f32 + self.offset_value[at(h.offset, 2 * k, iy, ix, gh, gw) as usize];
            let x = ix as f32 + self.offset_value[at(h.offset, 2 * k + 1, iy, ix, gh, gw) as usize];
            let j = TO_BLAZEPOSE[k] * 3;
            pose[j] = x / gw as f32;
            pose[j + 1] = y / gh as f32;
            pose[j + 2] = self.heatmap_sigmoid[at(h.heatmap, k, iy, ix, gh, gw) as usize];
        }
        apply_joint_offsets(&mut pose, aspect);
        pose
    }
}

/// Moves COCO joint positions to BlazePose's (CocoPose.applyJointOffsets).
pub(crate) fn apply_joint_offsets(pose: &mut [f32; POSE_FLOATS], aspect: f32) {
    let (sx, sy) = (
        (pose[11 * 3] + pose[12 * 3]) / 2.0,
        (pose[11 * 3 + 1] + pose[12 * 3 + 1]) / 2.0,
    );
    let (hx, hy) = (
        (pose[23 * 3] + pose[24 * 3]) / 2.0,
        (pose[23 * 3 + 1] + pose[24 * 3 + 1]) / 2.0,
    );
    let torso = (((sx - hx) * aspect) as f64).hypot((sy - hy) as f64) as f32;
    for &(i, ox, oy) in &JOINT_OFFSETS {
        let j = i * 3;
        pose[j] -= ox / aspect * torso;
        pose[j + 1] -= oy * torso;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic person: one centre peak, keypoint peaks where the
    /// regression points.
    #[test]
    fn finds_a_synthetic_person() {
        let (gw, gh, rw, rh) = (16, 12, 8, 6);
        let q = Quant {
            scale: 0.1,
            zero: 128,
        };
        let d = Decoder::new((gw, gh), (rw, rh), q, q, q, q).unwrap();
        let mut center = vec![0u8; gw * gh];
        center[6 * gw + 8] = 255;
        let mut heatmap = vec![0u8; KEYPOINTS * gw * gh];
        for k in 0..KEYPOINTS {
            heatmap[k * gw * gh + 6 * gw + 8] = 255;
        }
        let offset = vec![128u8; 2 * KEYPOINTS * gw * gh];
        let regress = vec![128u8; 2 * KEYPOINTS * rw * rh];
        let poses = d.decode(
            &Heads {
                center: &center,
                heatmap: &heatmap,
                offset: &offset,
                regress: &regress,
            },
            4,
            16.0 / 9.0,
        );
        assert_eq!(poses.len(), 1);
        // The nose (landmark 0) at the peak cell, before the small joint offset.
        assert!((poses[0][0] - 8.0 / 16.0).abs() < 0.01);
        assert!(poses[0][2] > 0.9);
    }

    /// Bit-identical to the Java decoder on frames it dumped
    /// (`--ez dumpmovenet true`; set MOVENET_DUMP to the pulled folder).
    #[test]
    fn matches_the_java_decoder() {
        let Ok(dir) = std::env::var("MOVENET_DUMP") else {
            eprintln!("MOVENET_DUMP not set: skipped");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
        let num = |key: &str| -> f64 {
            meta.lines()
                .find_map(|l| l.strip_prefix(&format!("{key} ")))
                .unwrap_or_else(|| panic!("{key}"))
                .trim()
                .parse()
                .unwrap()
        };
        let quant = |name: &str| Quant {
            scale: num(&format!("{name}_scale")) as f32,
            zero: num(&format!("{name}_zero_point")) as i32,
        };
        let d = Decoder::new(
            (num("grid_w") as usize, num("grid_h") as usize),
            (num("reg_w") as usize, num("reg_h") as usize),
            quant("center"),
            quant("kpt_heatmap"),
            quant("kpt_offset"),
            quant("kpt_regress"),
        )
        .unwrap();
        let aspect = num("aspect") as f32;
        let mut frames = 0;
        let mut people = 0;
        for i in 0.. {
            let Ok(center) = std::fs::read(dir.join(format!("{i}_center.bin"))) else {
                break;
            };
            let heatmap = std::fs::read(dir.join(format!("{i}_kpt_heatmap.bin"))).unwrap();
            let offset = std::fs::read(dir.join(format!("{i}_kpt_offset.bin"))).unwrap();
            let regress = std::fs::read(dir.join(format!("{i}_kpt_regress.bin"))).unwrap();
            let java: Vec<u32> = std::fs::read(dir.join(format!("{i}_poses.bin")))
                .unwrap()
                .chunks_exact(4)
                .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let max = num("max_poses") as usize;
            let rust = d.decode(
                &Heads {
                    center: &center,
                    heatmap: &heatmap,
                    offset: &offset,
                    regress: &regress,
                },
                max,
                aspect,
            );
            let rust: Vec<u32> = rust.iter().flatten().map(|v| v.to_bits()).collect();
            assert_eq!(rust.len(), java.len(), "frame {i}: pose count");
            assert_eq!(rust, java, "frame {i}: values differ");
            frames += 1;
            people += java.len() / POSE_FLOATS;
        }
        assert!(frames > 0, "no frames in {dir:?}");
        eprintln!("{frames} frames, {people} people: identical");
    }
}
