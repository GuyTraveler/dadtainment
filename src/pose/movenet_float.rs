//! MoveNet MultiPose decoding for the float model (LiteRT: Google Tensor,
//! other GPUs): the same CenterNet-style decoding as movenet.rs, on the
//! float32 NHWC heads of the LiteRT model (onnx-edit litert-model), with
//! the thresholds on raw logits. A port of LiteRtMoveNetEngine.decode
//! (Java): the same operations in the same order.

use super::movenet::{
    DIST_OFFSET, KEYPOINTS, MAX_CANDIDATES, POSE_FLOATS, TO_BLAZEPOSE, WINDOW, apply_joint_offsets,
};

/// logit(0.1) and logit(0.2): centre peaks are found on the raw logits.
const CENTER_THRESHOLD: f32 = -2.197_224_6;
const MIN_PERSON_SCORE: f32 = -1.386_294_4;

/// The heads of one frame, float32 NHWC: [y][x][channel].
pub struct FloatHeads<'a> {
    pub center: &'a [f32],
    pub heatmap: &'a [f32],
    pub offset: &'a [f32],
    pub regress: &'a [f32],
}

/// The decoder for one model's grid (centre/heatmap/offsets) and pooled
/// regression grid sizes.
#[derive(Clone, Copy, Debug)]
pub struct FloatDecoder {
    pub grid_w: usize,
    pub grid_h: usize,
    pub reg_w: usize,
    pub reg_h: usize,
}

fn sigmoid(v: f32) -> f32 {
    (1.0 / (1.0 + (-(v as f64)).exp())) as f32
}

impl FloatDecoder {
    pub fn new(grid: (usize, usize), reg: (usize, usize)) -> Result<FloatDecoder, String> {
        let d = FloatDecoder {
            grid_w: grid.0,
            grid_h: grid.1,
            reg_w: reg.0,
            reg_h: reg.1,
        };
        if d.reg_h * 2 < d.grid_h || d.reg_w * 2 < d.grid_w {
            return Err(
                "decode expects the regression head pooled 2x (tools/onnx-edit slim)".into(),
            );
        }
        Ok(d)
    }

    /// Up to `max_poses` people, strongest first; `aspect` = frame width / height.
    pub fn decode(&self, h: &FloatHeads, max_poses: usize, aspect: f32) -> Vec<[f32; POSE_FLOATS]> {
        let (gw, gh) = (self.grid_w, self.grid_h);
        // Person centres: 3x3 local maxima of the centre heatmap.
        let mut peaks: Vec<(usize, usize)> = Vec::new();
        for y in 0..gh {
            for x in 0..gw {
                if h.center[y * gw + x] >= CENTER_THRESHOLD && self.is_peak(h.center, y, x) {
                    peaks.push((y, x));
                }
            }
        }
        // Stable, strongest first (as Java's List.sort).
        peaks.sort_by(|a, b| h.center[b.0 * gw + b.1].total_cmp(&h.center[a.0 * gw + a.1]));
        let mut poses = Vec::new();
        for &(y, x) in peaks.iter().take(MAX_CANDIDATES) {
            if poses.len() >= max_poses {
                break;
            }
            if h.center[y * gw + x] < MIN_PERSON_SCORE {
                break;
            }
            poses.push(self.person(h, y, x, aspect));
        }
        poses
    }

    /// 3x3 local maximum; ties go to the first cell in scan order.
    fn is_peak(&self, center: &[f32], y: usize, x: usize) -> bool {
        let (gw, gh) = (self.grid_w as i32, self.grid_h as i32);
        let v = center[y * self.grid_w + x];
        for dy in -1..=1i32 {
            for dx in -1..=1i32 {
                let (yy, xx) = (y as i32 + dy, x as i32 + dx);
                if yy < 0 || yy >= gh || xx < 0 || xx >= gw || (dy == 0 && dx == 0) {
                    continue;
                }
                let n = center[yy as usize * self.grid_w + xx as usize];
                let earlier = dy < 0 || (dy == 0 && dx < 0);
                if n > v || (earlier && n == v) {
                    return false;
                }
            }
        }
        true
    }

    fn person(&self, h: &FloatHeads, cy: usize, cx: usize, aspect: f32) -> [f32; POSE_FLOATS] {
        let (gw, gh) = (self.grid_w as i32, self.grid_h as i32);
        let mut pose = [0.0f32; POSE_FLOATS];
        // The regression is pooled 2x: read its cell, relative to the cell's centre.
        let (ry0, rx0) = ((cy / 2).min(self.reg_h - 1), (cx / 2).min(self.reg_w - 1));
        let (by, bx) = (2.0 * ry0 as f32 + 0.5, 2.0 * rx0 as f32 + 0.5);
        let reg_cell = (ry0 * self.reg_w + rx0) * 2 * KEYPOINTS;
        for k in 0..KEYPOINTS {
            let ry = by + h.regress[reg_cell + 2 * k];
            let rx = bx + h.regress[reg_cell + 2 * k + 1];
            // Round half to even, like the reference decoder (Python round).
            let (cy0, cx0) = (ry.round_ties_even() as i32, rx.round_ties_even() as i32);
            let y0 = (cy0 - WINDOW).clamp(0, gh - 1);
            let y1 = (cy0 + WINDOW + 1).clamp(y0 + 1, gh);
            let x0 = (cx0 - WINDOW).clamp(0, gw - 1);
            let x1 = (cx0 + WINDOW + 1).clamp(x0 + 1, gw);
            let mut best = -1.0f32;
            let (mut iy, mut ix) = (y0 as usize, x0 as usize);
            for y in y0..y1 {
                let dy2 = (y as f32 - ry) * (y as f32 - ry);
                for x in x0..x1 {
                    let d = ((dy2 + (x as f32 - rx) * (x as f32 - rx)) as f64).sqrt() as f32;
                    let w =
                        sigmoid(h.heatmap[(y as usize * self.grid_w + x as usize) * KEYPOINTS + k])
                            / (d + DIST_OFFSET);
                    if w > best {
                        best = w;
                        iy = y as usize;
                        ix = x as usize;
                    }
                }
            }
            let cell = (iy * self.grid_w + ix) * 2 * KEYPOINTS;
            let y = iy as f32 + h.offset[cell + 2 * k];
            let x = ix as f32 + h.offset[cell + 2 * k + 1];
            let j = TO_BLAZEPOSE[k] * 3;
            pose[j] = x / self.grid_w as f32;
            pose[j + 1] = y / self.grid_h as f32;
            pose[j + 2] = sigmoid(h.heatmap[(iy * self.grid_w + ix) * KEYPOINTS + k]);
        }
        apply_joint_offsets(&mut pose, aspect);
        pose
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_synthetic_person() {
        let (gw, gh, rw, rh) = (16, 12, 8, 6);
        let d = FloatDecoder::new((gw, gh), (rw, rh)).unwrap();
        let mut center = vec![-8.0f32; gw * gh];
        center[6 * gw + 8] = 4.0;
        let mut heatmap = vec![-8.0f32; gw * gh * KEYPOINTS];
        for k in 0..KEYPOINTS {
            heatmap[(6 * gw + 8) * KEYPOINTS + k] = 4.0;
        }
        let offset = vec![0.0f32; gw * gh * 2 * KEYPOINTS];
        let regress = vec![0.0f32; rw * rh * 2 * KEYPOINTS];
        let poses = d.decode(
            &FloatHeads {
                center: &center,
                heatmap: &heatmap,
                offset: &offset,
                regress: &regress,
            },
            4,
            16.0 / 9.0,
        );
        assert_eq!(poses.len(), 1);
        assert!((poses[0][0] - 8.0 / 16.0).abs() < 0.01);
        assert!(poses[0][2] > 0.9);
        // Nobody below the person threshold.
        let quiet = vec![-8.0f32; gw * gh];
        assert!(
            d.decode(
                &FloatHeads {
                    center: &quiet,
                    heatmap: &heatmap,
                    offset: &offset,
                    regress: &regress
                },
                4,
                1.0
            )
            .is_empty()
        );
    }

    #[test]
    fn rejects_an_unpooled_regression() {
        assert!(FloatDecoder::new((16, 12), (4, 3)).is_err());
    }
}
