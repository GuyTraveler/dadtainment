//! The BlazePose pipeline on the desktop (MediaPipe's pose detector +
//! landmark model + tracking), float models run by ONNX Runtime: the
//! reference the engine's src/pose/blazepose.rs follows, used to make
//! calibration inputs for the w8a16 quantization and to score models on
//! recordings. Its float arithmetic follows the original Python/numpy
//! pipeline step by step (float32 where numpy computed in float32), so
//! the calibration crops come out the same.
//!
//! Constants follow MediaPipe's pose_detector_graph.cc and
//! pose_landmarks_detector_graph.cc.

use crate::image::{self, Img};
use crate::ortrun::Model;
use std::f64::consts::PI;

pub const DET: usize = 224;
pub const LMK: usize = 256;
const GRACE_FRAMES: u32 = 6;
const CHECK_EVERY: i64 = 10;
const KEEP_PRESENCE: f32 = 0.99;
const SAME_PERSON: f64 = 0.25;
const DET_THRESH: f32 = 0.5;
const PRESENCE_THRESH: f32 = 0.5;
const NMS_THRESH: f32 = 0.3;

/// A number as numpy carried it: a float32 or float64 scalar (it decides
/// the precision of the arithmetic it takes part in).
#[derive(Clone, Copy, Debug)]
pub struct N {
    v: f64,
    f32: bool,
}

impl N {
    fn f32(v: f32) -> N {
        N {
            v: v as f64,
            f32: true,
        }
    }
    fn f64(v: f64) -> N {
        N { v, f32: false }
    }
    /// self - other as numpy: float32 only if both are.
    fn sub(self, o: N) -> f64 {
        if self.f32 && o.f32 {
            (self.v as f32 - o.v as f32) as f64
        } else {
            self.v - o.v
        }
    }
    /// self - python float (a weak scalar: float32 stays float32).
    fn sub_py(self, p: f64) -> N {
        if self.f32 {
            N::f32(self.v as f32 - p as f32)
        } else {
            N::f64(self.v - p)
        }
    }
    fn add_py(self, p: f64) -> N {
        if self.f32 {
            N::f32(self.v as f32 + p as f32)
        } else {
            N::f64(self.v + p)
        }
    }
}

/// Rotated rect in pixels: centre, side, rotation (radians).
#[derive(Clone, Copy, Debug)]
pub struct Rect {
    cx: N,
    cy: N,
    w: f64,
    h: f64,
    rot: f64,
    missed: u32,
    presence: f32,
}

fn ssd_anchors() -> Vec<[f32; 2]> {
    let strides = [8usize, 16, 32, 32, 32];
    let mut anchors = Vec::new();
    let mut i = 0;
    while i < strides.len() {
        let mut j = i;
        let mut per_cell = 0;
        while j < strides.len() && strides[j] == strides[i] {
            per_cell += 2;
            j += 1;
        }
        let fm = DET.div_ceil(strides[i]);
        for y in 0..fm {
            for x in 0..fm {
                for _ in 0..per_cell {
                    anchors.push([
                        ((x as f64 + 0.5) / fm as f64) as f32,
                        ((y as f64 + 0.5) / fm as f64) as f32,
                    ]);
                }
            }
        }
        i = j;
    }
    anchors
}

/// numpy's float32 `1 / (1 + np.exp(-x))`: exp rounded to float32, the
/// rest in float32.
pub fn sigmoid32(x: f32) -> f32 {
    crate::npmath::sigmoid_f32(x)
}

/// numpy's pairwise summation (np.add.reduce of a contiguous array), in
/// the array's own precision.
fn pairwise<T: Copy + std::ops::Add<Output = T> + Default>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        let mut s = T::default();
        for &v in a {
            s = s + v;
        }
        s
    } else if n <= 128 {
        let mut r = [T::default(); 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[i..] {
            s = s + v;
        }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

fn np_sum<T: Copy + std::ops::Add<Output = T> + Default>(a: &[T]) -> T {
    T::default() + pairwise(a)
}

/// AlignmentPointsRectsCalculator (target angle 90 degrees) followed by
/// RectTransformationCalculator (scale 1.25, square).
fn rect_from_points(c: (N, N), s: (N, N)) -> Rect {
    let dx = s.0.sub(c.0);
    let dy = s.1.sub(c.1);
    let size = 2.0 * dx.hypot(dy);
    let mut rot = PI / 2.0 - (-dy).atan2(dx);
    rot = (rot + PI).rem_euclid(2.0 * PI) - PI;
    let side = size * 1.25;
    Rect {
        cx: c.0,
        cy: c.1,
        w: side,
        h: side,
        rot,
        missed: 0,
        presence: 0.0,
    }
}

fn dist(a: &Rect, b: &Rect) -> f64 {
    a.cx.sub(b.cx).hypot(a.cy.sub(b.cy))
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

type Det = (f32, [f32; 4], [[f32; 2]; 4]);

fn weighted_nms(mut dets: Vec<Det>) -> Vec<Det> {
    dets.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = Vec::new();
    while !dets.is_empty() {
        let best = dets[0];
        let (group, rest): (Vec<Det>, Vec<Det>) = dets
            .into_iter()
            .partition(|d| iou(&best.1, &d.1) > NMS_THRESH);
        let wsum: f32 = group.iter().fold(0.0, |s, g| s + g.0);
        let bx: [f32; 4] =
            std::array::from_fn(|k| group.iter().fold(0.0f32, |s, g| s + g.0 * g.1[k]) / wsum);
        let kps: [[f32; 2]; 4] = std::array::from_fn(|k| {
            [
                group.iter().fold(0.0f32, |s, g| s + g.0 * g.2[k][0]) / wsum,
                group.iter().fold(0.0f32, |s, g| s + g.0 * g.2[k][1]) / wsum,
            ]
        });
        out.push((best.0, bx, kps));
        dets = rest;
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
pub enum Confirm {
    /// Track on the landmark presence; the detector every CHECK_EVERY frames.
    Hybrid,
    /// The detector every frame, tracks kept while a detection is near.
    Every,
    /// The detector only while fewer people are tracked than wanted.
    Off,
}

pub struct BlazePose<'a> {
    det: &'a mut Model,
    lmk: &'a mut Model,
    det_out: (usize, usize),
    lmk_out: (usize, usize, Option<usize>),
    anchors: Vec<[f32; 2]>,
    pub num_poses: usize,
    pub tiles: i64,
    pub nearest: bool,
    pub confirm: Confirm,
    tracked: Vec<Rect>,
    frame: i64,
    pub detector_runs: usize,
    /// Model inputs seen, for calibration (detector float32 inputs; crops).
    pub calib: Option<(
        std::io::BufWriter<std::fs::File>,
        std::io::BufWriter<std::fs::File>,
    )>,
    pub calib_counts: (usize, usize),
}

fn shape_of(m: &Model, i: usize) -> Vec<i64> {
    m.outputs[i].shape.clone()
}

impl<'a> BlazePose<'a> {
    pub fn new(
        det: &'a mut Model,
        lmk: &'a mut Model,
        refine: bool,
    ) -> Result<BlazePose<'a>, String> {
        // Outputs by shape: boxes [1,2254,12] / scores [1,2254,1];
        // landmarks [1,195] / presence [1,1] / heatmap [1,64,64,39].
        let find = |m: &Model, f: &dyn Fn(&[i64]) -> bool| {
            (0..m.outputs.len()).find(|&i| f(&shape_of(m, i)))
        };
        let bi = find(det, &|s| s.last() == Some(&12)).ok_or("detector: no [.., 12] output")?;
        let si = find(det, &|s| s.last() == Some(&1)).ok_or("detector: no [.., 1] output")?;
        let li = find(lmk, &|s| s == [1, 195]).ok_or("landmarks: no [1, 195] output")?;
        let fi = find(lmk, &|s| s == [1, 1]).ok_or("landmarks: no [1, 1] output")?;
        let hi = if refine {
            find(lmk, &|s| s == [1, 64, 64, 39])
        } else {
            None
        };
        Ok(BlazePose {
            det,
            lmk,
            det_out: (bi, si),
            lmk_out: (li, fi, hi),
            anchors: ssd_anchors(),
            num_poses: 1,
            tiles: 3,
            nearest: false,
            confirm: Confirm::Hybrid,
            tracked: Vec::new(),
            frame: -1,
            detector_runs: 0,
            calib: None,
            calib_counts: (0, 0),
        })
    }

    /// (score, 4 keypoints in image pixels), best first.
    fn detect(&mut self, img: &Img) -> Result<Vec<(f32, [[f32; 2]; 4])>, String> {
        let (w, h) = (img.width, img.height);
        let s = DET as f64 / w.max(h) as f64;
        let nw = (w as f64 * s).round_ties_even() as usize;
        let nh = (h as f64 * s).round_ties_even() as usize;
        let pad_x = (DET as f64 - nw as f64) / 2.0;
        let pad_y = (DET as f64 - nh as f64) / 2.0;
        let resized = image::resize_linear(img, nw, nh);
        let ox = pad_x.round_ties_even() as usize;
        let oy = pad_y.round_ties_even() as usize;
        let mut x = vec![0f32; DET * DET * 3];
        for y in 0..nh {
            for xx in 0..nw {
                for c in 0..3 {
                    x[((oy + y) * DET + ox + xx) * 3 + c] =
                        resized.data[(y * nw + xx) * 3 + c] as f32 / 127.5 - 1.0;
                }
            }
        }
        if let Some((f, _)) = self.calib.as_mut() {
            use std::io::Write;
            f.write_all(&crate::rec::f32_bytes(&x))
                .map_err(|e| e.to_string())?;
            self.calib_counts.0 += 1;
        }
        let u8x: Vec<u8> = x
            .iter()
            .map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8)
            .collect();
        let outs = self.det.run(&[1, DET, DET, 3], Some(&x), Some(&u8x))?;
        self.detector_runs += 1;
        let (boxes, scores) = (&outs[self.det_out.0].values, &outs[self.det_out.1].values);
        let mut dets = Vec::new();
        for (i, a) in self.anchors.iter().enumerate() {
            let sc = sigmoid32(scores[i].clamp(-100.0, 100.0));
            if sc < DET_THRESH {
                continue;
            }
            let r = &boxes[i * 12..i * 12 + 12];
            let d = DET as f32;
            let (cx, cy) = (r[0] / d + a[0], r[1] / d + a[1]);
            let (bw, bh) = (r[2] / d, r[3] / d);
            let kps: [[f32; 2]; 4] =
                std::array::from_fn(|k| [r[4 + 2 * k] / d + a[0], r[5 + 2 * k] / d + a[1]]);
            dets.push((
                sc,
                [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
                kps,
            ));
        }
        let dets = weighted_nms(dets);
        let (px, py, s32) = (pad_x as f32, pad_y as f32, s as f32);
        Ok(dets
            .into_iter()
            .take(self.num_poses)
            .map(|(score, _, kps)| {
                (
                    score,
                    kps.map(|p| {
                        [
                            (p[0] * DET as f32 - px) / s32,
                            (p[1] * DET as f32 - py) / s32,
                        ]
                    }),
                )
            })
            .collect())
    }

    /// (presence, 33 x [x, y, vis] image-normalized, next frame's ROI).
    fn landmarks(&mut self, img: &Img, r: &Rect) -> Result<(f32, [f32; 99], Rect), String> {
        let (w, h) = (img.width, img.height);
        let (c, sn) = (r.rot.cos(), r.rot.sin());
        let (sx, sy) = (r.w / LMK as f64, r.h / LMK as f64);
        let m = [
            c * sx,
            -sn * sy,
            r.cx.sub_py(c * sx * LMK as f64 / 2.0)
                .add_py(sn * sy * LMK as f64 / 2.0)
                .v,
            sn * sx,
            c * sy,
            r.cy.sub_py(sn * sx * LMK as f64 / 2.0)
                .sub_py(c * sy * LMK as f64 / 2.0)
                .v,
        ];
        let crop = if self.nearest {
            image::warp_affine_inv_nearest(img, &m, LMK, LMK)
        } else {
            image::warp_affine_inv(img, &m, LMK, LMK)
        };
        if let Some((_, f)) = self.calib.as_mut() {
            use std::io::Write;
            f.write_all(&crop.data).map_err(|e| e.to_string())?;
            self.calib_counts.1 += 1;
        }
        let x: Vec<f32> = crop.data.iter().map(|&b| b as f32 / 255.0).collect();
        let u8x: Vec<u8> = x
            .iter()
            .map(|v| (v * 255.0).round_ties_even() as u8)
            .collect();
        let outs = self.lmk.run(&[1, LMK, LMK, 3], Some(&x), Some(&u8x))?;
        let (li, fi, hi) = self.lmk_out;
        let presence = outs[fi].values[0];
        let mut lm: Vec<f32> = outs[li].values.clone();
        if let Some(hi) = hi {
            refine_from_heatmap(&mut lm, &outs[hi].values);
        }
        let img_xy: Vec<[f64; 2]> = (0..39)
            .map(|i| {
                let (u, v) = (lm[i * 5] as f64, lm[i * 5 + 1] as f64);
                // uv @ m.T as OpenBLAS dgemm accumulates it (fused multiply-adds).
                [
                    v.mul_add(m[1], u * m[0]) + m[2],
                    v.mul_add(m[4], u * m[3]) + m[5],
                ]
            })
            .collect();
        let mut out = [0f32; 99];
        for i in 0..33 {
            out[3 * i] = (img_xy[i][0] / w as f64) as f32;
            out[3 * i + 1] = (img_xy[i][1] / h as f64) as f32;
            out[3 * i + 2] = sigmoid32(lm[i * 5 + 3]);
        }
        let next = rect_from_points(
            (N::f64(img_xy[33][0]), N::f64(img_xy[33][1])),
            (N::f64(img_xy[34][0]), N::f64(img_xy[34][1])),
        );
        Ok((presence, out, next))
    }

    fn rects_of(found: &[(f32, [[f32; 2]; 4])]) -> Vec<Rect> {
        found
            .iter()
            .map(|(_, k)| {
                rect_from_points(
                    (N::f32(k[0][0]), N::f32(k[0][1])),
                    (N::f32(k[1][0]), N::f32(k[1][1])),
                )
            })
            .collect()
    }

    /// One upright RGB frame -> poses (33 x [x, y, vis] each).
    pub fn process(&mut self, img: &Img) -> Result<Vec<[f32; 99]>, String> {
        self.frame += 1;
        let mut rects: Vec<Rect>;
        match self.confirm {
            Confirm::Hybrid => {
                rects = self.tracked.clone();
                let mut every = if rects.is_empty() {
                    (CHECK_EVERY / 2).max(1)
                } else {
                    CHECK_EVERY
                };
                let mut region: Option<(i64, i64)> = None;
                let found;
                let run;
                if self.num_poses > 1 {
                    // One detector window per check, cycling through the tiles.
                    every = (every / self.tiles).max(1);
                    run = self.frame % every == 0;
                    if run {
                        let (w, h) = (img.width as i64, img.height as i64);
                        let side = w.min(h);
                        let tile = (self.frame / every) % self.tiles;
                        let x0 = if w > side {
                            if self.tiles == 1 {
                                return Err("--tiles 1: division by zero (as the original)".into());
                            }
                            (tile as f64 * (w - side) as f64 / (self.tiles - 1) as f64)
                                .round_ties_even() as i64
                        } else {
                            0
                        };
                        region = Some((x0, x0 + side));
                        let sub = crop_cols(img, x0 as usize, side as usize);
                        found = self
                            .detect(&sub)?
                            .into_iter()
                            .map(|(s, k)| (s, k.map(|p| [p[0] + x0 as f32, p[1]])))
                            .collect::<Vec<_>>();
                    } else {
                        found = Vec::new();
                    }
                } else {
                    run = self.frame % every == 0;
                    found = if run { self.detect(img)? } else { Vec::new() };
                }
                if run {
                    let dets = Self::rects_of(&found);
                    let near = |a: &Rect, b: &Rect| dist(a, b) < SAME_PERSON * a.w.max(b.w);
                    let outside = |t: &Rect| match region {
                        Some((a, b)) => !((a as f64) <= t.cx.v && t.cx.v < b as f64),
                        None => false,
                    };
                    rects.retain(|t| {
                        outside(t) || dets.iter().any(|d| near(t, d)) || t.presence >= KEEP_PRESENCE
                    });
                    for d in &dets {
                        if rects.len() < self.num_poses && !rects.iter().any(|r| near(d, r)) {
                            rects.push(*d);
                        }
                    }
                }
            }
            Confirm::Every => {
                let found = self.detect(img)?;
                let dets = Self::rects_of(&found);
                rects = Vec::new();
                for t in self.tracked.clone() {
                    let mut t = t;
                    if dets.iter().any(|d| dist(d, &t) < 0.5 * t.w.max(d.w)) {
                        t.missed = 0;
                        rects.push(t);
                    } else if t.missed < GRACE_FRAMES {
                        t.missed += 1;
                        rects.push(t);
                    }
                }
                for d in &dets {
                    if rects.len() >= self.num_poses {
                        break;
                    }
                    if rects.iter().all(|r| dist(d, r) > 0.5 * r.w.max(d.w)) {
                        rects.push(*d);
                    }
                }
            }
            Confirm::Off => {
                rects = self.tracked.clone();
                if rects.len() < self.num_poses {
                    let found = self.detect(img)?;
                    for r in Self::rects_of(&found) {
                        if rects.iter().all(|t| dist(&r, t) > 0.25 * r.w) {
                            rects.push(r);
                        }
                        if rects.len() >= self.num_poses {
                            break;
                        }
                    }
                }
            }
        }
        let mut poses = Vec::new();
        let mut tracked: Vec<Rect> = Vec::new();
        for rect in rects {
            let (presence, lms, mut nxt) = self.landmarks(img, &rect)?;
            if self.confirm == Confirm::Every || presence >= PRESENCE_THRESH {
                if tracked
                    .iter()
                    .any(|t| dist(&nxt, t) < SAME_PERSON * nxt.w.max(t.w))
                {
                    continue;
                }
                poses.push(lms);
                nxt.missed = rect.missed;
                nxt.presence = presence;
                tracked.push(nxt);
            }
        }
        self.tracked = tracked;
        Ok(poses)
    }
}

/// Columns x0..x0+w of an image (numpy's img[:, x0:x0 + w]).
fn crop_cols(img: &Img, x0: usize, w: usize) -> Img {
    let w = w.min(img.width - x0);
    let mut out = Img::new(w, img.height, img.channels);
    let c = img.channels;
    for y in 0..img.height {
        let s = (y * img.width + x0) * c;
        out.data[y * w * c..(y + 1) * w * c].copy_from_slice(&img.data[s..s + w * c]);
    }
    out
}

/// RefineLandmarksFromHeatmapCalculator: each landmark moves to the
/// confidence-weighted centre of its 7x7 heatmap window. lm: 39 x 5 in
/// crop pixels; heatmap: [64, 64, 39] logits.
fn refine_from_heatmap(lm: &mut [f32], heatmap: &[f32]) {
    const HM: usize = 64;
    const N: usize = 39;
    const OFF: i64 = 3;
    for i in 0..N {
        // int() truncates toward zero.
        let col = (lm[i * 5] / LMK as f32 * HM as f32) as i64;
        let row = (lm[i * 5 + 1] / LMK as f32 * HM as f32) as i64;
        if !(0..HM as i64).contains(&col) || !(0..HM as i64).contains(&row) {
            continue;
        }
        let (r0, r1) = (
            (row - OFF).max(0) as usize,
            (row + OFF).min(HM as i64 - 1) as usize,
        );
        let (c0, c1) = (
            (col - OFF).max(0) as usize,
            (col + OFF).min(HM as i64 - 1) as usize,
        );
        // The window's confidences (row-major, as numpy's new array) and
        // their sums: float32 for the total, float64 for the weighted
        // coordinates (int64 grid * float32).
        let (mut conf, mut wx, mut wy) = (Vec::new(), Vec::new(), Vec::new());
        for r in r0..=r1 {
            for c in c0..=c1 {
                let v = sigmoid32(heatmap[(r * HM + c) * N + i]);
                conf.push(v);
                wx.push(c as f64 * v as f64);
                wy.push(r as f64 * v as f64);
            }
        }
        let total = np_sum(&conf);
        let top = conf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if top >= 0.5 && total > 0.0 {
            lm[i * 5] = ((np_sum(&wx) / total as f64) / HM as f64 * LMK as f64) as f32;
            lm[i * 5 + 1] = ((np_sum(&wy) / total as f64) / HM as f64 * LMK as f64) as f32;
        }
    }
}
