//! BlazePose for one player, the pure parts: a port of NpuPoseEngine.java
//! (MediaPipe's pose detector + landmark model + tracking, the models run
//! on the NPU by rustpipe/blaze.rs).
//!
//! - The detector (224x224, letterboxed) finds people: SSD anchors, scores
//!   kept from logit 0 (score 0.5), weighted non-max suppression, and the
//!   hip centre and body-scale keypoints turned into a rotated square ROI.
//! - The landmark model (256x256 crop of the ROI) gives 33 landmarks plus
//!   two that place the next frame's ROI, so a person is tracked without
//!   the detector, which only runs every few frames to confirm the track.
//! - Landmarks move to the confidence-weighted centre of their heatmap
//!   window (RefineLandmarksFromHeatmapCalculator).
//!
//! The decoding follows the Java float operations in the same order (tests
//! against dumps of the Java engine's model outputs); the crops are drawn
//! here with bilinear sampling where Java used Android's Canvas, so they
//! differ by rounding only.

/// Detector input size.
pub const DET: usize = 224;
/// Landmark model input size.
pub const LMK: usize = 256;
pub const LANDMARKS: usize = 33;
/// Floats per pose: 33 landmarks x (x, y, visibility), upright normalized.
pub const POSE_FLOATS: usize = LANDMARKS * 3;
/// Landmark model outputs: 39 landmarks x 5 values.
pub const LANDMARK_VALUES: usize = 195;
pub const HEATMAP: usize = 64;
pub const HEATMAP_CHANNELS: usize = 39;
const NMS_THRESHOLD: f32 = 0.3;
const PRESENCE_THRESHOLD: f32 = 0.5;
const KEEP_PRESENCE: f32 = 0.99;
const CHECK_EVERY: i64 = 10;
const DETECT_TILES: i64 = 3;
const SAME_PERSON: f32 = 0.25;

/// Rotated square ROI in upright-frame pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roi {
    pub cx: f32,
    pub cy: f32,
    pub size: f32,
    pub rot: f32,
    pub presence: f32,
    /// Detector score, for ranking detections.
    pub score: f32,
}

fn sigmoid(x: f32) -> f32 {
    // Java: 1f / (1f + (float) Math.exp(-x)).
    1.0 / (1.0 + (-(x as f64)).exp() as f32)
}

/// AlignmentPointsRects (target 90 degrees) + RectTransformation (x1.25,
/// square).
pub fn roi_from_points(x0: f32, y0: f32, x1: f32, y1: f32) -> Roi {
    let size = 2.0 * ((x1 - x0) as f64).hypot((y1 - y0) as f64) as f32 * 1.25;
    let rot = std::f64::consts::FRAC_PI_2 - (-(y1 - y0) as f64).atan2((x1 - x0) as f64);
    let rot = rot
        - 2.0
            * std::f64::consts::PI
            * ((rot + std::f64::consts::PI) / (2.0 * std::f64::consts::PI)).floor();
    Roi {
        cx: x0,
        cy: y0,
        size,
        rot: rot as f32,
        presence: 0.0,
        score: 0.0,
    }
}

/// SsdAnchorsCalculator for the pose detector: strides 8, 16, 32, 32, 32,
/// two anchors per layer (2254 anchors).
pub fn anchors() -> Vec<[f32; 2]> {
    let strides = [8usize, 16, 32, 32, 32];
    let mut out = Vec::new();
    let mut i = 0;
    while i < strides.len() {
        let mut j = i;
        let mut per_cell = 0;
        while j < strides.len() && strides[j] == strides[i] {
            per_cell += 2;
            j += 1;
        }
        let fm = (DET as f64 / strides[i] as f64).ceil() as usize;
        for y in 0..fm {
            for x in 0..fm {
                for _ in 0..per_cell {
                    out.push([(x as f32 + 0.5) / fm as f32, (y as f32 + 0.5) / fm as f32]);
                }
            }
        }
        i = j;
    }
    out
}

/// Where the detector's 224x224 letterbox sits in the upright frame.
#[derive(Clone, Copy, Debug)]
pub struct Letterbox {
    pub x0: f32,
    pub y0: f32,
    /// Upright pixels -> detector pixels.
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

impl Letterbox {
    /// The window at (x0, y0) of size w x h, fitted into the detector input.
    pub fn new(x0: f32, y0: f32, w: f32, h: f32) -> Letterbox {
        let scale = DET as f32 / w.max(h);
        Letterbox {
            x0,
            y0,
            scale,
            pad_x: (DET as f32 - w * scale) / 2.0,
            pad_y: (DET as f32 - h * scale) / 2.0,
        }
    }

    /// Detector pixels -> upright pixels.
    pub fn to_upright(&self) -> Affine {
        let s = 1.0 / self.scale;
        Affine([
            s,
            0.0,
            -self.pad_x * s + self.x0,
            0.0,
            s,
            -self.pad_y * s + self.y0,
        ])
    }
}

fn iou(a: &[f32; 9], b: &[f32; 9]) -> f32 {
    let ix = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let iy = (a[4].min(b[4]) - a[2].max(b[2])).max(0.0);
    let inter = ix * iy;
    let union = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The detector's outputs (boxes `[2254, 12]`, score logits `[2254]`) ->
/// ROIs in upright pixels, best first (NpuPoseEngine.detect).
pub fn decode_detections(
    boxes: &[f32],
    scores: &[f32],
    anchors: &[[f32; 2]],
    lb: &Letterbox,
) -> Vec<Roi> {
    let det = DET as f32;
    // score, x0, y0, x1, y1, kp0x, kp0y, kp1x, kp1y
    let mut dets: Vec<[f32; 9]> = Vec::new();
    for (i, a) in anchors.iter().enumerate() {
        // Score >= 0.5 <=> logit >= 0: no sigmoid for the rejected anchors.
        let logit = scores[i];
        if !(logit >= 0.0) {
            continue;
        }
        let score = sigmoid(logit.min(100.0));
        let r = i * 12;
        let (ax, ay) = (a[0], a[1]);
        let (cx, cy) = (boxes[r] / det + ax, boxes[r + 1] / det + ay);
        let (w, h) = (boxes[r + 2] / det, boxes[r + 3] / det);
        if !(w > 0.0 && h > 0.0) {
            continue; // degenerate box: no overlap with itself
        }
        dets.push([
            score,
            cx - w / 2.0,
            cy - h / 2.0,
            cx + w / 2.0,
            cy + h / 2.0,
            boxes[r + 4] / det + ax,
            boxes[r + 5] / det + ay,
            boxes[r + 6] / det + ax,
            boxes[r + 7] / det + ay,
        ]);
    }
    // Java: stable sort by Float.compare(q, p).
    dets.sort_by(|p, q| q[0].total_cmp(&p[0]));
    let mut rois = Vec::new();
    while !dets.is_empty() {
        let best = dets[0];
        let mut acc = [0.0f32; 9];
        let mut total = 0.0f32;
        let mut rest = Vec::new();
        for (k, d) in dets.iter().enumerate() {
            if k == 0 || iou(&best, d) > NMS_THRESHOLD {
                for m in 1..9 {
                    acc[m] += d[0] * d[m];
                }
                total += d[0];
            } else {
                rest.push(*d);
            }
        }
        dets = rest;
        // Keypoints 0 (hip centre) and 1 (body scale) -> ROI, upright pixels.
        let up = |v: f32, pad: f32, origin: f32| (v / total * det - pad) / lb.scale + origin;
        let hip_x = up(acc[5], lb.pad_x, lb.x0);
        let hip_y = up(acc[6], lb.pad_y, lb.y0);
        let scale_x = up(acc[7], lb.pad_x, lb.x0);
        let scale_y = up(acc[8], lb.pad_y, lb.y0);
        let mut roi = roi_from_points(hip_x, hip_y, scale_x, scale_y);
        roi.score = best[0];
        rois.push(roi);
    }
    rois
}

/// A 2D affine map `[a, b, c, d, e, f]`: x' = a x + b y + c, y' = d x + e y + f.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [f32; 6]);

impl Affine {
    pub const IDENTITY: Affine = Affine([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

    pub fn map(&self, x: f32, y: f32) -> (f32, f32) {
        let m = &self.0;
        (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5])
    }

    /// `self` then `next`.
    pub fn then(&self, next: &Affine) -> Affine {
        let (a, n) = (&self.0, &next.0);
        Affine([
            n[0] * a[0] + n[1] * a[3],
            n[0] * a[1] + n[1] * a[4],
            n[0] * a[2] + n[1] * a[5] + n[2],
            n[3] * a[0] + n[4] * a[3],
            n[3] * a[1] + n[4] * a[4],
            n[3] * a[2] + n[4] * a[5] + n[5],
        ])
    }

    pub fn invert(&self) -> Affine {
        let m = &self.0;
        let det = m[0] as f64 * m[4] as f64 - m[1] as f64 * m[3] as f64;
        let inv = 1.0 / det;
        let (a, b, d, e) = (
            m[4] as f64 * inv,
            -m[1] as f64 * inv,
            -m[3] as f64 * inv,
            m[0] as f64 * inv,
        );
        let c = -(a * m[2] as f64 + b * m[5] as f64);
        let f = -(d * m[2] as f64 + e * m[5] as f64);
        Affine([a as f32, b as f32, c as f32, d as f32, e as f32, f as f32])
    }

    /// Frames.uprightMatrix: a raw w x h frame needing `rotation` degrees
    /// clockwise -> upright.
    pub fn upright(w: f32, h: f32, rotation: u32) -> Affine {
        match rotation % 360 {
            90 => Affine([0.0, -1.0, h, 1.0, 0.0, 0.0]),
            180 => Affine([-1.0, 0.0, w, 0.0, -1.0, h]),
            270 => Affine([0.0, 1.0, 0.0, -1.0, 0.0, w]),
            _ => Affine::IDENTITY,
        }
    }

    /// The landmark crop: crop pixel (u, v) -> upright, centre + R(rot) *
    /// ((u - 128) k, (v - 128) k) with k = size / 256.
    pub fn crop_to_upright(roi: &Roi) -> Affine {
        let k = roi.size / LMK as f32;
        // Android's postRotate(degrees): sin and cos of the float radians.
        let rad = ((roi.rot as f64).to_degrees() as f32).to_radians();
        let (s, c) = rad.sin_cos();
        let half = LMK as f32 / 2.0;
        Affine([
            c * k,
            -s * k,
            -half * c * k + half * s * k + roi.cx,
            s * k,
            c * k,
            -half * s * k - half * c * k + roi.cy,
        ])
    }
}

/// Draws `src` (RGBA, `sw` x `sh`, `stride` bytes per row) into `dst`
/// (RGBA, `dw` x `dh`, packed) through `dst_to_src` (dst pixel coordinates
/// -> src), bilinear, as Android's Canvas.drawBitmap with bitmap filtering:
/// pixels whose centre falls outside the source keep `background`.
#[allow(clippy::too_many_arguments)]
pub fn warp_rgba(
    src: &[u8],
    sw: usize,
    sh: usize,
    stride: usize,
    dst: &mut [u8],
    dw: usize,
    dh: usize,
    dst_to_src: &Affine,
    background: [u8; 4],
) {
    // 16.16 fixed point, and 8-bit weights blending two channels per
    // multiply (red+blue, green+alpha), as Skia's raster pipeline does:
    // ~3x faster than per-channel floats.
    const ONE: i64 = 1 << 16;
    let m = dst_to_src.0;
    let (max_x, max_y) = (sw as i64 * ONE, sh as i64 * ONE);
    let (step_x, step_y) = (
        (m[0] as f64 * ONE as f64) as i64,
        (m[3] as f64 * ONE as f64) as i64,
    );
    let bg = u32::from_le_bytes(background);
    let px = |x: usize, y: usize| {
        let i = y * stride + x * 4;
        u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]])
    };
    // a + (b - a) * w / 256, two 8-bit channels at a time.
    let lerp = |a: u32, b: u32, w: u32| {
        let iw = 256 - w;
        let rb = ((a & 0x00FF_00FF) * iw + (b & 0x00FF_00FF) * w + 0x0080_0080) >> 8 & 0x00FF_00FF;
        let ga = (((a >> 8) & 0x00FF_00FF) * iw + ((b >> 8) & 0x00FF_00FF) * w + 0x0080_0080)
            & 0xFF00_FF00;
        rb | ga
    };
    for v in 0..dh {
        let vy = v as f64 + 0.5;
        // Row start (the first pixel's centre), then per-column steps.
        let mut x = ((m[1] as f64 * vy + m[2] as f64 + m[0] as f64 * 0.5) * ONE as f64) as i64;
        let mut y = ((m[4] as f64 * vy + m[5] as f64 + m[3] as f64 * 0.5) * ONE as f64) as i64;
        let row = &mut dst[v * dw * 4..(v + 1) * dw * 4];
        for out in row.chunks_exact_mut(4) {
            let p = if x >= 0 && y >= 0 && x < max_x && y < max_y {
                let (sx, sy) = (x - ONE / 2, y - ONE / 2);
                let (x0, y0) = (sx >> 16, sy >> 16);
                let (wx, wy) = (((sx >> 8) & 0xFF) as u32, ((sy >> 8) & 0xFF) as u32);
                if x0 >= 0 && y0 >= 0 && x0 + 1 < sw as i64 && y0 + 1 < sh as i64 {
                    // Inside: the 2x2 block is two 8-byte runs.
                    let i = y0 as usize * stride + x0 as usize * 4;
                    let (top, bottom) = (&src[i..i + 8], &src[i + stride..i + stride + 8]);
                    let word = |s: &[u8], k: usize| {
                        u32::from_le_bytes([s[k], s[k + 1], s[k + 2], s[k + 3]])
                    };
                    let t = lerp(word(top, 0), word(top, 4), wx);
                    let b = lerp(word(bottom, 0), word(bottom, 4), wx);
                    lerp(t, b, wy)
                } else {
                    // The edge: neighbours clamp to the frame.
                    let (xa, xb) = (
                        x0.clamp(0, sw as i64 - 1) as usize,
                        (x0 + 1).clamp(0, sw as i64 - 1) as usize,
                    );
                    let (ya, yb) = (
                        y0.clamp(0, sh as i64 - 1) as usize,
                        (y0 + 1).clamp(0, sh as i64 - 1) as usize,
                    );
                    let top = lerp(px(xa, ya), px(xb, ya), wx);
                    let bottom = lerp(px(xa, yb), px(xb, yb), wx);
                    lerp(top, bottom, wy)
                }
            } else {
                bg
            };
            out.copy_from_slice(&p.to_le_bytes());
            x += step_x;
            y += step_y;
        }
    }
}

/// RefineLandmarksFromHeatmapCalculator: each landmark moves to the
/// confidence-weighted centre of its 7x7 heatmap window (NHWC, 64x64 x 39).
pub fn refine_from_heatmap(lm: &mut [f32; LANDMARK_VALUES], heatmap: impl Fn(usize) -> f32) {
    let (size, channels, offset) = (HEATMAP as i32, HEATMAP_CHANNELS as i32, 3);
    for i in 0..LANDMARKS {
        let col = (lm[5 * i] / LMK as f32 * size as f32) as i32;
        let row = (lm[5 * i + 1] / LMK as f32 * size as f32) as i32;
        if col < 0 || col >= size || row < 0 || row >= size {
            continue;
        }
        let (mut sum, mut w_col, mut w_row, mut max) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for r in (row - offset).max(0)..=(row + offset).min(size - 1) {
            for c in (col - offset).max(0)..=(col + offset).min(size - 1) {
                let conf = sigmoid(heatmap(((r * size + c) * channels + i as i32) as usize));
                sum += conf;
                w_col += c as f32 * conf;
                w_row += r as f32 * conf;
                max = max.max(conf);
            }
        }
        if max >= 0.5 && sum > 0.0 {
            lm[5 * i] = w_col / sum / size as f32 * LMK as f32;
            lm[5 * i + 1] = w_row / sum / size as f32 * LMK as f32;
        }
    }
}

/// Landmarks in crop pixels -> the upright-normalized pose and the next
/// frame's ROI (from auxiliary landmarks 33, hip centre, and 34, scale).
pub fn to_person(
    crop_to_upright: &Affine,
    lm: &[f32; LANDMARK_VALUES],
    presence: f32,
    width: f32,
    height: f32,
) -> ([f32; POSE_FLOATS], Roi) {
    let pt = |i: usize| crop_to_upright.map(lm[5 * i], lm[5 * i + 1]);
    let mut pose = [0.0; POSE_FLOATS];
    for i in 0..LANDMARKS {
        let (x, y) = pt(i);
        pose[3 * i] = x / width;
        pose[3 * i + 1] = y / height;
        pose[3 * i + 2] = sigmoid(lm[5 * i + 3]);
    }
    let ((hx, hy), (sx, sy)) = (pt(33), pt(34));
    let mut next = roi_from_points(hx, hy, sx, sy);
    next.presence = presence;
    (pose, next)
}

/// "Same person": centres within a quarter of the larger ROI.
fn near_any(a: &Roi, others: &[Roi]) -> bool {
    others.iter().any(|b| {
        (((a.cx - b.cx) as f64).hypot((a.cy - b.cy) as f64))
            < (SAME_PERSON * a.size.max(b.size)) as f64
    })
}

/// One landmark pass's result for a ROI (None: the person is lost).
pub type Person = Option<([f32; POSE_FLOATS], Roi)>;

/// Frame-to-frame tracking (NpuPoseEngine.process): the detector runs on
/// the first frame and then every few frames to confirm tracks and find new
/// people; between, each person's last landmarks place their next crop.
#[derive(Default)]
pub struct Tracker {
    tracked: Vec<Roi>,
    frame: i64,
    started: bool,
    pub detector_runs: u64,
}

impl Tracker {
    /// Forgets everyone (another engine was tracking meanwhile).
    pub fn reset(&mut self) {
        self.tracked.clear();
        self.started = false;
    }

    /// One frame of an upright `width` x `height` image: `detect` runs the
    /// detector on a window (x0, y0, w, h) and returns ROIs; `landmarks`
    /// runs the landmark model on a ROI.
    pub fn step(
        &mut self,
        width: f32,
        height: f32,
        max_poses: usize,
        mut detect: impl FnMut(f32, f32, f32, f32) -> Vec<Roi>,
        mut landmarks: impl FnMut(&Roi) -> Person,
    ) -> Vec<[f32; POSE_FLOATS]> {
        self.frame = if self.started { self.frame + 1 } else { 0 };
        self.started = true;
        let mut rois = self.tracked.clone();
        let mut every = if rois.is_empty() {
            CHECK_EVERY / 2
        } else {
            CHECK_EVERY
        };
        let (mut region_x0, mut region_x1) = (0.0f32, f32::MAX);
        if max_poses > 1 {
            every = (every / DETECT_TILES).max(1);
        }
        if self.frame % every == 0 || rois.len() > max_poses {
            self.detector_runs += 1;
            let dets = if max_poses > 1 {
                // One square tile per check, cycling across the frame.
                let side = width.min(height);
                let tile = (self.frame / every) % DETECT_TILES;
                let x0 = if width > side {
                    tile as f32 * (width - side) / (DETECT_TILES - 1) as f32
                } else {
                    0.0
                };
                let y0 = if height > side {
                    tile as f32 * (height - side) / (DETECT_TILES - 1) as f32
                } else {
                    0.0
                };
                region_x0 = x0;
                region_x1 = x0 + side;
                detect(x0, y0, side, side)
            } else {
                detect(0.0, 0.0, width, height)
            };
            let mut kept: Vec<Roi> = Vec::new();
            for t in &rois {
                // Only judge tracks inside the window that was searched.
                let outside = t.cx < region_x0 || t.cx >= region_x1;
                if kept.len() < max_poses
                    && (outside || near_any(t, &dets) || t.presence >= KEEP_PRESENCE)
                {
                    kept.push(*t);
                }
            }
            for d in &dets {
                if kept.len() < max_poses && !near_any(d, &kept) {
                    kept.push(*d);
                }
            }
            rois = kept;
        }
        let mut poses = Vec::new();
        let mut next: Vec<Roi> = Vec::new();
        for roi in &rois {
            let Some((pose, n)) = landmarks(roi) else {
                continue;
            };
            // A second track that drifted onto someone already tracked.
            if rois.len() > 1 && near_any(&n, &next) {
                continue;
            }
            poses.push(pose);
            next.push(n);
        }
        self.tracked = next;
        poses
    }
}

/// The detector's input: the window letterboxed into 224x224 (mid grey
/// padding), as floats in [-1, 1].
pub fn detector_input(
    rgba: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    raw_to_upright: &Affine,
    lb: &Letterbox,
    scratch: &mut Vec<u8>,
    out: &mut [f32],
) {
    scratch.resize(DET * DET * 4, 0);
    let det_to_raw = lb.to_upright().then(&raw_to_upright.invert());
    warp_rgba(
        rgba,
        w,
        h,
        stride,
        scratch,
        DET,
        DET,
        &det_to_raw,
        [0x80, 0x80, 0x80, 0xFF],
    );
    let scale = 1.0f32 / 127.5;
    for (px, o) in scratch.chunks_exact(4).zip(out.chunks_exact_mut(3)) {
        o[0] = px[0] as f32 * scale + -1.0;
        o[1] = px[1] as f32 * scale + -1.0;
        o[2] = px[2] as f32 * scale + -1.0;
    }
}

/// The landmark model's input: the ROI's 256x256 RGBA crop (black outside
/// the frame).
pub fn landmark_input(
    rgba: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    raw_to_upright: &Affine,
    roi: &Roi,
    out: &mut [u8],
) -> Affine {
    let crop_to_upright = Affine::crop_to_upright(roi);
    let crop_to_raw = crop_to_upright.then(&raw_to_upright.invert());
    warp_rgba(
        rgba,
        w,
        h,
        stride,
        out,
        LMK,
        LMK,
        &crop_to_raw,
        [0, 0, 0, 0xFF],
    );
    crop_to_upright
}

/// The landmark model's outputs -> a person, or None below the presence
/// threshold. `heatmap` is the quantized int16 heatmap (NHWC).
pub fn decode_landmarks(
    crop_to_upright: &Affine,
    landmarks: &[f32],
    presence: f32,
    heatmap: &[i16],
    zero_point: i32,
    scale: f32,
    width: f32,
    height: f32,
) -> Person {
    if presence < PRESENCE_THRESHOLD {
        return None;
    }
    let mut lm = [0.0f32; LANDMARK_VALUES];
    lm.copy_from_slice(&landmarks[..LANDMARK_VALUES]);
    refine_from_heatmap(&mut lm, |i| (heatmap[i] as i32 - zero_point) as f32 * scale);
    Some(to_person(crop_to_upright, &lm, presence, width, height))
}

/// [`decode_landmarks`] for the float landmark model (the laptop's GPU,
/// pose/desktop): the heatmap as float logits.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn decode_landmarks_float(
    crop_to_upright: &Affine,
    landmarks: &[f32],
    presence: f32,
    heatmap: &[f32],
    width: f32,
    height: f32,
) -> Person {
    if presence < PRESENCE_THRESHOLD {
        return None;
    }
    let mut lm = [0.0f32; LANDMARK_VALUES];
    lm.copy_from_slice(&landmarks[..LANDMARK_VALUES]);
    refine_from_heatmap(&mut lm, |i| heatmap[i]);
    Some(to_person(crop_to_upright, &lm, presence, width, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(path: &std::path::Path) -> Option<Vec<f32>> {
        let b = std::fs::read(path).ok()?;
        Some(
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }

    fn roi(v: &[f32]) -> Roi {
        Roi {
            cx: v[0],
            cy: v[1],
            size: v[2],
            rot: v[3],
            presence: v[4],
            score: v[5],
        }
    }

    /// Mean and largest per-channel difference of two RGBA images.
    fn image_diff(a: &[u8], b: &[u8]) -> (f64, u8) {
        let mut sum = 0u64;
        let mut max = 0u8;
        for (x, y) in a.iter().zip(b) {
            let d = x.abs_diff(*y);
            sum += d as u64;
            max = max.max(d);
        }
        (sum as f64 / a.len() as f64, max)
    }

    /// Against dumps of the Java engine on the phone (`--ei dumpblaze N`,
    /// files/blaze_dump; set BLAZE_DUMP to the pulled folder): the decoding
    /// from the same raw model outputs, and the crops from the same frames.
    #[test]
    fn matches_the_java_engine() {
        let Ok(dir) = std::env::var("BLAZE_DUMP") else {
            eprintln!("BLAZE_DUMP not set: skipped");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let anchors = anchors();
        let (mut frames, mut detections, mut people) = (0, 0, 0);
        let (mut det_diff, mut crop_diff, mut det_max, mut crop_max) = (0.0f64, 0.0f64, 0u8, 0u8);
        let (mut roi_err, mut pose_err) = (0.0f32, 0.0f32);
        for i in 0.. {
            let Some(meta) = floats(&dir.join(format!("{i}_frame_meta.f32"))) else {
                break;
            };
            frames += 1;
            let (w, h, rotation, stride) = (
                meta[0] as usize,
                meta[1] as usize,
                meta[2] as u32,
                meta[3] as usize,
            );
            let (zero, scale) = (meta[4] as i32, meta[5]);
            let frame = std::fs::read(dir.join(format!("{i}_frame.rgba"))).unwrap();
            let to_upright = Affine::upright(w as f32, h as f32, rotation);
            let sideways = rotation % 180 == 90;
            let (uw, uh) = if sideways {
                (h as f32, w as f32)
            } else {
                (w as f32, h as f32)
            };
            if let Some(win) = floats(&dir.join(format!("{i}_det_window.f32"))) {
                detections += 1;
                let lb = Letterbox::new(win[0], win[1], win[2], win[3]);
                // The detector's input: drawn here vs by Android's Canvas.
                let java = std::fs::read(dir.join(format!("{i}_det_input.rgba"))).unwrap();
                let (mut scratch, mut input) = (Vec::new(), vec![0.0f32; DET * DET * 3]);
                detector_input(
                    &frame,
                    w,
                    h,
                    stride,
                    &to_upright,
                    &lb,
                    &mut scratch,
                    &mut input,
                );
                let (mean, max) = image_diff(&scratch, &java);
                det_diff += mean;
                det_max = det_max.max(max);
                // Decoding the same outputs: the same ROIs.
                let boxes = floats(&dir.join(format!("{i}_det_boxes.f32"))).unwrap();
                let scores = floats(&dir.join(format!("{i}_det_scores.f32"))).unwrap();
                let java_rois = floats(&dir.join(format!("{i}_det_rois.f32"))).unwrap_or_default();
                let rust_rois = decode_detections(&boxes, &scores, &anchors, &lb);
                assert_eq!(
                    rust_rois.len(),
                    java_rois.len() / 6,
                    "frame {i}: detections"
                );
                for (r, j) in rust_rois.iter().zip(java_rois.chunks_exact(6)) {
                    let j = roi(j);
                    for (a, b) in [
                        (r.cx, j.cx),
                        (r.cy, j.cy),
                        (r.size, j.size),
                        (r.rot, j.rot),
                        (r.score, j.score),
                    ] {
                        roi_err = roi_err.max((a - b).abs());
                    }
                }
            }
            if let Some(r) = floats(&dir.join(format!("{i}_lmk_roi.f32"))) {
                let r = roi(&r);
                let java = std::fs::read(dir.join(format!("{i}_lmk_crop.rgba"))).unwrap();
                let mut crop = vec![0u8; LMK * LMK * 4];
                let crop_to_upright =
                    landmark_input(&frame, w, h, stride, &to_upright, &r, &mut crop);
                let (mean, max) = image_diff(&crop, &java);
                crop_diff += mean;
                crop_max = crop_max.max(max);
                let lm = floats(&dir.join(format!("{i}_lmk_landmarks.f32"))).unwrap();
                let presence = floats(&dir.join(format!("{i}_lmk_presence.f32"))).unwrap()[0];
                let hm: Vec<i16> = std::fs::read(dir.join(format!("{i}_lmk_heatmap.i16")))
                    .unwrap()
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]))
                    .collect();
                let java_poses = floats(&dir.join(format!("{i}_poses.f32"))).unwrap_or_default();
                let person =
                    decode_landmarks(&crop_to_upright, &lm, presence, &hm, zero, scale, uw, uh);
                match person {
                    Some((pose, next)) => {
                        people += 1;
                        assert_eq!(
                            java_poses.len(),
                            POSE_FLOATS,
                            "frame {i}: Java lost the person, Rust didn't"
                        );
                        for (a, b) in pose.iter().zip(&java_poses) {
                            pose_err = pose_err.max((a - b).abs());
                        }
                        let tracked = floats(&dir.join(format!("{i}_tracked.f32"))).unwrap();
                        let j = roi(&tracked);
                        for (a, b) in [
                            (next.cx, j.cx),
                            (next.cy, j.cy),
                            (next.size, j.size),
                            (next.rot, j.rot),
                        ] {
                            roi_err = roi_err.max((a - b).abs() / b.abs().max(1.0));
                        }
                    }
                    None => assert!(
                        java_poses.is_empty(),
                        "frame {i}: Rust lost the person, Java didn't"
                    ),
                }
            }
        }
        assert!(frames > 0, "no frames in {dir:?}");
        eprintln!(
            "{frames} frames, {detections} detector runs, {people} people: ROI max error {roi_err:.2e}, pose max error {pose_err:.2e}; \
             detector input mean diff {:.3} (max {det_max}), crop mean diff {:.3} (max {crop_max})",
            det_diff / detections.max(1) as f64,
            crop_diff / people.max(1) as f64
        );
        // Decoding: float rounding only (Android's Matrix maps in float).
        assert!(roi_err < 1e-3, "ROIs differ: {roi_err}");
        assert!(pose_err < 1e-4, "poses differ: {pose_err}");
        // Crops: bilinear rounding, a fraction of a level on average.
        assert!(crop_diff / (people.max(1) as f64) < 2.0, "crops differ");
    }

    /// `cargo test --release ... warp_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn warp_speed() {
        let (w, h) = (640, 360);
        let frame: Vec<u8> = (0..w * h * 4).map(|i| (i * 31 % 251) as u8).collect();
        let to_upright = Affine::upright(w as f32, h as f32, 180);
        let roi = Roi {
            cx: 320.0,
            cy: 200.0,
            size: 380.0,
            rot: 0.2,
            presence: 0.0,
            score: 0.0,
        };
        let mut crop = vec![0u8; LMK * LMK * 4];
        let t = std::time::Instant::now();
        for _ in 0..200 {
            landmark_input(&frame, w, h, w * 4, &to_upright, &roi, &mut crop);
        }
        eprintln!("crop: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / 200.0);
    }

    /// The float heatmap decodes as the quantized one does at the same values.
    #[test]
    fn float_heatmap_decodes_as_quantized() {
        let roi = Roi {
            cx: 640.0,
            cy: 360.0,
            size: 500.0,
            rot: 0.1,
            presence: 0.0,
            score: 0.0,
        };
        let m = Affine::crop_to_upright(&roi);
        let lm: Vec<f32> = (0..LANDMARK_VALUES)
            .map(|i| (i * 37 % 256) as f32)
            .collect();
        let (zero, scale) = (100i32, 0.01f32);
        let q: Vec<i16> = (0..HEATMAP * HEATMAP * HEATMAP_CHANNELS)
            .map(|i| (i * 7919 % 1200) as i16)
            .collect();
        let f: Vec<f32> = q
            .iter()
            .map(|&v| (v as i32 - zero) as f32 * scale)
            .collect();
        let a = decode_landmarks(&m, &lm, 0.9, &q, zero, scale, 1280.0, 720.0).unwrap();
        let b = decode_landmarks_float(&m, &lm, 0.9, &f, 1280.0, 720.0).unwrap();
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert!(decode_landmarks_float(&m, &lm, 0.2, &f, 1280.0, 720.0).is_none());
    }

    #[test]
    fn anchors_count() {
        assert_eq!(anchors().len(), 2254);
    }

    #[test]
    fn affine_round_trip() {
        let roi = Roi {
            cx: 300.0,
            cy: 200.0,
            size: 280.0,
            rot: 0.3,
            presence: 0.0,
            score: 0.0,
        };
        let m = Affine::crop_to_upright(&roi);
        // The crop centre is the ROI centre; the inverse undoes the map.
        let (cx, cy) = m.map(128.0, 128.0);
        assert!((cx - 300.0).abs() < 1e-3 && (cy - 200.0).abs() < 1e-3);
        let (u, v) = m.invert().map(cx, cy);
        assert!((u - 128.0).abs() < 1e-3 && (v - 128.0).abs() < 1e-3);
        let up = Affine::upright(640.0, 360.0, 180);
        assert_eq!(up.map(0.0, 0.0), (640.0, 360.0));
    }

    #[test]
    fn warp_identity_copies() {
        let (w, h) = (8, 6);
        let src: Vec<u8> = (0..w * h * 4).map(|i| (i * 7 % 251) as u8).collect();
        let mut dst = vec![0u8; w * h * 4];
        warp_rgba(&src, w, h, w * 4, &mut dst, w, h, &Affine::IDENTITY, [0; 4]);
        assert_eq!(src, dst);
    }

    #[test]
    fn tracker_detects_then_tracks() {
        let mut t = Tracker::default();
        let mut detections = 0;
        let person = Roi {
            cx: 320.0,
            cy: 300.0,
            size: 300.0,
            rot: 0.0,
            presence: 0.0,
            score: 0.9,
        };
        for _ in 0..12 {
            let poses = t.step(
                640.0,
                360.0,
                1,
                |_, _, _, _| {
                    detections += 1;
                    vec![person]
                },
                |roi| {
                    Some((
                        [0.5; POSE_FLOATS],
                        Roi {
                            presence: 0.9,
                            ..*roi
                        },
                    ))
                },
            );
            assert_eq!(poses.len(), 1);
        }
        // Frame 0, then every 10 frames once tracking.
        assert_eq!(detections, 2);
    }
}
