//! CPU decoding of MoveNet MultiPose's four heads (CenterNet style), the
//! reference the engine's src/pose/movenet.rs follows: centre-heatmap 3x3
//! peaks give people, each keypoint starts at its regressed position,
//! snaps to the keypoint heatmap (weighted by inverse distance) and gets
//! its sub-cell offset.

/// A head, NCHW float32 (batch 1): `c` channels of `h` x `w`.
pub struct Head {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Head {
    fn at(&self, ch: usize, y: usize, x: usize) -> f32 {
        self.data[(ch * self.h + y) * self.w + x]
    }
}

pub struct Heads {
    pub center: Head,
    pub heatmap: Head,
    pub offset: Head,
    pub regress: Head,
}

/// numpy's float32 sigmoid (exp rounded to float32, the rest float32).
fn sigmoid(x: f32) -> f32 {
    crate::npmath::sigmoid_f32(x)
}

/// One person: centre score and 17 keypoints as (y, x, score), normalized.
pub type Person = (f32, [[f32; 3]; 17]);

/// decode(heads, max_people, window): `window` limits each keypoint's
/// search to +-window cells around its regressed position (None: the
/// whole map); `first_wins` breaks 3x3 peak ties to the first cell in scan
/// order (the app's decoder, needed for 8-bit centre maps with flat tops).
pub fn decode(
    heads: &Heads,
    max_people: usize,
    window: Option<i64>,
    first_wins: bool,
) -> Vec<Person> {
    const CENTER_THRESH: f32 = 0.1;
    const DIST_OFFSET: f64 = 1.8;
    let (h, w) = (heads.center.h, heads.center.w);
    assert!(
        heads.heatmap.c >= 17 && heads.offset.c >= 34 && heads.regress.c >= 34,
        "MoveNet heads expected"
    );
    let c: Vec<f32> = heads.center.data[..h * w]
        .iter()
        .map(|&v| sigmoid(v))
        .collect();
    let hm: Vec<f32> = heads.heatmap.data.iter().map(|&v| sigmoid(v)).collect();
    let reg = &heads.regress;
    let off = &heads.offset;
    let pooled = reg.h != h;
    let cv = |y: i64, x: i64| -> f32 {
        if y < 0 || x < 0 || y >= h as i64 || x >= w as i64 {
            f32::NEG_INFINITY
        } else {
            c[y as usize * w + x as usize]
        }
    };
    let mut peaks = Vec::new();
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let v = cv(y, x);
            let mut peak = v > CENTER_THRESH;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if (dy, dx) == (0, 0) || !peak {
                        continue;
                    }
                    let n = cv(y + dy, x + dx);
                    // Ties: the plain decoder keeps both; first-wins keeps
                    // the earlier cell (neighbours before in scan order).
                    peak = if first_wins && (dy, dx) < (0, 0) {
                        v > n
                    } else {
                        v >= n
                    };
                }
            }
            if peak {
                peaks.push((y as usize, x as usize));
            }
        }
    }
    // Highest centres first (ties in scan order).
    peaks.sort_by(|a, b| c[b.0 * w + b.1].total_cmp(&c[a.0 * w + a.1]));
    peaks.truncate(max_people);
    let hmv = |k: usize, y: usize, x: usize| hm[(k * h + y) * w + x];
    let mut people = Vec::new();
    for (cy, cx) in peaks {
        let mut kp = [[0f32; 3]; 17];
        let (ry0, rx0) = if pooled {
            ((cy / 2).min(reg.h - 1), (cx / 2).min(reg.w - 1))
        } else {
            (cy, cx)
        };
        for (k, kpk) in kp.iter_mut().enumerate() {
            // In float64, as numpy computes it (int64 cell + float32).
            let (ry, rx) = if pooled {
                (
                    (2 * ry0) as f64 + 0.5 + reg.at(2 * k, ry0, rx0) as f64,
                    (2 * rx0) as f64 + 0.5 + reg.at(2 * k + 1, ry0, rx0) as f64,
                )
            } else {
                (
                    cy as f64 + reg.at(2 * k, ry0, rx0) as f64,
                    cx as f64 + reg.at(2 * k + 1, ry0, rx0) as f64,
                )
            };
            let (y0, y1, x0, x1) = match window {
                None => (0, h as i64, 0, w as i64),
                Some(win) => {
                    let ry_r = ry.round_ties_even() as i64;
                    let rx_r = rx.round_ties_even() as i64;
                    let y0 = (ry_r - win).clamp(0, h as i64 - 1);
                    let y1 = (ry_r + win + 1).clamp(y0 + 1, h as i64);
                    let x0 = (rx_r - win).clamp(0, w as i64 - 1);
                    let x1 = (rx_r + win + 1).clamp(x0 + 1, w as i64);
                    (y0, y1, x0, x1)
                }
            };
            let mut best = (f64::NEG_INFINITY, 0usize, 0usize);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let d = ((yy as f64 - ry).powi(2) + (xx as f64 - rx).powi(2)).sqrt();
                    let v = hmv(k, yy as usize, xx as usize) as f64 / (d + DIST_OFFSET);
                    if v > best.0 {
                        best = (v, yy as usize, xx as usize);
                    }
                }
            }
            let (iy, ix) = (best.1, best.2);
            let y = iy as f64 + off.at(2 * k, iy, ix) as f64;
            let x = ix as f64 + off.at(2 * k + 1, iy, ix) as f64;
            *kpk = [(y / h as f64) as f32, (x / w as f64) as f32, hmv(k, iy, ix)];
        }
        people.push((c[cy * w + cx], kp));
    }
    people
}

/// COCO keypoint -> BlazePose landmark.
pub const COCO_TO_BLAZEPOSE: [usize; 17] = [
    0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
];

/// A person in the 33-landmark layout (x, y, score), other landmarks 0;
/// `bias`: per-joint offsets in torso lengths (x divided by the aspect
/// `w / h`), subtracted (run-movenet --bias).
pub fn to_blazepose(kp: &[[f32; 3]; 17], bias: &[(usize, f64, f64)], aspect: f64) -> [f32; 99] {
    let mut bp = [0f32; 99];
    for (k, p) in kp.iter().enumerate() {
        let j = COCO_TO_BLAZEPOSE[k];
        bp[3 * j] = p[1];
        bp[3 * j + 1] = p[0];
        bp[3 * j + 2] = p[2];
    }
    if !bias.is_empty() {
        let m = |a: usize, b: usize, i: usize| (bp[3 * a + i] + bp[3 * b + i]) / 2.0;
        let (shx, shy, hpx, hpy) = (m(11, 12, 0), m(11, 12, 1), m(23, 24, 0), m(23, 24, 1));
        let dx = (shx - hpx) as f64 * aspect;
        let dy = (shy - hpy) as f64;
        let torso = (dx * dx + dy * dy).sqrt();
        for &(j, bx, by) in bias {
            bp[3 * j] = (bp[3 * j] as f64 - bx / aspect * torso) as f32;
            bp[3 * j + 1] = (bp[3 * j + 1] as f64 - by * torso) as f32;
        }
    }
    bp
}
