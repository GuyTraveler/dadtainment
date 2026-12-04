//! Clothes, not body paint, and the visor. The arithmetic follows the
//! original pipeline step by step (f32 where it worked in f32, f64 where it
//! smoothed in f64, sums in the same order) so the output stays the same.

use crate::Verts;
use std::collections::HashMap;

/// Linear-interpolated percentile of `v` (sorted in place), in f32.
pub fn percentile(v: &mut [f32], q: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    let vi = (n - 1) as f32 * (q / 100.0);
    let lo = vi.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let t = vi - lo as f32;
    let (a, b) = (v[lo], v[hi]);
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// Tailors the body triangles (the brows and eyes keep their shape).
pub fn tailor_all(v: &mut Verts, idx: &[u32], waist: f32, sleeve: f32) {
    let body: Vec<[u32; 3]> = idx
        .chunks(3)
        .map(|t| [t[0], t[1], t[2]])
        .filter(|t| t.iter().all(|&i| v.grp[i as usize] <= 6))
        .collect();
    let mut used: Vec<u32> = body.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let mut remap = vec![u32::MAX; v.pos.len()];
    for (k, &u) in used.iter().enumerate() {
        remap[u as usize] = k as u32;
    }
    let pick = |i: &u32| *i as usize;
    let pos: Vec<[f32; 3]> = used.iter().map(|i| v.pos[pick(i)]).collect();
    let nrm: Vec<[f32; 3]> = used.iter().map(|i| v.nrm[pick(i)]).collect();
    let grp: Vec<u8> = used.iter().map(|i| v.grp[pick(i)]).collect();
    let tris: Vec<[usize; 3]> = body
        .iter()
        .map(|t| t.map(|i| remap[i as usize] as usize))
        .collect();
    let (p, n) = tailor(&pos, &nrm, &grp, &tris, waist, sleeve);
    for (k, &u) in used.iter().enumerate() {
        v.pos[u as usize] = p[k];
        v.nrm[u as usize] = n[k];
    }
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: V3) -> f64 {
    ((a[0] * a[0] + a[1] * a[1]) + a[2] * a[2]).sqrt()
}

/// The regions always clothed (trunk, hips and thighs, upper arms, feet)
/// lose their curves (plain Laplacian on the trunk, hips and feet; then
/// Taubin, which keeps volume, over all of them) and are puffed out 4 mm;
/// their edges stay put.
fn tailor(
    pos: &[[f32; 3]],
    nrm: &[[f32; 3]],
    grp: &[u8],
    tris: &[[usize; 3]],
    waist: f32,
    sleeve: f32,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    // Welded points: vertices on the same spot (to 0.01 mm) move together.
    let mut keys: HashMap<[i64; 3], usize> = HashMap::new();
    let mut canon = Vec::with_capacity(pos.len());
    let mut pts: Vec<V3> = Vec::new();
    for p in pos {
        let k = p.map(|x| (x * 1e5f32) as i64);
        let c = *keys.entry(k).or_insert_with(|| {
            pts.push(p.map(|x| x as f64));
            pts.len() - 1
        });
        canon.push(c);
    }
    let n = pts.len();
    let mut cloth = vec![true; n];
    let mut flat = vec![false; n];
    for i in 0..pos.len() {
        let (g, y, ax) = (grp[i], pos[i][1], pos[i][0].abs());
        let c = canon[i];
        let is_cloth = g == 1 || g == 6 || (g == 3 && y > waist * 0.55) || (g == 2 && ax < sleeve);
        if !is_cloth {
            cloth[c] = false;
        }
        if g == 1 || g == 6 || (g == 3 && y > waist * 0.75) {
            flat[c] = true;
        }
    }
    let ctris: Vec<[usize; 3]> = tris.iter().map(|t| t.map(|i| canon[i])).collect();
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[a, b, c] in &ctris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                nb[u].push(v);
                nb[v].push(u);
            }
        }
    }
    for s in &mut nb {
        s.sort_unstable();
        s.dedup();
    }
    let free: Vec<bool> = (0..n)
        .map(|i| cloth[i] && !nb[i].is_empty() && nb[i].iter().all(|&j| cloth[j]))
        .collect();
    for i in 0..n {
        flat[i] &= free[i];
    }

    let smooth = |pts: &mut Vec<V3>, mask: &[bool], factor: f64, rounds: usize| {
        let sel: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
        for _ in 0..rounds {
            let avg: Vec<V3> = sel
                .iter()
                .map(|&i| {
                    let mut s = pts[nb[i][0]];
                    for &j in &nb[i][1..] {
                        s = [s[0] + pts[j][0], s[1] + pts[j][1], s[2] + pts[j][2]];
                    }
                    let k = nb[i].len() as f64;
                    s.map(|x| x / k)
                })
                .collect();
            for (&i, a) in sel.iter().zip(avg) {
                let p = pts[i];
                pts[i] = std::array::from_fn(|c| p[c] + (a[c] - p[c]) * factor);
            }
        }
    };
    smooth(&mut pts, &flat, 0.5, 40);
    for _ in 0..30 {
        smooth(&mut pts, &free, 0.6, 1);
        smooth(&mut pts, &free, -0.63, 1);
    }
    let mut normals = vec![[0.0f64; 3]; n];
    for &[a, b, c] in &ctris {
        let f = cross(sub(pts[b], pts[a]), sub(pts[c], pts[a]));
        for v in [a, b, c] {
            normals[v] = std::array::from_fn(|k| normals[v][k] + f[k]);
        }
    }
    for nm in &mut normals {
        let l = norm(*nm).max(1e-9);
        *nm = nm.map(|x| x / l);
    }
    for i in 0..n {
        if free[i] {
            pts[i] = std::array::from_fn(|k| pts[i][k] + normals[i][k] * 0.004);
        }
    }
    let new_pos = canon.iter().map(|&c| pts[c].map(|x| x as f32)).collect();
    let new_nrm = canon
        .iter()
        .zip(nrm)
        .map(|(&c, n)| {
            if cloth[c] {
                normals[c].map(|x| x as f32)
            } else {
                *n
            }
        })
        .collect();
    (new_pos, new_nrm)
}

/// A wrap-around visor over the eyes (group 9), on the head joint.
pub fn visor(lo: [f32; 3], hi: [f32; 3], head: u8, base: u32) -> (Verts, Vec<u32>) {
    let centre: [f32; 3] = std::array::from_fn(|i| (lo[i] + hi[i]) * 0.5);
    let half: [f32; 3] = std::array::from_fn(|i| (hi[i] - lo[i]) * 0.5);
    let size = [half[0] * 1.75, half[1] * 2.8, half[0] * 1.3].map(|x: f32| x as f64);
    let centre = [
        centre[0] as f64,
        centre[1] as f64,
        centre[2] as f64 + -(size[2] as f32 * 0.5) as f64,
    ];
    let (rings, segs) = (12usize, 32usize);
    let pi = std::f64::consts::PI;
    let mut v = Verts::default();
    for r in 0..=rings {
        let t = r as f64 / rings as f64 * pi;
        for s in 0..=segs {
            let a = s as f64 / segs as f64 * 2.0 * pi;
            let d = [t.sin() * a.cos(), -t.cos(), t.sin() * a.sin()];
            v.pos
                .push(std::array::from_fn(|i| (centre[i] + d[i] * size[i]) as f32));
            let q: V3 = std::array::from_fn(|i| d[i] / size[i]);
            let l = norm(q);
            v.nrm.push(q.map(|x| (x / l) as f32));
            v.uv.push([
                (s as f64 / segs as f64) as f32,
                (r as f64 / rings as f64) as f32,
            ]);
        }
    }
    let mut idx = Vec::new();
    for r in 0..rings {
        for s in 0..segs {
            let a = (r * (segs + 1) + s) as u32 + base;
            let w = segs as u32;
            idx.extend([a, a + w + 1, a + w + 2, a, a + w + 2, a + 1]);
        }
    }
    let n = v.pos.len();
    v.ji = vec![[head, 0, 0, 0]; n];
    v.jw = vec![[255, 0, 0, 0]; n];
    v.grp = vec![9; n];
    (v, idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_interpolates() {
        let mut v = vec![4.0, 1.0, 3.0, 2.0, 5.0];
        assert_eq!(percentile(&mut v, 30.0), 2.2);
        assert_eq!(percentile(&mut [7.0], 30.0), 7.0);
    }

    #[test]
    fn visor_is_a_closed_grid_on_the_head() {
        let (v, idx) = visor([-0.05, 1.6, 0.05], [0.05, 1.62, 0.07], 5, 100);
        assert_eq!(v.pos.len(), 13 * 33);
        assert_eq!(idx.len(), 12 * 32 * 6);
        assert!(idx.iter().all(|&i| (100..100 + 13 * 33).contains(&i)));
        assert!(v.grp.iter().all(|&g| g == 9) && v.ji.iter().all(|j| j[0] == 5));
    }
}
