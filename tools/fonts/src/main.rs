//! Builds the outline fonts behind the game's outlined labels: Lilita One
//! with every glyph grown by a round stroke, so one text entity in the
//! outline colour behind the label replaces the eight offset copies the
//! labels used (Bevy 0.15 has no text outline; each copy cost a text entity
//! whose glyphs were extracted, batched and drawn every frame).
//!
//! Lilita One is under the SIL Open Font License with the Reserved Font
//! Name "Lilita", so the modified fonts are renamed ("Popcorn Outline") and
//! stay under the OFL (assets/LilitaOne-OFL.txt).
//!
//!   assets/PopcornOutline-<NN>.ttf: grown by NN/100 em (04, 06, 10)
//!
//! usage: outline-fonts [assets dir]   (default: the repository's assets/)
//!        outline-fonts compare <a.ttf> <b.ttf> [px per em]
//!            (how far two fonts' rasterised glyphs differ)
//!
//! Each glyph's outline is flattened (curves to 0.1 font units), grown by
//! a round-joined offset (the union of the fill and a round stroke), and
//! written back as straight TrueType contours. The hinting programs, which
//! belong to the original outlines, are dropped.

mod compare;
mod sfnt;

use i_overlay::core::fill_rule::FillRule;
use i_overlay::float::simplify::SimplifyShape;
use i_overlay::mesh::outline::offset::OutlineOffset;
use i_overlay::mesh::style::{LineJoin, OutlineStyle};
use std::path::{Path, PathBuf};

/// Stroke (grow) distances as a share of the em; the game picks the closest
/// for each label (theme.rs spawn_label).
const GROWS: [f64; 3] = [0.04, 0.06, 0.10];
/// Largest distance of a flattened curve from the true one, font units.
const FLATNESS: f64 = 0.1;

/// Collects a glyph's contours as polygons.
#[derive(Default)]
struct Flatten {
    contours: Vec<Vec<[f64; 2]>>,
    at: [f64; 2],
}

impl Flatten {
    fn push(&mut self, p: [f64; 2]) {
        self.contours.last_mut().unwrap().push(p);
        self.at = p;
    }

    fn curve(&mut self, ctrl: &[[f64; 2]], to: [f64; 2]) {
        let from = self.at;
        let mut pts = vec![from];
        pts.extend_from_slice(ctrl);
        pts.push(to);
        // Segments for a deviation below FLATNESS (from the hull's size).
        let len: f64 = pts
            .windows(2)
            .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
            .sum();
        let n = ((len / (8.0 * FLATNESS).sqrt()).sqrt() * 2.0)
            .ceil()
            .max(1.0) as usize;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            let mut q = pts.clone();
            while q.len() > 1 {
                q = q
                    .windows(2)
                    .map(|w| {
                        [
                            w[0][0] + (w[1][0] - w[0][0]) * t,
                            w[0][1] + (w[1][1] - w[0][1]) * t,
                        ]
                    })
                    .collect();
            }
            self.push(q[0]);
        }
    }
}

impl ttf_parser::OutlineBuilder for Flatten {
    fn move_to(&mut self, x: f32, y: f32) {
        self.contours.push(Vec::new());
        self.push([x as f64, y as f64]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.push([x as f64, y as f64]);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.curve(&[[x1 as f64, y1 as f64]], [x as f64, y as f64]);
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.curve(
            &[[x1 as f64, y1 as f64], [x2 as f64, y2 as f64]],
            [x as f64, y as f64],
        );
    }
    fn close(&mut self) {
        let c = self.contours.last_mut().unwrap();
        if c.len() > 1 && c.first() == c.last() {
            c.pop();
        }
    }
}

/// Twice the signed area (positive: counter-clockwise, y up).
fn area2(c: &[[i32; 2]]) -> i64 {
    (0..c.len())
        .map(|i| {
            let (a, b) = (c[i], c[(i + 1) % c.len()]);
            a[0] as i64 * b[1] as i64 - b[0] as i64 * a[1] as i64
        })
        .sum()
}

/// Largest distance a dropped point may lie from the simplified contour,
/// font units.
const SIMPLIFY: f64 = 0.4;

/// Douglas-Peucker: the points of `c[a..=b]` worth keeping (marks `keep`).
fn douglas_peucker(c: &[[f64; 2]], a: usize, b: usize, keep: &mut [bool]) {
    if b <= a + 1 {
        return;
    }
    let (p, q) = (c[a], c[b % c.len()]);
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let len = (dx * dx + dy * dy).sqrt();
    let dist = |r: [f64; 2]| {
        if len == 0.0 {
            ((r[0] - p[0]).powi(2) + (r[1] - p[1]).powi(2)).sqrt()
        } else {
            ((r[0] - p[0]) * dy - (r[1] - p[1]) * dx).abs() / len
        }
    };
    let (far, d) = (a + 1..b)
        .map(|i| (i, dist(c[i])))
        .fold((a, 0.0), |m, x| if x.1 > m.1 { x } else { m });
    if d > SIMPLIFY {
        keep[far] = true;
        douglas_peucker(c, a, far, keep);
        douglas_peucker(c, far, b, keep);
    }
}

/// Simplifies, rounds to whole font units and drops repeated and
/// collinear points.
fn tidy(c: &[[f64; 2]]) -> Vec<[i32; 2]> {
    let n = c.len();
    let mut keep = vec![false; n];
    if n > 3 {
        // Split the ring at its first point and the point farthest from it.
        let d = |i: usize| (c[i][0] - c[0][0]).powi(2) + (c[i][1] - c[0][1]).powi(2);
        let far = (1..n).max_by(|&i, &j| d(i).total_cmp(&d(j))).unwrap();
        keep[0] = true;
        keep[far] = true;
        douglas_peucker(c, 0, far, &mut keep);
        douglas_peucker(c, far, n, &mut keep);
    } else {
        keep.iter_mut().for_each(|k| *k = true);
    }
    let mut pts: Vec<[i32; 2]> = Vec::with_capacity(c.len());
    for p in c.iter().zip(&keep).filter(|(_, k)| **k).map(|(p, _)| p) {
        let q = [p[0].round() as i32, p[1].round() as i32];
        if pts.last() != Some(&q) {
            pts.push(q);
        }
    }
    while pts.len() > 1 && pts.first() == pts.last() {
        pts.pop();
    }
    loop {
        let n = pts.len();
        if n < 3 {
            return pts;
        }
        let keep: Vec<bool> = (0..n)
            .map(|i| {
                let (a, b, c) = (pts[(i + n - 1) % n], pts[i], pts[(i + 1) % n]);
                let cross = (b[0] - a[0]) as i64 * (c[1] - b[1]) as i64
                    - (b[1] - a[1]) as i64 * (c[0] - b[0]) as i64;
                cross != 0
            })
            .collect();
        if keep.iter().all(|k| *k) {
            return pts;
        }
        let mut i = 0;
        pts.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
}

/// The glyph grown by `distance` (round joins), as clockwise outer
/// contours and counter-clockwise holes (TrueType's orientation).
pub fn grow(contours: &[Vec<[f64; 2]>], distance: f64) -> Vec<Vec<[i32; 2]>> {
    let shapes = contours.to_vec().simplify_shape(FillRule::NonZero);
    let style = OutlineStyle::new(distance).line_join(LineJoin::Round(0.05));
    let grown = shapes.outline(&style);
    let mut out = Vec::new();
    for shape in grown {
        for contour in shape {
            let mut c = tidy(&contour);
            if c.len() < 3 {
                continue;
            }
            // Outer boundaries come counter-clockwise: TrueType wants them
            // clockwise (and holes the other way round).
            c.reverse();
            if area2(&c) != 0 {
                out.push(c);
            }
        }
    }
    out
}

fn build(source: &[u8], grow_em: f64, out_dir: &Path) -> Result<(), String> {
    let face = ttf_parser::Face::parse(source, 0).map_err(|e| format!("source font: {e}"))?;
    let upm = face.units_per_em() as f64;
    let mut glyphs: Vec<Option<Vec<Vec<[i32; 2]>>>> = Vec::new();
    for id in 0..face.number_of_glyphs() {
        let mut f = Flatten::default();
        glyphs.push(match face.outline_glyph(ttf_parser::GlyphId(id), &mut f) {
            Some(_) if !f.contours.is_empty() => Some(grow(&f.contours, grow_em * upm)),
            _ => None,
        });
    }
    let style = format!("{:02}", (grow_em * 100.0).round() as i32);
    let family = "Popcorn Outline";
    let names = [
        (1, family.to_string()),
        (16, family.to_string()),
        (2, style.clone()),
        (17, style.clone()),
        (4, format!("{family} {style}")),
        (6, format!("PopcornOutline-{style}")),
        (
            3,
            format!("PopcornOutline-{style}; derived from Lilita One"),
        ),
    ];
    let bytes = sfnt::rebuild(source, &glyphs, &names)?;
    let out = out_dir.join(format!("PopcornOutline-{style}.ttf"));
    std::fs::write(&out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    let grown = glyphs.iter().filter(|g| g.is_some()).count();
    println!(
        "{} {grown} glyphs grown by {grow_em} em",
        out.file_name().unwrap().to_string_lossy()
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("compare") && (3..=4).contains(&args.len()) {
        let px = args.get(3).and_then(|p| p.parse().ok()).unwrap_or(64.0);
        return match compare::compare(&args[1], &args[2], px) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("outline-fonts: {e}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    let assets = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets"));
    let run = || -> Result<(), String> {
        let src = assets.join("LilitaOne-Regular.ttf");
        let source = std::fs::read(&src).map_err(|e| format!("{}: {e}", src.display()))?;
        for g in GROWS {
            build(&source, g, &assets)?;
        }
        Ok(())
    };
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("outline-fonts: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_grows_by_the_distance_with_round_corners() {
        let square = vec![vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]];
        let g = grow(&square, 10.0);
        assert_eq!(g.len(), 1);
        let xs: Vec<i32> = g[0].iter().map(|p| p[0]).collect();
        assert_eq!(
            (*xs.iter().min().unwrap(), *xs.iter().max().unwrap()),
            (-10, 110)
        );
        // Clockwise (TrueType outer contour) and round: more than 4 corners.
        assert!(area2(&g[0]) < 0 && g[0].len() > 8);
    }

    #[test]
    fn a_ring_keeps_its_hole_smaller() {
        let ring = vec![
            vec![[0.0, 0.0], [0.0, 100.0], [100.0, 100.0], [100.0, 0.0]],
            vec![[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]],
        ];
        let g = grow(&ring, 5.0);
        assert_eq!(g.len(), 2);
        let hole = g.iter().find(|c| area2(c) > 0).unwrap();
        let xs: Vec<i32> = hole.iter().map(|p| p[0]).collect();
        assert_eq!(
            (*xs.iter().min().unwrap(), *xs.iter().max().unwrap()),
            (35, 65)
        );
    }
}
