//! `outline-fonts compare <a.ttf> <b.ttf> [px per em]`: rasterises every
//! glyph of both fonts at the same size and reports how much their
//! coverage differs (per glyph: the summed |a - b| over the summed
//! coverage; and the largest single-pixel difference).

use ab_glyph_rasterizer::{Point, Rasterizer, point};
use ttf_parser::{Face, GlyphId, OutlineBuilder};

struct Draw<'a> {
    r: &'a mut Rasterizer,
    s: f32,
    ox: f32,
    oy: f32,
    at: Point,
    start: Point,
}

impl Draw<'_> {
    fn p(&self, x: f32, y: f32) -> Point {
        point((x - self.ox) * self.s, (self.oy - y) * self.s)
    }
}

impl OutlineBuilder for Draw<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.at = self.p(x, y);
        self.start = self.at;
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.p(x, y);
        self.r.draw_line(self.at, p);
        self.at = p;
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (c, p) = (self.p(x1, y1), self.p(x, y));
        self.r.draw_quad(self.at, c, p);
        self.at = p;
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (c1, c2, p) = (self.p(x1, y1), self.p(x2, y2), self.p(x, y));
        self.r.draw_cubic(self.at, c1, c2, p);
        self.at = p;
    }
    fn close(&mut self) {
        if self.at != self.start {
            self.r.draw_line(self.at, self.start);
        }
        self.at = self.start;
    }
}

/// A glyph's coverage on a fixed canvas (font units -> pixels).
fn raster(face: &Face, id: u16, px: f32, area: [f32; 4]) -> Vec<f32> {
    let s = px / face.units_per_em() as f32;
    let (w, h) = (
        ((area[2] - area[0]) * s).ceil() as usize + 2,
        ((area[3] - area[1]) * s).ceil() as usize + 2,
    );
    let mut r = Rasterizer::new(w, h);
    let mut d = Draw {
        r: &mut r,
        s,
        ox: area[0] - 1.0 / s,
        oy: area[3] + 1.0 / s,
        at: point(0.0, 0.0),
        start: point(0.0, 0.0),
    };
    face.outline_glyph(GlyphId(id), &mut d);
    let mut out = vec![0.0; w * h];
    r.for_each_pixel(|i, v| out[i] = v.min(1.0));
    out
}

pub fn compare(a: &str, b: &str, px: f32) -> Result<(), String> {
    let (da, db) = (
        std::fs::read(a).map_err(|e| format!("{a}: {e}"))?,
        std::fs::read(b).map_err(|e| format!("{b}: {e}"))?,
    );
    let fa = Face::parse(&da, 0).map_err(|e| format!("{a}: {e}"))?;
    let fb = Face::parse(&db, 0).map_err(|e| format!("{b}: {e}"))?;
    if fa.number_of_glyphs() != fb.number_of_glyphs() || fa.units_per_em() != fb.units_per_em() {
        return Err("the fonts differ in glyph count or units per em".into());
    }
    let (mut total_diff, mut total_cov, mut worst, mut worst_px) =
        (0.0f64, 0.0f64, (0.0f64, 0u16), 0.0f32);
    for id in 0..fa.number_of_glyphs() {
        let (ba, bb) = (
            fa.glyph_bounding_box(GlyphId(id)),
            fb.glyph_bounding_box(GlyphId(id)),
        );
        let (Some(ba), Some(bb)) = (ba, bb) else {
            if ba.is_some() != bb.is_some() {
                return Err(format!("glyph {id} is empty in one font only"));
            }
            continue;
        };
        if fa.glyph_hor_advance(GlyphId(id)) != fb.glyph_hor_advance(GlyphId(id)) {
            return Err(format!("glyph {id}: advances differ"));
        }
        let area = [
            ba.x_min.min(bb.x_min) as f32,
            ba.y_min.min(bb.y_min) as f32,
            ba.x_max.max(bb.x_max) as f32,
            ba.y_max.max(bb.y_max) as f32,
        ];
        let (ra, rb) = (raster(&fa, id, px, area), raster(&fb, id, px, area));
        let diff: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - y).abs() as f64).sum();
        let cov: f64 = ra.iter().zip(&rb).map(|(x, y)| x.max(*y) as f64).sum();
        let px_max = ra
            .iter()
            .zip(&rb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        total_diff += diff;
        total_cov += cov;
        worst_px = worst_px.max(px_max);
        if std::env::var_os("OUTLINE_FONTS_DETAIL").is_some() && diff / cov.max(1e-9) > 0.01 {
            println!("glyph {id}: {:.2}% {ba:?} vs {bb:?}", 100.0 * diff / cov);
            // Where they differ: '+' only in a, '-' only in b, '#' both.
            let w = ((area[2] - area[0]) * px / fa.units_per_em() as f32).ceil() as usize + 2;
            for row in ra.chunks(w).zip(rb.chunks(w)) {
                let line: String = row
                    .0
                    .iter()
                    .zip(row.1)
                    .map(|(x, y)| match (*x > 0.5, *y > 0.5) {
                        (true, true) => '#',
                        (true, false) => '+',
                        (false, true) => '-',
                        _ => ' ',
                    })
                    .collect();
                println!("  {line}");
            }
        }
        if cov > 0.0 && diff / cov > worst.0 {
            worst = (diff / cov, id);
        }
    }
    println!(
        "{} glyphs at {px} px/em: coverage differs by {:.3}% overall, worst glyph {} {:.3}%, largest pixel difference {:.3}",
        fa.number_of_glyphs(),
        100.0 * total_diff / total_cov.max(1e-9),
        worst.1,
        100.0 * worst.0,
        worst_px
    );
    Ok(())
}
