//! Popcorn Party's art, as the native game draws it: the home-theatre set,
//! the Dash-style popper, the buckets and the popcorn.

use dadtainment_sdk::ui::{gold, ink, popcorn_red};
use dadtainment_sdk::{Color, Shape, Vec2, mix, shade, star};

use crate::rng::Rng;

// ---- the set (core src/stage.rs) ------------------------------------------

/// Wide enough for ultra-wide windows; the camera shows 1080 high.
pub const STAGE_HALF_WIDTH: f32 = 1300.0;
const TOP: f32 = 540.0;
const BOTTOM: f32 = -540.0;
const FLOOR_Y: f32 = -400.0;
pub const VALANCE_Y: f32 = 470.0;
/// Top surface of the shelf the popper stands on.
pub const SHELF_Y: f32 = 50.0;
pub const SHELF_HALF_WIDTH: f32 = 640.0;
const CURTAIN_WIDTH: f32 = 230.0;
const WALL_STRIPE: f32 = 70.0;

/// Whether the wallpaper stripe at `x` is a light one (see back_wall).
fn light_stripe(x: f32) -> bool {
    ((x + STAGE_HALF_WIDTH) / WALL_STRIPE).floor() as i32 % 2 == 1
}

/// Wallpaper colour at a point: plum, darker at the top, with soft
/// vertical stripes and two warm spotlights.
fn wall_color(p: Vec2, light_stripe: bool) -> Color {
    let t = ((p.y - FLOOR_Y) / (TOP - FLOOR_Y)).clamp(0.0, 1.0);
    let mut c = mix(
        Color::srgb(0.33, 0.12, 0.22),
        Color::srgb(0.17, 0.06, 0.16),
        t,
    );
    if light_stripe {
        c = mix(c, Color::srgb(1.0, 0.8, 0.9), 0.035);
    }
    let spot = |centre: Vec2, radii: Vec2, color: Color, strength: f32| {
        let d = ((p - centre) / radii).length();
        (color, strength * (1.0 - d).max(0.0))
    };
    for (color, k) in [
        spot(
            Vec2::new(0.0, SHELF_Y + 120.0),
            Vec2::new(560.0, 330.0),
            Color::srgb(1.0, 0.78, 0.45),
            0.32,
        ),
        spot(
            Vec2::new(0.0, -200.0),
            Vec2::new(1100.0, 420.0),
            Color::srgb(1.0, 0.7, 0.55),
            0.12,
        ),
    ] {
        c = mix(c, color, k);
    }
    c
}

pub fn back_wall() -> Shape {
    let mut s = Shape::new();
    let w = STAGE_HALF_WIDTH;
    let stripe = WALL_STRIPE;
    let rows = 24;
    let mut x = -w;
    let mut odd = false;
    while x < w {
        let x1 = (x + stripe).min(w);
        for r in 0..rows {
            let y0 = FLOOR_Y + (TOP - FLOOR_Y) * r as f32 / rows as f32;
            let y1 = FLOOR_Y + (TOP - FLOOR_Y) * (r + 1) as f32 / rows as f32;
            let corners = [
                Vec2::new(x, y1),
                Vec2::new(x1, y1),
                Vec2::new(x1, y0),
                Vec2::new(x, y0),
            ];
            s.quad(corners, corners.map(|p| wall_color(p, odd)));
        }
        x = x1;
        odd = !odd;
    }
    s
}

pub fn posters() -> Shape {
    let mut s = Shape::new();
    for side in [-1.0f32, 1.0] {
        let c = Vec2::new(side * 830.0, 250.0);
        s.rounded_rect(
            c,
            Vec2::new(190.0, 270.0),
            8.0,
            Color::srgb(0.75, 0.55, 0.25),
            Color::srgb(0.5, 0.33, 0.14),
        );
        let inner = if side < 0.0 {
            (Color::srgb(0.2, 0.4, 0.8), Color::srgb(0.1, 0.15, 0.4))
        } else {
            (Color::srgb(0.9, 0.35, 0.3), Color::srgb(0.45, 0.1, 0.2))
        };
        s.rounded_rect(c, Vec2::new(160.0, 240.0), 4.0, inner.0, inner.1);
        star(
            &mut s,
            c + Vec2::new(0.0, 25.0),
            46.0,
            Color::srgb(1.0, 0.9, 0.55),
        );
        let panel = mix(inner.0, inner.1, 0.75);
        s.rounded_rect(
            c + Vec2::new(0.0, -70.0),
            Vec2::new(110.0, 16.0),
            8.0,
            mix(panel, Color::WHITE, 0.7),
            mix(panel, Color::WHITE, 0.55),
        );
        s.rounded_rect(
            c + Vec2::new(0.0, -95.0),
            Vec2::new(80.0, 10.0),
            5.0,
            mix(panel, Color::WHITE, 0.45),
            mix(panel, Color::WHITE, 0.35),
        );
    }
    s
}

/// The shelf's soft shadow on the wall (see-through, so its own mesh).
pub fn shelf_shadow() -> Shape {
    let mut s = Shape::new();
    let w = SHELF_HALF_WIDTH;
    s.quad(
        [
            Vec2::new(-w - 10.0, SHELF_Y - 26.0),
            Vec2::new(w + 10.0, SHELF_Y - 26.0),
            Vec2::new(w + 40.0, SHELF_Y - 70.0),
            Vec2::new(-w - 40.0, SHELF_Y - 70.0),
        ],
        [
            Color::srgba(0.0, 0.0, 0.0, 0.3),
            Color::srgba(0.0, 0.0, 0.0, 0.3),
            Color::srgba(0.0, 0.0, 0.0, 0.0),
            Color::srgba(0.0, 0.0, 0.0, 0.0),
        ],
    );
    s
}

pub fn shelf() -> Shape {
    let mut s = Shape::new();
    let w = SHELF_HALF_WIDTH;
    let wood = Color::srgb(0.62, 0.38, 0.2);
    s.rounded_rect(
        Vec2::new(0.0, SHELF_Y - 13.0),
        Vec2::new(2.0 * w + 8.0, 34.0),
        6.0,
        shade(wood, 0.55),
        shade(wood, 0.4),
    );
    s.rounded_rect(
        Vec2::new(0.0, SHELF_Y - 11.0),
        Vec2::new(2.0 * w, 28.0),
        5.0,
        wood,
        shade(wood, 0.7),
    );
    s.line(
        Vec2::new(-w + 6.0, SHELF_Y + 1.0),
        Vec2::new(w - 6.0, SHELF_Y + 1.0),
        3.0,
        mix(wood, Color::srgb(1.0, 0.85, 0.6), 0.5),
    );
    for x in [-w + 70.0, w - 70.0] {
        s.poly(
            &[
                Vec2::new(x - 12.0, SHELF_Y - 28.0),
                Vec2::new(x + 12.0, SHELF_Y - 28.0),
                Vec2::new(x + 12.0, SHELF_Y - 95.0),
            ],
            shade(wood, 0.45),
        );
    }
    s
}

pub fn floor() -> Shape {
    let mut s = Shape::new();
    let w = STAGE_HALF_WIDTH;
    let board = Color::srgb(0.47, 0.27, 0.15);
    s.quad(
        [
            Vec2::new(-w, FLOOR_Y),
            Vec2::new(w, FLOOR_Y),
            Vec2::new(w, BOTTOM),
            Vec2::new(-w, BOTTOM),
        ],
        [shade(board, 0.75), shade(board, 0.75), board, board],
    );
    let vanish = Vec2::new(0.0, 900.0);
    for i in -14..=14 {
        let bottom = Vec2::new(i as f32 * 170.0, BOTTOM);
        let t = (FLOOR_Y - BOTTOM) / (vanish.y - BOTTOM);
        let top = bottom.lerp(vanish, t);
        s.line(
            top,
            bottom,
            3.0,
            mix(shade(board, 0.85), Color::srgb(0.15, 0.07, 0.03), 0.45),
        );
    }
    s.quad(
        [
            Vec2::new(-w, FLOOR_Y + 8.0),
            Vec2::new(w, FLOOR_Y + 8.0),
            Vec2::new(w, FLOOR_Y - 10.0),
            Vec2::new(-w, FLOOR_Y - 10.0),
        ],
        [
            shade(gold(), 0.9),
            shade(gold(), 0.9),
            shade(gold(), 0.5),
            shade(gold(), 0.5),
        ],
    );
    s
}

pub fn curtains() -> Shape {
    let mut s = Shape::new();
    let velvet = Color::srgb(0.72, 0.08, 0.14);
    for side in [-1.0f32, 1.0] {
        let outer = side * STAGE_HALF_WIDTH;
        let inner_top = side * (960.0 - CURTAIN_WIDTH);
        let folds = 7;
        for f in 0..folds {
            let t0 = f as f32 / folds as f32;
            let t1 = (f + 1) as f32 / folds as f32;
            let x = |t: f32, y: f32| {
                let tie = 1.0 - 0.55 * (-((y - 40.0) / 220.0).powi(2)).exp();
                outer + (inner_top - outer) * t * tie
            };
            let ys = [TOP, 300.0, 120.0, 40.0, -60.0, -250.0, BOTTOM];
            for w in ys.windows(2) {
                let (ya, yb) = (w[0], w[1]);
                let light = mix(velvet, Color::srgb(1.0, 0.35, 0.35), 0.35);
                let dark = shade(velvet, 0.45);
                s.quad(
                    [
                        Vec2::new(x(t0, ya), ya),
                        Vec2::new(x(t1, ya), ya),
                        Vec2::new(x(t1, yb), yb),
                        Vec2::new(x(t0, yb), yb),
                    ],
                    [light, dark, dark, light],
                );
            }
        }
        let tie_x = outer + (inner_top - outer) * 0.45;
        s.capsule(
            Vec2::new(outer, 60.0),
            Vec2::new(tie_x, 30.0),
            16.0,
            shade(gold(), 0.8),
        );
        s.ball(
            Vec2::new(tie_x, 28.0),
            16.0,
            Color::srgb(1.0, 0.92, 0.5),
            shade(gold(), 0.6),
        );
    }
    s
}

pub fn valance() -> Shape {
    let mut s = Shape::new();
    let w = STAGE_HALF_WIDTH;
    let velvet = Color::srgb(0.62, 0.06, 0.12);
    s.quad(
        [
            Vec2::new(-w, TOP),
            Vec2::new(w, TOP),
            Vec2::new(w, VALANCE_Y),
            Vec2::new(-w, VALANCE_Y),
        ],
        [shade(velvet, 0.6), shade(velvet, 0.6), velvet, velvet],
    );
    let n = 18;
    let width = 2.0 * w / n as f32;
    for i in 0..n {
        let cx = -w + (i as f32 + 0.5) * width;
        s.ellipse_with(
            Vec2::new(cx, VALANCE_Y),
            Vec2::new(width * 0.52, 34.0),
            |p| {
                mix(
                    velvet,
                    shade(velvet, 0.5),
                    ((VALANCE_Y - p.y) / 34.0).clamp(0.0, 1.0),
                )
            },
        );
    }
    s.line(
        Vec2::new(-w, VALANCE_Y + 6.0),
        Vec2::new(w, VALANCE_Y + 6.0),
        6.0,
        shade(gold(), 0.9),
    );
    s
}

/// The marquee bulbs: their glow baked into the wall (opaque) and, over the
/// curtains, a see-through glow; and the bulbs' centres.
pub fn bulb_glows() -> (Shape, Shape, Vec<Vec2>) {
    let glow = Color::srgb(1.0, 0.85, 0.4);
    let mut baked = Shape::new();
    let mut over_curtains = Shape::new();
    let mut centres = Vec::new();
    let n = 31;
    for i in 0..n {
        let x =
            -STAGE_HALF_WIDTH + 80.0 + i as f32 * (2.0 * STAGE_HALF_WIDTH - 160.0) / (n - 1) as f32;
        let centre = Vec2::new(x, VALANCE_Y - 38.0);
        if x.abs() <= 700.0 {
            baked.ellipse_with(centre, Vec2::splat(30.0), |p| {
                let k = 0.55 * (1.0 - p.distance(centre) / 30.0).max(0.0);
                mix(wall_color(p, light_stripe(p.x)), glow, k)
            });
        } else {
            over_curtains.glow(
                centre,
                Vec2::splat(30.0),
                glow.with_alpha(0.55),
                Color::srgba(1.0, 0.6, 0.2, 0.0),
            );
        }
        centres.push(centre);
    }
    (baked, over_curtains, centres)
}

pub fn bulb() -> Shape {
    let mut bulb = Shape::new();
    bulb.circle(Vec2::ZERO, 10.0, Color::srgb(0.55, 0.35, 0.12));
    bulb.ball(
        Vec2::ZERO,
        8.5,
        Color::srgb(1.0, 0.98, 0.85),
        Color::srgb(1.0, 0.75, 0.3),
    );
    bulb
}

// ---- the popper (core popper.rs) ------------------------------------------

pub fn aqua() -> Color {
    Color::srgb(0.55, 0.88, 0.83)
}

fn body_outline() -> Vec<Vec2> {
    vec![
        Vec2::new(-62.0, 14.0),
        Vec2::new(50.0, 14.0),
        Vec2::new(47.0, 50.0),
        Vec2::new(50.0, 95.0),
        Vec2::new(58.0, 140.0),
        Vec2::new(68.0, 180.0),
        Vec2::new(74.0, 214.0),
        Vec2::new(-74.0, 214.0),
        Vec2::new(-73.0, 160.0),
        Vec2::new(-69.0, 90.0),
        Vec2::new(-65.0, 40.0),
    ]
}

fn hood_outline() -> Vec<Vec2> {
    vec![
        Vec2::new(-74.0, 222.0),
        Vec2::new(74.0, 222.0),
        Vec2::new(116.0, 224.0),
        Vec2::new(132.0, 230.0),
        Vec2::new(142.0, 274.0),
        Vec2::new(112.0, 300.0),
        Vec2::new(40.0, 322.0),
        Vec2::new(-60.0, 324.0),
        Vec2::new(-74.0, 310.0),
    ]
}

pub fn body_shape() -> Shape {
    let mut s = Shape::new();
    let ink = Color::srgb(0.13, 0.12, 0.14);
    let body = body_outline();
    s.outline(&body, 4.0, ink);
    let aqua = aqua();
    s.poly_with(&body, |p| {
        let side = ((p.x + 74.0) / 148.0).clamp(0.0, 1.0);
        let lit = mix(Color::srgb(0.74, 0.96, 0.92), aqua, side.powf(0.6));
        mix(lit, shade(aqua, 0.78), ((214.0 - p.y) / 214.0) * 0.45)
    });
    s.poly(
        &[
            Vec2::new(-56.0, 30.0),
            Vec2::new(-44.0, 30.0),
            Vec2::new(-50.0, 200.0),
            Vec2::new(-62.0, 200.0),
        ],
        Color::srgb(0.88, 0.99, 0.97),
    );
    s.rounded_rect(
        Vec2::new(-6.0, 9.0),
        Vec2::new(134.0, 18.0),
        7.0,
        Color::srgb(0.22, 0.2, 0.22),
        ink,
    );
    for x in [-52.0, 40.0] {
        s.ellipse(Vec2::new(x, 1.0), Vec2::new(12.0, 4.0), ink);
    }
    let button = Vec2::new(-8.0, 52.0);
    s.circle(button, 19.0, ink);
    s.ellipse_with(button, Vec2::splat(17.0), |p| {
        mix(
            Color::srgb(0.97, 0.98, 1.0),
            Color::srgb(0.45, 0.48, 0.52),
            ((p.y - button.y) / -17.0 + 1.0) * 0.5,
        )
    });
    s.ball(button, 11.5, mix(aqua, Color::WHITE, 0.3), shade(aqua, 0.7));
    s.rounded_rect(
        Vec2::new(0.0, 218.0),
        Vec2::new(156.0, 14.0),
        5.0,
        Color::srgb(0.3, 0.29, 0.32),
        ink,
    );
    s
}

pub fn hood_shape() -> Shape {
    let mut s = Shape::new();
    let hood = hood_outline();
    s.outline(&hood, 3.0, Color::srgba(0.85, 0.95, 1.0, 0.75));
    s.poly_with(&hood, |p| {
        mix(
            Color::srgba(0.85, 0.92, 1.0, 0.10),
            Color::srgba(1.0, 1.0, 1.0, 0.28),
            ((p.y - 222.0) / 96.0).clamp(0.0, 1.0),
        )
    });
    for k in 0..3 {
        let o = k as f32 * 11.0;
        s.line(
            Vec2::new(50.0 + o, 314.0 - o * 0.35),
            Vec2::new(112.0 + o * 0.6, 290.0 - o),
            2.5,
            Color::srgba(1.0, 1.0, 1.0, 0.4),
        );
    }
    s.poly(
        &[
            Vec2::new(-66.0, 306.0),
            Vec2::new(-60.0, 318.0),
            Vec2::new(36.0, 316.0),
            Vec2::new(32.0, 306.0),
        ],
        Color::srgba(1.0, 1.0, 1.0, 0.45),
    );
    s.poly(
        &[
            Vec2::new(117.0, 226.0),
            Vec2::new(132.0, 231.0),
            Vec2::new(141.0, 272.0),
            Vec2::new(128.0, 266.0),
        ],
        Color::srgba(0.1, 0.12, 0.16, 0.5),
    );
    let cup = Vec2::new(-12.0, 336.0);
    s.rounded_rect(
        cup + Vec2::new(44.0, -2.0),
        Vec2::new(20.0, 8.0),
        3.0,
        Color::srgba(1.0, 1.0, 1.0, 0.6),
        Color::srgba(0.9, 0.95, 1.0, 0.5),
    );
    s.rounded_rect(
        cup,
        Vec2::new(70.0, 26.0),
        6.0,
        Color::srgba(1.0, 1.0, 1.0, 0.35),
        Color::srgba(0.85, 0.92, 1.0, 0.18),
    );
    s.line(
        cup + Vec2::new(-35.0, 13.0),
        cup + Vec2::new(35.0, 13.0),
        3.0,
        Color::srgba(1.0, 1.0, 1.0, 0.7),
    );
    s
}

/// What a popped piece is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Plain,
    /// Buttered: worth 3 to the family tub.
    Golden,
}

/// A piece of popcorn as the popper's inner pile and the flying pieces use.
pub fn popcorn_shape(rng: &mut Rng, kernel: Kernel, size: f32) -> Shape {
    let (light, dark, outline) = match kernel {
        Kernel::Plain => (
            Color::srgb(1.0, 0.99, 0.93),
            Color::srgb(0.95, 0.84, 0.6),
            Color::srgb(0.55, 0.36, 0.15),
        ),
        Kernel::Golden => (
            Color::srgb(1.0, 0.95, 0.55),
            Color::srgb(0.98, 0.68, 0.12),
            Color::srgb(0.6, 0.33, 0.02),
        ),
    };
    let mut puffs = Vec::new();
    let n = 4 + (rng.f32() * 2.0) as usize;
    for i in 0..n {
        let a = i as f32 / n as f32 * core::f32::consts::TAU + rng.range(-0.4, 0.4);
        let d = if i == 0 {
            0.0
        } else {
            size * rng.range(0.42, 0.62)
        };
        puffs.push((Vec2::from_angle(a) * d, size * rng.range(0.42, 0.58)));
    }
    let mut s = Shape::new();
    for &(c, r) in &puffs {
        s.circle(c, r + size * 0.09, outline);
    }
    for &(c, r) in &puffs {
        s.ball(c, r, light, dark);
    }
    let hull = Color::srgb(0.75, 0.42, 0.12);
    s.ellipse(
        Vec2::new(size * 0.12, -size * 0.18),
        Vec2::new(size * 0.18, size * 0.11),
        hull,
    );
    s
}

// ---- buckets (core pieces.rs, flow.rs) ------------------------------------

/// Bucket, in its own frame: rim centre at the origin, body below.
pub const BUCKET_TOP_HALF: f32 = 100.0;
pub const BUCKET_BOTTOM_HALF: f32 = 72.0;
pub const BUCKET_HEIGHT: f32 = 165.0;

pub fn bucket_shape(color: Color) -> Shape {
    let mut s = Shape::new();
    let ink = Color::srgb(0.25, 0.04, 0.06);
    let body = [
        Vec2::new(-BUCKET_TOP_HALF, 0.0),
        Vec2::new(BUCKET_TOP_HALF, 0.0),
        Vec2::new(BUCKET_BOTTOM_HALF, -BUCKET_HEIGHT),
        Vec2::new(-BUCKET_BOTTOM_HALF, -BUCKET_HEIGHT),
    ];
    s.outline(&body, 5.0, ink);
    let stripes = 8;
    for i in 0..stripes {
        let t0 = i as f32 / stripes as f32 * 2.0 - 1.0;
        let t1 = (i + 1) as f32 / stripes as f32 * 2.0 - 1.0;
        let base = if i % 2 == 0 {
            popcorn_red()
        } else {
            Color::srgb(1.0, 0.97, 0.93)
        };
        let lit = |t: f32| shade(base, 1.0 - 0.38 * (t + 0.25).abs().powf(1.5));
        s.quad(
            [
                Vec2::new(t0 * BUCKET_TOP_HALF, 0.0),
                Vec2::new(t1 * BUCKET_TOP_HALF, 0.0),
                Vec2::new(t1 * BUCKET_BOTTOM_HALF, -BUCKET_HEIGHT),
                Vec2::new(t0 * BUCKET_BOTTOM_HALF, -BUCKET_HEIGHT),
            ],
            [lit(t0), lit(t1), lit(t1), lit(t0)],
        );
    }
    s.quad(
        [
            Vec2::new(-BUCKET_BOTTOM_HALF - 3.0, -BUCKET_HEIGHT + 16.0),
            Vec2::new(BUCKET_BOTTOM_HALF + 3.0, -BUCKET_HEIGHT + 16.0),
            Vec2::new(BUCKET_BOTTOM_HALF, -BUCKET_HEIGHT),
            Vec2::new(-BUCKET_BOTTOM_HALF, -BUCKET_HEIGHT),
        ],
        [shade(popcorn_red(), 0.6); 4],
    );
    let badge = Vec2::new(0.0, -BUCKET_HEIGHT * 0.5);
    s.circle(badge, 40.0, ink);
    s.circle(badge, 36.0, Color::srgb(1.0, 0.98, 0.92));
    star(&mut s, badge, 34.0, shade(color, 0.7));
    star(&mut s, badge + Vec2::new(0.0, 2.0), 29.0, color);
    s.rounded_rect(
        Vec2::new(0.0, 2.0),
        Vec2::new(2.0 * BUCKET_TOP_HALF + 16.0, 22.0),
        10.0,
        ink,
        ink,
    );
    s.rounded_rect(
        Vec2::new(0.0, 3.0),
        Vec2::new(2.0 * BUCKET_TOP_HALF + 10.0, 16.0),
        8.0,
        Color::WHITE,
        Color::srgb(0.85, 0.82, 0.8),
    );
    s
}

/// A static popcorn bucket heaped by `heap_points` (one puff per 3), in a
/// player's colour (or gold for the family tub).
pub fn podium_bucket(s: &mut Shape, color: Color, heap_points: i32) {
    let mut rng = Rng::new(heap_points as u64 + 3);
    let heap = (heap_points.max(0) as usize / 3).min(16);
    for i in 0..heap {
        let row = i / 5;
        let k = (i % 5) as f32 - 2.0;
        let mut piece = popcorn_shape(&mut rng, Kernel::Plain, 24.0);
        piece.transform(
            Vec2::new(
                k * 34.0 * (1.0 - row as f32 * 0.18),
                8.0 + row as f32 * 22.0,
            ),
            i as f32,
            Vec2::ONE,
        );
        s.extend(piece);
    }
    let mut tub = Shape::new();
    let top = BUCKET_TOP_HALF;
    let bottom = 72.0;
    let h = 165.0;
    let body = [
        Vec2::new(-top, 0.0),
        Vec2::new(top, 0.0),
        Vec2::new(bottom, -h),
        Vec2::new(-bottom, -h),
    ];
    tub.outline(&body, 5.0, ink());
    for i in 0..8 {
        let t0 = i as f32 / 8.0 * 2.0 - 1.0;
        let t1 = (i + 1) as f32 / 8.0 * 2.0 - 1.0;
        let c = if i % 2 == 0 {
            popcorn_red()
        } else {
            Color::srgb(1.0, 0.97, 0.93)
        };
        let lit = |t: f32| shade(c, 1.0 - 0.38 * (t + 0.25).abs().powf(1.5));
        tub.quad(
            [
                Vec2::new(t0 * top, 0.0),
                Vec2::new(t1 * top, 0.0),
                Vec2::new(t1 * bottom, -h),
                Vec2::new(t0 * bottom, -h),
            ],
            [lit(t0), lit(t1), lit(t1), lit(t0)],
        );
    }
    let badge = Vec2::new(0.0, -h * 0.5);
    tub.circle(badge, 40.0, ink());
    tub.circle(badge, 36.0, Color::srgb(1.0, 0.98, 0.92));
    star(&mut tub, badge, 30.0, color);
    tub.rounded_rect(
        Vec2::new(0.0, 2.0),
        Vec2::new(2.0 * top + 16.0, 22.0),
        10.0,
        ink(),
        ink(),
    );
    tub.rounded_rect(
        Vec2::new(0.0, 3.0),
        Vec2::new(2.0 * top + 10.0, 16.0),
        8.0,
        Color::WHITE,
        Color::srgb(0.85, 0.82, 0.8),
    );
    s.extend(tub);
}
