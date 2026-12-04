//! The start-up screen (docs/BRANDING.md): the DadTainment dad, built from
//! the launcher icon's own polygons (tools/branding/dadtainment_logo.svg),
//! assembles from flying facets under a giant "DadTainment". The hexagon and his amber
//! rim light draw themselves on, a sheen sweeps across him, his glasses catch
//! a glint, and amber motes drift up. Meanwhile the camera and the pose
//! engine warm up underneath, and the bar follows them.
//!
//! It adds no wait: the screen fades into the home screen once camera frames
//! arrive and the animation has played (MIN_SHOW), and any key, click or
//! touch skips it. Like the rest of the art (art.rs) it is baked
//! vertex-colour meshes moved by transforms. Everything shares one
//! material, whose alpha fades the lot out at the end.

use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};

use bevy::prelude::*;
use bevy::sprite::{AlphaMode2d, Anchor};

use crate::art::{Shape, mix};
use crate::launcher::Mode;
use crate::pose::{PlayField, PoseSourceKind, PoseStats};
use crate::sfx::{Loops, Sounds, play};
use crate::theme::{BRAND_AMBER as ACCENT, BrandFont};

static RUNNING: AtomicBool = AtomicBool::new(false);

/// The start-up screen is showing (the launcher ignores picks under it, and
/// the frame pacing in lib.rs leaves its 60 fps alone).
pub fn running() -> bool {
    RUNNING.load(Ordering::Relaxed)
}

/// World units per logo unit: the 400-unit logo drawn ~820 units tall.
const K: f32 = 2.05;
/// Where the logo's centre (200, 200) sits: the bust rises from the bottom
/// edge, the hexagon's top point clear below the giant name and the tagline.
const BUST_Y: f32 = -215.0;
/// Above every other screen (the HUD is 60, overlays 70).
const Z: f32 = 80.0;
/// Shortest show (the animation's length) and longest wait for the camera.
const MIN_SHOW: f32 = 3.4;
const MAX_WAIT: f32 = 9.0;
const EXIT_SECS: f32 = 0.7;
/// The giant wordmark: its size, where it settles (above his head) and how
/// far it rises to get there.
const BIG_SIZE: f32 = 200.0;
const BIG_Y: f32 = 373.0;
const BIG_RISE: f32 = 70.0;
/// The tagline's centre, under the giant name.
const TAGLINE_Y: f32 = 262.0;

type Pts = &'static [(f32, f32)];

/// The bust's facets, back to front (dadtainment_logo.svg), dimmed like the poster.
const FACETS: &[(Pts, u32)] = &[
    // Body.
    (
        &[(20., 400.), (40., 330.), (120., 292.), (110., 400.)],
        0x57575e,
    ),
    (
        &[
            (110., 400.),
            (120., 292.),
            (166., 278.),
            (200., 312.),
            (200., 400.),
        ],
        0x4a4a51,
    ),
    (
        &[(40., 330.), (120., 292.), (166., 262.), (168., 282.)],
        0x6c6c73,
    ),
    (
        &[(380., 400.), (360., 330.), (280., 292.), (290., 400.)],
        0x3a3a40,
    ),
    (
        &[
            (290., 400.),
            (280., 292.),
            (234., 278.),
            (200., 312.),
            (200., 400.),
        ],
        0x333339,
    ),
    (
        &[(360., 330.), (280., 292.), (234., 262.), (232., 282.)],
        0x48484f,
    ),
    // Neck.
    (
        &[(168., 240.), (200., 242.), (200., 300.), (166., 288.)],
        0xb4b4b9,
    ),
    (
        &[(232., 240.), (200., 242.), (200., 300.), (234., 288.)],
        0x929298,
    ),
    (
        &[
            (172., 254.),
            (200., 262.),
            (228., 254.),
            (232., 268.),
            (200., 276.),
            (168., 268.),
        ],
        0x7c7c82,
    ),
    // Collar, tie and pocket.
    (
        &[(164., 272.), (200., 306.), (186., 320.), (156., 286.)],
        0xececef,
    ),
    (
        &[(236., 272.), (200., 306.), (214., 320.), (244., 286.)],
        0xcfcfd4,
    ),
    (
        &[(191., 304.), (209., 304.), (205., 318.), (195., 318.)],
        0x26262b,
    ),
    (
        &[
            (195., 318.),
            (205., 318.),
            (213., 388.),
            (200., 400.),
            (187., 388.),
        ],
        0x1a1a1e,
    ),
    (
        &[(248., 346.), (290., 346.), (290., 380.), (248., 380.)],
        0x2c2c31,
    ),
    // Ears.
    (
        &[(128., 152.), (140., 150.), (142., 190.), (132., 186.)],
        0xbdbdc2,
    ),
    (
        &[(272., 152.), (260., 150.), (258., 190.), (268., 186.)],
        0x9a9aa0,
    ),
    // Face: one tone, a shadow band down the far side, nose, mouth.
    (
        &[
            (200., 96.),
            (244., 106.),
            (260., 150.),
            (256., 200.),
            (250., 230.),
            (228., 254.),
            (200., 262.),
            (172., 254.),
            (150., 230.),
            (144., 200.),
            (140., 150.),
            (156., 106.),
        ],
        0xd6d6db,
    ),
    (
        &[
            (244., 106.),
            (260., 150.),
            (256., 200.),
            (250., 230.),
            (228., 254.),
            (236., 226.),
            (242., 196.),
            (245., 150.),
            (236., 110.),
        ],
        0xb4b4ba,
    ),
    (&[(200., 158.), (208., 200.), (200., 206.)], 0xa0a0a6),
    (
        &[(186., 226.), (214., 226.), (212., 230.), (188., 230.)],
        0x55555b,
    ),
    // Hair.
    (
        &[
            (136., 150.),
            (134., 112.),
            (150., 84.),
            (184., 70.),
            (226., 68.),
            (258., 82.),
            (268., 112.),
            (264., 150.),
            (256., 124.),
            (240., 108.),
            (200., 104.),
            (170., 110.),
            (150., 124.),
            (142., 150.),
        ],
        0x2f2f35,
    ),
    (
        &[
            (150., 84.),
            (184., 70.),
            (226., 68.),
            (258., 82.),
            (240., 92.),
            (200., 88.),
            (168., 96.),
        ],
        0x45454c,
    ),
    (
        &[(170., 96.), (206., 78.), (250., 84.), (214., 90.)],
        0x6a6a73,
    ),
    // Brows.
    (
        &[(148., 138.), (190., 140.), (190., 146.), (150., 144.)],
        0x2a2a2f,
    ),
    (
        &[(252., 138.), (210., 140.), (210., 146.), (250., 144.)],
        0x2a2a2f,
    ),
];

/// Lines drawn on once he has assembled: (points, width, colour, dimmed,
/// start). The crisp highlights stay bright over the dimmed bust; the last
/// three are the amber rim on his shadow side.
const LINES: &[(Pts, f32, u32, bool, f32)] = &[
    (&[(126., 352.), (196., 340.)], 2.0, 0x7a7a82, true, 1.25),
    (&[(204., 340.), (274., 352.)], 2.0, 0x26262b, true, 1.25),
    (&[(197., 322.), (193., 384.)], 1.5, 0x4a4a52, true, 1.25),
    (&[(166., 110.), (158., 82.)], 3.0, 0x1a1a1e, true, 1.25),
    (
        &[(40., 330.), (120., 292.), (166., 262.)],
        2.0,
        0x8e8e96,
        false,
        1.35,
    ),
    (
        &[(150., 230.), (172., 254.), (200., 262.)],
        2.0,
        0xb4b4ba,
        false,
        1.45,
    ),
    (&[(156., 106.), (140., 150.)], 1.5, 0xd6d6dc, false, 1.45),
    (
        &[(170., 96.), (206., 78.), (250., 84.)],
        1.5,
        0x9a9aa2,
        false,
        1.5,
    ),
    (
        &[(380., 400.), (360., 330.), (280., 292.), (234., 262.)],
        3.0,
        0,
        false,
        1.6,
    ),
    (
        &[(256., 200.), (250., 230.), (228., 254.)],
        2.5,
        0,
        false,
        1.8,
    ),
    (
        &[(258., 82.), (268., 112.), (264., 150.)],
        2.5,
        0,
        false,
        1.9,
    ),
];

const HEX_OUTER: Pts = &[
    (200., -6.),
    (380., 98.),
    (380., 306.),
    (200., 410.),
    (20., 306.),
    (20., 98.),
];
const HEX_INNER: Pts = &[
    (200., 18.),
    (358., 110.),
    (358., 294.),
    (200., 386.),
    (42., 294.),
    (42., 110.),
];

fn hex(c: u32) -> Color {
    Color::srgb_u8((c >> 16) as u8, (c >> 8) as u8, c as u8)
}

/// The poster's CSS `brightness(0.6) contrast(1.2)`.
fn dim(c: u32) -> Color {
    let f = |v: u32| (((v & 0xff) as f32 / 255.0 * 0.6 - 0.5) * 1.2 + 0.5).clamp(0.0, 1.0);
    Color::srgb(f(c >> 16), f(c >> 8), f(c))
}

/// A logo point in the bust's space (y up, centre at the origin).
fn w(x: f32, y: f32) -> Vec2 {
    Vec2::new((x - 200.0) * K, (200.0 - y) * K)
}

/// The DadTainment logo as one shape (the launcher icon's look: the dad, undimmed,
/// in the amber hexagon), `size` world units tall, centred on `centre`:
/// the home screen's mark.
pub fn logo(s: &mut Shape, centre: Vec2, size: f32) {
    let k = size / 400.0;
    let p = |x: f32, y: f32| centre + Vec2::new(x - 200.0, 200.0 - y) * k;
    let pts = |v: Pts| v.iter().map(|&(x, y)| p(x, y)).collect::<Vec<_>>();
    let hexagon = pts(&[
        (200., 14.),
        (362., 107.),
        (362., 293.),
        (200., 386.),
        (38., 293.),
        (38., 107.),
    ]);
    s.outline(&hexagon, 6.0 * k, ACCENT);
    s.poly(&hexagon, hex(0x26262b));
    for (v, color) in FACETS {
        // Inside the hexagon: the body's outer corners pulled in.
        let clipped: Vec<(f32, f32)> = v
            .iter()
            .map(|&(x, y)| (x.clamp(48.0, 352.0), y.min(380.0)))
            .collect();
        s.poly_any(
            &clipped.iter().map(|&(x, y)| p(x, y)).collect::<Vec<_>>(),
            hex(*color),
        );
    }
    for (v, width, color, _, _) in LINES {
        let color = if *color == 0 { ACCENT } else { hex(*color) };
        for seg in v.windows(2) {
            let (a, b) = (
                p(seg[0].0.clamp(48.0, 352.0), seg[0].1.min(380.0)),
                p(seg[1].0.clamp(48.0, 352.0), seg[1].1.min(380.0)),
            );
            s.line(a, b, (width * k).max(1.5), color);
        }
    }
    let frame = hex(0x0c0c0e);
    for cx in [169.0, 231.0] {
        s.poly(
            &Shape::rounded_rect_points(p(cx, 167.0), Vec2::new(58.0, 42.0) * k, 13.0 * k),
            frame,
        );
        s.poly(
            &Shape::rounded_rect_points(p(cx, 167.0), Vec2::new(42.0, 26.0) * k, 5.0 * k),
            hex(0x3a3a40),
        );
    }
    s.poly(
        &pts(&[(194., 162.), (206., 162.), (206., 168.), (194., 168.)]),
        frame,
    );
    s.poly_any(
        &pts(&[(152., 178.), (166., 156.), (172., 156.), (158., 178.)]),
        Color::srgba(1.0, 1.0, 1.0, 0.9),
    );
}

fn mapped(pts: Pts) -> Vec<Vec2> {
    pts.iter().map(|&(x, y)| w(x, y)).collect()
}

fn ease_out(u: f32) -> f32 {
    1.0 - (1.0 - u).powi(3)
}

fn ease_out_back(u: f32) -> f32 {
    let (c1, c3) = (1.70158, 2.70158);
    1.0 + c3 * (u - 1.0).powi(3) + c1 * (u - 1.0).powi(2)
}

fn progress(t: f32, delay: f32, dur: f32) -> f32 {
    ((t - delay) / dur).clamp(0.0, 1.0)
}

#[derive(Resource)]
struct Intro {
    t: f32,
    /// The bar's shown progress (0..1).
    shown: f32,
    ready: bool,
    exit_at: Option<f32>,
    glinted: bool,
    /// Desktop `DAD_INTRO_STILL=<seconds>`: hold that moment (screenshots).
    still: Option<f32>,
    material: Handle<ColorMaterial>,
    /// The frame pacing to restore (lib.rs; Android).
    #[cfg(target_os = "android")]
    pacing: Option<(bevy::winit::UpdateMode, bevy::winit::UpdateMode)>,
}

#[derive(Component)]
struct IntroRoot;

#[derive(Component)]
struct Bust;

/// A facet flying in from `from` to `home`, spinning into place.
#[derive(Component)]
struct Fly {
    home: Vec3,
    from: Vec3,
    spin: f32,
    delay: f32,
}

/// A line segment growing from its start (its x scale).
#[derive(Component)]
struct DrawOn {
    delay: f32,
    dur: f32,
}

/// Scales up from nothing; `back` overshoots a little.
#[derive(Component)]
struct Pop {
    delay: f32,
    dur: f32,
    back: bool,
}

/// Slides in sideways (from `dx` away) at `delay`, hidden before.
#[derive(Component)]
struct Slide {
    home: Vec3,
    dx: f32,
    delay: f32,
}

/// Text fading in to `color` (and out with the screen).
#[derive(Component)]
struct Fade {
    color: Color,
    delay: f32,
    dur: f32,
}

/// Follows the screen's left (-1) or right (+1) edge.
#[derive(Component)]
struct Corner(f32);

#[derive(Component)]
struct BigText;

#[derive(Component)]
struct Shard {
    base: Vec3,
    phase: f32,
    spin: f32,
}

#[derive(Component)]
struct Mote {
    x: f32,
    speed: f32,
    phase: f32,
}

#[derive(Component)]
struct Sheen;

#[derive(Component)]
struct Sparkle;

#[derive(Component)]
struct BarFill;

#[derive(Component)]
struct BarLabel;

const BAR_W: f32 = 330.0;
const MARGIN: f32 = 96.0;

pub struct IntroPlugin;

impl Plugin for IntroPlugin {
    fn build(&self, app: &mut App) {
        // `tick` runs last: when the screen ends it removes Intro, and a
        // system still to run that frame would find it gone (a panic, seen
        // on the Pixel).
        app.add_systems(Startup, spawn_intro).add_systems(
            Update,
            (
                (
                    fly, draw_on, pop, slide, fade_text, big_text, bust, ambient, corners,
                ),
                tick,
            )
                .chain()
                .run_if(resource_exists::<Intro>),
        );
    }
}

/// A small deterministic generator: the same scatter every start.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
}

fn spawn_mesh(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<ColorMaterial>,
    shape: Shape,
    transform: Transform,
) -> Entity {
    commands
        .spawn((
            Mesh2d(meshes.add(shape.mesh())),
            MeshMaterial2d(material.clone()),
            transform,
        ))
        .id()
}

/// A line drawn on segment by segment over `dur` (each segment in
/// proportion to its length), as children collected in `kids`.
#[allow(clippy::too_many_arguments)]
fn spawn_draw_on(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<ColorMaterial>,
    kids: &mut Vec<Entity>,
    pts: &[Vec2],
    width: f32,
    color: Color,
    delay: f32,
    dur: f32,
    z: f32,
) {
    let total: f32 = pts.windows(2).map(|s| s[0].distance(s[1])).sum();
    let mut done = 0.0;
    for s in pts.windows(2) {
        let (a, b) = (s[0], s[1]);
        let len = a.distance(b);
        let mut line = Shape::new();
        line.capsule(Vec2::ZERO, Vec2::new(len, 0.0), width, color);
        kids.push(
            commands
                .spawn((
                    Mesh2d(meshes.add(line.mesh())),
                    MeshMaterial2d(material.clone()),
                    Transform::from_translation(a.extend(z))
                        .with_rotation(Quat::from_rotation_z((b - a).to_angle()))
                        .with_scale(Vec3::new(0.0, 1.0, 1.0)),
                    DrawOn {
                        delay: delay + dur * done / total,
                        dur: dur * len / total,
                    },
                ))
                .id(),
        );
        done += len;
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_intro(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    font: Res<BrandFont>,
    mut loops: ResMut<Loops>,
    #[cfg(target_os = "android")] mut pacing: Option<ResMut<bevy::winit::WinitSettings>>,
) {
    // Test and benchmark launches go straight to their game; a hot phone
    // skips the show.
    if crate::launcher::game_requested() || crate::thermal::level() >= 2 {
        return;
    }
    RUNNING.store(true, Ordering::Relaxed);
    // The home theme waits for the reveal.
    loops.home = 0.0;
    let material = materials.add(ColorMaterial {
        color: Color::WHITE,
        alpha_mode: AlphaMode2d::Blend,
        texture: None,
    });
    let meshes = &mut *meshes;
    let mut rng = Lcg(11);
    let mut kids = Vec::new();
    let bg = hex(0x1a1a1d);

    // Backdrop: flat charcoal, a soft light behind the bust and a faint
    // amber glow on his rim side.
    let mut back = Shape::new();
    back.quad(
        [
            Vec2::new(-2600.0, 700.0),
            Vec2::new(2600.0, 700.0),
            Vec2::new(2600.0, -700.0),
            Vec2::new(-2600.0, -700.0),
        ],
        [bg; 4],
    );
    back.glow(
        Vec2::new(0.0, 60.0),
        Vec2::new(780.0, 580.0),
        hex(0x2c2c32),
        bg,
    );
    back.glow(
        Vec2::new(560.0, -330.0),
        Vec2::new(620.0, 460.0),
        ACCENT.with_alpha(0.05),
        ACCENT.with_alpha(0.0),
    );
    kids.push(spawn_mesh(
        &mut commands,
        meshes,
        &material,
        back,
        Transform::from_xyz(0.0, 0.0, Z),
    ));

    // Low-poly shards drifting at the sides.
    for i in 0..14 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let pos = Vec2::new(
            side * (380.0 + rng.next() * 720.0),
            -480.0 + rng.next() * 960.0,
        );
        let r = 40.0 + rng.next() * 110.0;
        let a0 = rng.next() * TAU;
        let pts: Vec<Vec2> = (0..3)
            .map(|k| {
                Vec2::from_angle(a0 + k as f32 * 2.1 + rng.next() * 0.5)
                    * r
                    * (0.6 + rng.next() * 0.4)
            })
            .collect();
        let mut s = Shape::new();
        s.poly(&pts, mix(hex(0x1f1f23), hex(0x2e2e33), rng.next()));
        let base = pos.extend(Z + 0.5 + i as f32 * 0.001);
        let e = spawn_mesh(
            &mut commands,
            meshes,
            &material,
            s,
            Transform::from_translation(base),
        );
        commands.entity(e).insert(Shard {
            base,
            phase: rng.next() * TAU,
            spin: (rng.next() - 0.5) * 0.12,
        });
        kids.push(e);
    }

    // The giant "DadTainment" across the top, above his head: the letters
    // in near-white, the T in amber, so the name reads from the couch. In
    // front of the hexagon and the motes (the outline passes behind the
    // letters), behind the dad.
    let big = TextFont {
        font: font.0.clone(),
        font_size: BIG_SIZE,
        ..default()
    };
    let letters = hex(0xe6e6ea);
    kids.push(
        commands
            .spawn((
                BigText,
                Text2d::new("Dad"),
                big.clone(),
                TextColor(Color::NONE),
                Fade {
                    color: letters,
                    delay: 0.25,
                    dur: 0.9,
                },
                Transform::from_xyz(0.0, BIG_Y - BIG_RISE, Z + 2.4),
            ))
            .with_children(|p| {
                p.spawn((
                    TextSpan::new("T"),
                    big.clone(),
                    TextColor(Color::NONE),
                    Fade {
                        color: ACCENT,
                        delay: 0.25,
                        dur: 0.9,
                    },
                ));
                p.spawn((
                    TextSpan::new("ainment"),
                    big,
                    TextColor(Color::NONE),
                    Fade {
                        color: letters,
                        delay: 0.25,
                        dur: 0.9,
                    },
                ));
            })
            .id(),
    );

    // The hexagon: a smoky fill, then its outlines drawn on.
    let centre = w(200.0, 202.0);
    let mut fill = Shape::new();
    fill.poly(
        &mapped(HEX_OUTER)
            .iter()
            .map(|p| *p - centre)
            .collect::<Vec<_>>(),
        bg.with_alpha(0.55),
    );
    let e = spawn_mesh(
        &mut commands,
        meshes,
        &material,
        fill,
        Transform::from_translation((centre + Vec2::new(0.0, BUST_Y)).extend(Z + 2.0))
            .with_scale(Vec3::ZERO),
    );
    commands.entity(e).insert(Pop {
        delay: 0.3,
        dur: 0.6,
        back: false,
    });
    kids.push(e);
    let ring = |pts: Pts| {
        let mut v: Vec<Vec2> = mapped(pts)
            .iter()
            .map(|p| *p + Vec2::new(0.0, BUST_Y))
            .collect();
        v.push(v[0]);
        v
    };
    spawn_draw_on(
        &mut commands,
        meshes,
        &material,
        &mut kids,
        &ring(HEX_INNER),
        1.2 * K,
        hex(0x3a3a40),
        0.6,
        0.9,
        Z + 2.1,
    );
    spawn_draw_on(
        &mut commands,
        meshes,
        &material,
        &mut kids,
        &ring(HEX_OUTER),
        2.0 * K,
        ACCENT.with_alpha(0.7),
        0.45,
        0.8,
        Z + 2.2,
    );

    // Amber motes rising, behind the giant name (none crosses a letter).
    for _ in 0..16 {
        let mut s = Shape::new();
        s.glow(
            Vec2::ZERO,
            Vec2::splat(10.0),
            ACCENT.with_alpha(0.45),
            ACCENT.with_alpha(0.0),
        );
        s.circle(Vec2::ZERO, 2.0 + rng.next() * 1.5, ACCENT.with_alpha(0.85));
        let e = spawn_mesh(
            &mut commands,
            meshes,
            &material,
            s,
            Transform::from_xyz(0.0, -2000.0, Z + 2.3),
        );
        commands.entity(e).insert(Mote {
            x: (rng.next() - 0.5) * 1900.0,
            speed: 18.0 + rng.next() * 28.0,
            phase: rng.next(),
        });
        kids.push(e);
    }

    // The bust: facets fly in from all sides and assemble, back to front.
    let mut parts = Vec::new();
    for (i, (pts, color)) in FACETS.iter().enumerate() {
        let pts = mapped(pts);
        let c = pts.iter().copied().sum::<Vec2>() / pts.len() as f32;
        let mut s = Shape::new();
        s.poly_any(&pts.iter().map(|p| *p - c).collect::<Vec<_>>(), dim(*color));
        let z = i as f32 * 0.01;
        let dir = Vec2::from_angle((rng.next() - 0.5) * 0.9)
            .rotate((c - Vec2::new(0.0, 60.0)).normalize_or(Vec2::Y));
        let from = c + dir * (520.0 + rng.next() * 520.0);
        let e = spawn_mesh(
            &mut commands,
            meshes,
            &material,
            s,
            Transform::from_translation(from.extend(z)).with_scale(Vec3::ZERO),
        );
        commands.entity(e).insert(Fly {
            home: c.extend(z),
            from: from.extend(z),
            spin: (rng.next() - 0.5) * 3.0,
            delay: 0.1 + i as f32 * 0.03,
        });
        parts.push(e);
    }
    // Then his details and the crisp highlights are drawn on, and the
    // amber rim last.
    for (pts, width, color, dimmed, delay) in LINES {
        let color = match (*color, *dimmed) {
            (0, _) => ACCENT,
            (c, true) => dim(c),
            (c, false) => hex(c),
        };
        spawn_draw_on(
            &mut commands,
            meshes,
            &material,
            &mut parts,
            &mapped(pts),
            width * K,
            color,
            *delay,
            0.35,
            0.5,
        );
    }
    // Pens, then the glasses pop on.
    let pc = w(269.0, 337.0);
    let mut pens = Shape::new();
    for (x0, y0) in [(256.0, 326.0), (267.0, 322.0), (278.0, 328.0)] {
        pens.poly(
            &[
                w(x0, y0) - pc,
                w(x0 + 4.0, y0) - pc,
                w(x0 + 4.0, 348.0) - pc,
                w(x0, 348.0) - pc,
            ],
            hex(0xc8c8cd),
        );
    }
    let e = spawn_mesh(
        &mut commands,
        meshes,
        &material,
        pens,
        Transform::from_translation(pc.extend(0.55)).with_scale(Vec3::ZERO),
    );
    commands.entity(e).insert(Pop {
        delay: 1.3,
        dur: 0.35,
        back: true,
    });
    parts.push(e);
    let gc = w(200.0, 167.0);
    let frame = hex(0x0c0c0e);
    let mut glasses = Shape::new();
    let rect = |x0: f32, y0: f32, x1: f32, y1: f32| {
        [
            w(x0, y0) - gc,
            w(x1, y0) - gc,
            w(x1, y1) - gc,
            w(x0, y1) - gc,
        ]
    };
    glasses.poly(&rect(194.0, 162.0, 206.0, 168.0), frame);
    glasses.poly_any(
        &[
            w(130.0, 158.0) - gc,
            w(144.0, 160.0) - gc,
            w(144.0, 166.0) - gc,
            w(130.0, 164.0) - gc,
        ],
        frame,
    );
    glasses.poly_any(
        &[
            w(270.0, 158.0) - gc,
            w(256.0, 160.0) - gc,
            w(256.0, 166.0) - gc,
            w(270.0, 164.0) - gc,
        ],
        frame,
    );
    for cx in [169.0, 231.0] {
        let c = w(cx, 167.0) - gc;
        glasses.poly(
            &Shape::rounded_rect_points(c, Vec2::new(58.0, 42.0) * K, 13.0 * K),
            frame,
        );
        glasses.poly(
            &Shape::rounded_rect_points(c, Vec2::new(42.0, 26.0) * K, 5.0 * K),
            hex(0x2a2a2f),
        );
    }
    let glint = |pts: [(f32, f32); 4]| pts.map(|(x, y)| w(x, y) - gc);
    glasses.poly_any(
        &glint([
            (152.0, 178.0),
            (166.0, 156.0),
            (172.0, 156.0),
            (158.0, 178.0),
        ]),
        Color::srgba(1.0, 1.0, 1.0, 0.9),
    );
    glasses.poly_any(
        &glint([
            (214.0, 178.0),
            (228.0, 156.0),
            (232.0, 156.0),
            (218.0, 178.0),
        ]),
        Color::srgba(1.0, 1.0, 1.0, 0.55),
    );
    let e = spawn_mesh(
        &mut commands,
        meshes,
        &material,
        glasses,
        Transform::from_translation(gc.extend(0.6)).with_scale(Vec3::ZERO),
    );
    commands.entity(e).insert(Pop {
        delay: 1.1,
        dur: 0.4,
        back: true,
    });
    parts.push(e);
    // The glint's sparkle on his left lens.
    let mut star = Shape::new();
    star.glow(
        Vec2::ZERO,
        Vec2::splat(30.0),
        Color::srgba(1.0, 1.0, 1.0, 0.25),
        Color::srgba(1.0, 1.0, 1.0, 0.0),
    );
    let pts: Vec<Vec2> = (0..8)
        .map(|k| Vec2::from_angle(k as f32 * TAU / 8.0) * if k % 2 == 0 { 46.0 } else { 7.0 })
        .collect();
    star.poly(&pts, Color::srgba(1.0, 1.0, 1.0, 0.95));
    let e = spawn_mesh(
        &mut commands,
        meshes,
        &material,
        star,
        Transform::from_translation(w(160.0, 160.0).extend(0.8)).with_scale(Vec3::ZERO),
    );
    commands.entity(e).insert(Sparkle);
    parts.push(e);
    let bust = commands
        .spawn((
            Bust,
            Transform::from_xyz(0.0, BUST_Y, Z + 3.0),
            Visibility::default(),
        ))
        .add_children(&parts)
        .id();
    kids.push(bust);

    // A sheen sweeping across now and then.
    let mut sheen = Shape::new();
    let (half, glow) = (110.0, Color::srgba(1.0, 1.0, 1.0, 0.055));
    let clear = glow.with_alpha(0.0);
    sheen.quad(
        [
            Vec2::new(-half, 800.0),
            Vec2::new(0.0, 800.0),
            Vec2::new(0.0, -800.0),
            Vec2::new(-half, -800.0),
        ],
        [clear, glow, glow, clear],
    );
    sheen.quad(
        [
            Vec2::new(0.0, 800.0),
            Vec2::new(half, 800.0),
            Vec2::new(half, -800.0),
            Vec2::new(0.0, -800.0),
        ],
        [glow, clear, clear, glow],
    );
    let e = spawn_mesh(
        &mut commands,
        meshes,
        &material,
        sheen,
        Transform::from_xyz(-3000.0, 0.0, Z + 5.0).with_rotation(Quat::from_rotation_z(-0.35)),
    );
    commands.entity(e).insert(Sheen);
    kids.push(e);

    // The tagline, centred under the giant name; bottom right, the bar and
    // what it waits for.
    let text = |size: f32| TextFont {
        font: font.0.clone(),
        font_size: size,
        ..default()
    };
    kids.push(
        commands
            .spawn((
                Text2d::new("DAD'S ENTERTAINMENT XPERIENCE"),
                text(38.0),
                // Always on one line.
                TextLayout::new_with_no_wrap(),
                TextColor(Color::NONE),
                Fade {
                    color: hex(0xb8b8c0),
                    delay: 1.2,
                    dur: 0.6,
                },
                Transform::from_xyz(0.0, TAGLINE_Y, Z + 2.4),
            ))
            .id(),
    );
    let bottom = -540.0;
    let right = commands
        .spawn((
            Corner(1.0),
            Transform::from_xyz(960.0, bottom, Z + 6.0),
            Visibility::default(),
        ))
        .with_children(|p| {
            let mut track = Shape::new();
            track.rounded_rect(
                Vec2::new(BAR_W * 0.5, 0.0),
                Vec2::new(BAR_W, 6.0),
                3.0,
                hex(0x34343a),
                hex(0x34343a),
            );
            let home = Vec3::new(-MARGIN - BAR_W, 100.0, 0.0);
            p.spawn((
                Mesh2d(meshes.add(track.mesh())),
                MeshMaterial2d(material.clone()),
                Slide {
                    home,
                    dx: 70.0,
                    delay: 1.7,
                },
                Transform::from_translation(home),
                Visibility::Hidden,
            ));
            let mut bar = Shape::new();
            bar.quad(
                [
                    Vec2::new(0.0, 3.0),
                    Vec2::new(1.0, 3.0),
                    Vec2::new(1.0, -3.0),
                    Vec2::new(0.0, -3.0),
                ],
                [ACCENT; 4],
            );
            let home = home + Vec3::Z * 0.1;
            p.spawn((
                BarFill,
                Mesh2d(meshes.add(bar.mesh())),
                MeshMaterial2d(material.clone()),
                Slide {
                    home,
                    dx: 70.0,
                    delay: 1.7,
                },
                Transform::from_translation(home).with_scale(Vec3::new(0.0, 1.0, 1.0)),
                Visibility::Hidden,
            ));
            let home = Vec3::new(-MARGIN, 84.0, 0.0);
            p.spawn((
                BarLabel,
                Text2d::new("Warming up the camera"),
                text(21.0),
                TextColor(Color::NONE),
                Anchor::TopRight,
                Fade {
                    color: hex(0x8e8e96),
                    delay: 1.7,
                    dur: 0.5,
                },
                Slide {
                    home,
                    dx: 70.0,
                    delay: 1.7,
                },
                Transform::from_translation(home),
            ));
        })
        .id();
    kids.push(right);

    commands
        .spawn((IntroRoot, Transform::default(), Visibility::default()))
        .add_children(&kids);

    // Smooth animation: wake ~60 times a second while it shows (lib.rs
    // otherwise draws only when the camera's poses arrive).
    #[cfg(target_os = "android")]
    let pacing = pacing.as_deref_mut().map(|s| {
        use bevy::winit::UpdateMode;
        let saved = (s.focused_mode, s.unfocused_mode);
        let fast = UpdateMode::Reactive {
            wait: std::time::Duration::from_millis(16),
            react_to_device_events: false,
            react_to_user_events: true,
            react_to_window_events: false,
        };
        s.focused_mode = fast;
        s.unfocused_mode = fast;
        saved
    });
    commands.insert_resource(Intro {
        t: 0.0,
        shown: 0.0,
        ready: false,
        exit_at: None,
        glinted: false,
        still: if cfg!(any(target_os = "android", target_arch = "wasm32")) {
            None
        } else {
            std::env::var("DAD_INTRO_STILL")
                .ok()
                .and_then(|s| s.parse().ok())
        },
        material,
        #[cfg(target_os = "android")]
        pacing,
    });
}

#[allow(clippy::too_many_arguments)]
fn tick(
    mut commands: Commands,
    time: Res<Time>,
    mut intro: ResMut<Intro>,
    stats: Res<PoseStats>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    touches: Res<Touches>,
    sounds: Res<Sounds>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut loops: ResMut<Loops>,
    mode: Res<State<Mode>>,
    roots: Query<Entity, With<IntroRoot>>,
    mut label: Query<&mut Text2d, With<BarLabel>>,
    #[cfg(target_os = "android")] mut pacing: Option<ResMut<bevy::winit::WinitSettings>>,
) {
    // Start-up frames can be long: step at most 50 ms so nothing is skipped.
    let dt = time.delta_secs().min(0.05);
    intro.t += dt;
    if let Some(still) = intro.still {
        intro.t = still;
        intro.shown = (still / 2.8).min(1.0) * 0.85;
        return;
    }
    let t = intro.t;
    let now = time.elapsed_secs();
    let ready = match stats.source {
        Some(PoseSourceKind::Camera) => stats.camera_active(now),
        Some(PoseSourceKind::Simulated) => true,
        None => false,
    };
    if ready && !intro.ready {
        intro.ready = true;
        if let Ok(mut l) = label.get_single_mut() {
            l.0 = "Ready".into();
        }
    }
    // The bar creeps while waiting and fills once the camera runs.
    let target = if intro.ready {
        1.0
    } else {
        (t / 2.8).min(1.0) * 0.85
    };
    intro.shown += (target - intro.shown) * (1.0 - (-dt * 5.0).exp());
    if !intro.glinted && t >= 2.05 {
        intro.glinted = true;
        play(&mut commands, &sounds.golden, 0.3);
    }

    let skip = keys.any_just_pressed([KeyCode::Enter, KeyCode::Escape, KeyCode::Space])
        || mouse.just_pressed(MouseButton::Left)
        || touches.any_just_pressed();
    let done = intro.ready && t >= MIN_SHOW && intro.shown > 0.98;
    if intro.exit_at.is_none() && (done || skip || t >= MAX_WAIT) {
        intro.exit_at = Some(t);
    }
    let Some(exit) = intro.exit_at else { return };
    let u = progress(t, exit, EXIT_SECS);
    if let Some(m) = materials.get_mut(&intro.material) {
        m.color = Color::WHITE.with_alpha(1.0 - u * u * (3.0 - 2.0 * u));
    }
    if u < 1.0 {
        return;
    }
    for root in &roots {
        commands.entity(root).despawn_recursive();
    }
    commands.remove_resource::<Intro>();
    RUNNING.store(false, Ordering::Relaxed);
    if *mode.get() == Mode::Launcher {
        loops.home = crate::sfx::HOME_LEVEL;
    }
    #[cfg(target_os = "android")]
    if let (Some(s), Some((focused, unfocused))) = (pacing.as_deref_mut(), intro.pacing) {
        s.focused_mode = focused;
        s.unfocused_mode = unfocused;
    }
}

fn fly(intro: Res<Intro>, mut facets: Query<(&Fly, &mut Transform)>) {
    for (f, mut tf) in &mut facets {
        let u = progress(intro.t, f.delay, 0.75);
        if u <= 0.0 {
            continue;
        }
        let e = ease_out(u);
        tf.translation = f.from.lerp(f.home, e);
        tf.rotation = Quat::from_rotation_z(f.spin * (1.0 - e));
        tf.scale = Vec3::splat(0.4 + 0.6 * e);
    }
}

fn draw_on(intro: Res<Intro>, mut lines: Query<(&DrawOn, &mut Transform)>) {
    for (d, mut tf) in &mut lines {
        let x = ease_out(progress(intro.t, d.delay, d.dur));
        if tf.scale.x != x {
            tf.scale.x = x;
        }
    }
}

fn pop(intro: Res<Intro>, mut items: Query<(&Pop, &mut Transform)>) {
    for (p, mut tf) in &mut items {
        let u = progress(intro.t, p.delay, p.dur);
        let s = if p.back {
            ease_out_back(u)
        } else {
            ease_out(u)
        };
        if tf.scale.x != s {
            tf.scale = Vec3::splat(s);
        }
    }
}

fn slide(intro: Res<Intro>, mut items: Query<(&Slide, &mut Transform, &mut Visibility)>) {
    for (s, mut tf, mut vis) in &mut items {
        let u = progress(intro.t, s.delay, 0.5);
        vis.set_if_neq(if u > 0.0 {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        tf.translation.x = s.home.x + s.dx * (1.0 - ease_out(u));
    }
}

/// Text fades in on its own schedule and out with the screen.
fn fade_text(
    intro: Res<Intro>,
    materials: Res<Assets<ColorMaterial>>,
    mut texts: Query<(&Fade, &mut TextColor)>,
) {
    let master = materials
        .get(&intro.material)
        .map_or(1.0, |m| m.color.alpha());
    for (f, mut c) in &mut texts {
        let a = f.color.alpha() * ease_out(progress(intro.t, f.delay, f.dur)) * master;
        let want = f.color.with_alpha(a);
        if c.0 != want {
            c.0 = want;
        }
    }
}

fn big_text(intro: Res<Intro>, mut text: Query<&mut Transform, With<BigText>>) {
    for mut tf in &mut text {
        tf.translation.y = BIG_Y - BIG_RISE + BIG_RISE * ease_out(progress(intro.t, 0.25, 1.1));
    }
}

/// The bar, the bust's slow breath, and its lean in as the screen leaves.
fn bust(
    intro: Res<Intro>,
    mut bust: Query<&mut Transform, With<Bust>>,
    mut bar: Query<&mut Transform, (With<BarFill>, Without<Bust>)>,
) {
    let leave = intro
        .exit_at
        .map_or(0.0, |e| ease_out(progress(intro.t, e, EXIT_SECS)));
    for mut tf in &mut bust {
        tf.scale = Vec3::splat(1.0 + 0.006 * (intro.t * 1.8).sin() + 0.06 * leave);
    }
    for mut tf in &mut bar {
        tf.scale.x = BAR_W * intro.shown;
    }
}

#[allow(clippy::type_complexity)]
fn ambient(
    intro: Res<Intro>,
    mut shards: Query<(&Shard, &mut Transform)>,
    mut motes: Query<(&Mote, &mut Transform), Without<Shard>>,
    mut sheen: Query<&mut Transform, (With<Sheen>, Without<Shard>, Without<Mote>)>,
    mut sparkle: Query<
        &mut Transform,
        (With<Sparkle>, Without<Sheen>, Without<Shard>, Without<Mote>),
    >,
) {
    let t = intro.t;
    for (s, mut tf) in &mut shards {
        tf.translation = s.base
            + Vec3::new(
                (t * 0.3 + s.phase).sin() * 14.0,
                (t * 0.25 + s.phase).cos() * 18.0,
                0.0,
            );
        tf.rotation = Quat::from_rotation_z(s.phase + t * s.spin);
    }
    for (m, mut tf) in &mut motes {
        let y = -560.0 + (t * m.speed + m.phase * 1120.0) % 1120.0;
        tf.translation.x = m.x + (t * 0.6 + m.phase * TAU).sin() * 18.0;
        tf.translation.y = y;
    }
    // From 1.7 s, a sweep every 4.5 s; the glint from 2 s, every 3.5 s.
    let sweep = if t >= 1.7 {
        ((t - 1.7) % 4.5) / 1.0
    } else {
        2.0
    };
    for mut tf in &mut sheen {
        tf.translation.x = if sweep < 1.0 {
            -900.0 + 1800.0 * ease_out(sweep)
        } else {
            -3000.0
        };
    }
    let glint = if t >= 2.0 {
        ((t - 2.0) % 3.5) / 0.45
    } else {
        2.0
    };
    for mut tf in &mut sparkle {
        let s = if glint < 1.0 {
            (glint * std::f32::consts::PI).sin()
        } else {
            0.0
        };
        tf.scale = Vec3::splat(s);
        tf.rotation = Quat::from_rotation_z(glint * 0.6);
    }
}

fn corners(field: Res<PlayField>, mut corners: Query<(&Corner, &mut Transform)>) {
    for (c, mut tf) in &mut corners {
        let x = c.0 * field.half().x;
        if tf.translation.x != x {
            tf.translation.x = x;
        }
    }
}
