//! The home screen: DadTainment's game selector, in its own look (charcoal,
//! amber, hexagons, the logo; each game's card keeps its own art), the
//! games on a carousel, and a line saying who's choosing.
//!
//! The carousel suits hand controls better than a grid: one big card in
//! the middle (the host holds their cursor on it to play: it lifts, lights
//! up and fills), its neighbours smaller and dimmed at the sides (hold the
//! cursor on one to bring it round). It wraps round, and remembers its
//! place between visits. Only the host (control.rs) chooses. Left/Right
//! keys browse and Enter plays; a click works like a hold.
//!
//! With fifteen games, one card at a time was slow to get through
//! (2026-11-15: finding a game on the home screen took too long), so:
//! - **Shelves.** The games sit on the carousel in five colourful shelves
//!   (Active, Music & Dance, Calm & Create, Learning, Party), each with
//!   its own colour and picture. A row of big shelf tabs under the
//!   carousel, at about the host's chest height in the cursor's body
//!   space, jumps straight to a shelf (hold one, 0.6 s); the tab of the
//!   game in the middle is lit. Down/Up keys step through the shelves.
//! - **Two neighbours a side**, smaller further out, so five games show at
//!   once; holding the second one out turns two steps.
//! - **Each card wears its shelf's colour** (a band and its picture), so
//!   children who can't read yet find "the green ones" by colour.
//! - **The game in the middle is spoken** (tts.rs) when it settles.
//!
//! Everything is a few baked vertex-colour meshes (art.rs); animation is
//! transforms and visibility only, so the screen costs little more than
//! the theatre it replaces.

use std::sync::atomic::{AtomicI32, Ordering};

use bevy::prelude::*;
use bevy::sprite::Anchor;

use crate::art::{ArtMaterial, OpaqueArt, Shape, ellipse_points, grow, mix, shade, star};
use crate::control::Host;
use crate::gesture::{ButtonPressed, HoverButton};
use crate::launcher::Mode;
use crate::pose::aim::{self, AimHint};
use crate::pose::{PlayField, Players, landmark};
use crate::theme::{BRAND_AMBER, BrandFont, GOLD, GameFont, INK, POPCORN_RED, spawn_label, z};

/// The phone's support verdict (DeviceSupport.java): level 0 supported,
/// 1 conditional, 2 unsupported, and why (shown unless supported).
static DEVICE_NOTE: std::sync::Mutex<Option<(u32, String)>> = std::sync::Mutex::new(None);

#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn set_device_note(level: u32, note: String) {
    if let Ok(mut n) = DEVICE_NOTE.lock() {
        *n = Some((level, note));
    }
}

pub struct HomePlugin;

impl Plugin for HomePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(OnEnter(Mode::Launcher), spawn_home)
            .add_systems(
                Update,
                (
                    (browse, animate_cards).chain(),
                    drift,
                    update_status,
                    update_aim,
                    fit_card_subs,
                )
                    .run_if(in_state(Mode::Launcher)),
            );
    }
}

/// The carousel's place, kept between visits (a step count: the game in the
/// middle is this modulo the number of games).
static SELECTED: AtomicI32 = AtomicI32::new(0);

/// The carousel: how many games, which is wanted in the middle, and where
/// it is on its way there (in cards, eased).
#[derive(Resource)]
pub struct Carousel {
    count: usize,
    target: i32,
    pos: f32,
    /// Each game's shelf, by card index (the cards are in shelf order).
    shelves: Vec<Shelf>,
    /// The middle game last spoken (tts), and how long the middle has
    /// been still.
    spoken: Option<usize>,
    still_for: f32,
}

impl Carousel {
    pub fn new(shelves: Vec<Shelf>) -> Self {
        // DAD_CARD=n (desktop): open with game n in the middle.
        #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
        if let Some(n) = std::env::var("DAD_CARD")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
        {
            SELECTED.store(n, Ordering::Relaxed);
        }
        let target = SELECTED.load(Ordering::Relaxed);
        Self {
            count: shelves.len().max(1),
            target,
            pos: target as f32,
            shelves,
            spoken: None,
            still_for: 0.0,
        }
    }

    fn step(&mut self, by: i32) {
        self.target += by;
        SELECTED.store(self.target, Ordering::Relaxed);
    }

    /// The game in the middle (when the carousel settles there).
    fn middle(&self) -> usize {
        self.target.rem_euclid(self.count as i32) as usize
    }

    /// Turns to the first game on `shelf` the shortest way round (none
    /// there: stays).
    fn go_to_shelf(&mut self, shelf: Shelf) {
        let Some(first) = self.shelves.iter().position(|&s| s == shelf) else {
            return;
        };
        let n = self.count as i32;
        let d = (first as i32 - self.middle() as i32).rem_euclid(n);
        let d = if d > n / 2 { d - n } else { d };
        self.step(d);
    }

    /// Where card `index` sits: 0 in the middle, -1 / +1 beside it, wrapped
    /// round so the nearest way is used.
    fn offset(&self, index: usize) -> f32 {
        let n = self.count as f32;
        let d = (index as f32 - self.pos).rem_euclid(n);
        if d > n * 0.5 { d - n } else { d }
    }
}

/// The card in the middle of the carousel: the one a hold plays.
#[derive(Component)]
pub struct Centered;

/// The shelves the games sit on (in this order on the carousel).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shelf {
    Active,
    Music,
    Create,
    Learn,
    Party,
}

impl Shelf {
    pub const ALL: [Shelf; 5] = [
        Shelf::Active,
        Shelf::Music,
        Shelf::Create,
        Shelf::Learn,
        Shelf::Party,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Shelf::Active => "ACTIVE",
            Shelf::Music => "MUSIC & DANCE",
            Shelf::Create => "CALM & CREATE",
            Shelf::Learn => "LEARNING",
            Shelf::Party => "PARTY",
        }
    }

    /// Its colour: five clearly different hues, bright on the charcoal.
    pub fn color(self) -> Color {
        match self {
            Shelf::Active => Color::srgb(0.98, 0.42, 0.18),
            Shelf::Music => Color::srgb(0.85, 0.3, 0.95),
            Shelf::Create => Color::srgb(0.22, 0.78, 0.55),
            Shelf::Learn => Color::srgb(0.25, 0.62, 1.0),
            Shelf::Party => Color::srgb(1.0, 0.8, 0.15),
        }
    }

    /// Its picture, `r` across, drawn at `c` in `ink`: a runner, a note, a
    /// flower, a 1-2-3 of blocks, a balloon.
    pub fn icon(self, s: &mut Shape, c: Vec2, r: f32, ink: Color) {
        match self {
            Shelf::Active => {
                // A running figure, both arms swinging (never one arm up).
                s.circle(c + Vec2::new(r * 0.18, r * 0.62), r * 0.2, ink);
                let w = r * 0.17;
                let hip = c + Vec2::new(-r * 0.05, -r * 0.1);
                let neck = c + Vec2::new(r * 0.1, r * 0.36);
                s.capsule(hip, neck, w, ink);
                s.capsule(
                    neck + Vec2::new(-r * 0.05, -r * 0.08),
                    c + Vec2::new(-r * 0.42, r * 0.18),
                    w * 0.8,
                    ink,
                );
                s.capsule(
                    neck + Vec2::new(-r * 0.02, -r * 0.08),
                    c + Vec2::new(r * 0.5, r * 0.05),
                    w * 0.8,
                    ink,
                );
                s.capsule(hip, c + Vec2::new(r * 0.42, -r * 0.42), w * 0.85, ink);
                s.capsule(
                    c + Vec2::new(r * 0.42, -r * 0.42),
                    c + Vec2::new(r * 0.3, -r * 0.82),
                    w * 0.8,
                    ink,
                );
                s.capsule(hip, c + Vec2::new(-r * 0.35, -r * 0.5), w * 0.85, ink);
                s.capsule(
                    c + Vec2::new(-r * 0.35, -r * 0.5),
                    c + Vec2::new(-r * 0.72, -r * 0.62),
                    w * 0.8,
                    ink,
                );
            }
            Shelf::Music => {
                // Two beamed notes.
                let (a, b) = (
                    c + Vec2::new(-r * 0.4, -r * 0.5),
                    c + Vec2::new(r * 0.38, -r * 0.32),
                );
                for h in [a, b] {
                    s.glow(h, Vec2::new(r * 0.26, r * 0.2), ink, ink);
                    s.line(
                        h + Vec2::new(r * 0.22, 0.0),
                        h + Vec2::new(r * 0.22, r * 0.95),
                        r * 0.1,
                        ink,
                    );
                }
                s.quad(
                    [
                        a + Vec2::new(r * 0.17, r * 0.95),
                        b + Vec2::new(r * 0.27, r * 0.95),
                        b + Vec2::new(r * 0.27, r * 0.72),
                        a + Vec2::new(r * 0.17, r * 0.72),
                    ],
                    [ink; 4],
                );
            }
            Shelf::Create => {
                // A five-petal flower.
                for k in 0..5 {
                    let a = std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::TAU / 5.0;
                    s.circle(c + Vec2::from_angle(a) * r * 0.42, r * 0.3, ink);
                }
                s.circle(c, r * 0.24, Color::WHITE);
            }
            Shelf::Learn => {
                // Three stacked blocks.
                let b = r * 0.5;
                for (x, y) in [(-0.3, -0.42), (0.32, -0.42), (0.0, 0.18)] {
                    s.rounded_rect(
                        c + Vec2::new(x * r * 1.05, y * r * 1.05),
                        Vec2::splat(b),
                        r * 0.08,
                        ink,
                        ink,
                    );
                }
            }
            Shelf::Party => {
                // A balloon on a string.
                s.glow(
                    c + Vec2::new(0.0, r * 0.22),
                    Vec2::new(r * 0.5, r * 0.62),
                    ink,
                    ink,
                );
                s.poly(
                    &[
                        c + Vec2::new(-r * 0.1, -r * 0.44),
                        c + Vec2::new(r * 0.1, -r * 0.44),
                        c + Vec2::new(0.0, -r * 0.34),
                    ],
                    ink,
                );
                s.line(
                    c + Vec2::new(0.0, -r * 0.44),
                    c + Vec2::new(r * 0.12, -r * 0.95),
                    r * 0.06,
                    ink,
                );
            }
        }
    }
}

/// A shelf tab under the carousel: holding it brings that shelf's first
/// game round.
#[derive(Component)]
pub struct ShelfTab(pub Shelf);

/// The lit frame of the tab whose shelf is in the middle.
#[derive(Component)]
struct TabLit(Shelf);

/// A tab's hold bar.
#[derive(Component)]
struct TabBar {
    width: f32,
}

/// The card art style: which illustration.
#[derive(Clone, Copy)]
pub enum CardArt {
    Popcorn,
    PlayPlace,
    Kitchen,
    GameRoom,
    PetPals,
    SplatSquad,
    BeatDojo,
    Skybound,
    LostTemple,
    MechCity,
    LilyHop,
    SkyShow,
    SpookyParty,
    /// An installed game package (generic art).
    Package,
}

/// What the launcher passes per game.
pub struct CardSpec<M: Component> {
    pub marker: M,
    pub title: String,
    pub subtitle: String,
    pub art: CardArt,
    /// The game's own key art (its package's `card.jpg`, [`card_image`]):
    /// shown in the art panel instead of `art` when there is one.
    pub image: Option<Handle<Image>>,
    /// The shelf it sits on (its colour and picture on the card).
    pub shelf: Shelf,
}

/// The art panel's size within a card (the procedural art fills it; a
/// `card.jpg` is made at twice this: 1088 x 512).
const ART_SIZE: Vec2 = Vec2::new(CARD_SIZE.x - 16.0, CARD_SIZE.y - 104.0);
const ART_RADIUS: f32 = 30.0;

/// A game package's `card.jpg` (card art rendered from the game itself),
/// decoded into a texture with its mipmaps: the side cards show it
/// at about a third of its size, which without mipmaps shimmers.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub fn card_image(jpeg: &[u8]) -> Option<Image> {
    use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
    use bevy::render::render_asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let mut decoder = JpegDecoder::new_with_options(
        jpeg,
        DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA),
    );
    let rgba = decoder
        .decode()
        .map_err(|e| warn!("card.jpg: {e:?}"))
        .ok()?;
    let (w, h) = decoder.dimensions()?;
    let (w, h) = (w as u32, h as u32);
    let mut image = Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba.clone(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    // Mip levels down to 16 px, each the 2x2 mean of the one above
    // (averaged in sRGB: close enough for a picture this soft).
    let mut level = rgba;
    let (mut lw, mut lh) = (w, h);
    let mut levels = 1;
    while lw >= 32 && lh >= 32 && lw % 2 == 0 && lh % 2 == 0 {
        let (nw, nh) = (lw / 2, lh / 2);
        let mut next = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let at = |xx: u32, yy: u32| level[((yy * lw + xx) * 4 + c) as usize] as u32;
                    let sum = at(2 * x, 2 * y)
                        + at(2 * x + 1, 2 * y)
                        + at(2 * x, 2 * y + 1)
                        + at(2 * x + 1, 2 * y + 1);
                    next[((y * nw + x) * 4 + c) as usize] = ((sum + 2) / 4) as u8;
                }
            }
        }
        image.data.extend_from_slice(&next);
        level = next;
        (lw, lh) = (nw, nh);
        levels += 1;
    }
    image.texture_descriptor.mip_level_count = levels;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    Some(image)
}

/// The art panel as a textured mesh: the rounded rectangle, the picture
/// stretched over its bounds.
fn image_panel(centre: Vec2, size: Vec2) -> Mesh {
    image_panel_radius(centre, size, ART_RADIUS)
}

/// A picture's panel with its own corner radius (games' KIND_IMAGE nodes).
pub(crate) fn image_panel_radius(centre: Vec2, size: Vec2, radius: f32) -> Mesh {
    use bevy::render::mesh::{Indices, PrimitiveTopology};
    use bevy::render::render_asset::RenderAssetUsages;
    let rim = Shape::rounded_rect_points(centre, size, radius.max(0.5));
    let mut pos = vec![[centre.x, centre.y, 0.0]];
    let mut uv = vec![[0.5, 0.5]];
    for p in &rim {
        pos.push([p.x, p.y, 0.0]);
        let t = (*p - centre) / size + Vec2::splat(0.5);
        uv.push([t.x, 1.0 - t.y]);
    }
    let n = rim.len() as u32;
    let idx: Vec<u32> = (0..n).flat_map(|i| [0, 1 + i, 1 + (i + 1) % n]).collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_indices(Indices::U32(idx))
}

pub const CARD_SIZE: Vec2 = Vec2::new(560.0, 360.0);
/// Cards sit high, and only a band around their centre takes a hand
/// (HOT_HEIGHT, scaled with the card): on the phone, replayed players'
/// hands at chest height picked a game from the full-height cards.
const CARD_Y: f32 = 172.0;
const HOT_HEIGHT: f32 = 220.0;
/// The middle card's scale, the side cards', and how far out they sit;
/// then the second card out each side (smaller, further), so five games
/// show at once.
const MIDDLE_SCALE: f32 = 1.1;
const SIDE_SCALE: f32 = 0.66;
const SIDE_X: f32 = 540.0;
const FAR_SCALE: f32 = 0.44;
const FAR_STEP: f32 = 330.0;
/// Holding a hand on the middle card plays it; on a side card, brings it
/// round (the second one out: two steps).
const PLAY_HOLD: f32 = 1.5;
const BROWSE_HOLD: f32 = 0.8;
/// The middle game is spoken once it has stayed this long.
const SPEAK_AFTER: f32 = 0.7;

#[derive(Component)]
struct HomeCard {
    index: usize,
    phase: f32,
    lift: f32,
    centered: bool,
    /// Spoken when it settles in the middle.
    title: String,
}

/// The dark veil over a side card.
#[derive(Component)]
struct CardDim;

/// A card's subtitle: only on the middle card (the smaller side cards'
/// ran into their neighbours). A long one is fitted beside the shelf
/// badge ([`fit_card_subs`]).
#[derive(Component, Default)]
struct CardSub {
    fitted: bool,
}

/// The room for a card's subtitle in its title strip (card space): from
/// just right of the shelf badge to the card's right edge.
const SUB_LEFT: f32 = -CARD_SIZE.x * 0.5 + 50.0 + 37.0 + 10.0;
const SUB_RIGHT: f32 = CARD_SIZE.x * 0.5 - 18.0;
/// Where a subtitle that fits is centred (under the title).
const SUB_X: f32 = 24.0;
/// A subtitle shrinks this far at most to fit; past that it's cut short.
const SUB_MIN_SCALE: f32 = 0.72;

/// A subtitle `width` wide (unscaled): its scale and centre to fit the
/// room, or None when even at [`SUB_MIN_SCALE`] it doesn't.
fn sub_fit(width: f32) -> Option<(f32, f32)> {
    let room = SUB_RIGHT - SUB_LEFT;
    let k = (room / width.max(1.0)).min(1.0);
    if k < SUB_MIN_SCALE {
        return None;
    }
    let half = width * k * 0.5;
    // (Not f32::clamp: when the scaled subtitle fills the room exactly,
    // rounding can put the lower bound a hair above the upper one, and
    // clamp panics on that; this gives the room's centre instead.)
    let (lo, hi) = (SUB_LEFT + half, SUB_RIGHT - half);
    let x = if lo >= hi {
        (SUB_LEFT + SUB_RIGHT) * 0.5
    } else {
        SUB_X.max(lo).min(hi)
    };
    Some((k, x))
}

/// A subtitle cut short at a word, about `keep` of it, with "...".
fn cut_sub(text: &str, keep: f32) -> String {
    let n = text.chars().count();
    let want = ((n as f32 * keep) as usize).saturating_sub(3).max(1);
    let head: String = text.chars().take(want).collect();
    let head = match head.rfind(' ') {
        Some(i) if i > 0 && want < n => &head[..i],
        _ => head.as_str(),
    };
    format!(
        "{}...",
        head.trim_end_matches(|c: char| c == ' ' || c == '-' || c == ',' || c == ':')
    )
}

/// Fits each card's subtitle beside the shelf badge once it's laid out:
/// shrunk a little if it's long, cut short at a word if it's longer still
/// (then fitted again), so it never runs over the badge or off the card.
fn fit_card_subs(
    mut subs: Query<(
        Entity,
        &mut CardSub,
        &bevy::text::TextLayoutInfo,
        &mut Transform,
    )>,
    mut texts: Query<&mut Text2d>,
    children: Query<&Children>,
) {
    for (entity, mut sub, info, mut tf) in &mut subs {
        if sub.fitted || info.size.x <= 0.0 {
            continue;
        }
        match sub_fit(info.size.x) {
            Some((k, x)) => {
                tf.scale = Vec3::new(k, k, 1.0);
                tf.translation.x = x;
                sub.fitted = true;
            }
            None => {
                let Ok(text) = texts.get(entity) else {
                    continue;
                };
                let keep = (SUB_RIGHT - SUB_LEFT) / (info.size.x * SUB_MIN_SCALE);
                let cut = cut_sub(&text.0, keep);
                crate::theme::set_label(entity, &cut, &mut texts, &children);
            }
        }
    }
}

#[derive(Component)]
struct CardRing;

#[derive(Component)]
struct CardBar {
    width: f32,
}

#[derive(Component)]
struct Drift {
    base: Vec3,
    phase: f32,
    amplitude: Vec2,
}

/// What to do now, under the carousel (who's in control, or how to take it).
#[derive(Component)]
struct StatusLabel;

/// The status line's ink outline (its copies, kept to the same words).
#[derive(Component)]
struct StatusOutline;

/// The small line under it: how to stand, or a tip for the phone's aim
/// (pose/aim.rs).
#[derive(Component)]
struct AimLabel;

/// The tip line's ink outline (its copies, kept to the same words).
#[derive(Component)]
struct AimOutline;

const STAND_BACK: &str = "Stand back so the camera sees you from head to toe";
const TIP_DOWN: &str = "Tip the phone down a little so we can see you better";

/// DadTainment's own look (tools/branding): charcoal, amber, hexagons. The game
/// cards keep each game's own art and colours.
const BG_TOP: Color = Color::srgb(0.13, 0.13, 0.15);
const BG_BOTTOM: Color = Color::srgb(0.045, 0.045, 0.055);
const ACCENT: Color = BRAND_AMBER;
const LINE: Color = Color::srgb(0.17, 0.17, 0.2);
const SOFT: Color = Color::srgb(0.66, 0.66, 0.7);

fn spawn_home(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    opaque: Res<OpaqueArt>,
    blend: Res<ArtMaterial>,
    font: Res<GameFont>,
    brand: Res<BrandFont>,
) {
    let scoped = StateScoped(Mode::Launcher);

    // Backdrop: a charcoal gradient (opaque, one mesh) with a faint
    // hexagon lattice, and a floor of perspective lines meeting an amber
    // horizon.
    let mut bg = Shape::new();
    let (w, h) = (1300.0f32, 560.0f32);
    let rows = 12;
    for r in 0..rows {
        let (y0, y1) = (
            -h + 2.0 * h * r as f32 / rows as f32,
            -h + 2.0 * h * (r + 1) as f32 / rows as f32,
        );
        let c = |y: f32| mix(BG_BOTTOM, BG_TOP, ((y + h) / (2.0 * h)).powf(0.8));
        bg.quad(
            [
                Vec2::new(-w, y1),
                Vec2::new(w, y1),
                Vec2::new(w, y0),
                Vec2::new(-w, y0),
            ],
            [c(y1), c(y1), c(y0), c(y0)],
        );
    }
    let horizon = -170.0;
    let cell = 92.0f32;
    for row in 0..9 {
        for col in -15..=15 {
            let c = Vec2::new(
                col as f32 * cell * 1.5,
                horizon
                    + 40.0
                    + row as f32 * cell * 0.87 * 2.0
                    + if col % 2 == 0 { 0.0 } else { cell * 0.87 },
            );
            if c.y > h {
                continue;
            }
            let hexagon: Vec<Vec2> = (0..=6)
                .map(|k| c + Vec2::from_angle(k as f32 * std::f32::consts::TAU / 6.0) * cell)
                .collect();
            for s in hexagon.windows(2) {
                bg.line(s[0], s[1], 2.0, LINE);
            }
        }
    }
    for i in -11..=11 {
        let x = i as f32 * 120.0;
        bg.line(
            Vec2::new(x * 0.25, horizon),
            Vec2::new(x * 2.2, -h),
            3.0,
            Color::srgb(0.14, 0.14, 0.17),
        );
    }
    for k in 0..6 {
        let t = (k as f32 / 6.0).powf(1.8);
        let y = horizon - t * (h + horizon);
        bg.line(
            Vec2::new(-w, y),
            Vec2::new(w, y),
            2.0 + 3.0 * t,
            Color::srgb(0.12 + 0.03 * t, 0.12 + 0.03 * t, 0.15),
        );
    }
    bg.line(
        Vec2::new(-w, horizon),
        Vec2::new(w, horizon),
        4.0,
        mix(ACCENT, BG_BOTTOM, 0.35),
    );
    commands.spawn((
        Mesh2d(meshes.add(bg.mesh())),
        MeshMaterial2d(opaque.0.clone()),
        Transform::from_xyz(0.0, 0.0, z::STAGE - 1.0),
        scoped.clone(),
    ));

    // Two big soft lights drifting slowly behind everything: amber and a
    // cool grey.
    for (i, (pos, size, color)) in [
        (
            Vec2::new(-520.0, 120.0),
            Vec2::new(640.0, 430.0),
            ACCENT.with_alpha(0.13),
        ),
        (
            Vec2::new(560.0, -40.0),
            Vec2::new(580.0, 400.0),
            Color::srgba(0.75, 0.78, 0.9, 0.08),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut g = Shape::new();
        g.glow(Vec2::ZERO, size, color, color.with_alpha(0.0));
        let base = pos.extend(z::STAGE - 0.5);
        commands.spawn((
            Mesh2d(meshes.add(g.mesh())),
            MeshMaterial2d(blend.0.clone()),
            Transform::from_translation(base),
            Drift {
                base,
                phase: i as f32 * 2.1,
                amplitude: Vec2::new(60.0, 30.0),
            },
            scoped.clone(),
        ));
    }

    // The DadTainment mark and wordmark, top left (the brand's face, not a game's).
    let mut mark = Shape::new();
    crate::intro::logo(&mut mark, Vec2::new(-840.0, 440.0), 120.0);
    commands.spawn((
        Mesh2d(meshes.add(mark.mesh())),
        MeshMaterial2d(blend.0.clone()),
        Transform::from_xyz(0.0, 0.0, z::HUD),
        scoped.clone(),
    ));
    let text = |size: f32| TextFont {
        font: brand.0.clone(),
        font_size: size,
        ..default()
    };
    commands
        .spawn((
            Text2d::new("Dad"),
            text(55.0),
            TextColor(Color::srgb(0.95, 0.95, 0.96)),
            Anchor::CenterLeft,
            Transform::from_xyz(-765.0, 456.0, z::HUD),
            scoped.clone(),
        ))
        .with_children(|p| {
            p.spawn((TextSpan::new("T"), text(55.0), TextColor(ACCENT)));
            p.spawn((
                TextSpan::new("ainment"),
                text(55.0),
                TextColor(Color::srgb(0.95, 0.95, 0.96)),
            ));
        });
    commands.spawn((
        Text2d::new("DAD'S ENTERTAINMENT XPERIENCE"),
        text(19.0),
        // The tagline always stays on one line.
        TextLayout::new_with_no_wrap(),
        TextColor(SOFT),
        Anchor::CenterLeft,
        Transform::from_xyz(-763.0, 408.0, z::HUD),
        scoped.clone(),
    ));

    // Under the carousel: who's choosing, or how to take control, outlined
    // in ink (dark copies just behind it, round about): it reads over a
    // player's figure standing behind the words.
    commands
        .spawn((
            StatusLabel,
            Text2d::new(""),
            text(40.0),
            TextColor(Color::srgb(0.96, 0.96, 0.97)),
            Transform::from_xyz(0.0, -352.0, z::HUD),
            scoped.clone(),
        ))
        .with_children(|p| {
            for k in 0..8 {
                let at = Vec2::from_angle(k as f32 * std::f32::consts::TAU / 8.0) * 3.0;
                p.spawn((
                    StatusOutline,
                    Text2d::new(""),
                    text(40.0),
                    TextColor(INK),
                    Transform::from_xyz(at.x, at.y - 1.0, -0.001),
                ));
            }
        });
    commands
        .spawn((
            AimLabel,
            Text2d::new(STAND_BACK),
            text(22.0),
            TextColor(SOFT),
            Transform::from_xyz(0.0, -404.0, z::HUD),
            scoped.clone(),
        ))
        // (Outlined in ink too, like the line over it.)
        .with_children(|p| {
            for k in 0..8 {
                let at = Vec2::from_angle(k as f32 * std::f32::consts::TAU / 8.0) * 2.0;
                p.spawn((
                    AimOutline,
                    Text2d::new(STAND_BACK),
                    text(22.0),
                    TextColor(INK),
                    Transform::from_xyz(at.x, at.y - 0.7, -0.001),
                ));
            }
        });

    // A phone outside the supported list says so (docs/DEVICES.md).
    if let Some((level, note)) = DEVICE_NOTE.lock().ok().and_then(|n| n.clone()) {
        if level > 0 {
            let color = if level == 1 {
                Color::srgb(1.0, 0.85, 0.45)
            } else {
                Color::srgb(1.0, 0.55, 0.5)
            };
            let n = spawn_label(
                &mut commands,
                &font,
                note,
                24.0,
                color,
                2.5,
                Vec3::new(0.0, -470.0, z::HUD),
            );
            commands.entity(n).insert(scoped);
        }
    }
}

/// The shelf tabs' size, spacing and height (about the host's shoulders in
/// the cursor's body space: a comfortable reach, no stretch).
const TAB_SIZE: Vec2 = Vec2::new(300.0, 116.0);
const TAB_GAP: f32 = 330.0;
const TAB_Y: f32 = -222.0;
/// Holding a tab this long brings its shelf round.
const TAB_HOLD: f32 = 0.6;

/// The carousel for the games, by their shelves in card order (the
/// launcher calls this, then [`spawn_card`] per game): its state and the
/// shelf tabs under it (only the shelves that have games; none for fewer
/// than three games).
pub fn spawn_carousel(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &ArtMaterial,
    font: &Handle<Font>,
    shelves: Vec<Shelf>,
) {
    let used: Vec<Shelf> = Shelf::ALL
        .into_iter()
        .filter(|s| shelves.contains(s))
        .collect();
    let count = shelves.len();
    commands.insert_resource(Carousel::new(shelves));
    if count < 3 || used.len() < 2 {
        return;
    }
    for (k, &shelf) in used.iter().enumerate() {
        let x = (k as f32 - (used.len() as f32 - 1.0) * 0.5) * TAB_GAP;
        let col = shelf.color();
        let mut tab = Shape::new();
        tab.glow(
            Vec2::new(0.0, -10.0),
            TAB_SIZE * 0.66,
            Color::srgba(0.0, 0.0, 0.0, 0.45),
            Color::srgba(0.0, 0.0, 0.0, 0.0),
        );
        tab.rounded_rect(
            Vec2::ZERO,
            TAB_SIZE + Vec2::splat(6.0),
            31.0,
            mix(col, Color::BLACK, 0.25),
            mix(col, Color::BLACK, 0.25),
        );
        tab.rounded_rect(
            Vec2::ZERO,
            TAB_SIZE,
            28.0,
            mix(col, BG_TOP, 0.62),
            mix(col, BG_BOTTOM, 0.75),
        );
        let ic = Vec2::new(-TAB_SIZE.x * 0.5 + 54.0, 0.0);
        tab.circle(ic, 40.0, col);
        shelf.icon(&mut tab, ic, 30.0, Color::WHITE);
        // Lit: a bright ring and glow round the tab.
        let mut lit = Shape::new();
        lit.glow(
            Vec2::ZERO,
            TAB_SIZE * 0.8,
            col.with_alpha(0.35),
            col.with_alpha(0.0),
        );
        let outer = Shape::rounded_rect_points(Vec2::ZERO, TAB_SIZE + Vec2::splat(22.0), 38.0);
        let inner = Shape::rounded_rect_points(Vec2::ZERO, TAB_SIZE + Vec2::splat(8.0), 32.0);
        for i in 0..outer.len() {
            let j = (i + 1) % outer.len();
            lit.quad(
                [outer[i], outer[j], inner[j], inner[i]],
                [mix(col, Color::WHITE, 0.35); 4],
            );
        }
        let mut bar = Shape::new();
        bar.quad(
            [
                Vec2::new(0.0, 5.0),
                Vec2::new(1.0, 5.0),
                Vec2::new(1.0, -5.0),
                Vec2::new(0.0, -5.0),
            ],
            [Color::WHITE; 4],
        );
        let bar_w = TAB_SIZE.x - 60.0;
        let words = shelf.name().replacen(" & ", "\n& ", 1);
        commands
            .spawn((
                ShelfTab(shelf),
                HoverButton {
                    hold_secs: TAB_HOLD,
                    ..HoverButton::new(TAB_SIZE + Vec2::new(26.0, 40.0))
                },
                Mesh2d(meshes.add(tab.mesh())),
                MeshMaterial2d(material.0.clone()),
                Transform::from_xyz(x, TAB_Y, z::HUD),
                StateScoped(Mode::Launcher),
            ))
            .with_children(|p| {
                p.spawn((
                    TabLit(shelf),
                    Mesh2d(meshes.add(lit.mesh())),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(0.0, 0.0, -0.1),
                    Visibility::Hidden,
                ));
                p.spawn((
                    Text2d::new(words),
                    TextFont {
                        font: font.clone(),
                        font_size: 27.0,
                        ..default()
                    },
                    TextLayout::new_with_justify(JustifyText::Center),
                    TextColor(Color::WHITE),
                    Transform::from_xyz(46.0, 0.0, 0.2),
                ));
                p.spawn((
                    TabBar { width: bar_w },
                    Mesh2d(meshes.add(bar.mesh())),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(-bar_w * 0.5, -TAB_SIZE.y * 0.5 + 12.0, 0.3)
                        .with_scale(Vec3::new(0.0, 1.0, 1.0)),
                ));
            });
    }
}

/// Spawns one game card on the carousel (the launcher calls this per game,
/// after [`spawn_carousel`]).
pub fn spawn_card<M: Component>(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<ColorMaterial>,
    material: &ArtMaterial,
    font: &GameFont,
    spec: CardSpec<M>,
    index: usize,
) {
    let size = CARD_SIZE;
    let base = Vec3::new(0.0, CARD_Y, z::HUD - 5.0);
    let art_h = size.y - 96.0;
    let art_c = Vec2::new(0.0, size.y * 0.5 - art_h * 0.5);

    let mut card = Shape::new();
    // Shadow, frame, art panel, title strip.
    card.glow(
        Vec2::new(0.0, -30.0),
        size * 0.62,
        Color::srgba(0.0, 0.0, 0.0, 0.55),
        Color::srgba(0.0, 0.0, 0.0, 0.0),
    );
    // A frame in the shelf's colour, and the title strip tinted with it;
    // the art inside is the game's own.
    let shelf = spec.shelf.color();
    card.rounded_rect(
        Vec2::ZERO,
        size + Vec2::splat(12.0),
        41.0,
        mix(shelf, Color::WHITE, 0.15),
        mix(shelf, Color::BLACK, 0.45),
    );
    card.rounded_rect(
        Vec2::ZERO,
        size,
        36.0,
        mix(shelf, Color::BLACK, 0.7),
        mix(shelf, Color::BLACK, 0.82),
    );
    let art_size = ART_SIZE;
    if spec.image.is_some() {
        // Under the picture (it is a separate mesh, drawn just above).
        card.rounded_rect(
            art_c,
            art_size,
            ART_RADIUS,
            Color::srgb(0.06, 0.06, 0.07),
            Color::srgb(0.03, 0.03, 0.04),
        );
    } else {
        let (c, sz) = (art_c, art_size);
        match spec.art {
            CardArt::Popcorn => popcorn_art(&mut card, c, sz),
            CardArt::PlayPlace => play_place_art(&mut card, c, sz),
            CardArt::Kitchen => kitchen_art(&mut card, c, sz),
            CardArt::GameRoom => game_room_art(&mut card, c, sz),
            CardArt::PetPals => pet_pals_art(&mut card, c, sz),
            CardArt::SplatSquad => splat_squad_art(&mut card, c, sz),
            CardArt::BeatDojo => beat_dojo_art(&mut card, c, sz),
            CardArt::Skybound => skybound_art(&mut card, c, sz),
            CardArt::LostTemple => lost_temple_art(&mut card, c, sz),
            CardArt::MechCity => mech_city_art(&mut card, c, sz),
            CardArt::LilyHop => lily_hop_art(&mut card, c, sz),
            CardArt::SkyShow => sky_show_art(&mut card, c, sz),
            CardArt::SpookyParty => spooky_party_art(&mut card, c, sz),
            CardArt::Package => package_art(&mut card, c, sz),
        }
    }
    // Gloss across the top of the art (over a picture, in its own mesh
    // above it).
    let gloss = |s: &mut Shape| {
        s.rounded_rect(
            art_c + Vec2::new(0.0, art_h * 0.38),
            Vec2::new(size.x - 24.0, art_h * 0.2),
            26.0,
            Color::srgba(1.0, 1.0, 1.0, 0.07),
            Color::srgba(1.0, 1.0, 1.0, 0.0),
        );
    };
    let picture = spec.image.map(|texture| {
        let material = materials.add(ColorMaterial {
            color: Color::WHITE,
            alpha_mode: bevy::sprite::AlphaMode2d::Blend,
            texture: Some(texture),
        });
        let mut over = Shape::new();
        gloss(&mut over);
        (
            meshes.add(image_panel(art_c, art_size)),
            material,
            meshes.add(over.mesh()),
        )
    });
    if picture.is_none() {
        gloss(&mut card);
    }
    // The shelf's badge in the title strip, left: its colour and picture.
    let badge = Vec2::new(-size.x * 0.5 + 50.0, -size.y * 0.5 + 47.0);
    card.circle(badge, 37.0, mix(shelf, Color::WHITE, 0.3));
    card.circle(badge, 33.0, shelf);
    spec.shelf.icon(&mut card, badge, 25.0, Color::WHITE);

    let mut ring = Shape::new();
    let outer = Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(26.0), 48.0);
    let inner = Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(12.0), 42.0);
    ring.glow(
        Vec2::ZERO,
        size * 0.75,
        ACCENT.with_alpha(0.22),
        ACCENT.with_alpha(0.0),
    );
    for i in 0..outer.len() {
        let j = (i + 1) % outer.len();
        ring.quad([outer[i], outer[j], inner[j], inner[i]], [ACCENT; 4]);
    }
    let mut bar = Shape::new();
    bar.rounded_rect(
        Vec2::new(0.5, 0.0),
        Vec2::new(1.0, 10.0),
        0.0,
        ACCENT,
        mix(ACCENT, Color::WHITE, 0.4),
    );

    // A veil dimming the card while it waits at the side.
    let mut veil = Shape::new();
    veil.poly(
        &Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(12.0), 42.0),
        Color::srgba(0.03, 0.03, 0.04, 0.6),
    );

    let bar_w = size.x - 80.0;
    let entity = commands
        .spawn((
            spec.marker,
            HoverButton {
                hold_secs: PLAY_HOLD,
                ..HoverButton::new(Vec2::new(size.x, HOT_HEIGHT))
            },
            HomeCard {
                index,
                phase: index as f32 * 1.7,
                lift: 0.0,
                centered: false,
                title: spec.title.clone(),
            },
            Transform::from_translation(base),
            Visibility::default(),
            StateScoped(Mode::Launcher),
        ))
        .with_children(|c| {
            c.spawn((
                CardRing,
                Mesh2d(meshes.add(ring.mesh())),
                MeshMaterial2d(material.0.clone()),
                Transform::from_xyz(0.0, 0.0, -0.2),
                Visibility::Hidden,
            ));
            c.spawn((
                Mesh2d(meshes.add(card.mesh())),
                MeshMaterial2d(material.0.clone()),
                Transform::default(),
            ));
            if let Some((panel, texture, over)) = picture {
                c.spawn((
                    Mesh2d(panel),
                    MeshMaterial2d(texture),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                ));
                c.spawn((
                    Mesh2d(over),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(0.0, 0.0, 0.2),
                ));
            }
            c.spawn((
                CardDim,
                Mesh2d(meshes.add(veil.mesh())),
                MeshMaterial2d(material.0.clone()),
                Transform::from_xyz(0.0, 0.0, 0.6),
                Visibility::Hidden,
            ));
            c.spawn((
                CardBar { width: bar_w },
                Mesh2d(meshes.add(bar.mesh())),
                MeshMaterial2d(material.0.clone()),
                // Over the veil: a side card's hold shows too.
                Transform::from_xyz(-bar_w * 0.5, -size.y * 0.5 + 14.0, 0.7)
                    .with_scale(Vec3::new(0.0, 1.0, 1.0)),
            ));
        })
        .id();
    let title = spawn_label(
        commands,
        font,
        spec.title.as_str(),
        // Sized and placed so the descenders (y, p, q, g) clear the
        // subtitle under it.
        50.0,
        Color::WHITE,
        5.0,
        Vec3::new(24.0, -size.y * 0.5 + 68.0, 0.4),
    );
    let sub = spawn_label(
        commands,
        font,
        spec.subtitle.as_str(),
        26.0,
        Color::srgb(0.84, 0.84, 0.88),
        2.5,
        Vec3::new(24.0, -size.y * 0.5 + 28.0, 0.4),
    );
    commands.entity(sub).insert(CardSub::default());
    commands.entity(entity).add_children(&[title, sub]);
}

/// An installed game package: a teal panel with a play mark.
fn package_art(s: &mut Shape, c: Vec2, size: Vec2) {
    s.rounded_rect(
        c,
        size,
        30.0,
        Color::srgb(0.05, 0.3, 0.38),
        Color::srgb(0.02, 0.1, 0.16),
    );
    let teal = Color::srgb(0.24, 0.85, 1.0);
    s.glow(
        c,
        Vec2::new(size.x * 0.45, size.y * 0.6),
        teal.with_alpha(0.35),
        teal.with_alpha(0.0),
    );
    let tri = [
        c + Vec2::new(-40.0, 60.0),
        c + Vec2::new(-40.0, -60.0),
        c + Vec2::new(65.0, 0.0),
    ];
    s.outline(&tri, 8.0, INK);
    s.poly_vgrad(&tri, Color::WHITE, Color::srgb(0.7, 0.9, 1.0));
}

/// Popcorn Party: a striped bucket overflowing under a spotlight on red velvet.
fn popcorn_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    s.rounded_rect(
        c,
        size,
        30.0,
        Color::srgb(0.62, 0.06, 0.12),
        Color::srgb(0.28, 0.02, 0.06),
    );
    // Curtain folds.
    for k in 0..9 {
        let x = c.x - half.x + 30.0 + k as f32 * (size.x - 60.0) / 8.0;
        s.quad(
            [
                Vec2::new(x - 14.0, c.y + half.y - 10.0),
                Vec2::new(x + 14.0, c.y + half.y - 10.0),
                Vec2::new(x + 10.0, c.y - half.y + 10.0),
                Vec2::new(x - 10.0, c.y - half.y + 10.0),
            ],
            [Color::srgba(0.0, 0.0, 0.0, 0.18); 4],
        );
    }
    s.glow(
        c + Vec2::new(0.0, -10.0),
        Vec2::new(230.0, 170.0),
        Color::srgba(1.0, 0.85, 0.5, 0.55),
        Color::srgba(1.0, 0.7, 0.3, 0.0),
    );
    // Marquee bulbs along the top.
    for k in 0..12 {
        let p = Vec2::new(
            c.x - half.x + 34.0 + k as f32 * (size.x - 68.0) / 11.0,
            c.y + half.y - 22.0,
        );
        s.glow(
            p,
            Vec2::splat(16.0),
            Color::srgba(1.0, 0.85, 0.4, 0.8),
            Color::srgba(1.0, 0.7, 0.2, 0.0),
        );
        s.circle(p, 6.0, Color::srgb(1.0, 0.95, 0.75));
    }
    // The bucket (drawn about its base, ~270 units tall with its popcorn,
    // then scaled to fit the panel): tapered, red and white stripes, a rim.
    let mut b = Shape::new();
    let (top_w, bot_w, bh) = (190.0, 140.0, 150.0);
    let stripes = 7;
    for k in 0..stripes {
        let t0 = k as f32 / stripes as f32;
        let t1 = (k + 1) as f32 / stripes as f32;
        let xt = |t: f32| -top_w * 0.5 + t * top_w;
        let xb = |t: f32| -bot_w * 0.5 + t * bot_w;
        let col = if k % 2 == 0 {
            POPCORN_RED
        } else {
            Color::srgb(1.0, 0.97, 0.92)
        };
        b.quad(
            [
                Vec2::new(xt(t0), bh),
                Vec2::new(xt(t1), bh),
                Vec2::new(xb(t1), 0.0),
                Vec2::new(xb(t0), 0.0),
            ],
            [col, col, shade(col, 0.8), shade(col, 0.8)],
        );
    }
    // Popcorn heaped over the rim and a few flying pieces.
    let puffs = [
        (-70.0, 165.0, 30.0),
        (-30.0, 182.0, 34.0),
        (15.0, 176.0, 32.0),
        (60.0, 166.0, 30.0),
        (-48.0, 205.0, 26.0),
        (35.0, 206.0, 27.0),
        (-5.0, 225.0, 25.0),
    ];
    for (x, y, r) in puffs {
        let p = Vec2::new(x, y);
        b.ball(
            p,
            r,
            Color::srgb(1.0, 0.98, 0.88),
            Color::srgb(0.93, 0.8, 0.5),
        );
        b.circle(
            p + Vec2::new(r * 0.3, -r * 0.25),
            r * 0.35,
            Color::srgb(0.96, 0.72, 0.3),
        );
    }
    for (x, y, r) in [
        (-170.0, 210.0, 16.0),
        (150.0, 228.0, 14.0),
        (190.0, 170.0, 12.0),
        (-200.0, 140.0, 11.0),
    ] {
        b.ball(
            Vec2::new(x, y),
            r,
            Color::srgb(1.0, 0.98, 0.88),
            Color::srgb(0.93, 0.8, 0.5),
        );
    }
    b.rounded_rect(
        Vec2::new(0.0, bh),
        Vec2::new(top_w + 16.0, 18.0),
        9.0,
        Color::srgb(1.0, 0.85, 0.35),
        shade(GOLD, 0.75),
    );
    star(&mut b, Vec2::new(0.0, bh * 0.45), 34.0, GOLD);
    let k = ((size.y - 50.0) / 270.0).min(1.0);
    b.transform(c + Vec2::new(0.0, -half.y + 22.0), 0.0, Vec2::splat(k));
    s.extend(b);
}

/// An sRGB colour from 0-255 components (the game modules' palettes).
fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::srgb(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0)
}

/// A soft patch of light or shadow, fading to nothing at its edge.
fn soft(s: &mut Shape, centre: Vec2, radii: Vec2, color: Color) {
    s.glow(centre, radii, color, color.with_alpha(0.0));
}

/// Spooky Party (package `zombie-party`; the card normally shows its
/// `card.jpg`): a town square at night under string lights, a friendly
/// green zombie in a party hat giving a red and a blue player a high five,
/// confetti in the air.
fn spooky_party_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(18, 20, 48), rgb(70, 44, 70));
    // Houses round the square, windows lit warm.
    for k in 0..9 {
        let x = -half.x + 20.0 + k as f32 * (size.x - 40.0) / 8.0;
        let h = 90.0 + ((k * 37) % 5) as f32 * 14.0;
        let base = -half.y * 0.25;
        s.quad(
            [
                at(x - 30.0, base + h),
                at(x + 30.0, base + h),
                at(x + 30.0, base),
                at(x - 30.0, base),
            ],
            [
                rgb(60, 44, 66),
                rgb(60, 44, 66),
                rgb(40, 30, 48),
                rgb(40, 30, 48),
            ],
        );
        for j in 0..3 {
            for i in 0..2 {
                if (k + i + j) % 3 != 0 {
                    let w = at(x - 14.0 + i as f32 * 28.0, base + 22.0 + j as f32 * 28.0);
                    s.rounded_rect(
                        w,
                        Vec2::new(10.0, 14.0),
                        1.0,
                        rgb(255, 214, 140),
                        rgb(240, 160, 80),
                    );
                }
            }
        }
    }
    // Wet cobbles, the lights in them.
    s.rounded_rect(
        at(0.0, -half.y * 0.62),
        Vec2::new(size.x, size.y * 0.75),
        30.0,
        rgb(52, 42, 60),
        rgb(24, 20, 32),
    );
    soft(
        s,
        at(0.0, -half.y * 0.45),
        Vec2::new(220.0, 30.0),
        Color::srgba(1.0, 0.7, 0.4, 0.35),
    );
    // String lights.
    for (y0, sag) in [(half.y - 30.0, 30.0), (half.y - 60.0, 24.0)] {
        for k in 0..23 {
            let t = k as f32 / 22.0;
            let p = at(
                -half.x + 10.0 + t * (size.x - 20.0),
                y0 - sag * 4.0 * t * (1.0 - t),
            );
            let col = [
                rgb(255, 210, 120),
                rgb(255, 110, 120),
                rgb(120, 220, 140),
                rgb(130, 170, 255),
            ][k % 4];
            soft(s, p, Vec2::splat(9.0), col.with_alpha(0.5));
            s.circle(p, 3.5, col);
        }
    }
    // The zombie: green, a striped party hat, a bow tie, a raised hand.
    let z = at(0.0, -40.0);
    s.rounded_rect(
        z + Vec2::new(0.0, -40.0),
        Vec2::new(70.0, 80.0),
        26.0,
        rgb(150, 70, 170),
        rgb(100, 40, 120),
    );
    s.circle(z + Vec2::new(0.0, 22.0), 32.0, rgb(140, 200, 100));
    s.circle(z + Vec2::new(-11.0, 26.0), 7.0, Color::WHITE);
    s.circle(z + Vec2::new(11.0, 26.0), 7.0, Color::WHITE);
    s.circle(z + Vec2::new(-11.0, 27.0), 3.5, rgb(30, 20, 30));
    s.circle(z + Vec2::new(11.0, 27.0), 3.5, rgb(30, 20, 30));
    s.ellipse(
        z + Vec2::new(0.0, 8.0),
        Vec2::new(12.0, 6.0),
        rgb(60, 20, 30),
    );
    s.poly(
        &[
            z + Vec2::new(-18.0, 48.0),
            z + Vec2::new(18.0, 48.0),
            z + Vec2::new(4.0, 92.0),
        ],
        rgb(255, 90, 120),
    );
    s.circle(z + Vec2::new(4.0, 94.0), 7.0, rgb(255, 220, 90));
    s.poly(
        &[
            z + Vec2::new(-10.0, -4.0),
            z + Vec2::new(10.0, -4.0),
            z + Vec2::new(0.0, -12.0),
        ],
        rgb(255, 60, 70),
    );
    for side in [-1.0f32, 1.0] {
        s.line(
            z + Vec2::new(side * 30.0, -14.0),
            z + Vec2::new(side * 64.0, -4.0),
            12.0,
            rgb(150, 70, 170),
        );
        s.line(
            z + Vec2::new(side * 64.0, -4.0),
            z + Vec2::new(side * 68.0, 34.0),
            11.0,
            rgb(150, 70, 170),
        );
        s.circle(z + Vec2::new(side * 68.0, 42.0), 11.0, rgb(140, 200, 100));
    }
    // The players from behind, reaching up to slap its hands.
    for (side, col) in [(-1.0f32, rgb(255, 84, 97)), (1.0f32, rgb(56, 158, 255))] {
        let p = at(side * 120.0, -half.y + 40.0);
        s.rounded_rect(
            p,
            Vec2::new(54.0, 80.0),
            24.0,
            shade(col, 1.05),
            shade(col, 0.7),
        );
        s.circle(p + Vec2::new(0.0, 56.0), 22.0, shade(col, 0.9));
        // A bent arm up to the zombie's hand on that side.
        let hand = z + Vec2::new(side * 74.0, 40.0);
        let elbow = p + Vec2::new(-side * 30.0, 62.0);
        s.line(
            p + Vec2::new(-side * 22.0, 30.0),
            elbow,
            12.0,
            shade(col, 0.95),
        );
        s.line(elbow, hand, 11.0, shade(col, 0.95));
    }
    // Confetti.
    for k in 0..26 {
        let x = -half.x + 20.0 + ((k * 71) % 97) as f32 / 97.0 * (size.x - 40.0);
        let y = -20.0 + ((k * 43) % 61) as f32 / 61.0 * (half.y - 10.0);
        let col = [
            rgb(255, 90, 110),
            rgb(255, 210, 80),
            rgb(90, 160, 255),
            rgb(120, 220, 120),
            rgb(220, 110, 240),
        ][k % 5];
        s.rounded_rect(at(x, y), Vec2::new(7.0, 4.0), 1.0, col, shade(col, 0.8));
    }
}

/// Sky Show (package `sky-show`; the card normally shows its `card.jpg`):
/// fireworks over a harbour at night, a red one, a blue one and a heart in
/// both colours, a skyline of lit windows, their light in the water.
fn sky_show_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(10, 14, 40), rgb(40, 34, 70));
    // The skyline across the water, a few windows lit.
    let shore = -half.y * 0.32;
    let mut x = -half.x + 18.0;
    let mut k = 0;
    while x < half.x - 30.0 {
        let (w, h) = (
            22.0 + (k * 7 % 3) as f32 * 4.0,
            26.0 + (k * 13 % 5) as f32 * 9.0,
        );
        s.quad(
            [
                at(x, shore + h),
                at(x + w - 2.0, shore + h),
                at(x + w - 2.0, shore),
                at(x, shore),
            ],
            [rgb(30, 30, 52); 4],
        );
        if k % 2 == 0 {
            s.circle(at(x + w * 0.5, shore + h * 0.55), 2.6, rgb(255, 196, 110));
        }
        x += w;
        k += 1;
    }
    s.rounded_rect(
        at(0.0, -half.y * 0.66),
        Vec2::new(size.x, size.y * 0.68),
        30.0,
        rgb(16, 20, 44),
        rgb(6, 8, 20),
    );
    // Three bursts: red, blue, and a heart between them.
    let burst = |s: &mut Shape, p: Vec2, r: f32, col: Color| {
        soft(s, p, Vec2::splat(r * 1.1), col.with_alpha(0.25));
        for i in 0..20 {
            let d = Vec2::from_angle(i as f32 / 20.0 * std::f32::consts::TAU);
            s.capsule(
                p + d * r * 0.35,
                p + d * r,
                2.4,
                mix(Color::WHITE, col, 0.55),
            );
        }
        // Their light shines in the water below.
        soft(
            s,
            Vec2::new(p.x, c.y - half.y * 0.55),
            Vec2::new(r * 0.35, r * 0.6),
            col.with_alpha(0.3),
        );
    };
    burst(s, at(-150.0, 52.0), 52.0, rgb(255, 70, 60));
    burst(s, at(155.0, 58.0), 56.0, rgb(80, 140, 255));
    let hc = at(0.0, 40.0);
    for i in 0..40 {
        let t = i as f32 / 40.0 * std::f32::consts::TAU;
        let hx = 16.0 * t.sin().powi(3);
        let hy = 13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos();
        let col = if hx < 0.0 {
            rgb(255, 110, 110)
        } else {
            rgb(130, 170, 255)
        };
        s.circle(hc + Vec2::new(hx, hy) * 2.6, 2.6, col);
    }
}

/// An ellipse shaded from `inner` at its centre to `outer` at its rim.
fn radial(s: &mut Shape, centre: Vec2, radii: Vec2, inner: Color, outer: Color) {
    s.ellipse_with(centre, radii, |p| {
        mix(inner, outer, ((p - centre) / radii).length())
    });
}

/// Light across a lit cylinder: `side` from -1 (left, towards the light)
/// to 1, with a glossy streak near the lit edge.
fn cyl(base: Color, side: f32) -> Color {
    let lit = 1.08 - 0.55 * ((side + 0.35) / 1.35).clamp(0.0, 1.0).powf(1.5);
    let streak = (-((side + 0.5) / 0.2).powi(2)).exp();
    mix(shade(base, lit), Color::WHITE, 0.4 * streak)
}

/// A turned solid seen side on (a pin, a handle): `profile(t)` its
/// half-width at height `t` (0 at `base` .. 1 at the top) for each
/// height in `ts`, coloured by height and by side (-1 left .. 1 right).
/// Each band takes its colours from just inside it, so hard bands (a
/// pin's stripes) stay crisp.
fn lathe(
    s: &mut Shape,
    base: Vec2,
    height: f32,
    ts: &[f32],
    profile: impl Fn(f32) -> f32,
    color: impl Fn(f32, f32) -> Color,
) {
    let cols = 6;
    for w in ts.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        let (r0, r1) = (profile(t0), profile(t1));
        let (c0, c1) = (t0 + (t1 - t0) * 0.02, t1 - (t1 - t0) * 0.02);
        for j in 0..cols {
            let (a, b) = (
                -1.0 + 2.0 * j as f32 / cols as f32,
                -1.0 + 2.0 * (j + 1) as f32 / cols as f32,
            );
            let p = |side: f32, t: f32, r: f32| base + Vec2::new(side * r, t * height);
            s.quad(
                [p(a, t1, r1), p(b, t1, r1), p(b, t0, r0), p(a, t0, r0)],
                [color(c1, a), color(c1, b), color(c0, b), color(c0, a)],
            );
        }
    }
}

/// A straight rounded rod from `a` to `b`, `w` thick (a cucumber, a
/// handle), shaded across by `color(side)`.
fn rod(s: &mut Shape, a: Vec2, b: Vec2, w: f32, color: impl Fn(f32) -> Color) {
    let n = (b - a).normalize_or_zero().perp() * w * 0.5;
    let cols = 8;
    for j in 0..cols {
        let (u, v) = (
            -1.0 + 2.0 * j as f32 / cols as f32,
            -1.0 + 2.0 * (j + 1) as f32 / cols as f32,
        );
        // `n` points up-left for a rod running right: side -1 is up there.
        s.quad(
            [a - n * u, b - n * u, b - n * v, a - n * v],
            [color(u), color(u), color(v), color(v)],
        );
    }
}

/// How flat a round thing lying on the kitchen counter looks (the card's
/// viewing angle: height over width of a plate, a slice, the pan's rim).
const TILT: f32 = 0.42;

/// Kitchen Crew: real food on a marble counter in window light: a maple
/// board with a chef's knife, a ripe tomato, a cucumber and fresh slices,
/// and a golden pancake in a pan with butter melting on it, all seen from
/// one viewing angle.
fn kitchen_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    // The wall: glazed white subway tile on warm grout, lit from a window
    // to the upper left.
    s.rounded_rect(c, size, 30.0, rgb(196, 188, 178), rgb(176, 166, 154));
    let back = 48.0;
    let light = |p: Vec2| 0.98 - 0.5 * ((p - at(-300.0, 170.0)).length() / 620.0).min(1.0);
    let (tw, th, gap) = (46.0, 20.0, 3.0);
    for row in 0..5 {
        let y0 = back + gap + row as f32 * (th + gap);
        let y1 = (y0 + th).min(half.y - 3.0);
        if y1 - y0 < 4.0 {
            break;
        }
        let inset = if y1 > half.y - 28.0 { 20.0 } else { 3.0 };
        let mut x0 = -half.x
            - if row % 2 == 0 {
                10.0
            } else {
                10.0 + (tw + gap) * 0.5
            };
        while x0 < half.x {
            let (a, b) = (x0.max(-half.x + inset), (x0 + tw).min(half.x - inset));
            if b - a > 4.0 {
                let k = light(at((a + b) * 0.5, (y0 + y1) * 0.5));
                let (top, bottom) = (shade(rgb(252, 250, 246), k), shade(rgb(222, 218, 212), k));
                s.quad(
                    [at(a, y1), at(b, y1), at(b, y0), at(a, y0)],
                    [top, top, bottom, bottom],
                );
                s.line(
                    at(a + 3.0, y1 - 3.0),
                    at(b - 3.0, y1 - 3.0),
                    2.0,
                    Color::srgba(1.0, 1.0, 1.0, 0.8 * k),
                );
            }
            x0 += tw + gap;
        }
    }
    // The counter: pale marble with soft grey veins, shadowed at the wall.
    let (ctop, cbottom) = (rgb(240, 238, 234), rgb(196, 192, 186));
    s.rounded_rect(
        at(0.0, (back - half.y) * 0.5),
        Vec2::new(size.x, back + half.y),
        30.0,
        ctop,
        cbottom,
    );
    let mid = mix(cbottom, ctop, (back - 40.0 + half.y) / (back + half.y));
    s.quad(
        [
            at(-half.x, back),
            at(half.x, back),
            at(half.x, back - 40.0),
            at(-half.x, back - 40.0),
        ],
        [ctop, ctop, mid, mid],
    );
    for (x0, y0, x1, y1, w) in [
        (-272.0, -10.0, 90.0, -126.0, 2.0),
        (-60.0, 20.0, 272.0, -60.0, 1.6),
        (130.0, 20.0, 272.0, 2.0, 1.2),
    ] {
        let mut prev = at(x0, y0);
        for i in 1..=12 {
            let t = i as f32 / 12.0;
            let p = at(
                x0 + (x1 - x0) * t,
                y0 + (y1 - y0) * t + 4.0 * (t * 5.0 + x0).sin(),
            );
            s.line(prev, p, w, Color::srgba(0.42, 0.42, 0.48, 0.12));
            prev = p;
        }
    }
    s.quad(
        [
            at(-half.x, back),
            at(half.x, back),
            at(half.x, back - 12.0),
            at(-half.x, back - 12.0),
        ],
        [
            Color::srgba(0.25, 0.2, 0.15, 0.25),
            Color::srgba(0.25, 0.2, 0.15, 0.25),
            Color::srgba(0.25, 0.2, 0.15, 0.0),
            Color::srgba(0.25, 0.2, 0.15, 0.0),
        ],
    );
    soft(
        s,
        at(-170.0, 30.0),
        Vec2::new(330.0, 150.0),
        Color::srgba(1.0, 0.96, 0.86, 0.4),
    );
    // A shaft of sunlight from the window, falling across wall and counter.
    let sun = Color::srgba(1.0, 0.9, 0.62, 0.2);
    s.quad(
        [
            at(-250.0, half.y - 4.0),
            at(-120.0, half.y - 4.0),
            at(80.0, -half.y + 4.0),
            at(-90.0, -half.y + 4.0),
        ],
        [sun, sun, sun.with_alpha(0.04), sun.with_alpha(0.04)],
    );

    // The board: edge-grain maple strips in perspective, a juice groove,
    // its front edge and its shadow on the marble.
    let (bl, br, fl, fr) = (
        at(-242.0, 22.0),
        at(14.0, 22.0),
        at(-262.0, -94.0),
        at(30.0, -94.0),
    );
    let board = |u: f32, v: f32| bl.lerp(br, u).lerp(fl.lerp(fr, u), v);
    let thick = 14.0;
    let drop = Vec2::new(0.0, -thick);
    let shadow = [
        fl + drop + Vec2::new(6.0, -4.0),
        fr + drop + Vec2::new(14.0, -4.0),
        br + Vec2::new(16.0, -6.0),
        bl + Vec2::new(6.0, -6.0),
    ];
    s.poly(&grow(&shadow, 7.0), Color::srgba(0.2, 0.14, 0.08, 0.1));
    s.poly(&shadow, Color::srgba(0.2, 0.14, 0.08, 0.22));
    s.quad(
        [fl, fr, fr + drop, fl + drop],
        [
            rgb(196, 140, 82),
            rgb(170, 116, 64),
            rgb(150, 100, 54),
            rgb(172, 120, 68),
        ],
    );
    let strips = 8;
    for k in 0..strips {
        let (v0, v1) = (k as f32 / strips as f32, (k + 1) as f32 / strips as f32);
        let tone = mix(
            rgb(234, 192, 136),
            rgb(210, 156, 96),
            ((k * 7 + 3) % 5) as f32 / 4.0,
        );
        let lit = |u: f32, v: f32| shade(tone, 1.04 - 0.16 * u + 0.04 * v);
        s.quad(
            [
                board(0.0, v0),
                board(1.0, v0),
                board(1.0, v1),
                board(0.0, v1),
            ],
            [lit(0.0, v0), lit(1.0, v0), lit(1.0, v1), lit(0.0, v1)],
        );
        // Grain wandering along the strip.
        let v = (v0 + v1) * 0.5;
        let mut prev = board(0.02, v);
        for i in 1..=8 {
            let u = 0.02 + 0.96 * i as f32 / 8.0;
            let p = board(u, v + 0.02 * ((u * 9.0 + k as f32 * 1.7).sin()));
            s.line(prev, p, 1.2, Color::srgba(0.45, 0.26, 0.1, 0.16));
            prev = p;
        }
    }
    let groove = [
        board(0.04, 0.09),
        board(0.96, 0.09),
        board(0.96, 0.91),
        board(0.04, 0.91),
        board(0.04, 0.09),
    ];
    for g in groove.windows(2) {
        s.line(g[0], g[1], 3.0, Color::srgba(0.4, 0.22, 0.08, 0.28));
        s.line(
            g[0] + Vec2::new(0.0, -2.0),
            g[1] + Vec2::new(0.0, -2.0),
            1.5,
            Color::srgba(1.0, 0.92, 0.78, 0.3),
        );
    }
    soft(
        s,
        board(0.3, 0.3),
        Vec2::new(150.0, 40.0),
        Color::srgba(1.0, 0.97, 0.9, 0.22),
    );

    // On the board: a whole tomato and a cucumber cut open at the back...
    let cu_a = at(-152.0, 6.0);
    let cu_b = at(-46.0, -2.0);
    soft(
        s,
        (cu_a + cu_b) * 0.5 + Vec2::new(8.0, -14.0),
        Vec2::new(70.0, 12.0),
        Color::srgba(0.2, 0.1, 0.03, 0.35),
    );
    rod(s, cu_a, cu_b, 30.0, |side| {
        let stripe = ((side * 3.5).fract().abs() - 0.5).abs() * 2.0;
        cyl(mix(rgb(30, 78, 28), rgb(96, 142, 62), stripe * 0.5), side)
    });
    s.poly_with(&ellipse_points(cu_a, Vec2::new(9.0, 15.0), 20), |p| {
        cyl(rgb(48, 98, 38), (p.y - cu_a.y) / -15.0)
    });
    s.ellipse(cu_b, Vec2::new(9.0, 15.0), rgb(52, 104, 40));
    s.ellipse(
        cu_b + Vec2::new(1.0, 0.0),
        Vec2::new(7.5, 13.0),
        rgb(214, 232, 176),
    );
    s.ellipse(
        cu_b + Vec2::new(1.0, 0.0),
        Vec2::new(4.0, 7.0),
        rgb(188, 214, 140),
    );
    tomato(s, at(-204.0, -12.0), 32.0);
    // ...fresh slices lying flat in front...
    for (k, (x, y)) in [(-20.0, -34.0), (8.0, -42.0)].into_iter().enumerate() {
        cucumber_slice(s, at(x, y), Vec2::new(18.0, 18.0 * TILT), k);
    }
    for (x, y) in [(-140.0, -46.0), (-92.0, -52.0)] {
        tomato_slice(s, at(x, y), Vec2::new(27.0, 27.0 * TILT));
    }
    // ...and the knife lying along the front of the board.
    knife(s, at(-206.0, -68.0), at(22.0, -64.0));

    // The pan, seen at the counter's angle (every flat round thing here is
    // squashed to TILT): rim, side wall, floor, and its handle standing
    // straight out from the rim along the same plane.
    let pan = at(120.0, -44.0);
    let pr = Vec2::new(82.0, 82.0 * TILT);
    let deep = 16.0;
    soft(
        s,
        pan + Vec2::new(16.0, -deep - 8.0),
        Vec2::new(pr.x * 1.3, pr.y * 0.95),
        Color::srgba(0.15, 0.1, 0.05, 0.45),
    );
    let (h0, h1) = (pan + Vec2::new(pr.x - 8.0, -5.0), at(254.0, -50.0));
    let d = (h1 - h0).normalize_or_zero();
    let width = |t: f32| 6.0 + 3.0 * t;
    let bands = 6;
    for k in 0..bands {
        let (u, v) = (
            -1.0 + 2.0 * k as f32 / bands as f32,
            -1.0 + 2.0 * (k + 1) as f32 / bands as f32,
        );
        // `perp` points up: side -1 is the handle's lit top.
        let p = |t: f32, side: f32| h0.lerp(h1, t) - d.perp() * side * width(t);
        s.quad(
            [p(0.0, u), p(1.0, u), p(1.0, v), p(0.0, v)],
            [
                cyl(rgb(36, 36, 40), u),
                cyl(rgb(36, 36, 40), u),
                cyl(rgb(36, 36, 40), v),
                cyl(rgb(36, 36, 40), v),
            ],
        );
    }
    s.ellipse(h1, Vec2::new(4.0, width(1.0)), rgb(30, 30, 34));
    s.ellipse(h1 - d * 6.0, Vec2::new(3.5, 2.0), rgb(206, 204, 200));
    // Side wall: the rim's front half down to the (narrower) base.
    let base = pan + Vec2::new(0.0, -deep);
    let mut side: Vec<Vec2> = (0..=20)
        .map(|i| pan + Vec2::from_angle(std::f32::consts::PI * (1.0 + i as f32 / 20.0)) * pr)
        .collect();
    side.extend((0..=20).rev().map(|i| {
        base + Vec2::from_angle(std::f32::consts::PI * (1.0 + i as f32 / 20.0)) * pr * 0.92
    }));
    s.poly_with(&side, |p| {
        let x = (p.x - pan.x) / pr.x;
        mix(
            shade(
                rgb(70, 70, 78),
                1.0 + 0.6 * (-((x + 0.55) / 0.2).powi(2)).exp(),
            ),
            rgb(18, 18, 22),
            ((x + 1.0) * 0.5).clamp(0.0, 1.0),
        )
    });
    s.ellipse_with(pan, pr, |p| {
        mix(
            rgb(176, 178, 184),
            rgb(70, 70, 76),
            ((p - pan).dot(Vec2::new(0.7, -0.7)) / pr.x * 0.5 + 0.5).clamp(0.0, 1.0),
        )
    });
    s.ellipse_with(pan, pr * 0.95, |p| {
        mix(
            rgb(62, 62, 68),
            rgb(26, 26, 30),
            ((p.y - pan.y) / pr.y * -0.5 + 0.5).clamp(0.0, 1.0),
        )
    });
    let floor = pan + Vec2::new(0.0, -5.0);
    radial(s, floor, pr * 0.8, rgb(40, 40, 44), rgb(24, 24, 28));
    // The pancake on the pan's floor, butter melting on top.
    let cake = floor + Vec2::new(-2.0, 1.0);
    let cr = Vec2::new(56.0, 56.0 * TILT);
    s.ellipse(cake + Vec2::new(0.0, -4.0), cr, rgb(150, 86, 34));
    radial(s, cake, cr, rgb(204, 120, 44), rgb(242, 198, 118));
    soft(
        s,
        cake + Vec2::new(-14.0, 4.0),
        Vec2::new(22.0, 8.0),
        Color::srgba(1.0, 0.96, 0.85, 0.3),
    );
    for (dx, dy) in [
        (-28.0, 5.0),
        (-14.0, -8.0),
        (20.0, -7.0),
        (30.0, 4.0),
        (-34.0, -3.0),
        (6.0, 9.0),
    ] {
        s.ellipse(
            cake + Vec2::new(dx, dy),
            Vec2::new(2.2, 1.0),
            Color::srgba(0.5, 0.26, 0.08, 0.45),
        );
    }
    soft(
        s,
        cake + Vec2::new(4.0, 1.0),
        Vec2::new(22.0, 9.0),
        Color::srgba(1.0, 0.86, 0.36, 0.7),
    );
    let pat = cake + Vec2::new(4.0, 3.0);
    s.quad(
        [
            pat + Vec2::new(-9.0, -3.0),
            pat + Vec2::new(9.0, -3.0),
            pat + Vec2::new(9.0, -8.0),
            pat + Vec2::new(-9.0, -8.0),
        ],
        [
            rgb(240, 212, 118),
            rgb(226, 194, 98),
            rgb(226, 194, 98),
            rgb(240, 212, 118),
        ],
    );
    s.quad(
        [
            pat + Vec2::new(-9.0, 5.0),
            pat + Vec2::new(9.0, 5.0),
            pat + Vec2::new(9.0, -3.0),
            pat + Vec2::new(-9.0, -3.0),
        ],
        [
            rgb(255, 248, 204),
            rgb(255, 240, 180),
            rgb(250, 228, 146),
            rgb(255, 238, 170),
        ],
    );
    vignette(s, c, size, Color::srgba(0.22, 0.12, 0.04, 0.6));
}

/// Darkens a card's art towards its edges, for depth.
fn vignette(s: &mut Shape, c: Vec2, size: Vec2, color: Color) {
    let outer = Shape::rounded_rect_points(c, size, 30.0);
    let inner = Shape::rounded_rect_points(c, size - Vec2::new(110.0, 70.0), 30.0);
    let clear = color.with_alpha(0.0);
    for i in 0..outer.len() {
        let j = (i + 1) % outer.len();
        s.quad(
            [outer[i], outer[j], inner[j], inner[i]],
            [color, color, clear, clear],
        );
    }
}

/// A ripe tomato at `c`, radius `r`: glossy, with its green calyx on top.
fn tomato(s: &mut Shape, c: Vec2, r: f32) {
    soft(
        s,
        c + Vec2::new(r * 0.2, -r * 0.82),
        Vec2::new(r * 1.2, r * 0.36),
        Color::srgba(0.25, 0.08, 0.02, 0.5),
    );
    let light = c + Vec2::new(-0.38 * r, 0.42 * r);
    s.ellipse_with(c, Vec2::new(r, r * 0.92), |p| {
        mix(
            rgb(244, 76, 48),
            rgb(118, 12, 8),
            (p.distance(light) / (1.75 * r)).clamp(0.0, 1.0).powf(1.1),
        )
    });
    soft(
        s,
        c + Vec2::new(-0.34 * r, 0.38 * r),
        Vec2::new(0.3 * r, 0.2 * r),
        Color::srgba(1.0, 1.0, 1.0, 0.7),
    );
    s.ellipse(
        c + Vec2::new(-0.3 * r, 0.42 * r),
        Vec2::new(0.08 * r, 0.05 * r),
        Color::WHITE,
    );
    let top = c + Vec2::new(0.05 * r, 0.62 * r);
    for k in 0..5 {
        let a = 0.4 + k as f32 * std::f32::consts::TAU / 5.0;
        let d = Vec2::new(a.cos(), a.sin() * 0.5);
        let tip = top + d * r * 0.45;
        s.poly(
            &[top + d.perp() * r * 0.09, tip, top - d.perp() * r * 0.09],
            mix(rgb(70, 130, 44), rgb(40, 90, 26), (k % 2) as f32),
        );
    }
    s.ball(top, r * 0.08, rgb(130, 170, 76), rgb(50, 90, 30));
}

/// A tomato slice lying flat: skin, flesh and seed pockets.
fn tomato_slice(s: &mut Shape, c: Vec2, radii: Vec2) {
    soft(
        s,
        c + Vec2::new(5.0, -7.0),
        radii * 1.15,
        Color::srgba(0.25, 0.08, 0.02, 0.4),
    );
    s.ellipse(c + Vec2::new(0.0, -4.0), radii, rgb(150, 22, 14));
    radial(s, c, radii, rgb(248, 110, 86), rgb(212, 38, 26));
    s.ellipse(c, radii * 0.86, rgb(236, 72, 52));
    for k in 0..4 {
        let a = 0.6 + k as f32 * std::f32::consts::FRAC_PI_2;
        let pc = c + Vec2::new(a.cos() * radii.x, a.sin() * radii.y) * 0.48;
        s.ellipse(pc, radii * 0.25, rgb(252, 156, 92));
        for i in 0..3 {
            let sa = a + (i as f32 - 1.0) * 0.9;
            s.ellipse(
                pc + Vec2::new(sa.cos() * radii.x, sa.sin() * radii.y) * 0.1,
                Vec2::new(2.2, 1.5),
                rgb(250, 230, 170),
            );
        }
    }
    s.ellipse(c, radii * 0.16, rgb(250, 150, 120));
    soft(
        s,
        c + Vec2::new(-radii.x * 0.3, radii.y * 0.3),
        radii * 0.45,
        Color::srgba(1.0, 1.0, 1.0, 0.35),
    );
}

/// A cucumber slice lying flat: dark skin, pale flesh, a ring of seeds.
fn cucumber_slice(s: &mut Shape, c: Vec2, radii: Vec2, seed: usize) {
    soft(
        s,
        c + Vec2::new(4.0, -6.0),
        radii * 1.15,
        Color::srgba(0.1, 0.12, 0.02, 0.35),
    );
    s.ellipse(c + Vec2::new(0.0, -4.0), radii, rgb(40, 80, 30));
    s.ellipse(c, radii, rgb(52, 104, 40));
    radial(s, c, radii * 0.9, rgb(232, 242, 200), rgb(178, 216, 132));
    for k in 0..3 {
        let a = 0.5 + seed as f32 + k as f32 * std::f32::consts::TAU / 3.0;
        s.ellipse(
            c + Vec2::new(a.cos() * radii.x, a.sin() * radii.y) * 0.36,
            radii * 0.2,
            Color::srgba(0.9, 0.95, 0.78, 0.9),
        );
    }
    soft(
        s,
        c + Vec2::new(-radii.x * 0.3, radii.y * 0.3),
        radii * 0.4,
        Color::srgba(1.0, 1.0, 1.0, 0.35),
    );
}

/// A chef's knife lying flat: its tip at `tip`, the handle's end at `end`,
/// the edge on the near side.
fn knife(s: &mut Shape, tip: Vec2, end: Vec2) {
    let d = (end - tip).normalize_or_zero();
    let n = d.perp();
    let len = tip.distance(end);
    let blade = len * 0.64;
    let w = |x: f32, y: f32| tip + d * x + n * y;
    let off = Vec2::new(6.0, -8.0);
    s.poly(
        &[
            w(6.0, -2.0) + off,
            w(blade, -24.0) + off,
            w(len, -15.0) + off,
            w(len, -2.0) + off,
            w(blade, 2.0) + off,
        ],
        Color::srgba(0.15, 0.08, 0.03, 0.3),
    );
    // The blade: spine straight, the edge sweeping up to the tip.
    let edge = |x: f32| -24.0 * (x / blade * 2.0).min(1.0).powf(0.6);
    let steps = 10;
    for i in 0..steps {
        let (x0, x1) = (
            blade * i as f32 / steps as f32,
            blade * (i + 1) as f32 / steps as f32,
        );
        let sheen = |x: f32| (-((x / blade - 0.55) / 0.22).powi(2)).exp();
        let top = |x: f32| mix(rgb(176, 182, 190), rgb(238, 242, 246), sheen(x));
        let low = |x: f32| mix(rgb(132, 138, 148), rgb(206, 212, 220), sheen(x));
        s.quad(
            [w(x0, 0.0), w(x1, 0.0), w(x1, edge(x1)), w(x0, edge(x0))],
            [top(x0), top(x1), low(x1), low(x0)],
        );
    }
    for i in 0..steps {
        let (x0, x1) = (
            blade * i as f32 / steps as f32,
            blade * (i + 1) as f32 / steps as f32,
        );
        s.quad(
            [
                w(x0, edge(x0) * 0.82),
                w(x1, edge(x1) * 0.82),
                w(x1, edge(x1)),
                w(x0, edge(x0)),
            ],
            [Color::srgba(1.0, 1.0, 1.0, 0.55); 4],
        );
    }
    s.line(
        w(3.0, 0.5),
        w(blade, 0.5),
        1.5,
        Color::srgba(1.0, 1.0, 1.0, 0.7),
    );
    // Bolster and the black handle with its rivets.
    s.quad(
        [
            w(blade, 1.0),
            w(blade + 6.0, 1.0),
            w(blade + 6.0, -25.0),
            w(blade, -25.0),
        ],
        [
            rgb(220, 224, 230),
            rgb(150, 154, 160),
            rgb(110, 114, 120),
            rgb(180, 184, 190),
        ],
    );
    rod(
        s,
        w(blade + 6.0, -12.0),
        w(len - 6.0, -10.0),
        20.0,
        |side| cyl(rgb(40, 36, 36), side),
    );
    s.ellipse(w(len - 6.0, -10.0), Vec2::splat(10.0), rgb(30, 28, 28));
    for k in 0..3 {
        s.ball(
            w(blade + 18.0 + k as f32 * (len - blade - 34.0) / 2.0, -11.0),
            3.0,
            rgb(244, 244, 244),
            rgb(120, 120, 126),
        );
    }
}

/// Game Room: its two games under a pool-hall lamp: pins and a glossy ball
/// on the maple floor at the left, a table-tennis bat and a ball in flight
/// over the table at the right, a teal wall with wood panelling and a
/// dartboard behind.
fn game_room_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    // The wall, then wainscot panels under a rail.
    s.rounded_rect(c, size, 30.0, rgb(16, 52, 56), rgb(30, 86, 86));
    let (rail, floor) = (-12.0, -62.0);
    s.quad(
        [
            at(-half.x, rail),
            at(half.x, rail),
            at(half.x, floor),
            at(-half.x, floor),
        ],
        [
            rgb(98, 58, 32),
            rgb(98, 58, 32),
            rgb(66, 38, 20),
            rgb(66, 38, 20),
        ],
    );
    let panels = 6;
    let pw = (size.x - 12.0) / panels as f32;
    for k in 0..panels {
        let (x0, x1) = (
            -half.x + 12.0 + k as f32 * pw,
            -half.x + 12.0 + (k + 1) as f32 * pw - 12.0,
        );
        s.quad(
            [
                at(x0, rail - 9.0),
                at(x1, rail - 9.0),
                at(x1, floor + 7.0),
                at(x0, floor + 7.0),
            ],
            [
                rgb(70, 40, 22),
                rgb(70, 40, 22),
                rgb(84, 50, 28),
                rgb(84, 50, 28),
            ],
        );
        s.line(
            at(x0, floor + 7.0),
            at(x1, floor + 7.0),
            2.0,
            Color::srgba(1.0, 0.85, 0.6, 0.16),
        );
    }
    s.quad(
        [
            at(-half.x, rail + 5.0),
            at(half.x, rail + 5.0),
            at(half.x, rail - 3.0),
            at(-half.x, rail - 3.0),
        ],
        [
            rgb(178, 118, 66),
            rgb(178, 118, 66),
            rgb(118, 70, 36),
            rgb(118, 70, 36),
        ],
    );
    // The floor: polished maple boards running away from us.
    let (ftop, fbottom) = (rgb(176, 116, 64), rgb(122, 74, 38));
    s.rounded_rect(
        at(0.0, (floor - half.y) * 0.5),
        Vec2::new(size.x, floor + half.y),
        30.0,
        ftop,
        fbottom,
    );
    let fmid = mix(fbottom, ftop, (floor - 30.0 + half.y) / (floor + half.y));
    s.quad(
        [
            at(-half.x, floor),
            at(half.x, floor),
            at(half.x, floor - 30.0),
            at(-half.x, floor - 30.0),
        ],
        [ftop, ftop, fmid, fmid],
    );
    for i in -9..=9 {
        let x = i as f32 * 32.0;
        let end = x * 1.5;
        if end.abs() < half.x - 32.0 && x.abs() < half.x {
            s.line(
                at(x, floor),
                at(end, -half.y + 3.0),
                1.5,
                Color::srgba(0.3, 0.16, 0.06, 0.35),
            );
        }
    }
    s.quad(
        [
            at(-half.x, floor),
            at(half.x, floor),
            at(half.x, floor - 8.0),
            at(-half.x, floor - 8.0),
        ],
        [
            Color::srgba(0.1, 0.05, 0.02, 0.45),
            Color::srgba(0.1, 0.05, 0.02, 0.45),
            Color::srgba(0.1, 0.05, 0.02, 0.0),
            Color::srgba(0.1, 0.05, 0.02, 0.0),
        ],
    );

    dartboard(s, at(-196.0, 62.0), 36.0);

    // The lamp: a green shade over a warm bulb, its light pooling below.
    let lamp = at(0.0, 80.0);
    let warm = Color::srgba(1.0, 0.86, 0.55, 0.16);
    s.quad(
        [
            lamp + Vec2::new(-66.0, -12.0),
            lamp + Vec2::new(66.0, -12.0),
            at(236.0, -112.0),
            at(-236.0, -112.0),
        ],
        [warm, warm, warm.with_alpha(0.0), warm.with_alpha(0.0)],
    );
    soft(
        s,
        at(0.0, -40.0),
        Vec2::new(300.0, 120.0),
        Color::srgba(1.0, 0.82, 0.5, 0.22),
    );
    soft(
        s,
        at(0.0, -96.0),
        Vec2::new(170.0, 26.0),
        Color::srgba(1.0, 0.9, 0.7, 0.3),
    );
    s.line(
        at(0.0, half.y - 2.0),
        lamp + Vec2::new(0.0, 20.0),
        3.0,
        rgb(20, 20, 22),
    );
    s.poly_with(
        &[
            lamp + Vec2::new(-20.0, 20.0),
            lamp + Vec2::new(20.0, 20.0),
            lamp + Vec2::new(68.0, -10.0),
            lamp + Vec2::new(-68.0, -10.0),
        ],
        |p| {
            cyl(
                mix(
                    rgb(40, 140, 70),
                    rgb(22, 92, 46),
                    ((p.y - lamp.y + 10.0) / 30.0).clamp(0.0, 1.0),
                ),
                ((p.x - lamp.x) / 68.0).clamp(-1.0, 1.0),
            )
        },
    );
    s.rounded_rect(
        lamp + Vec2::new(0.0, 22.0),
        Vec2::new(18.0, 8.0),
        3.0,
        rgb(214, 170, 90),
        rgb(150, 110, 50),
    );
    s.line(
        lamp + Vec2::new(-69.0, -10.0),
        lamp + Vec2::new(69.0, -10.0),
        4.0,
        rgb(214, 170, 90),
    );
    s.ellipse(
        lamp + Vec2::new(0.0, -13.0),
        Vec2::new(64.0, 6.0),
        rgb(255, 244, 210),
    );
    soft(
        s,
        lamp + Vec2::new(0.0, -16.0),
        Vec2::new(110.0, 34.0),
        Color::srgba(1.0, 0.92, 0.7, 0.55),
    );

    // Bowling: a rack of pins and a ball rolling up to them.
    for (x, base, h) in [
        (-236.0, -68.0, 90.0),
        (-196.0, -68.0, 90.0),
        (-156.0, -68.0, 90.0),
        (-216.0, -82.0, 98.0),
        (-176.0, -82.0, 98.0),
        (-196.0, -96.0, 106.0),
    ] {
        pin(s, at(x, base), h);
    }
    bowling_ball(s, at(-100.0, -80.0), 40.0);

    // Table tennis: the table side on, its net, a bat mid-swing and the
    // ball in flight with its trail.
    let (tx0, tx1, ty) = (40.0, 254.0, -2.0);
    for x in [tx0 + 24.0, tx1 - 24.0] {
        s.quad(
            [
                at(x - 4.0, ty - 6.0),
                at(x + 4.0, ty - 6.0),
                at(x + 4.0, -86.0),
                at(x - 4.0, -86.0),
            ],
            [
                rgb(70, 70, 76),
                rgb(30, 30, 34),
                rgb(30, 30, 34),
                rgb(70, 70, 76),
            ],
        );
        soft(
            s,
            at(x + 2.0, -87.0),
            Vec2::new(16.0, 4.0),
            Color::srgba(0.0, 0.0, 0.0, 0.45),
        );
    }
    soft(
        s,
        at((tx0 + tx1) * 0.5, -90.0),
        Vec2::new(130.0, 10.0),
        Color::srgba(0.05, 0.02, 0.0, 0.3),
    );
    let depth = 18.0;
    s.quad(
        [
            at(tx0 + 10.0, ty + depth),
            at(tx1 - 10.0, ty + depth),
            at(tx1, ty),
            at(tx0, ty),
        ],
        [
            rgb(46, 96, 186),
            rgb(30, 70, 150),
            rgb(24, 58, 130),
            rgb(36, 82, 168),
        ],
    );
    s.quad(
        [
            at(tx0, ty),
            at(tx1, ty),
            at(tx1, ty - 7.0),
            at(tx0, ty - 7.0),
        ],
        [
            rgb(20, 46, 104),
            rgb(14, 34, 80),
            rgb(10, 26, 64),
            rgb(16, 38, 88),
        ],
    );
    for (a, b) in [
        (at(tx0, ty), at(tx1, ty)),
        (at(tx0 + 10.0, ty + depth), at(tx1 - 10.0, ty + depth)),
        (at(tx0, ty), at(tx0 + 10.0, ty + depth)),
        (at(tx1, ty), at(tx1 - 10.0, ty + depth)),
    ] {
        s.line(a, b, 2.0, Color::srgb(0.95, 0.96, 0.98));
    }
    s.line(
        at(tx0 + 5.0, ty + depth * 0.5),
        at(tx1 - 5.0, ty + depth * 0.5),
        1.2,
        Color::srgba(1.0, 1.0, 1.0, 0.7),
    );
    let net = (tx0 + tx1) * 0.5;
    s.quad(
        [
            at(net - 4.0, ty + 16.0),
            at(net + 4.0, ty + depth + 16.0),
            at(net + 4.0, ty + depth),
            at(net - 4.0, ty),
        ],
        [Color::srgba(0.06, 0.08, 0.1, 0.75); 4],
    );
    s.line(
        at(net - 4.0, ty + 16.0),
        at(net + 4.0, ty + depth + 16.0),
        2.5,
        Color::WHITE,
    );
    for x in [net - 4.0, net + 4.0] {
        s.line(
            at(x, ty + if x > net { depth } else { 0.0 } - 2.0),
            at(x, ty + 17.0 + if x > net { depth } else { 0.0 }),
            2.0,
            rgb(50, 50, 56),
        );
    }
    // The ball's trail: a tapering streak back along its arc.
    let ball = at(100.0, 56.0);
    s.ellipse(
        at(ball.x - c.x + 4.0, ty + depth * 0.5),
        Vec2::new(9.0, 2.5),
        Color::srgba(0.0, 0.0, 0.1, 0.4),
    );
    let arc = |t: f32| ball + Vec2::new(t * 76.0, -t * t * 50.0);
    let steps = 10;
    for k in 0..steps {
        let (t0, t1) = (k as f32 / steps as f32, (k + 1) as f32 / steps as f32);
        let n = |t: f32| (arc(t + 0.01) - arc(t)).normalize_or_zero().perp() * 9.0 * (1.0 - t);
        let col = |t: f32| Color::srgba(1.0, 0.96, 0.86, 0.5 * (1.0 - t));
        s.quad(
            [
                arc(t0) + n(t0),
                arc(t1) + n(t1),
                arc(t1) - n(t1),
                arc(t0) - n(t0),
            ],
            [col(t0), col(t1), col(t1), col(t0)],
        );
    }
    soft(
        s,
        ball,
        Vec2::splat(26.0),
        Color::srgba(1.0, 0.95, 0.8, 0.45),
    );
    s.ball(ball, 10.0, Color::WHITE, rgb(214, 196, 170));
    paddle(s, at(176.0, -46.0), 44.0, 0.82);
    vignette(s, c, size, Color::srgba(0.0, 0.03, 0.03, 0.4));
}

/// A bowling pin's half-width at height `t` (of its height): a real pin's
/// profile (belly, neck, head).
fn pin_width(t: f32) -> f32 {
    const PROFILE: [(f32, f32); 12] = [
        (0.0, 0.07),
        (0.1, 0.125),
        (0.28, 0.16),
        (0.42, 0.145),
        (0.55, 0.1),
        (0.65, 0.064),
        (0.74, 0.068),
        (0.84, 0.086),
        (0.92, 0.08),
        (0.97, 0.058),
        (0.995, 0.028),
        (1.0, 0.0),
    ];
    let i = PROFILE
        .iter()
        .position(|p| p.0 >= t)
        .unwrap_or(PROFILE.len() - 1)
        .max(1);
    let ((t0, w0), (t1, w1)) = (PROFILE[i - 1], PROFILE[i]);
    w0 + (w1 - w0) * ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
}

/// A bowling pin standing at `base`, `h` tall: glossy white, red neck stripes.
fn pin(s: &mut Shape, base: Vec2, h: f32) {
    soft(
        s,
        base + Vec2::new(h * 0.06, 0.0),
        Vec2::new(h * 0.24, h * 0.05),
        Color::srgba(0.08, 0.03, 0.0, 0.5),
    );
    let mut ts: Vec<f32> = (0..=18)
        .map(|i| i as f32 / 18.0)
        .filter(|t| !(0.58..0.75).contains(t))
        .collect();
    ts.extend([0.6, 0.64, 0.68, 0.72]);
    ts.extend([0.97, 0.99]);
    ts.sort_by(|a, b| a.total_cmp(b));
    lathe(
        s,
        base,
        h,
        &ts,
        |t| pin_width(t) * h,
        |t, side| {
            let stripe = (0.6..0.64).contains(&t) || (0.68..0.72).contains(&t);
            let white = mix(
                rgb(250, 248, 244),
                rgb(214, 160, 100),
                (0.14 - t).max(0.0) * 2.5,
            );
            cyl(if stripe { rgb(204, 22, 32) } else { white }, side)
        },
    );
}

/// A glossy marbled bowling ball at `c`, radius `r`, sitting on the floor.
fn bowling_ball(s: &mut Shape, c: Vec2, r: f32) {
    soft(
        s,
        c + Vec2::new(r * 0.2, -r * 0.92),
        Vec2::new(r * 1.25, r * 0.26),
        Color::srgba(0.06, 0.02, 0.0, 0.6),
    );
    s.ball(c, r, rgb(116, 104, 250), rgb(14, 8, 64));
    for k in 0..3 {
        let mut prev = c + Vec2::from_angle(k as f32 * 2.1) * r * (0.3 + 0.08 * k as f32);
        for i in 1..=9 {
            let a = k as f32 * 2.1 + i as f32 * 0.32;
            let p = c + Vec2::from_angle(a) * r * (0.3 + 0.08 * k as f32 + 0.035 * i as f32);
            s.line(prev, p, 0.05 * r, Color::srgba(0.8, 0.66, 1.0, 0.16));
            prev = p;
        }
    }
    for (x, y, k) in [(-0.22, 0.34, 0.12), (0.12, 0.42, 0.12), (-0.02, 0.0, 0.14)] {
        let h = c + Vec2::new(x, y) * r;
        s.ellipse(
            h + Vec2::new(0.0, -1.5),
            Vec2::new(k, k * 0.8) * r,
            Color::srgba(0.8, 0.75, 1.0, 0.35),
        );
        s.ellipse(h, Vec2::new(k, k * 0.8) * r, rgb(6, 4, 18));
    }
    soft(
        s,
        c + Vec2::new(-0.36, 0.44) * r,
        Vec2::new(0.42, 0.28) * r,
        Color::srgba(1.0, 1.0, 1.0, 0.5),
    );
    s.ellipse(
        c + Vec2::new(-0.4, 0.5) * r,
        Vec2::new(0.13, 0.07) * r,
        Color::srgba(1.0, 1.0, 1.0, 0.9),
    );
    soft(
        s,
        c + Vec2::new(0.62, -0.3) * r,
        Vec2::new(0.25, 0.4) * r,
        Color::srgba(1.0, 0.8, 0.5, 0.25),
    );
}

/// A table-tennis bat: red rubber on a wooden blade with a flared handle.
/// `c` is the face's centre; `angle` turns the bat (0: handle straight down).
fn paddle(s: &mut Shape, c: Vec2, r: f32, angle: f32) {
    let mut p = Shape::new();
    let ts: Vec<f32> = (0..=8).map(|i| i as f32 / 8.0).collect();
    lathe(
        &mut p,
        Vec2::new(0.0, -1.95 * r),
        1.05 * r,
        &ts,
        |t| r * (0.15 + 0.07 * (1.0 - t / 0.5).max(0.0).powi(2)),
        |_, side| {
            cyl(
                if side.abs() < 0.2 {
                    rgb(156, 100, 54)
                } else {
                    rgb(226, 176, 114)
                },
                side,
            )
        },
    );
    p.ellipse(
        Vec2::new(0.02 * r, -0.03 * r),
        Vec2::new(1.03, 0.97) * r,
        rgb(96, 58, 30),
    );
    let light = Vec2::new(-0.4, 0.45) * r;
    p.ellipse_with(Vec2::ZERO, Vec2::new(1.0, 0.94) * r, |q| {
        mix(
            rgb(238, 62, 56),
            rgb(122, 12, 16),
            (q.distance(light) / (1.7 * r)).clamp(0.0, 1.0),
        )
    });
    soft(
        &mut p,
        Vec2::new(-0.3, 0.36) * r,
        Vec2::new(0.55, 0.38) * r,
        Color::srgba(1.0, 1.0, 1.0, 0.22),
    );
    p.poly_with(
        &[
            Vec2::new(-0.26, -0.98) * r,
            Vec2::new(0.26, -0.98) * r,
            Vec2::new(0.17, -0.7) * r,
            Vec2::new(-0.17, -0.7) * r,
        ],
        |q| cyl(rgb(226, 176, 114), (q.x / (0.26 * r)).clamp(-1.0, 1.0)),
    );
    p.transform(c, angle, Vec2::ONE);
    s.extend(p);
}

/// A dartboard on the wall, a dart in its treble ring.
fn dartboard(s: &mut Shape, c: Vec2, r: f32) {
    soft(
        s,
        c + Vec2::new(5.0, -7.0),
        Vec2::splat(r * 1.3),
        Color::srgba(0.0, 0.0, 0.0, 0.45),
    );
    s.circle(c, r, rgb(24, 20, 18));
    let seg = std::f32::consts::TAU / 20.0;
    for k in 0..20 {
        let (a0, a1) = (
            std::f32::consts::FRAC_PI_2 + (k as f32 - 0.5) * seg,
            std::f32::consts::FRAC_PI_2 + (k as f32 + 0.5) * seg,
        );
        let ring = if k % 2 == 0 {
            rgb(196, 36, 36)
        } else {
            rgb(28, 126, 68)
        };
        let field = if k % 2 == 0 {
            rgb(30, 26, 24)
        } else {
            rgb(232, 218, 184)
        };
        for (r0, r1, col) in [
            (0.12, 0.46, field),
            (0.46, 0.52, ring),
            (0.52, 0.76, field),
            (0.76, 0.83, ring),
        ] {
            s.quad(
                [
                    c + Vec2::from_angle(a0) * r * r1,
                    c + Vec2::from_angle(a1) * r * r1,
                    c + Vec2::from_angle(a1) * r * r0,
                    c + Vec2::from_angle(a0) * r * r0,
                ],
                [col; 4],
            );
        }
    }
    s.circle(c, r * 0.12, rgb(28, 126, 68));
    s.circle(c, r * 0.05, rgb(196, 36, 36));
    soft(
        s,
        c + Vec2::new(-0.3, 0.35) * r,
        Vec2::splat(r * 0.7),
        Color::srgba(1.0, 0.95, 0.85, 0.12),
    );
    // The dart, pointing in from the lower right.
    let tip = c + Vec2::new(0.22, 0.38) * r;
    let tail = tip + Vec2::new(30.0, -14.0);
    s.line(tip, tail, 3.0, rgb(200, 200, 206));
    s.poly(
        &[
            tail,
            tail + Vec2::new(12.0, 8.0),
            tail + Vec2::new(14.0, -1.0),
        ],
        rgb(250, 190, 40),
    );
    s.poly(
        &[
            tail,
            tail + Vec2::new(14.0, -1.0),
            tail + Vec2::new(8.0, -12.0),
        ],
        rgb(220, 150, 20),
    );
}

/// Play Place: a bunch of balloons rising over green hills in a summer sky.
/// Pet Pals: a golden retriever puppy and a tabby kitten side by side in
/// a sunny garden, soft fur, natural eyes, a heart between them.
fn pet_pals_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    // Sky, a soft sun, the lawn.
    s.rounded_rect(c, size, 30.0, rgb(140, 196, 240), rgb(222, 240, 250));
    soft(
        s,
        at(-half.x * 0.7, half.y * 0.6),
        Vec2::splat(150.0),
        Color::srgba(1.0, 0.98, 0.85, 0.8),
    );
    s.rounded_rect(
        at(0.0, -half.y * 0.55),
        Vec2::new(size.x, size.y * 0.45),
        26.0,
        rgb(130, 190, 96),
        rgb(92, 150, 66),
    );
    for i in 0..14 {
        let x = -half.x + 20.0 + i as f32 * (size.x - 40.0) / 13.0;
        let y = -half.y + 20.0 + ((i * 7) % 5) as f32 * 9.0;
        s.circle(
            at(x, y),
            4.0,
            if i % 3 == 0 {
                rgb(255, 255, 255)
            } else {
                rgb(255, 214, 90)
            },
        );
    }
    // A soft head of fur: a lit form with a fuzzy rim.
    let fur = |s: &mut Shape, p: Vec2, r: Vec2, col: Color| {
        soft(s, p, r * 1.12, col.with_alpha(0.55));
        let light = p + Vec2::new(-0.35 * r.x, 0.4 * r.y);
        s.ellipse_with(p, r, |q| {
            shade(
                col,
                1.12 - 0.45 * ((q - light) / (r * 1.9)).length().min(1.0),
            )
        });
    };
    let eye = |s: &mut Shape, p: Vec2, w: f32, iris: Color| {
        s.ellipse(p, Vec2::new(w * 0.62, w * 0.46), rgb(30, 20, 14));
        s.ellipse(p, Vec2::new(w * 0.46, w * 0.4), iris);
        s.ellipse(
            p + Vec2::new(0.0, -w * 0.02),
            Vec2::new(w * 0.2, w * 0.2),
            rgb(10, 8, 6),
        );
        s.circle(
            p + Vec2::new(-w * 0.15, w * 0.14),
            w * 0.09,
            Color::srgba(1.0, 1.0, 1.0, 0.9),
        );
    };
    // The puppy: golden, ears hanging beside its face, a big dark nose.
    let pc = at(-92.0, -6.0);
    let gold = rgb(210, 154, 86);
    fur(
        s,
        pc + Vec2::new(0.0, -86.0),
        Vec2::new(84.0, 60.0),
        shade(gold, 0.95),
    );
    fur(s, pc, Vec2::new(76.0, 66.0), gold);
    for side in [-1.0, 1.0] {
        let e = pc + Vec2::new(side * 66.0, 4.0);
        s.ellipse_with(
            e + Vec2::new(side * 6.0, -30.0),
            Vec2::new(26.0, 50.0),
            |q| {
                shade(
                    rgb(176, 114, 54),
                    1.05 - 0.3 * ((q.y - e.y + 30.0) / 50.0).abs(),
                )
            },
        );
        eye(s, pc + Vec2::new(side * 28.0, 12.0), 22.0, rgb(92, 54, 26));
    }
    fur(
        s,
        pc + Vec2::new(0.0, -28.0),
        Vec2::new(36.0, 28.0),
        rgb(236, 206, 156),
    );
    s.ellipse_with(pc + Vec2::new(0.0, -16.0), Vec2::new(17.0, 12.0), |q| {
        shade(
            rgb(44, 34, 32),
            0.8 + 0.5 * ((q.y - pc.y + 16.0) / 12.0 * 0.5 + 0.5),
        )
    });
    s.ellipse(
        pc + Vec2::new(-5.0, -11.0),
        Vec2::new(5.0, 3.0),
        Color::srgba(1.0, 1.0, 1.0, 0.6),
    );
    s.line(
        pc + Vec2::new(0.0, -28.0),
        pc + Vec2::new(0.0, -40.0),
        2.0,
        rgb(60, 36, 20),
    );
    for side in [-1.0, 1.0] {
        s.line(
            pc + Vec2::new(0.0, -40.0),
            pc + Vec2::new(side * 14.0, -44.0),
            2.0,
            rgb(60, 36, 20),
        );
    }
    // The kitten: brown tabby, big upright ears, green-gold eyes.
    let kc = at(104.0, 6.0);
    let tabby = rgb(150, 122, 92);
    fur(s, kc + Vec2::new(0.0, -90.0), Vec2::new(60.0, 56.0), tabby);
    for side in [-1.0, 1.0] {
        let base = kc + Vec2::new(side * 34.0, 36.0);
        s.poly(
            &[
                base + Vec2::new(-side * 22.0, -6.0),
                base + Vec2::new(side * 22.0, -10.0),
                base + Vec2::new(side * 8.0, 50.0),
            ],
            shade(tabby, 0.9),
        );
        s.poly(
            &[
                base + Vec2::new(-side * 12.0, -2.0),
                base + Vec2::new(side * 14.0, -4.0),
                base + Vec2::new(side * 6.0, 38.0),
            ],
            rgb(220, 160, 150),
        );
    }
    fur(s, kc, Vec2::new(58.0, 50.0), tabby);
    for k in [-10.0, 0.0, 10.0] {
        s.line(
            kc + Vec2::new(k, 46.0),
            kc + Vec2::new(k * 0.8, 30.0),
            3.0,
            Color::srgba(0.2, 0.14, 0.1, 0.6),
        );
    }
    for side in [-1.0, 1.0] {
        eye(s, kc + Vec2::new(side * 22.0, 8.0), 20.0, rgb(150, 160, 66));
        s.line(
            kc + Vec2::new(side * 36.0, 6.0),
            kc + Vec2::new(side * 54.0, 2.0),
            2.5,
            Color::srgba(0.2, 0.14, 0.1, 0.6),
        );
    }
    fur(
        s,
        kc + Vec2::new(0.0, -20.0),
        Vec2::new(24.0, 16.0),
        rgb(206, 186, 156),
    );
    s.poly(
        &[
            kc + Vec2::new(-7.0, -10.0),
            kc + Vec2::new(7.0, -10.0),
            kc + Vec2::new(0.0, -17.0),
        ],
        rgb(200, 120, 116),
    );
    for side in [-1.0, 1.0] {
        for k in 0..3 {
            let y = -18.0 - k as f32 * 4.0;
            s.line(
                kc + Vec2::new(side * 14.0, y),
                kc + Vec2::new(side * 64.0, y + 6.0 - k as f32 * 6.0),
                1.2,
                Color::srgba(1.0, 1.0, 1.0, 0.75),
            );
        }
    }
    // A heart between them.
    let h = at(8.0, 78.0);
    s.circle(h + Vec2::new(-9.0, 4.0), 11.0, rgb(240, 90, 110));
    s.circle(h + Vec2::new(9.0, 4.0), 11.0, rgb(240, 90, 110));
    s.poly(
        &[
            h + Vec2::new(-19.0, 1.0),
            h + Vec2::new(19.0, 1.0),
            h + Vec2::new(0.0, -20.0),
        ],
        rgb(240, 90, 110),
    );
    s.circle(
        h + Vec2::new(-12.0, 8.0),
        3.0,
        Color::srgba(1.0, 1.0, 1.0, 0.7),
    );
}

fn play_place_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    s.rounded_rect(
        c,
        size,
        30.0,
        Color::srgb(0.36, 0.66, 0.98),
        Color::srgb(0.8, 0.92, 1.0),
    );
    s.glow(
        c + Vec2::new(half.x * 0.6, half.y * 0.55),
        Vec2::splat(110.0),
        Color::srgba(1.0, 0.97, 0.75, 0.85),
        Color::srgba(1.0, 0.95, 0.7, 0.0),
    );
    s.circle(
        c + Vec2::new(half.x * 0.6, half.y * 0.55),
        30.0,
        Color::srgb(1.0, 0.96, 0.7),
    );
    for (x, y, r) in [
        (-170.0, 70.0, 26.0),
        (-130.0, 82.0, 32.0),
        (-90.0, 70.0, 24.0),
    ] {
        s.circle(c + Vec2::new(x, y), r, Color::srgba(1.0, 1.0, 1.0, 0.85));
    }
    s.ellipse(
        c + Vec2::new(-150.0, -half.y + 10.0),
        Vec2::new(220.0, 60.0),
        Color::srgb(0.42, 0.78, 0.4),
    );
    s.ellipse(
        c + Vec2::new(160.0, -half.y + 4.0),
        Vec2::new(240.0, 50.0),
        Color::srgb(0.36, 0.72, 0.36),
    );
    // The bunch: strings to one hand-hold point, then the balloons.
    let knot = c + Vec2::new(0.0, -half.y + 40.0);
    let bunch = [
        (-80.0, 70.0, (1.0, 0.36, 0.42)),
        (0.0, 105.0, (1.0, 0.8, 0.22)),
        (80.0, 65.0, (0.25, 0.8, 0.86)),
        (-35.0, 10.0, (0.66, 0.46, 1.0)),
        (45.0, 15.0, (1.0, 0.5, 0.78)),
    ];
    for (x, y, _) in bunch {
        s.line(
            knot,
            c + Vec2::new(x, y - 50.0),
            2.0,
            Color::srgba(1.0, 1.0, 1.0, 0.8),
        );
    }
    for (x, y, (r, g, b)) in bunch {
        let col = Color::srgb(r, g, b);
        let p = c + Vec2::new(x, y);
        s.ellipse(p, Vec2::new(40.0, 46.0), shade(col, 0.6));
        s.ball(p, 37.0, mix(col, Color::WHITE, 0.25), shade(col, 0.75));
        s.ellipse(
            p + Vec2::new(-12.0, 16.0),
            Vec2::new(6.0, 11.0),
            Color::srgba(1.0, 1.0, 1.0, 0.55),
        );
    }
}

/// A hold on a side card, a click on one, or the Left/Right keys turn the
/// carousel. (A hold on the middle card plays it: launcher.rs.)
fn browse(
    keys: Res<ButtonInput<KeyCode>>,
    mut pressed: EventReader<ButtonPressed>,
    cards: Query<&HomeCard>,
    tabs: Query<&ShelfTab>,
    carousel: Option<ResMut<Carousel>>,
) {
    let Some(mut carousel) = carousel else {
        return;
    };
    // Under the start-up screen nothing moves.
    if crate::intro::running() {
        pressed.clear();
        return;
    }
    for p in pressed.read() {
        if let Ok(card) = cards.get(p.0) {
            let d = carousel.offset(card.index);
            if !card.centered && d.abs() >= 0.5 {
                // The second card out turns two steps.
                carousel.step(d.round().clamp(-2.0, 2.0) as i32);
            }
        }
        // A shelf tab: that shelf's first game (unless one of its games
        // is already in the middle: a hand resting on the lit tab never
        // fights the browsing).
        if let Ok(tab) = tabs.get(p.0) {
            if carousel.shelves.get(carousel.middle()) != Some(&tab.0) {
                carousel.go_to_shelf(tab.0);
            }
        }
    }
    // (Not under the close panel.)
    if crate::leave::open() {
        return;
    }
    if keys.just_pressed(KeyCode::ArrowRight) {
        carousel.step(1);
    }
    if keys.just_pressed(KeyCode::ArrowLeft) {
        carousel.step(-1);
    }
    // Down / Up: the next / previous shelf. (The number keys are the
    // simulator's bots.)
    let by =
        keys.just_pressed(KeyCode::ArrowDown) as i32 - keys.just_pressed(KeyCode::ArrowUp) as i32;
    if by != 0 {
        let used: Vec<Shelf> = Shelf::ALL
            .into_iter()
            .filter(|s| carousel.shelves.contains(s))
            .collect();
        if let Some(now) = carousel
            .shelves
            .get(carousel.middle())
            .and_then(|s| used.iter().position(|u| u == s))
        {
            let next = used[(now as i32 + by).rem_euclid(used.len() as i32) as usize];
            carousel.go_to_shelf(next);
        }
    }
}

#[allow(clippy::type_complexity)]
fn animate_cards(
    mut commands: Commands,
    time: Res<Time>,
    carousel: Option<ResMut<Carousel>>,
    mut cards: Query<(
        Entity,
        &mut HoverButton,
        &mut HomeCard,
        &mut Transform,
        &mut Visibility,
        &Children,
    )>,
    mut rings: Query<&mut Visibility, (With<CardRing>, Without<HomeCard>)>,
    mut veils: Query<&mut Visibility, (With<CardDim>, Without<HomeCard>, Without<CardRing>)>,
    mut subs: Query<
        &mut Visibility,
        (
            With<CardSub>,
            Without<HomeCard>,
            Without<CardRing>,
            Without<CardDim>,
            Without<TabLit>,
        ),
    >,
    mut bars: Query<(&CardBar, &mut Transform), Without<HomeCard>>,
    mut tab_lit: Query<
        (&TabLit, &mut Visibility),
        (Without<HomeCard>, Without<CardRing>, Without<CardDim>),
    >,
    tabs: Query<(&HoverButton, &Children), (With<ShelfTab>, Without<HomeCard>)>,
    mut tab_bars: Query<(&TabBar, &mut Transform), (Without<HomeCard>, Without<CardBar>)>,
) {
    let Some(mut carousel) = carousel else {
        return;
    };
    let t = time.elapsed_secs();
    let dt = time.delta_secs();
    // Ease towards the wanted card (quick, with no overshoot).
    let target = carousel.target as f32;
    carousel.pos += (target - carousel.pos) * (1.0 - (-dt * 9.0).exp());
    if (target - carousel.pos).abs() < 1e-3 {
        carousel.pos = target;
    }
    let middle = carousel.target.rem_euclid(carousel.count as i32) as usize;

    for (entity, mut button, mut card, mut transform, mut vis, children) in &mut cards {
        let d = carousel.offset(card.index);
        let a = d.abs();
        let near = a.min(1.0);
        let centered = a < 0.5;
        if centered != card.centered {
            card.centered = centered;
            if centered {
                commands.entity(entity).insert(Centered);
            } else {
                commands.entity(entity).remove::<Centered>();
            }
        }
        // Middle: big, floating gently, lifting under a hand. Sides: small,
        // low and dimmed; further cards out of sight.
        // The second card out each side smaller still, further out (with
        // five games or more).
        let far = (a - 1.0).clamp(0.0, 1.0);
        let scale =
            MIDDLE_SCALE + (SIDE_SCALE - MIDDLE_SCALE) * near + (FAR_SCALE - SIDE_SCALE) * far
                - 0.2 * (a - 2.0).max(0.0);
        let x = d.signum() * (SIDE_X * near + FAR_STEP * far + 200.0 * (a - 2.0).max(0.0));
        let want = if button.hovered && centered { 1.0 } else { 0.0 };
        card.lift += (want - card.lift) * (1.0 - (-dt * 10.0).exp());
        let float = (t * 1.3 + card.phase).sin() * 6.0 * (1.0 - near);
        transform.translation = Vec3::new(
            x,
            CARD_Y - 40.0 * near - 30.0 * far + float + card.lift * 18.0,
            z::HUD - 5.0 - 2.0 * a,
        );
        transform.scale = Vec3::splat(scale * (1.0 + card.lift * 0.04));
        // Out past the shown cards it is hidden (with three games, that's
        // where a card wraps round from one side to the other).
        let shown = a < if carousel.count >= 5 { 2.3 } else { 1.2 };
        vis.set_if_neq(if shown {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        // The hand's hot area follows the card's size (none while hidden).
        let hot = if shown {
            Vec2::new(CARD_SIZE.x, HOT_HEIGHT) * scale
        } else {
            Vec2::ZERO
        };
        if button.size != hot {
            button.size = hot;
        }
        let hold = if centered { PLAY_HOLD } else { BROWSE_HOLD };
        if button.hold_secs != hold {
            button.hold_secs = hold;
        }
        for &child in children {
            if let Ok(mut v) = rings.get_mut(child) {
                v.set_if_neq(if centered {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                });
            }
            if let Ok(mut v) = subs.get_mut(child) {
                v.set_if_neq(if a < 0.5 {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                });
            }
            if let Ok(mut v) = veils.get_mut(child) {
                v.set_if_neq(if centered {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                });
            }
            if let Ok((bar, mut tf)) = bars.get_mut(child) {
                tf.scale.x = bar.width * button.progress;
            }
        }
    }
    // The middle game's shelf tab is lit; a tab's bar fills as it's held.
    let shelf = carousel.shelves.get(middle).copied();
    for (lit, mut v) in &mut tab_lit {
        v.set_if_neq(if Some(lit.0) == shelf {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    for (tab, children) in &tabs {
        for &child in children {
            if let Ok((bar, mut tf)) = tab_bars.get_mut(child) {
                let w = bar.width * tab.progress;
                if (tf.scale.x - w).abs() > 0.5 {
                    tf.scale.x = w;
                }
            }
        }
    }
    // The middle game, once settled, is spoken (for children who can't
    // read yet: tts.rs; the desktop logs it).
    let settled = (target - carousel.pos).abs() < 0.02;
    carousel.still_for = if settled {
        carousel.still_for + dt
    } else {
        0.0
    };
    if carousel.still_for >= SPEAK_AFTER
        && carousel.spoken != Some(middle)
        && !crate::intro::running()
    {
        carousel.spoken = Some(middle);
        if let Some((_, _, card, ..)) = cards.iter().find(|c| c.2.index == middle) {
            announce(&mut commands, &card.title);
        }
    }
}

/// Says a game's name (the hook for the hovered or middle game).
fn announce(commands: &mut Commands, title: &str) {
    // (After an engine prompt being spoken, rather than over it.)
    crate::tts::say(commands, None, title, 0, crate::tts::AFTER_PROMPT);
}

fn drift(time: Res<Time>, mut items: Query<(&Drift, &mut Transform)>) {
    let t = time.elapsed_secs() * 0.15;
    for (d, mut tf) in &mut items {
        tf.translation = d.base
            + Vec3::new(
                (t + d.phase).sin() * d.amplitude.x,
                (t * 1.3 + d.phase).cos() * d.amplitude.y,
                0.0,
            );
    }
}

/// The line under the carousel: who's choosing, or how to take control
/// (control.rs: one person at a time works the menus).
fn update_status(
    players: Res<Players>,
    host: Res<Host>,
    mut label: Query<&mut Text2d, Or<(With<StatusLabel>, With<StatusOutline>)>>,
) {
    let text = if players.count() == 0 {
        "Step into view"
    } else if host.contention {
        "One hand at a time"
    } else if host.slot.is_some() {
        "Point at a game and hold to choose"
    } else {
        "Raise one hand to take control"
    };
    for mut l in &mut label {
        if l.0 != text {
            l.0 = text.into();
        }
    }
}

/// The line under the status: a gentle tip when the camera sees mostly
/// ceiling or bright lights over the people (pose/aim.rs: everyone low in
/// the picture for a few seconds), how to stand otherwise.
fn update_aim(
    time: Res<Time>,
    players: Res<Players>,
    field: Res<PlayField>,
    mut hint: Local<AimHint>,
    mut label: Query<&mut Text2d, Or<(With<AimLabel>, With<AimOutline>)>>,
    mut commands: Commands,
    mut stand_back_said: Local<bool>,
) {
    let highest = players
        .iter()
        .filter_map(|(_, p)| {
            let (l, r) = (
                p.faint(landmark::LEFT_SHOULDER)?,
                p.faint(landmark::RIGHT_SHOULDER)?,
            );
            Some(field.to_normalized((l + r) * 0.5).y)
        })
        .reduce(f32::min);
    let was = hint.showing;
    let text = if hint.step(highest, aim::take_light(), time.delta_secs()) {
        TIP_DOWN
    } else {
        STAND_BACK
    };
    if hint.showing != was {
        info!(
            "home: camera aim tip {}",
            if hint.showing { "shown" } else { "hidden" }
        );
        if hint.showing {
            crate::tts::prompt_every(&mut commands, crate::tts::lines::TIP_DOWN, 60.0);
        }
    }
    // How to stand, spoken once a session, when someone first steps into
    // view (tts.rs).
    if !*stand_back_said && !hint.showing && players.count() > 0 && !crate::intro::running() {
        *stand_back_said = true;
        crate::tts::prompt(&mut commands, crate::tts::lines::STAND_BACK);
    }
    for mut l in &mut label {
        if l.0 != text {
            l.0 = text.into();
        }
    }
}

/// A paint splat: a blob with flung droplets, two drips and a wet shine.
fn splat(s: &mut Shape, p: Vec2, r: f32, col: Color) {
    for k in 0..9 {
        let dir = Vec2::from_angle(0.3 + k as f32 * 0.7);
        let reach = r * (1.15 + 0.12 * ((k * 37) % 5) as f32);
        s.capsule(p, p + dir * reach * 0.8, r * 0.32, col);
        s.circle(
            p + dir * reach,
            r * (0.12 + 0.03 * ((k * 13) % 3) as f32),
            col,
        );
    }
    s.circle(p, r, col);
    for (x, len) in [(-0.35, 1.5), (0.3, 1.25)] {
        let top = p + Vec2::new(x * r, -r * 0.6);
        let end = p + Vec2::new(x * r, -r * len);
        s.capsule(top, end, r * 0.18, col);
        s.circle(end, r * 0.13, col);
    }
    s.circle(
        p + Vec2::new(-r * 0.32, r * 0.3),
        r * 0.22,
        mix(col, Color::WHITE, 0.45).with_alpha(0.6),
    );
}

/// Splat Squad: a grey town hall in sunshine, red and blue paint bursting
/// across it, and a paint balloon on its way.
fn splat_squad_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(132, 192, 242), rgb(214, 234, 248));
    soft(
        s,
        at(-200.0, 80.0),
        Vec2::new(70.0, 44.0),
        Color::srgba(1.0, 0.97, 0.85, 0.8),
    );
    for (x, y, w) in [(150.0, 96.0, 70.0), (205.0, 84.0, 48.0)] {
        s.ellipse(
            at(x, y),
            Vec2::new(w, w * 0.32),
            Color::srgba(1.0, 1.0, 1.0, 0.85),
        );
    }
    // The plaza.
    s.rounded_rect(
        at(0.0, -half.y + 26.0),
        Vec2::new(size.x, 52.0),
        26.0,
        rgb(176, 176, 180),
        rgb(138, 138, 144),
    );
    for k in 0..8 {
        let x = -half.x + 40.0 + k as f32 * (size.x - 80.0) / 7.0;
        s.line(
            at(x, -half.y + 50.0),
            at(x * 1.25, -half.y + 4.0),
            2.0,
            rgb(150, 150, 155),
        );
    }
    let base = -half.y + 50.0;
    let grey = |k: f32| shade(rgb(196, 196, 200), k);
    // Grey houses either side.
    for side in [-1.0f32, 1.0] {
        let x = side * 212.0;
        s.quad(
            [
                at(x - 46.0, base + 92.0),
                at(x + 46.0, base + 92.0),
                at(x + 46.0, base),
                at(x - 46.0, base),
            ],
            [grey(0.92), grey(0.92), grey(0.75), grey(0.75)],
        );
        s.poly(
            &[
                at(x - 54.0, base + 92.0),
                at(x + 54.0, base + 92.0),
                at(x, base + 132.0),
            ],
            grey(0.62),
        );
        for (wx, wy) in [(-22.0, 60.0), (22.0, 60.0), (-22.0, 22.0)] {
            s.rounded_rect(
                at(x + wx, base + wy),
                Vec2::new(20.0, 24.0),
                3.0,
                grey(0.55),
                grey(0.45),
            );
        }
        s.rounded_rect(
            at(x + 22.0, base + 20.0),
            Vec2::new(20.0, 40.0),
            4.0,
            grey(0.5),
            grey(0.4),
        );
    }
    // The town hall: steps, columns, a pediment and a clock.
    s.quad(
        [
            at(-150.0, base + 116.0),
            at(150.0, base + 116.0),
            at(150.0, base),
            at(-150.0, base),
        ],
        [grey(1.0), grey(1.0), grey(0.8), grey(0.8)],
    );
    s.poly(
        &[
            at(-166.0, base + 114.0),
            at(166.0, base + 114.0),
            at(0.0, base + 168.0),
        ],
        grey(0.86),
    );
    s.poly(
        &[
            at(-140.0, base + 120.0),
            at(140.0, base + 120.0),
            at(0.0, base + 158.0),
        ],
        grey(0.72),
    );
    s.circle(at(0.0, base + 136.0), 13.0, grey(1.05));
    s.line(at(0.0, base + 136.0), at(0.0, base + 145.0), 2.5, grey(0.4));
    s.line(at(0.0, base + 136.0), at(7.0, base + 136.0), 2.5, grey(0.4));
    for i in 0..6 {
        let x = -125.0 + i as f32 * 50.0;
        rod(s, at(x, base + 8.0), at(x, base + 110.0), 16.0, |side| {
            cyl(grey(1.0), side)
        });
    }
    s.rounded_rect(
        at(0.0, base + 30.0),
        Vec2::new(40.0, 58.0),
        18.0,
        grey(0.45),
        grey(0.35),
    );
    for k in 0..3 {
        let w = 320.0 - k as f32 * 14.0;
        s.rounded_rect(
            at(0.0, base - 4.0 + k as f32 * 5.0),
            Vec2::new(w, 6.0),
            2.0,
            grey(0.95),
            grey(0.7),
        );
    }
    // Paint, bright against the grey: the squad's red and blue, and a
    // splash of yellow on a house.
    splat(s, at(-70.0, base + 66.0), 34.0, rgb(234, 60, 70));
    splat(s, at(78.0, base + 94.0), 28.0, rgb(52, 124, 236));
    splat(s, at(212.0, base + 52.0), 20.0, rgb(250, 200, 40));
    splat(s, at(-205.0, base + 70.0), 16.0, rgb(70, 196, 110));
    // A blue balloon arcing in from the bottom right.
    for k in 0..6 {
        let t = k as f32 / 6.0;
        let p = at(250.0 - 70.0 * t, -60.0 + 110.0 * t - 40.0 * t * t);
        s.circle(
            p,
            2.5 + 2.0 * t,
            Color::srgba(1.0, 1.0, 1.0, 0.35 + 0.5 * t),
        );
    }
    let b = at(168.0, 22.0);
    s.ball(b, 17.0, rgb(140, 190, 255), rgb(30, 90, 200));
    s.poly(
        &[
            b + Vec2::new(10.0, -12.0),
            b + Vec2::new(18.0, -18.0),
            b + Vec2::new(12.0, -20.0),
        ],
        rgb(30, 90, 200),
    );
}

/// A musical note: a head, a stem and a flag.
fn note(s: &mut Shape, p: Vec2, h: f32, col: Color) {
    s.ellipse(p, Vec2::new(h * 0.24, h * 0.17), col);
    let top = p + Vec2::new(h * 0.21, h * 0.85);
    s.line(p + Vec2::new(h * 0.21, 0.0), top, h * 0.08, col);
    s.poly(
        &[
            top,
            top + Vec2::new(h * 0.3, -h * 0.25),
            top + Vec2::new(h * 0.26, -h * 0.38),
            top + Vec2::new(0.0, -h * 0.2),
        ],
        col,
    );
}

/// Beat Dojo: sound pads round a dark stage, one lit and ringing, the rest
/// resting in muted slate; a keyboard and a pulse of light underneath.
fn beat_dojo_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(16, 40, 46), rgb(4, 12, 16));
    let lime = rgb(170, 255, 90);
    let cyan = rgb(70, 230, 240);
    // An equaliser behind, low and soft.
    let floor = -half.y + 54.0;
    for i in 0..20 {
        let x = -half.x + 32.0 + i as f32 * (size.x - 64.0) / 19.0;
        let h = 24.0 + ((i * 53 + 11) % 9) as f32 * 13.0;
        s.quad(
            [
                at(x - 7.0, floor + h),
                at(x + 7.0, floor + h),
                at(x + 7.0, floor),
                at(x - 7.0, floor),
            ],
            [
                cyan.with_alpha(0.22),
                cyan.with_alpha(0.22),
                cyan.with_alpha(0.05),
                cyan.with_alpha(0.05),
            ],
        );
    }
    s.line(
        at(-half.x + 20.0, floor),
        at(half.x - 20.0, floor),
        3.0,
        cyan.with_alpha(0.5),
    );
    // The pads in an arc; the top one is struck.
    let pads = [
        (-190.0, -14.0),
        (-102.0, 36.0),
        (0.0, 56.0),
        (102.0, 36.0),
        (190.0, -14.0),
    ];
    let lit = 2;
    let sc = at(pads[lit].0, pads[lit].1);
    // Electric arcs from the struck pad.
    for (k, (x, y)) in pads.iter().enumerate() {
        if k == lit {
            continue;
        }
        let to = at(*x, *y);
        let mut prev = sc;
        for j in 1..=6 {
            let t = j as f32 / 6.0;
            let wob = if j == 6 {
                0.0
            } else if j % 2 == 0 {
                7.0
            } else {
                -7.0
            };
            let p = sc.lerp(to, t) + (to - sc).normalize_or_zero().perp() * wob;
            s.line(prev, p, 2.0, lime.with_alpha(0.35));
            prev = p;
        }
    }
    soft(s, sc, Vec2::splat(70.0), cyan.with_alpha(0.45));
    // Rings spreading from the strike.
    for (r, a) in [(50.0, 0.4), (60.0, 0.2)] {
        let pts = ellipse_points(sc, Vec2::splat(r), 40);
        for (i, p) in pts.iter().enumerate() {
            s.line(*p, pts[(i + 1) % pts.len()], 3.0, cyan.with_alpha(a));
        }
    }
    for (k, (x, y)) in pads.iter().enumerate() {
        let p = at(*x, *y);
        let r = if k == lit { 40.0 } else { 33.0 };
        let (rim, inner, outer, mark) = if k == lit {
            (
                Color::WHITE,
                rgb(150, 250, 255),
                rgb(20, 160, 190),
                Color::WHITE,
            )
        } else {
            (
                rgb(80, 96, 104),
                rgb(56, 70, 78),
                rgb(34, 44, 50),
                rgb(120, 136, 144),
            )
        };
        s.circle(p, r + 4.0, rim);
        radial(s, p, Vec2::splat(r), inner, outer);
        match k % 3 {
            // A drum seen from the side, sticks crossed above it.
            0 => {
                s.quad(
                    [
                        p + Vec2::new(-14.0, 4.0),
                        p + Vec2::new(14.0, 4.0),
                        p + Vec2::new(14.0, -14.0),
                        p + Vec2::new(-14.0, -14.0),
                    ],
                    [mark; 4],
                );
                s.ellipse(
                    p + Vec2::new(0.0, 4.0),
                    Vec2::new(14.0, 5.0),
                    mix(mark, Color::WHITE, 0.4),
                );
                s.line(
                    p + Vec2::new(-14.0, 20.0),
                    p + Vec2::new(6.0, 8.0),
                    3.0,
                    mark,
                );
                s.line(
                    p + Vec2::new(14.0, 20.0),
                    p + Vec2::new(-6.0, 8.0),
                    3.0,
                    mark,
                );
            }
            1 => note(s, p + Vec2::new(-6.0, -12.0), r * 0.75, mark),
            _ => {
                note(s, p + Vec2::new(-14.0, -12.0), r * 0.62, mark);
                note(s, p + Vec2::new(8.0, -6.0), r * 0.62, mark);
            }
        }
    }
    // A keyboard along the bottom, one key lit.
    let (kx0, kx1, ky) = (-half.x + 26.0, half.x - 26.0, -half.y + 26.0);
    let keys = 21;
    let kw = (kx1 - kx0) / keys as f32;
    for i in 0..keys {
        let x = kx0 + (i as f32 + 0.5) * kw;
        let col = if i == 10 { cyan } else { rgb(214, 222, 226) };
        s.rounded_rect(
            at(x, ky),
            Vec2::new(kw - 3.0, 34.0),
            3.0,
            col,
            shade(col, 0.8),
        );
    }
    for i in 0..keys - 1 {
        if matches!(i % 7, 2 | 6) {
            continue;
        }
        let x = kx0 + (i as f32 + 1.0) * kw;
        s.rounded_rect(
            at(x, ky + 7.0),
            Vec2::new(kw * 0.55, 20.0),
            2.0,
            rgb(40, 46, 52),
            rgb(14, 16, 20),
        );
    }
}

/// A floating island: a rock tapering below a grassy top, a tree or two.
fn island(s: &mut Shape, p: Vec2, w: f32) {
    s.poly_any(
        &[
            p + Vec2::new(-w, 0.0),
            p + Vec2::new(w, 0.0),
            p + Vec2::new(w * 0.45, -w * 0.55),
            p + Vec2::new(w * 0.05, -w * 1.15),
            p + Vec2::new(-w * 0.5, -w * 0.5),
        ],
        rgb(60, 62, 96),
    );
    s.poly(
        &[
            p + Vec2::new(-w, 0.0),
            p + Vec2::new(-w * 0.1, 0.0),
            p + Vec2::new(w * 0.05, -w * 1.15),
            p + Vec2::new(-w * 0.5, -w * 0.5),
        ],
        rgb(80, 84, 126),
    );
    s.ellipse(
        p + Vec2::new(0.0, w * 0.04),
        Vec2::new(w * 1.02, w * 0.16),
        rgb(70, 150, 120),
    );
    for (x, r) in [(-0.45, 0.2), (0.35, 0.16)] {
        let t = p + Vec2::new(x * w, w * 0.12);
        s.line(t, t + Vec2::new(0.0, r * w), 3.0, rgb(50, 40, 50));
        s.circle(
            t + Vec2::new(0.0, r * w * 1.3),
            r * w * 0.8,
            rgb(50, 120, 110),
        );
    }
}

/// Skybound: a winged flyer seen from behind over a moonlit sea of cloud,
/// floating islands, a glowing ring arch, ribbons streaming behind.
fn skybound_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(14, 22, 66), rgb(40, 52, 120));
    // Aurora and stars.
    for (x, y, w, col) in [
        (-110.0, 92.0, 140.0, Color::srgba(0.3, 1.0, 0.7, 0.22)),
        (60.0, 104.0, 150.0, Color::srgba(0.4, 0.8, 1.0, 0.18)),
    ] {
        soft(s, at(x, y), Vec2::new(w, 26.0), col);
    }
    let mut seed = 11u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    for _ in 0..45 {
        let p = at((rnd() - 0.5) * (size.x - 50.0), rnd() * (half.y - 20.0));
        s.circle(
            p,
            1.0 + rnd() * 1.6,
            Color::srgba(1.0, 1.0, 1.0, 0.4 + rnd() * 0.5),
        );
    }
    // The moon.
    let m = at(196.0, 70.0);
    soft(s, m, Vec2::splat(52.0), Color::srgba(0.85, 0.9, 1.0, 0.35));
    s.circle(m, 28.0, rgb(240, 242, 226));
    s.circle(m + Vec2::new(-8.0, 6.0), 6.0, rgb(218, 220, 204));
    s.circle(m + Vec2::new(9.0, -8.0), 4.0, rgb(218, 220, 204));
    // Islands, far to near.
    island(s, at(-40.0, 12.0), 30.0);
    island(s, at(130.0, -8.0), 40.0);
    island(s, at(-205.0, 18.0), 46.0);
    // A ring arch to fly through.
    let ring = at(-110.0, 40.0);
    soft(
        s,
        ring,
        Vec2::new(46.0, 60.0),
        Color::srgba(1.0, 0.8, 0.4, 0.3),
    );
    let pts = ellipse_points(ring, Vec2::new(32.0, 44.0), 40);
    for (i, p) in pts.iter().enumerate() {
        let q = pts[(i + 1) % pts.len()];
        s.line(*p, q, 10.0, Color::srgba(1.0, 0.8, 0.4, 0.3));
        s.line(*p, q, 5.0, rgb(255, 214, 120));
    }
    // The cloud sea.
    for k in 0..9 {
        let x = -half.x + 60.0 + k as f32 * (size.x - 120.0) / 8.0;
        let y = -half.y + 32.0 + ((k * 7) % 3) as f32 * 8.0;
        s.ellipse(
            at(x, y),
            Vec2::new(54.0, 26.0),
            Color::srgba(0.82, 0.86, 1.0, 0.85),
        );
        s.ellipse(
            at(x + 10.0, y + 10.0),
            Vec2::new(30.0, 16.0),
            Color::srgba(0.95, 0.96, 1.0, 0.9),
        );
    }
    // The flyer from behind: body, head, wide glowing wings, ribbons.
    let f = at(40.0, -30.0);
    soft(
        s,
        f + Vec2::new(0.0, 14.0),
        Vec2::new(170.0, 60.0),
        Color::srgba(0.5, 0.9, 1.0, 0.3),
    );
    for side in [-1.0f32, 1.0] {
        let tip = f + Vec2::new(side * 150.0, 38.0);
        let mut prev = tip;
        for j in 1..=8 {
            let t = j as f32 / 8.0;
            let p =
                tip + Vec2::new(side * 30.0 * t, -70.0 * t) + Vec2::new(0.0, (t * 9.0).sin() * 6.0);
            s.line(
                prev,
                p,
                4.0 * (1.0 - t * 0.6),
                if side < 0.0 {
                    rgb(255, 120, 150)
                } else {
                    rgb(120, 220, 255)
                }
                .with_alpha(0.8 - 0.6 * t),
            );
            prev = p;
        }
        let wing = [
            f + Vec2::new(side * 10.0, 26.0),
            tip,
            f + Vec2::new(side * 128.0, 18.0),
            f + Vec2::new(side * 70.0, 6.0),
            f + Vec2::new(side * 12.0, 8.0),
        ];
        s.outline(&wing, 3.0, rgb(150, 230, 255));
        s.poly_with(&wing, |q| {
            mix(
                rgb(250, 252, 255),
                rgb(150, 190, 240),
                ((q - f).x.abs() / 150.0).min(1.0),
            )
        });
        for k in 1..4 {
            let a = f + Vec2::new(side * 14.0, 20.0);
            let b = f + Vec2::new(side * (40.0 + k as f32 * 28.0), 10.0 + k as f32 * 6.0);
            s.line(a, b, 1.5, rgb(170, 200, 240));
        }
    }
    s.capsule(
        f + Vec2::new(0.0, -26.0),
        f + Vec2::new(0.0, 22.0),
        22.0,
        rgb(40, 50, 100),
    );
    s.circle(f + Vec2::new(0.0, 36.0), 12.0, rgb(50, 36, 30));
}

/// Lost Temple: a stepped stone temple in a golden jungle clearing, its
/// doorway glowing with treasure, vines hanging in front.
fn lost_temple_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(255, 214, 140), rgb(150, 196, 130));
    soft(
        s,
        at(0.0, 50.0),
        Vec2::new(200.0, 70.0),
        Color::srgba(1.0, 0.95, 0.7, 0.6),
    );
    // The jungle behind: layered canopy.
    for (row, (y, col)) in [(-6.0, rgb(70, 130, 80)), (-30.0, rgb(46, 104, 62))]
        .into_iter()
        .enumerate()
    {
        for k in 0..10 {
            let x = -half.x + 10.0 + k as f32 * (size.x - 20.0) / 9.0 + row as f32 * 20.0;
            let r = 30.0 + ((k * 17 + row * 5) % 4) as f32 * 7.0;
            s.circle(at(x.clamp(-half.x + r, half.x - r), y + r * 0.2), r, col);
        }
    }
    // The temple: five tiers, a stair, a shrine on top.
    let stone = rgb(198, 170, 120);
    let mut y = -half.y + 34.0;
    for k in 0..5 {
        let w = 300.0 - k as f32 * 52.0;
        let h = 26.0;
        s.quad(
            [
                at(-w * 0.5, y + h),
                at(w * 0.5, y + h),
                at(w * 0.5, y),
                at(-w * 0.5, y),
            ],
            [
                shade(stone, 1.0),
                shade(stone, 1.0),
                shade(stone, 0.72),
                shade(stone, 0.72),
            ],
        );
        s.line(
            at(-w * 0.5, y + h),
            at(w * 0.5, y + h),
            3.0,
            shade(stone, 1.15),
        );
        for j in 0..(w / 36.0) as i32 {
            let x = -w * 0.5 + 18.0 + j as f32 * 36.0 + if k % 2 == 0 { 0.0 } else { 9.0 };
            s.line(at(x, y + 3.0), at(x, y + h - 3.0), 1.5, shade(stone, 0.65));
        }
        y += h;
    }
    let top = y;
    s.quad(
        [
            at(-26.0, top),
            at(26.0, top),
            at(46.0, -half.y + 34.0),
            at(-46.0, -half.y + 34.0),
        ],
        [shade(stone, 0.86); 4],
    );
    for k in 0..10 {
        let t = k as f32 / 10.0;
        let yy = -half.y + 34.0 + t * (top + half.y - 34.0);
        let w = 46.0 - 20.0 * t;
        s.line(at(-w, yy), at(w, yy), 2.0, shade(stone, 0.6));
    }
    s.quad(
        [
            at(-48.0, top + 40.0),
            at(48.0, top + 40.0),
            at(48.0, top),
            at(-48.0, top),
        ],
        [
            shade(stone, 1.0),
            shade(stone, 1.0),
            shade(stone, 0.78),
            shade(stone, 0.78),
        ],
    );
    s.poly(
        &[
            at(-58.0, top + 40.0),
            at(58.0, top + 40.0),
            at(36.0, top + 54.0),
            at(-36.0, top + 54.0),
        ],
        shade(stone, 0.85),
    );
    let door = at(0.0, top + 16.0);
    soft(
        s,
        door,
        Vec2::new(60.0, 40.0),
        Color::srgba(1.0, 0.8, 0.3, 0.7),
    );
    s.rounded_rect(
        door,
        Vec2::new(26.0, 32.0),
        12.0,
        rgb(255, 230, 140),
        rgb(230, 150, 40),
    );
    star(s, door + Vec2::new(0.0, -2.0), 9.0, Color::WHITE);
    // Vines hanging in front, and big leaves in the corners.
    for (x, len) in [
        (-236.0, 120.0),
        (-196.0, 70.0),
        (206.0, 100.0),
        (240.0, 140.0),
    ] {
        let a = at(x, half.y - 4.0);
        let b = a + Vec2::new(6.0, -len);
        s.line(a, b, 3.0, rgb(50, 110, 50));
        for j in 1..5 {
            let p = a.lerp(b, j as f32 / 5.0);
            let side = if j % 2 == 0 { 1.0 } else { -1.0 };
            s.ellipse(
                p + Vec2::new(side * 8.0, 0.0),
                Vec2::new(9.0, 5.0),
                rgb(70, 150, 70),
            );
        }
    }
    for side in [-1.0f32, 1.0] {
        for (dx, dy, r) in [(0.0, 0.0, 40.0), (40.0, -10.0, 30.0)] {
            let p = at(side * (half.x - 46.0 - dx), -half.y + 30.0 + dy);
            s.ellipse_with(p, Vec2::new(r, r * 0.55), |q| {
                shade(rgb(40, 110, 54), 1.1 - 0.4 * ((q - p).length() / r))
            });
        }
    }
}

/// Lily Hop (package `lily-pond`; the card normally shows its `card.jpg`):
/// a golden-hour pond, lily pads leading away, a red and a blue frog with
/// little crowns seen from behind, blooms in their colours.
fn lily_hop_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(150, 190, 235), rgb(250, 214, 150));
    soft(
        s,
        at(-140.0, 40.0),
        Vec2::new(170.0, 70.0),
        Color::srgba(1.0, 0.9, 0.6, 0.7),
    );
    // Trees along the far bank, the water below them.
    for k in 0..12 {
        let x = -half.x + 20.0 + k as f32 * (size.x - 40.0) / 11.0;
        let r = 26.0 + ((k * 7) % 4) as f32 * 6.0;
        s.circle(
            at(x, 30.0 + r * 0.3),
            r,
            if k % 2 == 0 {
                rgb(84, 128, 70)
            } else {
                rgb(66, 110, 60)
            },
        );
    }
    s.rounded_rect(
        at(0.0, -half.y * 0.45),
        Vec2::new(size.x, size.y * 0.62),
        30.0,
        rgb(150, 160, 120),
        rgb(60, 92, 86),
    );
    soft(
        s,
        at(-140.0, -10.0),
        Vec2::new(90.0, 18.0),
        Color::srgba(1.0, 0.95, 0.75, 0.7),
    );
    // Lily pads, far to near, each with its notch.
    let pads = [
        (-60.0, 0.0, 26.0),
        (60.0, -4.0, 24.0),
        (-170.0, -20.0, 30.0),
        (150.0, -24.0, 32.0),
        (0.0, -40.0, 40.0),
        (-110.0, -78.0, 58.0),
        (120.0, -80.0, 60.0),
        (-230.0, -70.0, 40.0),
        (240.0, -76.0, 42.0),
    ];
    for (x, y, r) in pads {
        let p = at(x, y);
        s.ellipse(
            p + Vec2::new(0.0, -3.0),
            Vec2::new(r, r * 0.36),
            rgb(92, 70, 40),
        );
        s.ellipse_with(p, Vec2::new(r, r * 0.34), |q| {
            mix(
                rgb(150, 200, 90),
                rgb(70, 140, 60),
                ((q - p).length() / r).min(1.0),
            )
        });
        s.poly(
            &[
                p,
                p + Vec2::new(r * 0.95, r * 0.12),
                p + Vec2::new(r * 0.95, -r * 0.05),
            ],
            rgb(90, 120, 100),
        );
    }
    // Blooms and buds.
    for (x, y, col) in [
        (-150.0, -64.0, rgb(255, 120, 150)),
        (160.0, -66.0, rgb(110, 170, 255)),
        (0.0, -30.0, rgb(255, 200, 80)),
    ] {
        let p = at(x, y);
        for k in 0..7 {
            let a = std::f32::consts::PI * (0.1 + 0.8 * k as f32 / 6.0);
            s.ellipse(
                p + Vec2::from_angle(a) * 9.0,
                Vec2::new(5.0, 9.0),
                mix(Color::WHITE, col, 0.7),
            );
        }
        s.circle(p + Vec2::new(0.0, 3.0), 4.0, rgb(255, 214, 80));
    }
    // Two frogs from behind: round bodies, eye bumps, a crown each.
    for (x, col) in [(-95.0, rgb(214, 50, 62)), (105.0, rgb(52, 120, 235))] {
        let p = at(x, -58.0);
        s.ellipse(
            p + Vec2::new(0.0, -14.0),
            Vec2::new(30.0, 8.0),
            Color::srgba(0.0, 0.1, 0.0, 0.35),
        );
        s.ellipse_with(p, Vec2::new(30.0, 24.0), |q| {
            mix(
                shade(col, 1.25),
                shade(col, 0.75),
                ((q - p).y / 24.0 * -0.5 + 0.5).clamp(0.0, 1.0),
            )
        });
        for side in [-1.0f32, 1.0] {
            s.ellipse(
                p + Vec2::new(side * 26.0, -12.0),
                Vec2::new(12.0, 8.0),
                shade(col, 0.85),
            );
            s.circle(p + Vec2::new(side * 13.0, 26.0), 10.0, shade(col, 1.1));
            s.circle(p + Vec2::new(side * 13.0, 27.0), 6.0, Color::WHITE);
        }
        let crown = p + Vec2::new(0.0, 30.0);
        s.poly(
            &[
                crown + Vec2::new(-9.0, 0.0),
                crown + Vec2::new(9.0, 0.0),
                crown + Vec2::new(11.0, 12.0),
                crown + Vec2::new(5.0, 6.0),
                crown + Vec2::new(0.0, 13.0),
                crown + Vec2::new(-5.0, 6.0),
                crown + Vec2::new(-11.0, 12.0),
            ],
            rgb(255, 200, 60),
        );
    }
    // The dragonfly guide, with its glow.
    let d = at(10.0, 40.0);
    soft(
        s,
        d,
        Vec2::new(30.0, 20.0),
        Color::srgba(0.4, 1.0, 0.9, 0.5),
    );
    s.capsule(
        d + Vec2::new(-26.0, 0.0),
        d + Vec2::new(10.0, 0.0),
        4.0,
        rgb(40, 140, 230),
    );
    s.circle(d + Vec2::new(12.0, 1.0), 6.0, rgb(60, 220, 200));
    for side in [-1.0f32, 1.0] {
        s.ellipse(
            d + Vec2::new(0.0, side * 9.0),
            Vec2::new(14.0, 5.0),
            Color::srgba(0.9, 1.0, 1.0, 0.7),
        );
    }
}

/// Mech City: a giant mech seen from behind at dusk, an old grey block
/// crumbling in dust beside it, a bright new building rising.
fn mech_city_art(s: &mut Shape, c: Vec2, size: Vec2) {
    let half = size * 0.5;
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    s.rounded_rect(c, size, 30.0, rgb(58, 52, 112), rgb(250, 156, 96));
    soft(
        s,
        at(-40.0, -50.0),
        Vec2::new(210.0, 70.0),
        Color::srgba(1.0, 0.75, 0.45, 0.6),
    );
    // Far skyline.
    let ground = -half.y + 30.0;
    for k in 0..14 {
        let x = -half.x + 24.0 + k as f32 * (size.x - 48.0) / 13.0;
        let h = 60.0 + ((k * 29 + 3) % 6) as f32 * 18.0;
        s.quad(
            [
                at(x - 18.0, ground + h),
                at(x + 18.0, ground + h),
                at(x + 18.0, ground),
                at(x - 18.0, ground),
            ],
            [rgb(110, 92, 136); 4],
        );
    }
    // The old grey block, cracking, in dust.
    let gx = -175.0;
    let grey = rgb(150, 146, 150);
    s.quad(
        [
            at(gx - 52.0, ground + 140.0),
            at(gx + 52.0, ground + 120.0),
            at(gx + 52.0, ground),
            at(gx - 52.0, ground),
        ],
        [grey, shade(grey, 0.95), shade(grey, 0.7), shade(grey, 0.7)],
    );
    for r in 0..5 {
        for k in 0..3 {
            s.rounded_rect(
                at(gx - 30.0 + k as f32 * 30.0, ground + 20.0 + r as f32 * 22.0),
                Vec2::new(16.0, 12.0),
                2.0,
                rgb(80, 78, 86),
                rgb(64, 62, 70),
            );
        }
    }
    s.line(
        at(gx + 10.0, ground + 128.0),
        at(gx - 6.0, ground + 90.0),
        3.0,
        rgb(60, 56, 60),
    );
    s.line(
        at(gx - 6.0, ground + 90.0),
        at(gx + 14.0, ground + 60.0),
        3.0,
        rgb(60, 56, 60),
    );
    for (x, y, r) in [
        (-200.0, 4.0, 60.0),
        (-140.0, 0.0, 50.0),
        (-110.0, 30.0, 34.0),
    ] {
        soft(
            s,
            at(x, ground + y),
            Vec2::new(r, r * 0.6),
            Color::srgba(0.95, 0.85, 0.7, 0.6),
        );
    }
    // The new building rising, with a crane.
    let nx = 196.0;
    s.quad(
        [
            at(nx - 44.0, ground + 150.0),
            at(nx + 44.0, ground + 150.0),
            at(nx + 44.0, ground),
            at(nx - 44.0, ground),
        ],
        [
            rgb(90, 214, 220),
            rgb(90, 214, 220),
            rgb(40, 140, 170),
            rgb(40, 140, 170),
        ],
    );
    for r in 0..6 {
        for k in 0..3 {
            let lit = (r + k) % 3 != 0;
            let col = if lit {
                rgb(255, 236, 150)
            } else {
                rgb(30, 100, 130)
            };
            s.rounded_rect(
                at(nx - 26.0 + k as f32 * 26.0, ground + 18.0 + r as f32 * 22.0),
                Vec2::new(16.0, 13.0),
                2.0,
                col,
                shade(col, 0.85),
            );
        }
    }
    s.rounded_rect(
        at(nx, ground + 154.0),
        Vec2::new(96.0, 8.0),
        3.0,
        rgb(255, 200, 60),
        rgb(220, 160, 40),
    );
    s.line(
        at(nx + 70.0, ground),
        at(nx + 70.0, ground + 200.0),
        4.0,
        rgb(255, 196, 60),
    );
    s.line(
        at(nx - 40.0, ground + 196.0),
        at(nx + 76.0, ground + 196.0),
        4.0,
        rgb(255, 196, 60),
    );
    s.line(
        at(nx + 10.0, ground + 196.0),
        at(nx + 10.0, ground + 166.0),
        1.5,
        rgb(60, 50, 60),
    );
    // The street.
    s.rounded_rect(
        at(0.0, -half.y + 15.0),
        Vec2::new(size.x, 30.0),
        26.0,
        rgb(70, 62, 80),
        rgb(40, 36, 48),
    );
    // The mech, from behind: legs, hips, a broad back with glowing vents,
    // shoulder pods and arms; one fist raised.
    let m = at(10.0, ground);
    let steel = |k: f32| shade(rgb(150, 164, 184), k);
    let orange = rgb(255, 140, 50);
    for side in [-1.0f32, 1.0] {
        s.rounded_rect(
            m + Vec2::new(side * 30.0, 30.0),
            Vec2::new(30.0, 62.0),
            6.0,
            steel(0.8),
            steel(0.55),
        );
        s.rounded_rect(
            m + Vec2::new(side * 30.0, 6.0),
            Vec2::new(40.0, 16.0),
            4.0,
            steel(0.7),
            steel(0.45),
        );
        s.rounded_rect(
            m + Vec2::new(side * 30.0, 50.0),
            Vec2::new(34.0, 12.0),
            4.0,
            orange,
            shade(orange, 0.75),
        );
    }
    s.rounded_rect(
        m + Vec2::new(0.0, 74.0),
        Vec2::new(90.0, 26.0),
        8.0,
        steel(0.8),
        steel(0.6),
    );
    s.poly(
        &[
            m + Vec2::new(-70.0, 170.0),
            m + Vec2::new(70.0, 170.0),
            m + Vec2::new(46.0, 84.0),
            m + Vec2::new(-46.0, 84.0),
        ],
        steel(0.95),
    );
    s.poly(
        &[
            m + Vec2::new(-56.0, 162.0),
            m + Vec2::new(0.0, 162.0),
            m + Vec2::new(0.0, 92.0),
            m + Vec2::new(-40.0, 92.0),
        ],
        steel(1.08),
    );
    for k in 0..3 {
        let v = m + Vec2::new(0.0, 104.0 + k as f32 * 18.0);
        soft(
            s,
            v,
            Vec2::new(36.0, 10.0),
            Color::srgba(0.4, 0.9, 1.0, 0.5),
        );
        s.rounded_rect(
            v,
            Vec2::new(46.0, 7.0),
            3.0,
            rgb(160, 240, 255),
            rgb(60, 180, 230),
        );
    }
    s.rounded_rect(
        m + Vec2::new(0.0, 180.0),
        Vec2::new(34.0, 22.0),
        6.0,
        steel(0.85),
        steel(0.6),
    );
    for side in [-1.0f32, 1.0] {
        let sh = m + Vec2::new(side * 78.0, 160.0);
        s.ball(sh, 26.0, steel(1.1), steel(0.6));
        s.circle(sh, 8.0, orange);
        let (elbow, fist) = if side < 0.0 {
            (sh + Vec2::new(-22.0, -50.0), sh + Vec2::new(-14.0, -98.0))
        } else {
            (sh + Vec2::new(32.0, 18.0), sh + Vec2::new(26.0, 44.0))
        };
        s.capsule(sh, elbow, 22.0, steel(0.85));
        s.capsule(elbow, fist, 26.0, steel(0.75));
        s.ball(fist, 17.0, steel(1.0), steel(0.55));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_carousel_wraps_round() {
        let c = |pos: f32| Carousel {
            count: 3,
            target: 0,
            pos,
            shelves: vec![Shelf::Active; 3],
            spoken: None,
            still_for: 0.0,
        };
        // In place: the middle card, one each side.
        assert_eq!([0, 1, 2].map(|i| c(0.0).offset(i)), [0.0, 1.0, -1.0]);
        // A step on (from either side of zero), and halfway there.
        assert_eq!([0, 1, 2].map(|i| c(1.0).offset(i)), [-1.0, 0.0, 1.0]);
        assert_eq!([0, 1, 2].map(|i| c(-1.0).offset(i)), [1.0, -1.0, 0.0]);
        assert_eq!(c(0.5).offset(0), -0.5);
        assert_eq!(c(0.5).offset(1), 0.5);
        // Five games: two each side, the far ones further out.
        let five = Carousel {
            count: 5,
            target: 0,
            pos: 0.0,
            shelves: vec![Shelf::Active; 5],
            spoken: None,
            still_for: 0.0,
        };
        assert_eq!(
            [0, 1, 2, 3, 4].map(|i| five.offset(i)),
            [0.0, 1.0, 2.0, -2.0, -1.0]
        );
    }

    /// A long subtitle shrinks or is cut short, and never reaches the
    /// shelf badge or the card's edge.
    #[test]
    fn a_long_subtitle_fits_beside_the_badge() {
        let badge_right = -CARD_SIZE.x * 0.5 + 50.0 + 37.0;
        for w in [200.0, 420.0, 470.0, 560.0] {
            let (k, x) = sub_fit(w).unwrap();
            assert!(
                x - w * k * 0.5 > badge_right && x + w * k * 0.5 < CARD_SIZE.x * 0.5,
                "{w}"
            );
        }
        assert_eq!(sub_fit(200.0), Some((1.0, SUB_X)));
        assert!(sub_fit(900.0).is_none());
        // Wider than the room but within the shrink: it fills the room
        // exactly, where float rounding once crossed clamp's bounds and
        // panicked at start-up (desktop: "min = 39.500015, max = 39.499985").
        let room = SUB_RIGHT - SUB_LEFT;
        let mut w = room + 0.001;
        while w < room / SUB_MIN_SCALE {
            if let Some((k, x)) = sub_fit(w) {
                assert!(
                    x.is_finite()
                        && (x - w * k * 0.5) >= SUB_LEFT - 0.01
                        && (x + w * k * 0.5) <= SUB_RIGHT + 0.01,
                    "{w}"
                );
            }
            w += 0.37;
        }
        let cut = cut_sub(
            "1-2 players  -  wake up sleepy zombies, skeletons, ghosts, mummies or monsters for a party",
            0.6,
        );
        assert!(
            cut.ends_with("...") && !cut.contains(" ...") && cut.len() < 60,
            "{cut}"
        );
    }

    /// A shelf tab turns to that shelf's first game the shortest way round.
    #[test]
    fn a_shelf_tab_brings_its_first_game_round() {
        use Shelf::*;
        let shelves = vec![
            Active, Active, Active, Active, Active, Music, Music, Create, Create, Create, Create,
            Learn, Party, Party, Party,
        ];
        let mut c = Carousel::new(shelves);
        c.target = 0;
        c.go_to_shelf(Learn);
        assert_eq!(c.middle(), 11);
        assert_eq!(c.target, -4, "round the back: 4 steps, not 11");
        c.go_to_shelf(Music);
        assert_eq!(c.middle(), 5);
        c.go_to_shelf(Party);
        assert_eq!(c.middle(), 12);
        // Every shelf in one hold, from anywhere.
        for start in 0..15 {
            for s in Shelf::ALL {
                c.target = start;
                c.go_to_shelf(s);
                assert_eq!(c.shelves[c.middle()], s);
                assert!((c.target - start).abs() <= 7);
            }
        }
    }
}
