//! Look and feel shared by every screen: palette, the display font and
//! outlined text that stays readable on a TV across the room.

use bevy::prelude::*;

use crate::pose::MAX_PLAYERS;

/// One colour per player slot, used for their avatar, bucket label, score
/// chip and popups (and nowhere else, so colour always means "player").
pub const PLAYER_COLORS: [Color; MAX_PLAYERS] = [
    Color::srgb(1.0, 0.33, 0.38),
    Color::srgb(0.22, 0.62, 1.0),
    Color::srgb(0.26, 0.86, 0.47),
    Color::srgb(0.72, 0.47, 1.0),
];

pub const CREAM: Color = Color::srgb(1.0, 0.95, 0.82);
pub const GOLD: Color = Color::srgb(1.0, 0.78, 0.18);
pub const INK: Color = Color::srgb(0.16, 0.06, 0.1);
pub const POPCORN_RED: Color = Color::srgb(0.88, 0.12, 0.16);

/// Z layers (world space, back to front).
pub mod z {
    pub const STAGE: f32 = 0.0;
    pub const AVATAR: f32 = 10.0;
    pub const HUD: f32 = 60.0;
    pub const OVERLAY: f32 = 70.0;
}

/// The display font, and its outline fonts (the glyphs grown by
/// OUTLINE_GROWS of the em; tools/fonts).
#[derive(Resource)]
pub struct GameFont(pub Handle<Font>, [Handle<Font>; 3]);

const OUTLINE_GROWS: [f32; 3] = [0.04, 0.06, 0.10];

/// The DadTainment brand's face, for the system's own screens (the start-up
/// screen, the leave panel): Archivo Black (SIL Open Font License,
/// assets/ArchivoBlack-OFL.txt).
#[derive(Resource)]
pub struct BrandFont(pub Handle<Font>);

/// The DadTainment brand colours (tools/branding/dadtainment_logo.svg): its amber, and the
/// charcoal it sits on.
pub const BRAND_AMBER: Color = Color::srgb(0.91, 0.639, 0.09);
pub const BRAND_CHARCOAL: Color = Color::srgb(0.102, 0.102, 0.114);

pub struct ThemePlugin;

impl Plugin for ThemePlugin {
    fn build(&self, app: &mut App) {
        // Loaded at build time: the first screen's OnEnter runs before any
        // Startup system. Lilita One (SIL Open Font License,
        // assets/LilitaOne-OFL.txt): a chunky, friendly display face that
        // reads from across a living room. (Top level of assets/, like the
        // sounds: see sfx.rs.)
        let assets = app.world().resource::<AssetServer>();
        let font = assets.load("LilitaOne-Regular.ttf");
        let outlines = OUTLINE_GROWS.map(|g| {
            assets.load(format!(
                "PopcornOutline-{:02}.ttf",
                (g * 100.0).round() as u32
            ))
        });
        let brand = assets.load("ArchivoBlack-Regular.ttf");
        app.insert_resource(GameFont(font, outlines))
            .insert_resource(BrandFont(brand));
    }
}

/// Outlined world-space text: the label over a dark outline (Bevy 0.15 has
/// no text outline): the same text in the outline font closest to
/// `outline` (world units at this size), dropped a little. Returns the
/// entity holding the label; the outline is its child, so moving, scaling
/// or despawning it moves it too. (Eight offset copies made the outline
/// before: 9 text entities a label, a sizeable share of the frame.)
pub fn spawn_label(
    commands: &mut Commands,
    font: &GameFont,
    text: impl Into<String>,
    size: f32,
    color: Color,
    outline: f32,
    pos: Vec3,
) -> Entity {
    let text = text.into();
    let grow = outline / size;
    let nearest = (0..OUTLINE_GROWS.len())
        .min_by(|&a, &b| {
            (OUTLINE_GROWS[a] - grow)
                .abs()
                .total_cmp(&(OUTLINE_GROWS[b] - grow).abs())
        })
        .unwrap_or(0);
    let style = |font: &Handle<Font>| TextFont {
        font: font.clone(),
        font_size: size,
        ..default()
    };
    commands
        .spawn((
            Text2d::new(text.clone()),
            style(&font.0),
            TextColor(color),
            Transform::from_translation(pos),
        ))
        .with_children(|p| {
            p.spawn((
                LabelOutline,
                Text2d::new(text),
                style(&font.1[nearest]),
                TextColor(INK),
                Transform::from_xyz(0.0, -outline * 0.3, -0.01),
            ));
        })
        .id()
}

/// Outline of a label (kept in sync by [`set_label`]).
#[derive(Component)]
pub struct LabelOutline;

/// Changes a label's text (and its outline's), only if it differs:
/// any write re-shapes and re-lays-out the glyphs.
pub fn set_label(
    entity: Entity,
    value: &str,
    texts: &mut Query<&mut Text2d>,
    children: &Query<&Children>,
) {
    let Ok(mut text) = texts.get_mut(entity) else {
        return;
    };
    if text.0 == value {
        return;
    }
    text.0 = value.to_string();
    if let Ok(kids) = children.get(entity) {
        for &kid in kids {
            if let Ok(mut t) = texts.get_mut(kid) {
                t.0 = value.to_string();
            }
        }
    }
}
