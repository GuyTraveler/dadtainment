//! Each player appears as a friendly character in their colour, drawn from
//! the tracked joints: a soft torso, rounded limbs, mitten hands and a
//! round head with a face. Players see where their body and hands are, and
//! who is who, without a camera image (cheaper to draw, and it reads like a
//! game character rather than a video feed).
//!
//! Built from fixed meshes moved by transforms (a unit rectangle per bone,
//! a unit circle per joint, a face), never from a mesh rebuilt each frame:
//! Bevy 0.15 leaks GPU memory when a mesh is modified every frame (~5 MB/s
//! for four players, until the phone ran out of memory and overheated).

use bevy::asset::load_internal_asset;
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderRef};
use bevy::sprite::{Material2d, Material2dPlugin};

use crate::art::{OpaqueArt, Shape, mix, shade};
#[cfg(not(target_arch = "wasm32"))]
use crate::avatar3d::AvatarView;

/// (No 3D avatars in the browser: the view lives here.)
#[cfg(target_arch = "wasm32")]
#[derive(Resource, Default, Clone, Copy, PartialEq)]
pub struct AvatarView {
    pub back: bool,
}
use crate::pose::{MAX_PLAYERS, Players, PoseSystems, TrackedPlayer, landmark as lm};
use crate::theme::{PLAYER_COLORS, z};

/// Outline width around the silhouette (world units).
const RIM: f32 = 6.0;

#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// A bone between two joints, `width` x the limb width.
    Bone(usize, usize, f32),
    /// The torso: shoulder centre to hip centre.
    Torso,
    /// A round joint, `radius` x the limb width.
    Joint(usize, f32),
    Head,
    Face,
}

impl Part {
    fn is_face(self) -> bool {
        self == Part::Face
    }
}

const PARTS: [Part; 23] = [
    Part::Torso,
    Part::Bone(lm::LEFT_SHOULDER, lm::LEFT_ELBOW, 1.0),
    Part::Bone(lm::LEFT_ELBOW, lm::LEFT_WRIST, 0.85),
    Part::Bone(lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW, 1.0),
    Part::Bone(lm::RIGHT_ELBOW, lm::RIGHT_WRIST, 0.85),
    Part::Bone(lm::LEFT_HIP, lm::LEFT_KNEE, 1.15),
    Part::Bone(lm::LEFT_KNEE, lm::LEFT_ANKLE, 1.0),
    Part::Bone(lm::RIGHT_HIP, lm::RIGHT_KNEE, 1.15),
    Part::Bone(lm::RIGHT_KNEE, lm::RIGHT_ANKLE, 1.0),
    Part::Joint(lm::LEFT_SHOULDER, 0.5),
    Part::Joint(lm::RIGHT_SHOULDER, 0.5),
    Part::Joint(lm::LEFT_ELBOW, 0.45),
    Part::Joint(lm::RIGHT_ELBOW, 0.45),
    Part::Joint(lm::LEFT_HIP, 0.55),
    Part::Joint(lm::RIGHT_HIP, 0.55),
    Part::Joint(lm::LEFT_KNEE, 0.55),
    Part::Joint(lm::RIGHT_KNEE, 0.55),
    Part::Joint(lm::LEFT_ANKLE, 0.5),
    Part::Joint(lm::RIGHT_ANKLE, 0.5),
    // Mitten hands.
    Part::Joint(lm::LEFT_WRIST, 0.62),
    Part::Joint(lm::RIGHT_WRIST, 0.62),
    Part::Head,
    Part::Face,
];

/// One drawn piece: its outline entity (behind every fill; none for the
/// face) and its fill entity.
struct Piece {
    part: Part,
    rim: Option<Entity>,
    fill: Entity,
    visible: bool,
}

#[derive(Component)]
struct Avatar {
    slot: usize,
    pieces: Vec<Piece>,
    faded: bool,
    mat: Mat,
}

/// Mesh handles for one player's look.
struct Look {
    rect_fill: Handle<Mesh>,
    rect_rim: Handle<Mesh>,
    circle_fill: Handle<Mesh>,
    circle_rim: Handle<Mesh>,
    face: Handle<Mesh>,
}

impl Look {
    /// (outline, fill) meshes for a part.
    fn meshes(&self, part: Part) -> (Option<&Handle<Mesh>>, &Handle<Mesh>) {
        match part {
            Part::Bone(..) | Part::Torso => (Some(&self.rect_rim), &self.rect_fill),
            Part::Joint(..) | Part::Head => (Some(&self.circle_rim), &self.circle_fill),
            Part::Face => (None, &self.face),
        }
    }
}

/// Each player's normal look and faded look (results screen).
#[derive(Resource)]
struct AvatarLooks([[Look; 2]; MAX_PLAYERS]);

/// Games set this to fade the players back (e.g. on a results screen, so
/// the celebration reads clearly).
#[derive(Resource, Default, PartialEq)]
pub struct AvatarFade(pub bool);

/// A 3D game draws the players itself (scene3d: 3D avatars or camera
/// cut-outs): the 2D avatars and the 2D-pass 3D types stay hidden.
pub static HIDDEN_FOR_3D: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn hidden_for_3d() -> bool {
    HIDDEN_FOR_3D.load(std::sync::atomic::Ordering::Relaxed)
}

/// A game's 3D scene is on (scene3d): the seats' standing zone lines hide.
pub static SCENE_3D_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn scene_3d_on() -> bool {
    SCENE_3D_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Games set this to draw single players faint (op::PLAYER_DIM: a bowler
/// waiting for their turn): their own colours, mostly see-through.
#[derive(Resource, Default, PartialEq)]
pub struct AvatarDim(pub [bool; MAX_PLAYERS]);

const GREY_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x6c1e_3a07_b94d_4d52_9e1f_58a2_c4b7_0d93);

/// Someone not playing yet (not joined, or not ready): their avatar in grey,
/// see-through (avatar_grey.wgsl). Pieces swap to it and back only when
/// that changes.
#[derive(Asset, TypePath, AsBindGroup, Clone, Debug, Default)]
pub struct GreyMaterial {}

impl Material2d for GreyMaterial {
    fn fragment_shader() -> ShaderRef {
        GREY_SHADER.into()
    }
}

#[derive(Resource)]
struct GreyArt(Handle<GreyMaterial>);

const GHOST_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x2f84_91c3_5ad0_4e17_b6a2_0c39_d8e5_71f4);

/// A player seen from behind (a game's behind-the-player view): their own
/// colours, see-through (avatar_ghost.wgsl), so what's in front of them
/// shows. The same look, sparser, draws a player faint (AvatarDim).
#[derive(Asset, TypePath, AsBindGroup, Clone, Debug, Default)]
pub struct GhostMaterial {
    /// x: the pixels kept of every 16.
    #[uniform(0)]
    params: Vec4,
}

/// Pixels kept of 16: seen from behind, and faint.
const GHOST_KEEP: f32 = 7.0;
const FAINT_KEEP: f32 = 3.0;

impl Material2d for GhostMaterial {
    fn fragment_shader() -> ShaderRef {
        GHOST_SHADER.into()
    }
}

/// The see-through looks: from behind, and faint.
#[derive(Resource)]
struct GhostArt(Handle<GhostMaterial>, Handle<GhostMaterial>);

/// How a cartoon avatar's pieces are drawn.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Mat {
    #[default]
    Own,
    /// Not playing yet: grey, see-through.
    Grey,
    /// Seen from behind: their colours, see-through.
    Ghost,
    /// Waiting for their turn (AvatarDim): their colours, mostly
    /// see-through.
    Faint,
}

impl Mat {
    /// How a player is drawn: grey (not joined or not ready) wins, then
    /// faint, then from behind.
    fn of(grey: bool, dim: bool, back: bool) -> Mat {
        match (grey, dim, back) {
            (true, ..) => Mat::Grey,
            (false, true, _) => Mat::Faint,
            (false, false, true) => Mat::Ghost,
            _ => Mat::Own,
        }
    }
}

/// Swaps a piece to material `to` from `from`.
fn set_mat(
    commands: &mut Commands,
    e: Entity,
    from: Mat,
    to: Mat,
    own: &Handle<ColorMaterial>,
    grey: &GreyArt,
    ghost: &GhostArt,
) {
    let mut entity = commands.entity(e);
    match from {
        Mat::Own => entity.remove::<MeshMaterial2d<ColorMaterial>>(),
        Mat::Grey => entity.remove::<MeshMaterial2d<GreyMaterial>>(),
        Mat::Ghost | Mat::Faint => entity.remove::<MeshMaterial2d<GhostMaterial>>(),
    };
    match to {
        Mat::Own => entity.insert(MeshMaterial2d(own.clone())),
        Mat::Grey => entity.insert(MeshMaterial2d(grey.0.clone())),
        Mat::Ghost => entity.insert(MeshMaterial2d(ghost.0.clone())),
        Mat::Faint => entity.insert(MeshMaterial2d(ghost.1.clone())),
    };
}

pub struct AvatarPlugin;

impl Plugin for AvatarPlugin {
    fn build(&self, app: &mut App) {
        load_internal_asset!(app, GREY_SHADER, "avatar_grey.wgsl", Shader::from_wgsl);
        load_internal_asset!(app, GHOST_SHADER, "avatar_ghost.wgsl", Shader::from_wgsl);
        app.add_plugins((
            Material2dPlugin::<GreyMaterial>::default(),
            Material2dPlugin::<GhostMaterial>::default(),
        ));
        let grey = app
            .world_mut()
            .resource_mut::<Assets<GreyMaterial>>()
            .add(GreyMaterial {});
        let mut ghosts = app.world_mut().resource_mut::<Assets<GhostMaterial>>();
        let ghost = ghosts.add(GhostMaterial {
            params: Vec4::new(GHOST_KEEP, 0.0, 0.0, 0.0),
        });
        let faint = ghosts.add(GhostMaterial {
            params: Vec4::new(FAINT_KEEP, 0.0, 0.0, 0.0),
        });
        app.insert_resource(GreyArt(grey))
            .insert_resource(GhostArt(ghost, faint))
            .init_resource::<AvatarView>()
            .init_resource::<AvatarFade>()
            .init_resource::<AvatarDim>()
            .init_resource::<AvatarStyle>()
            .init_resource::<ActiveStyle>()
            .add_systems(Startup, (spawn_avatars, spawn_styled))
            .add_systems(
                Update,
                (resolve_style, (pose_avatars, fade_avatars, pose_styled))
                    .chain()
                    .after(PoseSystems),
            );
    }
}

fn look(meshes: &mut Assets<Mesh>, color: Color, fade: f32) -> Look {
    // Faded towards the wall (opaque art: fading is a colour mix).
    let wall = Color::srgb(0.27, 0.1, 0.19);
    let fill = mix(mix(color, Color::WHITE, 0.3), wall, fade);
    let rim = mix(mix(color, Color::WHITE, 0.72), wall, fade);
    let dark = mix(shade(color, 0.4), wall, fade);
    let rect = |c: Color| {
        let mut s = Shape::new();
        s.quad(
            [
                Vec2::new(-0.5, 0.5),
                Vec2::new(0.5, 0.5),
                Vec2::new(0.5, -0.5),
                Vec2::new(-0.5, -0.5),
            ],
            [c; 4],
        );
        s.mesh()
    };
    let circle = |c: Color| {
        let mut s = Shape::new();
        s.circle(Vec2::ZERO, 1.0, c);
        s.mesh()
    };
    // Face in head-radius units: eyes with a sparkle, rosy cheeks, a smile.
    let mut face = Shape::new();
    for side in [-1.0, 1.0] {
        face.ellipse(Vec2::new(side * 0.36, 0.12), Vec2::new(0.11, 0.16), dark);
        face.circle(Vec2::new(side * 0.36 - 0.03, 0.2), 0.045, Color::WHITE);
        face.ellipse(
            Vec2::new(side * 0.58, -0.18),
            Vec2::new(0.14, 0.09),
            mix(fill, Color::srgb(1.0, 0.45, 0.5), 0.45),
        );
    }
    let smile: Vec<Vec2> = (0..=8)
        .map(|i| {
            let a = -std::f32::consts::FRAC_PI_2 + (i as f32 / 8.0 - 0.5) * 1.6;
            Vec2::new(0.0, -0.02) + Vec2::from_angle(a) * 0.36
        })
        .collect();
    for w in smile.windows(2) {
        face.capsule(w[0], w[1], 0.08, dark);
    }
    Look {
        rect_fill: meshes.add(rect(fill)),
        rect_rim: meshes.add(rect(rim)),
        circle_fill: meshes.add(circle(fill)),
        circle_rim: meshes.add(circle(rim)),
        face: meshes.add(face.mesh()),
    }
}

fn spawn_avatars(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<OpaqueArt>,
) {
    let looks = PLAYER_COLORS.map(|c| [look(&mut meshes, c, 0.0), look(&mut meshes, c, 0.6)]);
    for (slot, slot_looks) in looks.iter().enumerate() {
        let base = z::AVATAR + slot as f32 * 0.5;
        let mut spawn = |mesh: &Handle<Mesh>, z: f32| {
            commands
                .spawn((
                    crate::render_exp::ExpPart(crate::render_exp::NO_AVATARS),
                    Mesh2d(mesh.clone()),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(0.0, 0.0, z),
                    Visibility::Hidden,
                ))
                .id()
        };
        let pieces = PARTS
            .iter()
            .map(|&part| {
                let (rim, fill) = slot_looks[0].meshes(part);
                // Outlines all behind all fills, so limbs merge into one
                // figure; the face on top.
                let fill_z = if part == Part::Face {
                    base + 0.3
                } else {
                    base + 0.2
                };
                Piece {
                    part,
                    rim: rim.map(|m| spawn(m, base)),
                    fill: spawn(fill, fill_z),
                    visible: false,
                }
            })
            .collect();
        commands.spawn(Avatar {
            slot,
            pieces,
            faded: false,
            mat: Mat::Own,
        });
    }
    commands.insert_resource(AvatarLooks(looks));
}

/// Where a piece goes: (centre, angle, size). None when its joints aren't
/// visible.
fn place(part: Part, player: &TrackedPlayer, limb: f32, torso: f32) -> Option<(Vec2, f32, Vec2)> {
    let j = |i: usize| player.joint(i);
    match part {
        Part::Bone(a, b, w) => {
            let (a, b) = (j(a)?, j(b)?);
            let d = b - a;
            Some((
                (a + b) * 0.5,
                d.y.atan2(d.x),
                Vec2::new(d.length(), limb * w),
            ))
        }
        Part::Torso => {
            let (ls, rs, lh, rh) = (
                j(lm::LEFT_SHOULDER)?,
                j(lm::RIGHT_SHOULDER)?,
                j(lm::LEFT_HIP)?,
                j(lm::RIGHT_HIP)?,
            );
            let (top, bottom) = ((ls + rs) * 0.5, (lh + rh) * 0.5);
            let d = top - bottom;
            let width = ls.distance(rs).max(lh.distance(rh)) + limb * 0.8;
            Some((
                (top + bottom) * 0.5,
                d.y.atan2(d.x),
                Vec2::new(d.length(), width),
            ))
        }
        Part::Joint(i, r) => Some((j(i)?, 0.0, Vec2::splat(limb * r))),
        Part::Head | Part::Face => Some((
            j(lm::NOSE)? + Vec2::Y * torso * 0.06,
            0.0,
            Vec2::splat(torso * 0.3),
        )),
    }
}

fn pose_avatars(
    mut commands: Commands,
    players: Res<Players>,
    active: Res<ActiveStyle>,
    opaque: Res<OpaqueArt>,
    grey_art: Res<GreyArt>,
    ghost_art: Res<GhostArt>,
    view: Res<AvatarView>,
    dim: Res<AvatarDim>,
    mut avatars: Query<&mut Avatar>,
    mut pieces: Query<(&mut Transform, &mut Visibility)>,
) {
    // Another style draws the players: hide the cartoon once.
    if active.0 != AvatarStyle::Cartoon {
        if active.is_changed() {
            for mut avatar in &mut avatars {
                for piece in avatar.pieces.iter_mut() {
                    piece.visible = false;
                    for entity in [piece.rim, Some(piece.fill)].into_iter().flatten() {
                        if let Ok((_, mut vis)) = pieces.get_mut(entity) {
                            *vis = Visibility::Hidden;
                        }
                    }
                }
            }
        }
        return;
    }
    if !players.is_changed() && !active.is_changed() && !view.is_changed() && !dim.is_changed() {
        return;
    }
    // From behind: no face, and see-through so the game shows.
    let back = view.back;
    for mut avatar in &mut avatars {
        let drawn = players.drawn(avatar.slot);
        let player = drawn.map(|d| d.0).filter(|_| !hidden_for_3d());
        let mat = Mat::of(drawn.is_some_and(|d| d.1), dim.0[avatar.slot], back);
        if mat != avatar.mat {
            for piece in &avatar.pieces {
                for e in [piece.rim, Some(piece.fill)].into_iter().flatten() {
                    set_mat(
                        &mut commands,
                        e,
                        avatar.mat,
                        mat,
                        &opaque.0,
                        &grey_art,
                        &ghost_art,
                    );
                }
            }
            avatar.mat = mat;
        }
        let (limb, torso) = player.map_or((0.0, 0.0), |p| {
            let torso = p.torso_length().clamp(60.0, 400.0);
            (torso * 0.24, torso)
        });
        for piece in avatar.pieces.iter_mut() {
            let placed = player.and_then(|p| place(piece.part, p, limb, torso));
            if let Some((centre, angle, size)) = placed {
                for (entity, grow) in [(piece.rim, RIM), (Some(piece.fill), 0.0)] {
                    let Some(Ok((mut tf, _))) = entity.map(|e| pieces.get_mut(e)) else {
                        continue;
                    };
                    tf.translation.x = centre.x;
                    tf.translation.y = centre.y;
                    tf.rotation = Quat::from_rotation_z(angle);
                    tf.scale = match piece.part {
                        // Bones and torso widen only (their ends are under
                        // the joints' circles).
                        Part::Bone(..) | Part::Torso => Vec3::new(size.x, size.y + 2.0 * grow, 1.0),
                        _ => Vec3::new(size.x + grow, size.y + grow, 1.0),
                    };
                }
            }
            let visible = placed.is_some() && !(back && piece.part.is_face());
            if visible != piece.visible {
                piece.visible = visible;
                let v = if visible {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
                for entity in [piece.rim, Some(piece.fill)].into_iter().flatten() {
                    if let Ok((_, mut vis)) = pieces.get_mut(entity) {
                        *vis = v;
                    }
                }
            }
        }
    }
}

/// Faded when a game asks (AvatarFade): swap to the faded meshes (only
/// when it changes).
fn fade_avatars(
    fade: Res<AvatarFade>,
    looks: Res<AvatarLooks>,
    mut avatars: Query<&mut Avatar>,
    mut meshes: Query<&mut Mesh2d>,
) {
    if !fade.is_changed() {
        return;
    }
    let faded = fade.0;
    for mut avatar in &mut avatars {
        if avatar.faded == faded {
            continue;
        }
        avatar.faded = faded;
        let l = &looks.0[avatar.slot][faded as usize];
        for piece in &avatar.pieces {
            let (rim, fill) = l.meshes(piece.part);
            for (entity, mesh) in [(piece.rim, rim), (Some(piece.fill), Some(fill))] {
                if let (Some(entity), Some(mesh)) = (entity, mesh) {
                    if let Ok(mut m) = meshes.get_mut(entity) {
                        m.0 = mesh.clone();
                    }
                }
            }
        }
    }
}

// ---- styles ----------------------------------------------------------------

/// How the 2D avatar types draw (set by the avatar service, avatar3d/,
/// from the game's request): the cartoon character (default), a shaded
/// "dancer" in the player's own colours and proportions (pose/looks.rs),
/// or a translucent glowing mannequin; hidden while a 3D type draws. The
/// dancer becomes the mannequin while the phone is warm (thermal level >= 1).
#[derive(Resource, Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum AvatarStyle {
    #[default]
    Cartoon,
    Dancer,
    Mannequin,
    /// A 3D avatar type draws the players (avatar3d/; not in the browser).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Hidden,
}

/// The style actually drawn this frame (after the thermal fallback).
#[derive(Resource, Default, PartialEq)]
pub(crate) struct ActiveStyle(pub(crate) AvatarStyle);

/// Test override (`DAD_AVATAR`, `--es avatar`): any avatar type by name,
/// whatever the game asks (the avatar service).
#[cfg(not(target_arch = "wasm32"))]
pub fn set_style_override(name: &str) {
    crate::avatar3d::force_type(name);
}

fn resolve_style(style: Res<AvatarStyle>, mut active: ResMut<ActiveStyle>) {
    let mut s = *style;
    if s == AvatarStyle::Dancer && crate::thermal::level() >= 1 {
        s = AvatarStyle::Mannequin;
    }
    if active.0 != s {
        active.0 = s;
    }
}

/// What a styled piece is painted with (index into the colour sets).
#[derive(Clone, Copy, PartialEq)]
enum Paint {
    Shirt = 0,
    Skin = 1,
    Trousers = 2,
}

#[derive(Clone, Copy, PartialEq)]
enum SPart {
    Bone(usize, usize, f32, Paint),
    Torso,
    Neck,
    Joint(usize, f32, Paint),
    Shoe(usize),
    Head,
    Hair,
    Face,
}

impl SPart {
    fn is_face(self) -> bool {
        self == SPart::Face
    }
}

/// Painter's order: legs, torso, arms, head (outlines all behind).
const STYLED_PARTS: [SPart; 25] = [
    SPart::Bone(lm::LEFT_HIP, lm::LEFT_KNEE, 1.2, Paint::Trousers),
    SPart::Bone(lm::LEFT_KNEE, lm::LEFT_ANKLE, 1.0, Paint::Trousers),
    SPart::Bone(lm::RIGHT_HIP, lm::RIGHT_KNEE, 1.2, Paint::Trousers),
    SPart::Bone(lm::RIGHT_KNEE, lm::RIGHT_ANKLE, 1.0, Paint::Trousers),
    SPart::Joint(lm::LEFT_KNEE, 0.55, Paint::Trousers),
    SPart::Joint(lm::RIGHT_KNEE, 0.55, Paint::Trousers),
    SPart::Shoe(lm::LEFT_ANKLE),
    SPart::Shoe(lm::RIGHT_ANKLE),
    SPart::Joint(lm::LEFT_HIP, 0.6, Paint::Trousers),
    SPart::Joint(lm::RIGHT_HIP, 0.6, Paint::Trousers),
    SPart::Neck,
    SPart::Torso,
    SPart::Joint(lm::LEFT_SHOULDER, 0.55, Paint::Shirt),
    SPart::Joint(lm::RIGHT_SHOULDER, 0.55, Paint::Shirt),
    SPart::Bone(lm::LEFT_SHOULDER, lm::LEFT_ELBOW, 0.95, Paint::Shirt),
    SPart::Bone(lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW, 0.95, Paint::Shirt),
    SPart::Bone(lm::LEFT_ELBOW, lm::LEFT_WRIST, 0.75, Paint::Skin),
    SPart::Bone(lm::RIGHT_ELBOW, lm::RIGHT_WRIST, 0.75, Paint::Skin),
    SPart::Joint(lm::LEFT_ELBOW, 0.42, Paint::Skin),
    SPart::Joint(lm::RIGHT_ELBOW, 0.42, Paint::Skin),
    SPart::Joint(lm::LEFT_WRIST, 0.5, Paint::Skin),
    SPart::Joint(lm::RIGHT_WRIST, 0.5, Paint::Skin),
    SPart::Head,
    SPart::Hair,
    SPart::Face,
];

struct SPiece {
    part: SPart,
    rim: Option<Entity>,
    fill: Entity,
    visible: bool,
}

#[derive(Component)]
struct StyledAvatar {
    slot: usize,
    style: AvatarStyle,
    pieces: Vec<SPiece>,
    /// The look version the dancer's meshes were built from.
    version: u32,
    shown: bool,
    /// Its own material (opaque, or blended for the mannequin), and which
    /// it's drawn with now.
    material: Handle<ColorMaterial>,
    mat: Mat,
}

/// A unit rectangle (x along the bone, y across it) shaded like a cylinder
/// lit from one side, with a thin rim light along that side.
fn cylinder(base: Color, alpha: f32) -> Mesh {
    let mut s = Shape::new();
    let bands = 8;
    let at = |k: usize| -0.5 + k as f32 / bands as f32;
    let tone = |y: f32| {
        let d = (y - 0.15).abs() * 2.0;
        let k = 1.15 - 0.6 * d * d;
        let rim = if y > 0.38 { 0.35 } else { 0.0 };
        mix(shade(base, k.max(0.35)), Color::WHITE, rim).with_alpha(alpha)
    };
    for k in 0..bands {
        let (y0, y1) = (at(k), at(k + 1));
        s.quad(
            [
                Vec2::new(-0.5, y1),
                Vec2::new(0.5, y1),
                Vec2::new(0.5, y0),
                Vec2::new(-0.5, y0),
            ],
            [tone(y1), tone(y1), tone(y0), tone(y0)],
        );
    }
    s.mesh()
}

fn ball(light: Color, dark: Color) -> Mesh {
    let mut s = Shape::new();
    s.ball(Vec2::ZERO, 1.0, light, dark);
    s.mesh()
}

fn flat_rect(c: Color) -> Mesh {
    let mut s = Shape::new();
    s.quad(
        [
            Vec2::new(-0.5, 0.5),
            Vec2::new(0.5, 0.5),
            Vec2::new(0.5, -0.5),
            Vec2::new(-0.5, -0.5),
        ],
        [c; 4],
    );
    s.mesh()
}

fn flat_circle(c: Color) -> Mesh {
    let mut s = Shape::new();
    s.circle(Vec2::ZERO, 1.0, c);
    s.mesh()
}

/// Mesh handles for one styled avatar.
struct StyledMeshes {
    /// Shirt, skin, trousers.
    rect: [Handle<Mesh>; 3],
    circle: [Handle<Mesh>; 3],
    rim_rect: Handle<Mesh>,
    rim_circle: Handle<Mesh>,
    head: Handle<Mesh>,
    hair: Handle<Mesh>,
    face: Handle<Mesh>,
    shoe: Handle<Mesh>,
}

impl StyledMeshes {
    fn meshes(&self, part: SPart) -> (Option<&Handle<Mesh>>, &Handle<Mesh>) {
        match part {
            SPart::Bone(_, _, _, p) => (Some(&self.rim_rect), &self.rect[p as usize]),
            SPart::Torso => (Some(&self.rim_rect), &self.rect[Paint::Shirt as usize]),
            SPart::Neck => (Some(&self.rim_rect), &self.rect[Paint::Skin as usize]),
            SPart::Joint(_, _, p) => (Some(&self.rim_circle), &self.circle[p as usize]),
            SPart::Shoe(_) => (Some(&self.rim_circle), &self.shoe),
            SPart::Head => (Some(&self.rim_circle), &self.head),
            SPart::Hair => (None, &self.hair),
            SPart::Face => (None, &self.face),
        }
    }
}

/// The colours a dancer is built from.
struct Outfit {
    shirt: Color,
    skin: Color,
    trousers: Color,
    hair: Color,
}

fn default_outfit(slot: usize) -> Outfit {
    Outfit {
        shirt: PLAYER_COLORS[slot],
        skin: Color::srgb(0.85, 0.65, 0.52),
        trousers: Color::srgb(0.16, 0.18, 0.28),
        hair: Color::srgb(0.2, 0.13, 0.08),
    }
}

/// The dancer's meshes in a player's colours.
fn dancer_meshes(meshes: &mut Assets<Mesh>, o: &Outfit) -> StyledMeshes {
    let colors = [o.shirt, o.skin, o.trousers];
    let outline = Color::srgb(0.06, 0.05, 0.09);
    // A cap over the top of the head (head-radius units), a little fuller
    // than the head.
    let mut cap: Vec<Vec2> = (0..=16)
        .map(|i| Vec2::from_angle(-0.15 + i as f32 / 16.0 * (std::f32::consts::PI + 0.3)) * 1.08)
        .collect();
    cap.push(Vec2::new(-0.95, 0.05));
    cap.push(Vec2::new(0.95, 0.05));
    let mut hair = Shape::new();
    hair.poly_vgrad(&cap, mix(o.hair, Color::WHITE, 0.15), shade(o.hair, 0.7));
    // A calm, stylised face: eyes with a glint, brows, a small mouth.
    let mut face = Shape::new();
    for side in [-1.0f32, 1.0] {
        face.ellipse(
            Vec2::new(side * 0.34, -0.05),
            Vec2::new(0.09, 0.12),
            Color::srgb(0.1, 0.08, 0.1),
        );
        face.circle(Vec2::new(side * 0.34 - 0.03, 0.0), 0.03, Color::WHITE);
        face.line(
            Vec2::new(side * 0.22, 0.17),
            Vec2::new(side * 0.48, 0.2),
            0.07,
            shade(o.hair, 0.8),
        );
    }
    face.capsule(
        Vec2::new(-0.14, -0.45),
        Vec2::new(0.14, -0.45),
        0.07,
        shade(o.skin, 0.35),
    );
    let mut shoe = Shape::new();
    shoe.ellipse(
        Vec2::new(0.0, -0.2),
        Vec2::new(1.2, 0.75),
        Color::srgb(0.16, 0.15, 0.18),
    );
    shoe.ellipse(
        Vec2::new(-0.2, 0.05),
        Vec2::new(0.6, 0.25),
        Color::srgb(0.32, 0.31, 0.36),
    );
    StyledMeshes {
        rect: colors.map(|c| meshes.add(cylinder(c, 1.0))),
        circle: colors.map(|c| meshes.add(ball(mix(c, Color::WHITE, 0.2), shade(c, 0.6)))),
        rim_rect: meshes.add(flat_rect(outline)),
        rim_circle: meshes.add(flat_circle(outline)),
        head: meshes.add(ball(mix(o.skin, Color::WHITE, 0.15), shade(o.skin, 0.72))),
        hair: meshes.add(hair.mesh()),
        face: meshes.add(face.mesh()),
        shoe: meshes.add(shoe.mesh()),
    }
}

/// The glowing mannequin's meshes (the same for everyone; translucent,
/// drawn with the blending material).
fn mannequin_meshes(meshes: &mut Assets<Mesh>) -> StyledMeshes {
    let glow = Color::srgba(0.45, 0.72, 1.0, 0.24);
    let rect = meshes.add(cylinder(Color::srgb(0.72, 0.86, 1.0), 0.45));
    let circle = meshes.add(ball(
        Color::srgba(0.92, 0.97, 1.0, 0.55),
        Color::srgba(0.55, 0.75, 1.0, 0.4),
    ));
    // Soft halos behind every piece.
    let mut halo = Shape::new();
    halo.glow(Vec2::ZERO, Vec2::splat(1.0), glow, glow.with_alpha(0.0));
    let mut soft = Shape::new();
    for (y0, y1, a0, a1) in [(-0.5, 0.0, 0.0, 0.24), (0.0, 0.5, 0.24, 0.0)] {
        soft.quad(
            [
                Vec2::new(-0.5, y1),
                Vec2::new(0.5, y1),
                Vec2::new(0.5, y0),
                Vec2::new(-0.5, y0),
            ],
            [
                glow.with_alpha(a1),
                glow.with_alpha(a1),
                glow.with_alpha(a0),
                glow.with_alpha(a0),
            ],
        );
    }
    // A sheen on the head instead of hair; no face.
    let mut sheen = Shape::new();
    sheen.glow(
        Vec2::new(-0.25, 0.35),
        Vec2::new(0.45, 0.3),
        Color::srgba(1.0, 1.0, 1.0, 0.4),
        Color::srgba(1.0, 1.0, 1.0, 0.0),
    );
    let empty = Shape::new();
    StyledMeshes {
        rect: [rect.clone(), rect.clone(), rect],
        circle: [circle.clone(), circle.clone(), circle.clone()],
        rim_rect: meshes.add(soft.mesh()),
        rim_circle: meshes.add(halo.mesh()),
        head: circle.clone(),
        hair: meshes.add(sheen.mesh()),
        face: meshes.add(empty.mesh()),
        shoe: circle,
    }
}

fn spawn_styled(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    opaque: Res<OpaqueArt>,
    blend: Res<crate::art::ArtMaterial>,
) {
    let mannequin = mannequin_meshes(&mut meshes);
    for slot in 0..MAX_PLAYERS {
        let base = z::AVATAR + slot as f32 * 0.5;
        for style in [AvatarStyle::Dancer, AvatarStyle::Mannequin] {
            let dancer;
            let (set, material) = if style == AvatarStyle::Dancer {
                dancer = dancer_meshes(&mut meshes, &default_outfit(slot));
                (&dancer, opaque.0.clone())
            } else {
                (&mannequin, blend.0.clone())
            };
            let pieces = STYLED_PARTS
                .iter()
                .enumerate()
                .map(|(k, &part)| {
                    let (rim, fill) = set.meshes(part);
                    let mut spawn = |mesh: &Handle<Mesh>, z: f32| {
                        commands
                            .spawn((
                                crate::render_exp::ExpPart(crate::render_exp::NO_AVATARS),
                                Mesh2d(mesh.clone()),
                                MeshMaterial2d(material.clone()),
                                Transform::from_xyz(0.0, 0.0, z),
                                Visibility::Hidden,
                            ))
                            .id()
                    };
                    // Outlines behind every fill; fills in painter's order.
                    SPiece {
                        part,
                        rim: rim.map(|m| spawn(m, base)),
                        fill: spawn(fill, base + 0.1 + k as f32 * 0.01),
                        visible: false,
                    }
                })
                .collect();
            commands.spawn(StyledAvatar {
                slot,
                style,
                pieces,
                version: 0,
                shown: false,
                material,
                mat: Mat::Own,
            });
        }
    }
}

fn place_styled(
    part: SPart,
    player: &TrackedPlayer,
    limb: f32,
    torso: f32,
) -> Option<(Vec2, f32, Vec2)> {
    let j = |i: usize| player.joint(i);
    let head_r = torso * 0.24;
    let head_c = || Some(j(lm::NOSE)? + Vec2::Y * torso * 0.04);
    match part {
        SPart::Bone(a, b, w, _) => place(Part::Bone(a, b, w), player, limb, torso),
        SPart::Torso => {
            let (ls, rs, lh, rh) = (
                j(lm::LEFT_SHOULDER)?,
                j(lm::RIGHT_SHOULDER)?,
                j(lm::LEFT_HIP)?,
                j(lm::RIGHT_HIP)?,
            );
            let (top, bottom) = ((ls + rs) * 0.5, (lh + rh) * 0.5);
            let d = top - bottom;
            let width = ls.distance(rs).max(lh.distance(rh) * 1.1) + limb * 0.5;
            Some((
                (top + bottom) * 0.5,
                d.y.atan2(d.x),
                Vec2::new(d.length() + limb * 0.3, width),
            ))
        }
        SPart::Neck => {
            let shoulders = (j(lm::LEFT_SHOULDER)? + j(lm::RIGHT_SHOULDER)?) * 0.5;
            let top = head_c()? - Vec2::Y * head_r * 0.6;
            let d = top - shoulders;
            Some((
                (top + shoulders) * 0.5,
                d.y.atan2(d.x),
                Vec2::new(d.length().max(1.0), limb * 0.7),
            ))
        }
        SPart::Joint(i, r, _) => Some((j(i)?, 0.0, Vec2::splat(limb * r))),
        SPart::Shoe(i) => Some((j(i)? - Vec2::Y * limb * 0.25, 0.0, Vec2::splat(limb * 0.55))),
        SPart::Head | SPart::Hair | SPart::Face => Some((head_c()?, 0.0, Vec2::splat(head_r))),
    }
}

/// Places the active style's avatars (the cartoon is pose_avatars'),
/// rebuilds a dancer's meshes when its player's colours change (rarely:
/// looks.rs bumps the version only on a clear change), hides the rest.
fn pose_styled(
    mut commands: Commands,
    grey_art: Res<GreyArt>,
    ghost_art: Res<GhostArt>,
    (view, dim): (Res<AvatarView>, Res<AvatarDim>),
    players: Res<Players>,
    active: Res<ActiveStyle>,
    player_looks: Res<crate::pose::looks::PlayerLooks>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut avatars: Query<&mut StyledAvatar>,
    mut pieces: Query<(&mut Transform, &mut Visibility, &mut Mesh2d)>,
) {
    if !players.is_changed()
        && !active.is_changed()
        && !player_looks.is_changed()
        && !view.is_changed()
        && !dim.is_changed()
    {
        return;
    }
    let back = view.back;
    for mut avatar in &mut avatars {
        if avatar.style != active.0 {
            if avatar.shown {
                avatar.shown = false;
                for piece in avatar.pieces.iter_mut() {
                    piece.visible = false;
                    for e in [piece.rim, Some(piece.fill)].into_iter().flatten() {
                        if let Ok((_, mut vis, _)) = pieces.get_mut(e) {
                            *vis = Visibility::Hidden;
                        }
                    }
                }
            }
            continue;
        }
        avatar.shown = true;
        let slot = avatar.slot;
        let look = player_looks.drawn(slot);
        if avatar.style == AvatarStyle::Dancer {
            if let Some(l) = look.filter(|l| l.version != avatar.version) {
                avatar.version = l.version;
                let set = dancer_meshes(
                    &mut meshes,
                    &Outfit {
                        shirt: l.shirt,
                        skin: l.skin,
                        trousers: l.trousers,
                        hair: l.hair,
                    },
                );
                for piece in &avatar.pieces {
                    let (rim, fill) = set.meshes(piece.part);
                    for (e, m) in [(piece.rim, rim), (Some(piece.fill), Some(fill))] {
                        if let (Some(e), Some(m)) = (e, m) {
                            if let Ok((_, _, mut mesh)) = pieces.get_mut(e) {
                                mesh.0 = m.clone();
                            }
                        }
                    }
                }
            }
        }
        let drawn = players.drawn(slot);
        let player = drawn.map(|d| d.0).filter(|_| !hidden_for_3d());
        let mat = Mat::of(drawn.is_some_and(|d| d.1), dim.0[slot], back);
        if mat != avatar.mat {
            for piece in &avatar.pieces {
                for e in [piece.rim, Some(piece.fill)].into_iter().flatten() {
                    set_mat(
                        &mut commands,
                        e,
                        avatar.mat,
                        mat,
                        &avatar.material,
                        &grey_art,
                        &ghost_art,
                    );
                }
            }
            avatar.mat = mat;
        }
        let (limb, torso) = player.map_or((0.0, 0.0), |p| {
            let torso = p.torso_length().clamp(60.0, 400.0);
            // Broader shoulders: a slightly stockier build (proportions).
            let build = look.map_or(1.0, |l| {
                (l.proportions.shoulder_width / 0.8).clamp(0.85, 1.2)
            });
            (torso * 0.2 * build, torso)
        });
        let rim_grow = if avatar.style == AvatarStyle::Mannequin {
            18.0
        } else {
            5.0
        };
        for piece in avatar.pieces.iter_mut() {
            let placed = player.and_then(|p| place_styled(piece.part, p, limb, torso));
            if let Some((centre, angle, size)) = placed {
                for (entity, grow) in [(piece.rim, rim_grow), (Some(piece.fill), 0.0)] {
                    let Some(Ok((mut tf, _, _))) = entity.map(|e| pieces.get_mut(e)) else {
                        continue;
                    };
                    tf.translation.x = centre.x;
                    tf.translation.y = centre.y;
                    tf.rotation = Quat::from_rotation_z(angle);
                    tf.scale = match piece.part {
                        SPart::Bone(..) | SPart::Torso | SPart::Neck => {
                            Vec3::new(size.x, size.y + 2.0 * grow, 1.0)
                        }
                        _ => Vec3::new(size.x + grow, size.y + grow, 1.0),
                    };
                }
            }
            let visible = placed.is_some() && !(back && piece.part.is_face());
            if visible != piece.visible {
                piece.visible = visible;
                let v = if visible {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
                for e in [piece.rim, Some(piece.fill)].into_iter().flatten() {
                    if let Ok((_, mut vis, _)) = pieces.get_mut(e) {
                        *vis = v;
                    }
                }
            }
        }
    }
}
