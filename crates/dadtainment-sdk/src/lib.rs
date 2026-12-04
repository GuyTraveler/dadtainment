//! DadTainment game module SDK.
//!
//! A game is a WebAssembly module (`cargo build --target
//! wasm32-unknown-unknown`) that the DadTainment core loads from a
//! package (manifest, `game.wasm`, assets). The core owns the camera, pose
//! tracking, rendering, audio and the TV; the game owns its rules and its
//! scene. Each frame the core hands the game the players and what they did
//! (`Ctx` input) and the game answers with changes to its scene.
//!
//! The scene is retained, to keep the frame cheap: build each piece of art
//! once ([`Ctx::mesh`] from a [`Shape`]), spawn nodes once, then move, show
//! and hide them. Nothing crosses the boundary per node per frame unless it
//! changed.
//!
//! ```ignore
//! struct Hello { star: Node }
//! impl dadtainment_sdk::Game for Hello {
//!     fn new(ctx: &mut Ctx) -> Self {
//!         let mut s = Shape::new();
//!         star(&mut s, Vec2::ZERO, 60.0, Color::srgb(1.0, 0.8, 0.2));
//!         let mesh = ctx.mesh(&s, false);
//!         Hello { star: ctx.spawn_mesh(mesh, None, Tf::at(0.0, 0.0, 10.0)) }
//!     }
//!     fn update(&mut self, ctx: &mut Ctx) {
//!         ctx.set_transform(self.star, Tf::at(0.0, 0.0, 10.0).rotated(ctx.time()));
//!     }
//! }
//! dadtainment_sdk::export_game!(Hello);
//! ```

mod carousel;
/// A shared catalogue of gestures read from the pose, with a synthetic
/// corpus and replay of recordings (docs/GESTURES.md).
pub mod gestures;
/// The shared setup screen: the Play Card on rails (docs/SETUP.md).
pub mod playcard;
/// Named 3D avatar poses for stills and demos (op::AVATAR3D_POSE).
pub mod poses;
/// Who is playing (the family's profiles) and per-profile game saves
/// (docs/SDK-PROFILES.md).
pub mod profiles;
pub mod protocol;
/// The 3D tier (docs/SDK3D.md).
pub mod scene3d;
pub mod speech;
/// Which way a player's body faces (steering by a bodily turn).
pub mod turn;
pub mod ui;
pub use profiles::{Identity, Who};
pub use speech::Voice;
pub use turn::{TurnCues, Turning};

pub use dadtainment_art::{
    self as art, Color, Shape, Vec2, ellipse_points, grow, mix, shade, star,
};
use protocol::{Input, Reader, Writer, op};

/// Joint indices (BlazePose's 33 landmarks).
pub mod landmark {
    pub const NOSE: usize = 0;
    pub const LEFT_EAR: usize = 7;
    pub const RIGHT_EAR: usize = 8;
    pub const LEFT_SHOULDER: usize = 11;
    pub const RIGHT_SHOULDER: usize = 12;
    pub const LEFT_ELBOW: usize = 13;
    pub const RIGHT_ELBOW: usize = 14;
    pub const LEFT_WRIST: usize = 15;
    pub const RIGHT_WRIST: usize = 16;
    pub const LEFT_HIP: usize = 23;
    pub const RIGHT_HIP: usize = 24;
    pub const LEFT_KNEE: usize = 25;
    pub const RIGHT_KNEE: usize = 26;
    pub const LEFT_ANKLE: usize = 27;
    pub const RIGHT_ANKLE: usize = 28;
}

/// A joint counts as seen at this visibility.
pub const VISIBLE: f32 = 0.5;

/// The play field is 1080 world units high, origin at the centre
/// (1920 x 1080 on a 16:9 TV).
pub const WORLD_HEIGHT: f32 = 1080.0;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MeshId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Node(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Music(pub u32);

/// A node's placement relative to its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tf {
    pub pos: Vec2,
    pub z: f32,
    pub rot: f32,
    pub scale: Vec2,
}

impl Tf {
    pub const IDENTITY: Tf = Tf {
        pos: Vec2::ZERO,
        z: 0.0,
        rot: 0.0,
        scale: Vec2::ONE,
    };

    pub fn at(x: f32, y: f32, z: f32) -> Tf {
        Tf {
            pos: Vec2::new(x, y),
            z,
            ..Tf::IDENTITY
        }
    }
    pub fn at_v(p: Vec2, z: f32) -> Tf {
        Tf {
            pos: p,
            z,
            ..Tf::IDENTITY
        }
    }
    pub fn rotated(self, rot: f32) -> Tf {
        Tf { rot, ..self }
    }
    pub fn scaled(self, s: f32) -> Tf {
        Tf {
            scale: Vec2::splat(s),
            ..self
        }
    }
    pub fn scaled_xy(self, scale: Vec2) -> Tf {
        Tf { scale, ..self }
    }
}

/// A tracked player.
#[derive(Clone, Copy)]
pub struct Body {
    pub slot: usize,
    joints: [[f32; 3]; protocol::LANDMARKS],
}

impl Body {
    /// A body from its joints (x, y in world units, visibility): for
    /// games' tests of their gestures.
    pub fn from_joints(slot: usize, joints: [[f32; 3]; protocol::LANDMARKS]) -> Body {
        Body { slot, joints }
    }

    /// A joint in world units, if seen.
    pub fn joint(&self, i: usize) -> Option<Vec2> {
        let j = self.joints[i];
        (j[2] >= VISIBLE).then(|| Vec2::new(j[0], j[1]))
    }
    /// A joint's last position, seen or not, and its visibility.
    pub fn joint_raw(&self, i: usize) -> (Vec2, f32) {
        let j = self.joints[i];
        (Vec2::new(j[0], j[1]), j[2])
    }
}

/// What a game is: built once when the player opens it, updated every frame.
pub trait Game {
    fn new(ctx: &mut Ctx) -> Self;
    fn update(&mut self, ctx: &mut Ctx);
}

/// The game's view of the core for one frame: input in, scene changes out.
pub struct Ctx {
    input: Input,
    out: Writer,
    next_id: u32,
    /// The session memory as the game last saw or set it (op::MEMO_SET;
    /// it arrives once, on the first frame: `Ctx::memo`).
    memo: Vec<(String, String)>,
}

impl Default for Ctx {
    fn default() -> Self {
        Self::new()
    }
}

impl Ctx {
    pub fn new() -> Self {
        Ctx {
            input: Input::default(),
            out: Writer::default(),
            next_id: 1,
            memo: Vec::new(),
        }
    }

    /// A frame's input as given (tests of code that reads `Ctx`: a card,
    /// a menu). The commands it writes are in [`Ctx::commands`].
    pub fn with_input(input: Input) -> Self {
        let mut ctx = Ctx::new();
        ctx.memo.clone_from(&input.memo);
        ctx.input = input;
        ctx
    }

    /// The next frame's input (tests: see [`Ctx::with_input`]); the last
    /// frame's commands are cleared.
    pub fn next_frame(&mut self, input: Input) {
        self.out.buf.clear();
        if !input.memo.is_empty() {
            self.memo.clone_from(&input.memo);
        }
        self.input = input;
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    // ---- input ----------------------------------------------------------

    /// Game time in seconds (stops while the core is paused).
    pub fn time(&self) -> f32 {
        self.input.time
    }
    pub fn dt(&self) -> f32 {
        self.input.dt
    }
    pub fn autoplay(&self) -> bool {
        self.input.flags & protocol::FLAG_AUTOPLAY != 0
    }
    /// Poses come from the camera (a real room: ~0.06 s of lag to allow for).
    pub fn camera(&self) -> bool {
        self.input.flags & protocol::FLAG_CAMERA != 0
    }
    pub fn key_enter(&self) -> bool {
        self.input.flags & protocol::FLAG_KEY_ENTER != 0
    }
    pub fn key_m(&self) -> bool {
        self.input.flags & protocol::FLAG_KEY_M != 0
    }
    pub fn key_left(&self) -> bool {
        self.input.flags & protocol::FLAG_KEY_LEFT != 0
    }
    pub fn key_right(&self) -> bool {
        self.input.flags & protocol::FLAG_KEY_RIGHT != 0
    }
    /// Everyone seated raised a hand together (the ready check passed).
    pub fn all_ready(&self) -> bool {
        self.input.flags & protocol::FLAG_ALL_READY != 0
    }
    /// Someone took or gave up a seat this frame (they're already in
    /// [`Ctx::player`]): re-lay out for the new count now. A game whose
    /// layout depends on how many play (one alone full screen, two side by
    /// side) checks this every frame, in every state, and applies it at
    /// once where it can (the title, the lobby, between turns); mid-round,
    /// at the first safe moment, never waiting for a play event. (An older
    /// core never sets it; [`Ctx::player_count`] changes too.)
    pub fn players_changed(&self) -> bool {
        self.input.flags & protocol::FLAG_PLAYERS_CHANGED != 0
    }
    /// The players chose "back" (to the menu set with [`Ctx::back_to`]).
    pub fn back(&self) -> bool {
        self.input.flags & protocol::FLAG_BACK != 0
    }
    /// The players chose KEEP PLAYING on the core's end-of-game choice
    /// ([`Ctx::game_over`]) this frame: play again, or the next level.
    pub fn keep_playing(&self) -> bool {
        self.input.flags & protocol::FLAG_KEEP_PLAYING != 0
    }
    /// The player came (back) to this game from the launcher this frame.
    pub fn entered(&self) -> bool {
        self.input.flags & protocol::FLAG_ENTERED != 0
    }
    /// Running on a phone (else the desktop).
    pub fn phone(&self) -> bool {
        self.input.flags & protocol::FLAG_PHONE != 0
    }
    /// The phone's thermal level: 0 normal, 1 warm (ease effects off),
    /// 2 paused to cool down.
    pub fn thermal_level(&self) -> u8 {
        self.input.thermal_level
    }
    /// The avatars' detail level, 5 (everything) .. 1 (flat), set by the
    /// core from the phone's temperature; 0 from an older core. Games may
    /// scale their own effects with it.
    pub fn avatar_detail(&self) -> u8 {
        self.input.avatar_detail
    }
    /// What the player in `slot` looks like (the core's player
    /// fingerprint: clothes, skin and hair colours, build), once seen.
    pub fn look(&self, slot: usize) -> Option<&protocol::PlayerLook> {
        self.input.looks.get(slot)?.as_ref()
    }
    pub fn players(&self) -> impl Iterator<Item = Body> + '_ {
        self.input
            .players
            .iter()
            .enumerate()
            .filter_map(|(slot, j)| j.map(|joints| Body { slot, joints }))
    }
    pub fn player(&self, slot: usize) -> Option<Body> {
        self.input
            .players
            .get(slot)
            .copied()
            .flatten()
            .map(|joints| Body { slot, joints })
    }
    pub fn player_count(&self) -> usize {
        self.input.players.iter().filter(|p| p.is_some()).count()
    }
    /// The button on `node` was held to completion this frame, or tapped
    /// or clicked (the core presses a button at once on a tap: every
    /// `button` is tappable with no work in the game).
    pub fn pressed(&self, node: Node) -> bool {
        self.input.pressed.contains(&node.0)
    }
    /// Where the mouse is, or a finger is down, in world units (None: no
    /// pointer, or an older core). Motion stays the main way to play:
    /// this is an extra, for menus and scenes that can also be tapped.
    pub fn pointer(&self) -> Option<Vec2> {
        self.input.pointer.map(|[x, y]| Vec2::new(x, y))
    }
    /// A tap or click this frame that no button took: where, in world
    /// units. (A tap on a button arrives as [`Ctx::pressed`] instead.)
    pub fn tap(&self) -> Option<Vec2> {
        self.input.tap.map(|[x, y]| Vec2::new(x, y))
    }
    /// A tap this frame inside the `size` box centred on `centre` (world
    /// units): a tappable area without a hold-to-press button.
    pub fn tapped_in(&self, centre: Vec2, size: Vec2) -> bool {
        self.tap().is_some_and(|p| {
            (p.x - centre.x).abs() <= size.x * 0.5 && (p.y - centre.y).abs() <= size.y * 0.5
        })
    }
    /// Hold progress (0..1) and hover of the button on `node`.
    pub fn button_state(&self, node: Node) -> (f32, bool) {
        self.input
            .buttons
            .iter()
            .find(|b| b.0 == node.0)
            .map(|b| (b.1, b.2))
            .unwrap_or((0.0, false))
    }
    /// Slots that made `kind` (protocol::GESTURE_*) this frame.
    pub fn gestures(&self, kind: u8) -> impl Iterator<Item = usize> + '_ {
        self.input
            .gestures
            .iter()
            .filter(move |g| g.0 == kind)
            .map(|g| g.1 as usize)
    }
    /// Playback position (s) of a music track, and whether it is playing.
    pub fn music_position(&self, music: Music) -> Option<(f32, bool)> {
        self.input
            .music
            .iter()
            .find(|m| m.0 == music.0)
            .map(|m| (m.1, m.2))
    }

    // ---- scene ----------------------------------------------------------

    /// Uploads art once; nodes then reuse it. `opaque`: no see-through
    /// parts (drawn without blending, cheaper).
    pub fn mesh(&mut self, shape: &Shape, opaque: bool) -> MeshId {
        let id = self.id();
        let w = &mut self.out;
        w.u8(op::MESH)
            .u32(id)
            .u8(opaque as u8)
            .u32(shape.pos.len() as u32)
            .u32(shape.idx.len() as u32);
        for p in &shape.pos {
            w.f32(p[0]).f32(p[1]);
        }
        for c in &shape.col {
            w.f32s(c);
        }
        for &i in &shape.idx {
            w.u32(i);
        }
        MeshId(id)
    }

    fn spawn_head(&mut self, parent: Option<Node>, kind: u8) -> Node {
        let id = self.id();
        self.out
            .u8(op::SPAWN)
            .u32(id)
            .u32(parent.map_or(0, |p| p.0))
            .u8(kind);
        Node(id)
    }

    fn spawn_tail(&mut self, tf: Tf, visible: bool) {
        self.out
            .f32(tf.pos.x)
            .f32(tf.pos.y)
            .f32(tf.z)
            .f32(tf.rot)
            .f32(tf.scale.x)
            .f32(tf.scale.y)
            .u8(visible as u8);
    }

    /// A group to move children together.
    pub fn spawn_empty(&mut self, parent: Option<Node>, tf: Tf) -> Node {
        let n = self.spawn_head(parent, op::KIND_EMPTY);
        self.spawn_tail(tf, true);
        n
    }

    pub fn spawn_mesh(&mut self, mesh: MeshId, parent: Option<Node>, tf: Tf) -> Node {
        let n = self.spawn_head(parent, op::KIND_MESH);
        self.out.u32(mesh.0);
        self.spawn_tail(tf, true);
        n
    }

    /// A picture from the package's assets (`.jpg` or `.png`, e.g. an
    /// option's card art), `size` world units, centred on `tf`, its corners
    /// rounded by `radius` (0: square), in the 2D layer like meshes and
    /// text, so it can sit on a carousel card. The engine decodes each
    /// asset once and shares it between nodes.
    pub fn spawn_image(
        &mut self,
        asset: &str,
        size: Vec2,
        radius: f32,
        parent: Option<Node>,
        tf: Tf,
    ) -> Node {
        self.spawn_image_tinted(asset, size, radius, Color::WHITE, parent, tf)
    }

    /// As `spawn_image`, multiplied by `tint` (its alpha fades it).
    pub fn spawn_image_tinted(
        &mut self,
        asset: &str,
        size: Vec2,
        radius: f32,
        tint: Color,
        parent: Option<Node>,
        tf: Tf,
    ) -> Node {
        let n = self.spawn_head(parent, op::KIND_IMAGE);
        self.out
            .str(asset)
            .f32(size.x)
            .f32(size.y)
            .f32(radius)
            .f32s(&tint.to_linear_array());
        self.spawn_tail(tf, true);
        n
    }

    /// Display text (the core's game font), centred on `tf`, outlined in
    /// ink by `outline` world units (0: plain text, no outline).
    pub fn spawn_text(
        &mut self,
        text: &str,
        size: f32,
        color: Color,
        outline: f32,
        parent: Option<Node>,
        tf: Tf,
    ) -> Node {
        let n = self.spawn_head(parent, op::KIND_TEXT);
        self.out
            .f32(size)
            .f32s(&color.to_linear_array())
            .f32(outline)
            .str(text);
        self.spawn_tail(tf, true);
        n
    }

    pub fn set_transform(&mut self, node: Node, tf: Tf) {
        self.out
            .u8(op::TRANSFORM)
            .u32(node.0)
            .f32(tf.pos.x)
            .f32(tf.pos.y)
            .f32(tf.z)
            .f32(tf.rot)
            .f32(tf.scale.x)
            .f32(tf.scale.y);
    }

    /// A text node's colour; its alpha also fades the outline.
    pub fn set_text_color(&mut self, node: Node, color: Color) {
        self.out
            .u8(op::TEXT_COLOR)
            .u32(node.0)
            .f32s(&color.to_linear_array());
    }

    /// Stops a button taking hands (and clears its progress), or resumes it.
    pub fn set_button_enabled(&mut self, node: Node, enabled: bool) {
        self.out
            .u8(op::BUTTON_ENABLED)
            .u32(node.0)
            .u8(enabled as u8);
    }

    /// The play field's size in world units (1080 high).
    pub fn field(&self) -> Vec2 {
        let f = self.input.field;
        if f[1] > 0.0 {
            Vec2::new(f[0], f[1])
        } else {
            Vec2::new(1920.0, 1080.0)
        }
    }

    /// Shows another (already uploaded) mesh on a mesh node.
    pub fn set_mesh(&mut self, node: Node, mesh: MeshId) {
        self.out.u8(op::SET_MESH).u32(node.0).u32(mesh.0);
    }

    pub fn set_visible(&mut self, node: Node, visible: bool) {
        self.out.u8(op::VISIBLE).u32(node.0).u8(visible as u8);
    }

    pub fn set_text(&mut self, node: Node, text: &str) {
        self.out.u8(op::TEXT).u32(node.0).str(text);
    }

    /// Removes a node and its children.
    pub fn despawn(&mut self, node: Node) {
        self.out.u8(op::DESPAWN).u32(node.0);
    }

    /// Makes `node` a hover-and-hold button of `size` (centred on it).
    pub fn button(&mut self, node: Node, size: Vec2, hold_secs: f32) {
        self.out
            .u8(op::BUTTON)
            .u32(node.0)
            .f32(size.x)
            .f32(size.y)
            .f32(hold_secs);
    }

    /// Simulator bots (desktop) try to catch `node` (something falling).
    pub fn bot_target(&mut self, node: Node) {
        self.out.u8(op::BOT_TARGET).u32(node.0);
    }

    /// Simulator bots (desktop) reach for `node` with a hand by time `due`.
    pub fn bot_reach(&mut self, node: Node, right_hand: bool, due: f32) {
        self.out
            .u8(op::BOT_REACH)
            .u32(node.0)
            .u8(right_hand as u8)
            .f32(due);
    }

    // ---- sound ----------------------------------------------------------

    /// A one-shot sound from the package (or a core sound: "core:catch").
    pub fn sound(&mut self, asset: &str, volume: f32) {
        self.out.u8(op::SOUND).str(asset).f32(volume);
    }

    pub fn music(&mut self, asset: &str, volume: f32, looped: bool) -> Music {
        let id = self.id();
        self.out
            .u8(op::MUSIC_PLAY)
            .u32(id)
            .str(asset)
            .f32(volume)
            .u8(looped as u8);
        Music(id)
    }

    pub fn music_control(&mut self, music: Music, action: u8, value: f32) {
        self.out
            .u8(op::MUSIC_CTRL)
            .u32(music.0)
            .u8(action)
            .f32(value);
    }

    /// Opens the phone's music picker; the import shows in `user_music()`.
    pub fn pick_music(&mut self) {
        self.out.u8(op::PICK_MUSIC);
    }

    /// The players' own imported music (see protocol::UserMusic).
    /// A start option ("key=value" in the core's game arguments).
    pub fn arg(&self, key: &str) -> Option<&str> {
        self.input
            .args
            .split_whitespace()
            .find_map(|kv| kv.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
    }

    pub fn user_music(&self) -> &protocol::UserMusic {
        &self.input.user_music
    }

    /// The core's motor-hum loop (0 = off).
    pub fn hum(&mut self, level: f32) {
        self.out.u8(op::HUM).f32(level);
    }

    /// The core's quiet ambient loop (0 = off).
    pub fn ambient(&mut self, level: f32) {
        self.out.u8(op::AMBIENT).f32(level);
    }

    // ---- core -----------------------------------------------------------

    /// How many people the pose engine should look for. (The core now keeps
    /// following everyone in view, for its seats; kept for old modules.)
    pub fn wanted_poses(&mut self, count: usize) {
        self.out.u8(op::WANTED_POSES).u32(count as u32);
    }

    /// The core's seats (op::SEATS_OPEN between rounds, SEATS_ROUND while
    /// playing, SEATS_HIDDEN): who plays is whoever is seated.
    pub fn seats(&mut self, mode: u8) {
        self.out.u8(op::SEATS).u8(mode);
    }

    /// Starts (or stops) the core's ready check: everyone seated raises a
    /// hand, then [`Ctx::all_ready`] is true for a frame.
    pub fn ready_check(&mut self, on: bool) {
        self.out.u8(op::READY_CHECK).u8(on as u8);
    }

    /// Only the first `count` seats in play (a part of the game for fewer
    /// players than the manifest's `max_players`); 0 lifts it. The other
    /// seats keep their people until it's lifted. Reset on leaving.
    pub fn seat_limit(&mut self, count: usize) {
        self.out.u8(op::SEAT_LIMIT).u8(count.min(255) as u8);
    }

    /// Draws player `slot`'s avatar faint (waiting for their turn), or
    /// normally again. Reset on leaving.
    pub fn player_dim(&mut self, slot: usize, dim: bool) {
        self.out
            .u8(op::PLAYER_DIM)
            .u8(slot.min(255) as u8)
            .u8(dim as u8);
    }

    /// The pause pose (both hands on the head, held still) during a round:
    /// on by default; off for a while where play keeps the hands up at the
    /// head. The corner chip, Escape and Back still pause. Reset on leaving.
    pub fn pause_gesture(&mut self, on: bool) {
        self.out.u8(op::PAUSE_GESTURE).u8(on as u8);
    }

    /// While a round plays, each seated player is held at the middle of
    /// their own zone (alone: of the screen), whatever their real x
    /// (op::ZONE_CENTRE). Off by default; reset on leaving.
    pub fn zone_centre(&mut self, on: bool) {
        self.out.u8(op::ZONE_CENTRE).u8(on as u8);
    }

    /// Where the core's back choice goes: `Some("MODES")` while inside a
    /// part of the game with its own menu ([`Ctx::back`] then reports the
    /// choice), `None` for back to the games.
    pub fn back_to(&mut self, label: Option<&str>) {
        self.out.u8(op::BACK_TO).str(label.unwrap_or(""));
    }

    /// Player avatars drawn faint (behind a results screen).
    pub fn avatar_fade(&mut self, faded: bool) {
        self.out.u8(op::AVATAR_FADE).u8(faded as u8);
    }

    /// One of the 2D avatar types: op::AVATAR_CARTOON (default),
    /// AVATAR_DANCER (each player's own colours and build; the mannequin
    /// while the phone is warm) or AVATAR_MANNEQUIN. Reset on leaving.
    /// (The older form of `avatar_type`.)
    pub fn avatar_style(&mut self, style: u8) {
        self.out.u8(op::AVATAR_STYLE).u8(style);
    }

    /// The avatar types this game allows, in order of preference
    /// (op::AVATAR_*: e.g. `[AVATAR_NEON_SUIT, AVATAR_SHADOW_DANCER]`).
    /// Each player is drawn in the first. Declare the same list in
    /// manifest.json ("avatars": ["neon_suit", ...]) to have it from the
    /// first frame. The core sets the detail (`avatar_detail`). Reset on
    /// leaving.
    pub fn avatar_type(&mut self, types: &[u8]) {
        let n = types.len().min(16);
        self.out.u8(op::AVATAR_TYPE).u8(n as u8);
        for &t in &types[..n] {
            self.out.u8(t);
        }
    }

    /// Show the players from behind (a behind-the-player view, e.g. a
    /// runway), or from the front (mirror, the default). Same placement:
    /// hands still line up with the screen. Reset on leaving.
    pub fn avatar_view(&mut self, back: bool) {
        self.out.u8(op::AVATAR_VIEW).u8(back as u8);
    }

    /// Back to the launcher.
    pub fn exit(&mut self) {
        self.out.u8(op::EXIT);
    }

    /// The game has ended: the core shows its end-of-game choice, the same
    /// in every game (two big buttons side by side within a child's reach:
    /// KEEP PLAYING and GO BACK to the home screen), over the game's own
    /// celebration, which keeps running. Call it once, when the
    /// celebration has had its moment. Meanwhile the game's own buttons are
    /// hidden and take no hands, and a ready check waits. Then either
    /// [`Ctx::keep_playing`] is true for a frame (play again, or the next
    /// level; a ready check the game had on passes at once, so
    /// [`Ctx::all_ready`] follows), or the players went home. Safe with an
    /// older core (it is skipped).
    pub fn game_over(&mut self) {
        if self.input.flags & protocol::FLAG_END_CHOICE != 0 {
            self.out.u8(op::END_CHOICE).u8(1);
        }
    }

    /// Takes the end-of-game choice away (the game moved on by itself:
    /// autoplay, a key). Starting a round (SEATS_ROUND) does this too.
    pub fn game_over_clear(&mut self) {
        if self.input.flags & protocol::FLAG_END_CHOICE != 0 {
            self.out.u8(op::END_CHOICE).u8(0);
        }
    }

    /// The core shows its end-of-game choice (FLAG_END_CHOICE): a game
    /// keeps its own end buttons only for an older core.
    pub fn has_end_choice(&self) -> bool {
        self.input.flags & protocol::FLAG_END_CHOICE != 0
    }

    pub fn log(&mut self, text: &str) {
        self.out.u8(op::LOG).str(text);
    }

    /// A file from the game's package.
    pub fn read_asset(&self, name: &str) -> Option<Vec<u8>> {
        host::read_asset(name)
    }

    // ---- runtime (used by export_game!) ---------------------------------

    #[doc(hidden)]
    pub fn begin_frame(&mut self, input: &[u8]) -> bool {
        self.out.buf.clear();
        match Input::decode(&mut Reader::new(input)) {
            Some(i) => {
                if !i.memo.is_empty() {
                    self.memo.clone_from(&i.memo);
                }
                self.input = i;
                true
            }
            None => false,
        }
    }

    #[doc(hidden)]
    pub fn commands(&self) -> &[u8] {
        &self.out.buf
    }
}

#[cfg(target_arch = "wasm32")]
mod host {
    #[link(wasm_import_module = "dadtainment")]
    unsafe extern "C" {
        /// Copies package file `name` into `dst` (up to `cap` bytes);
        /// returns its full size, or -1 if missing.
        #[link_name = "read_asset"]
        fn host_read_asset(name: *const u8, name_len: u32, dst: *mut u8, cap: u32) -> i32;
    }

    pub fn read_asset(name: &str) -> Option<Vec<u8>> {
        let size =
            unsafe { host_read_asset(name.as_ptr(), name.len() as u32, core::ptr::null_mut(), 0) };
        if size < 0 {
            return None;
        }
        let mut buf = vec![0u8; size as usize];
        unsafe {
            host_read_asset(
                name.as_ptr(),
                name.len() as u32,
                buf.as_mut_ptr(),
                size as u32,
            )
        };
        Some(buf)
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod host {
    /// Native builds (tests): assets come from DADTAINMENT_ASSETS if set.
    pub fn read_asset(name: &str) -> Option<Vec<u8>> {
        let dir = std::env::var("DADTAINMENT_ASSETS").ok()?;
        std::fs::read(std::path::Path::new(&dir).join(name)).ok()
    }
}

/// Exports a `Game` to the core: the module's entry points.
#[macro_export]
macro_rules! export_game {
    ($game:ty) => {
        static mut DP_CTX: Option<$crate::Ctx> = None;
        static mut DP_GAME: Option<$game> = None;
        static mut DP_INPUT: Vec<u8> = Vec::new();

        /// Room for the next input block; returns where to write it.
        #[unsafe(no_mangle)]
        pub extern "C" fn dp_input_buffer(len: u32) -> *mut u8 {
            unsafe {
                let buf = &mut *core::ptr::addr_of_mut!(DP_INPUT);
                buf.resize(len as usize, 0);
                buf.as_mut_ptr()
            }
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn dp_protocol() -> u32 {
            $crate::protocol::PROTOCOL_VERSION
        }

        /// One frame: reads the input block, builds the game on the first
        /// call, updates it; returns the command buffer's length (its
        /// address: dp_commands).
        #[unsafe(no_mangle)]
        pub extern "C" fn dp_update() -> u32 {
            unsafe {
                let ctx = (*core::ptr::addr_of_mut!(DP_CTX)).get_or_insert_with($crate::Ctx::new);
                if !ctx.begin_frame(&*core::ptr::addr_of!(DP_INPUT)) {
                    return 0;
                }
                let game = &mut *core::ptr::addr_of_mut!(DP_GAME);
                match game {
                    Some(g) => <$game as $crate::Game>::update(g, ctx),
                    None => *game = Some(<$game as $crate::Game>::new(ctx)),
                }
                ctx.commands().len() as u32
            }
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn dp_commands() -> *const u8 {
            unsafe {
                (*core::ptr::addr_of!(DP_CTX))
                    .as_ref()
                    .map_or(core::ptr::null(), |c| c.commands().as_ptr())
            }
        }
    };
}
