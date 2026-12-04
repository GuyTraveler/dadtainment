//! The wire format between the core and a game module, used by both sides.
//!
//! Once a frame the core writes an input block into the module's memory and
//! calls its `dp_update`; the module answers with one command buffer. Both
//! are little-endian byte streams. The scene is retained: meshes are sent
//! once, nodes are created once, and a frame usually only moves nodes.

/// Bumped on any incompatible change; the core refuses other versions.
pub const PROTOCOL_VERSION: u32 = 1;

pub const MAX_PLAYERS: usize = 4;
pub const LANDMARKS: usize = 33;

/// Input flags.
pub const FLAG_AUTOPLAY: u32 = 1;
/// Poses come from the camera (else the simulator: no camera lag).
pub const FLAG_CAMERA: u32 = 2;
pub const FLAG_KEY_ENTER: u32 = 4;
pub const FLAG_KEY_M: u32 = 8;
/// The game was just (re)entered from the launcher.
pub const FLAG_ENTERED: u32 = 16;
/// Running on a phone (Android), not the desktop.
pub const FLAG_PHONE: u32 = 32;
/// The ready check (op::READY_CHECK) passed this frame: every seated
/// player raised a hand together. Start the round.
pub const FLAG_ALL_READY: u32 = 64;
/// The players chose the leave panel's back choice while the game had set
/// one (op::BACK_TO): go back to the game's own menu.
pub const FLAG_BACK: u32 = 128;
/// The Left / Right arrow key was pressed this frame (desktop: turns a
/// carousel, ui::Carousel).
pub const FLAG_KEY_LEFT: u32 = 256;
pub const FLAG_KEY_RIGHT: u32 = 512;
/// The core has the 3D tier (op::SCENE3D .. PLAYER_CARD_LIGHT,
/// docs/SDK3D.md). An older core skips a frame's commands from the first
/// one it doesn't know, so a 3D game checks this first.
pub const FLAG_3D: u32 = 1024;
/// Someone took or gave up a seat (in play) this frame: the players are
/// already in this frame's input (`Ctx::player`). A game that lays out by
/// how many play re-lays out now, not at its next event. (An older core
/// never sets it: compare `player_count` frame to frame as well.)
pub const FLAG_PLAYERS_CHANGED: u32 = 2048;
/// The core has the family's profiles and per-profile game saves
/// (op::IDENTIFY .. SAVE_SET, docs/SDK-PROFILES.md). An older core skips a
/// frame's commands from the first one it doesn't know, so a game checks
/// this before sending them.
pub const FLAG_PROFILES: u32 = 4096;
/// The core draws the 3D scene through more than one main camera, each in
/// its own part of the screen (op::CAMERA3D_VIEW: split screen). An older
/// core skips a frame's commands from the first one it doesn't know, so a
/// game checks this before sending it (and keeps one camera otherwise).
pub const FLAG_SPLIT3D: u32 = 8192;
/// The core speaks lines (op::SAY: pre-rendered clips, the phone's
/// text-to-speech). A high bit, clear of other additions.
pub const FLAG_SPEECH: u32 = 1 << 20;
/// The core takes game-given avatar poses (op::AVATAR3D_POSE).
pub const FLAG_AVATAR_POSE: u32 = 1 << 21;
/// The core takes game-given avatar moods (op::AVATAR3D_MOOD: the
/// Cartoon face's expression).
pub const FLAG_AVATAR_MOOD: u32 = 1 << 22;
/// The core pins avatar limbs to points and shapes the body
/// (op::AVATAR3D_LIMB, op::AVATAR3D_BODY): climbing, holding, pressing.
pub const FLAG_AVATAR_LIMBS: u32 = 1 << 24;
/// The players chose KEEP PLAYING on the core's end-of-game choice
/// (op::END_CHOICE) this frame: play again (or the next level). Set once;
/// the choice has closed. (Choosing GO BACK leaves the game.)
pub const FLAG_KEEP_PLAYING: u32 = 32768;
/// The core has the end-of-game choice (op::END_CHOICE). An older core
/// skips a frame's commands from the first one it doesn't know.
pub const FLAG_END_CHOICE: u32 = 65536;
/// The core has the Play Card's pieces (docs/SETUP.md): the ready check's
/// modes (READY_CHECK 2 and 3) and marks (op::READY_MARK), the count-in's
/// start line (op::COUNT_IN_LINE), the session memory (op::MEMO_SET,
/// Input::memo) and the end choice's quiet time-out (END_CHOICE 2). An
/// older core skips a frame's commands from the first one it doesn't
/// know, so a game checks this before sending them (`ui::PlayCard` does).
pub const FLAG_CARD: u32 = 1 << 17;
/// The end-of-game choice (END_CHOICE 2) timed out quietly: nobody chose
/// for END_QUIET_SECS. The core then goes home (2026-11-27), so
/// a game rarely sees it; if it does, the choice has closed: go to the card.
pub const FLAG_END_TIMEOUT: u32 = 1 << 18;
/// How long the end choice (END_CHOICE 2) waits before it closes by itself
/// (FLAG_END_TIMEOUT). No number counts down on the screen.
pub const END_QUIET_SECS: f32 = 45.0;

/// Ready check modes (op::READY_CHECK's value).
/// Everyone seated raises a hand (taking a seat counts): the default.
pub const READY_HANDS: u8 = 1;
/// As READY_HANDS, on a card whose choices the host's cursor can still
/// make: a raise that takes or drives the cursor isn't "ready". The host's
/// hand counts only once their cursor rests off the choices, nobody's
/// count-in runs while the host holds a choice, and taking a seat doesn't
/// count by itself (a second raise does).
pub const READY_CHOOSING: u8 = 2;
/// Only the game's marks (op::READY_MARK) make players ready: a per-player
/// step, where holding your own choice is your ready. Hands don't count.
pub const READY_MARKED: u8 = 3;

/// Identity values (Input::identity, op::IDENTIFY): nobody yet (not
/// confirmed / no guess), and a guest (plays, keeps nothing). Any other
/// value is a profile id.
pub const PROFILE_NONE: u32 = 0;
pub const PROFILE_GUEST: u32 = 0xFFFF_FFFF;
/// Save limits the core keeps to (longer keys or values are refused,
/// logged): a key is 1..=64 bytes of [A-Za-z0-9_.-], a value up to 8 KB,
/// up to 128 keys per game per profile.
pub const SAVE_KEY_MAX: usize = 64;
pub const SAVE_VALUE_MAX: usize = 8192;
pub const SAVE_KEYS_MAX: usize = 128;
/// At most this many family profiles are sent (Input::family).
pub const FAMILY_MAX: usize = 32;

/// Gesture kinds (input).
pub const GESTURE_HANDS_UP: u8 = 0;
pub const GESTURE_JUMP: u8 = 1;
pub const GESTURE_SQUAT: u8 = 2;

/// Commands (output).
pub mod op {
    /// id u32, opaque u8, nverts u32, nidx u32, pos [f32;2]*n, col [f32;4]*n, idx u32*m
    pub const MESH: u8 = 1;
    /// id u32, parent u32 (0 = scene root), kind u8, then by kind:
    /// KIND_EMPTY: -; KIND_MESH: mesh u32; KIND_TEXT: size f32, color [f32;4],
    /// outline f32, text str; KIND_IMAGE: asset str (a .jpg or .png in the
    /// package), w f32, h f32, corner radius f32, tint [f32;4]. Then transform (x, y, z, rot, sx, sy) f32 and visible u8.
    pub const SPAWN: u8 = 2;
    /// id u32, x y z rot sx sy f32
    pub const TRANSFORM: u8 = 3;
    /// id u32, visible u8
    pub const VISIBLE: u8 = 4;
    /// id u32, text str
    pub const TEXT: u8 = 5;
    /// id u32 (with its children)
    pub const DESPAWN: u8 = 6;
    /// node u32, w h hold_secs f32: a hover-and-hold button over the node
    pub const BUTTON: u8 = 7;
    /// asset str, volume f32
    pub const SOUND: u8 = 8;
    /// handle u32, asset str, volume f32, looped u8
    pub const MUSIC_PLAY: u8 = 9;
    /// handle u32, action u8 (MUSIC_PAUSE / RESUME / STOP), value f32
    pub const MUSIC_CTRL: u8 = 10;
    /// count u32
    pub const WANTED_POSES: u8 = 11;
    /// faded u8 (player avatars drawn faint behind results)
    pub const AVATAR_FADE: u8 = 12;
    /// back to the launcher
    pub const EXIT: u8 = 13;
    /// text str
    pub const LOG: u8 = 14;
    /// node u32, side u8 (0 left, 1 right), due f32: simulator bots reach for it
    pub const BOT_REACH: u8 = 15;
    /// level f32 (0..1): the core's ambient music loop
    pub const AMBIENT: u8 = 16;
    /// node u32: simulator bots try to catch it (falling things)
    pub const BOT_TARGET: u8 = 17;
    /// open the phone's music picker (the players' own music)
    pub const PICK_MUSIC: u8 = 18;
    /// level f32 (0..1): the core's motor-hum loop (Popcorn's popper)
    pub const HUM: u8 = 19;
    /// node u32, mesh u32: show another mesh on a mesh node
    pub const SET_MESH: u8 = 20;
    /// node u32, color [f32;4]: a text's colour (alpha fades its outline too)
    pub const TEXT_COLOR: u8 = 21;
    /// node u32, enabled u8: a button stops (and resets) or resumes taking hands
    pub const BUTTON_ENABLED: u8 = 22;
    /// style u8: one of the 2D avatar types (AVATAR_CARTOON..MANNEQUIN);
    /// the older form of AVATAR_TYPE
    pub const AVATAR_STYLE: u8 = 23;
    /// count u8, type u8 x count: the avatar types the game allows, in
    /// order of preference (each player gets the first)
    pub const AVATAR_TYPE: u8 = 24;
    /// back u8: show the players from behind (a behind-the-player view)
    pub const AVATAR_VIEW: u8 = 25;
    /// mode u8 (SEATS_*): the core's seats. The game's players are the
    /// seated people (up to the manifest's max_players), by seat; anyone
    /// else isn't drawn and can't press anything. A seat is taken by
    /// standing on its floor spot and raising a hand.
    pub const SEATS: u8 = 26;
    /// on u8: the ready check. While on, the core asks everyone seated to
    /// raise a hand, and sets FLAG_ALL_READY (once) when they all have;
    /// the check then ends.
    pub const READY_CHECK: u8 = 27;
    /// label str: where the core's back choice goes. Empty (the default):
    /// back to the games. A label (e.g. "MODES"): the leave panel offers
    /// "BACK TO <label>" instead, and choosing it sets FLAG_BACK (the game
    /// shows that menu, then sends an empty label again).
    pub const BACK_TO: u8 = 28;
    /// count u8: only the first `count` seats are in play (0: all, the
    /// default). The other seats keep their people, who aren't players
    /// meanwhile: not in the input, not drawn, no spot, not host, never
    /// freed. Lifted again with 0 (and when the game ends).
    pub const SEAT_LIMIT: u8 = 29;
    /// slot u8, dim u8: draw that player's avatar faint (e.g. the bowler
    /// waiting for their turn) or normally again.
    pub const PLAYER_DIM: u8 = 30;
    /// on u8: the core's pause pose (both hands on the head) during a
    /// round; on by default. A game may turn it off during intense play
    /// where players' hands are often up at their heads; the corner chip,
    /// Escape and Back still pause. Reset on leaving. (Added after protocol
    /// 1 shipped: an older core skips the rest of that frame's commands, so
    /// send it once, on its own frame's end, when changing it.)
    pub const PAUSE_GESTURE: u8 = 31;
    /// on u8: while a round plays, each seated player is drawn (and given
    /// to the game) with their hips at the middle of their own zone
    /// (manifest `zones`), or of the screen when playing alone: dancers
    /// stay centred in their half whatever their real x (the zone hold
    /// still keeps them on their side). Off by default; reset on leaving.
    /// (Added after protocol 1 shipped: an older core skips the rest of
    /// that frame's commands, so send it on its own frame's end.)
    pub const ZONE_CENTRE: u8 = 61;

    // ---- Profiles and saves (docs/SDK-PROFILES.md) ----------------------
    // Added after protocol 1 shipped, additively: check FLAG_PROFILES
    // before using them (an older core skips the rest of the frame).

    /// slot u8, profile u32 (an id, PROFILE_GUEST, or PROFILE_NONE to
    /// forget): who the player in the seat is, as they confirmed it. Kept
    /// by the core for that person for the rest of the session (every
    /// game), until they leave and someone else sits down.
    pub const IDENTIFY: u8 = 62;
    /// slot u8, name str, colour [f32;3] (sRGB 0..1): a new family profile
    /// for the player in the seat, made from their look as the camera sees
    /// it now (so they're recognised next time), and confirmed for them.
    pub const PROFILE_NEW: u8 = 63;
    /// profile u32: next frame's input carries this game's saved values for
    /// the profile (Input::saves), once, even when there are none.
    pub const SAVE_LOAD: u8 = 64;
    /// profile u32, key str, value str (empty: delete): one saved value,
    /// in this game's own space for that profile. Kept in the app's files
    /// on the device; never for PROFILE_GUEST.
    pub const SAVE_SET: u8 = 65;

    /// index u8 (0..MAX_VIEWS3D), rect [f32;4] (x, y, w, h: the part of
    /// the screen it draws in, as fractions of it, y down from the top),
    /// then CAMERA3D's fields (pos [f32;3], rot [f32;4], fov_y_deg f32,
    /// near f32, far f32, layers u32): one of the main cameras, for split
    /// screen. Index 0 is the main camera (CAMERA3D's), the others more of
    /// them drawn after it into the same picture (each with its own
    /// shadows, fog, bloom and grade). They stay until changed; CAMERA3D
    /// goes back to the one camera, full screen (the others removed). A
    /// view whose rect is empty (w or h 0) is off. (Added after protocol 1
    /// shipped, a 3D op: check FLAG_SPLIT3D first.)
    pub const CAMERA3D_VIEW: u8 = 66;
    /// slot u8 (255 = all), on u8, then if on: 15 x vec3 keypoints: a
    /// pose the game gives a 3D avatar instead of the player's own (stills,
    /// demos, sketches; `scene3d::AvatarPose`). The keypoints are in metres
    /// in the body's frame, in `scene3d::POSE_*` order (nose, ears,
    /// shoulders, elbows, wrists, hips, knees, ankles; each pair left
    /// then right, left on screen left as the tracker reports it), y up, z
    /// toward where the figure faces. The feet are kept on the floor. The
    /// avatar is drawn with it even with nobody in the seat. on 0 goes back
    /// to the player's pose. (Added after protocol 1 shipped, a 3D op:
    /// check FLAG_AVATAR_POSE first.)
    pub const AVATAR3D_POSE: u8 = 67;
    /// slot u8 (255 = all), mood u8 (MOOD_*), blend f32 (seconds): the
    /// mood a 3D avatar's face shows (the Cartoon body's live face:
    /// blinks, eye darts and its expression), blended over `blend`
    /// seconds. MOOD_AUTO (the default, and what every older game gets)
    /// reads it from the body: arms up or a jump is joy, a fast move
    /// effort, standing still calm, otherwise a gentle smile. A game's
    /// mood holds until the game sends another (MOOD_AUTO hands it back
    /// to the body) or the game ends. (Added after protocol 1 shipped, a
    /// 3D op: check FLAG_AVATAR_MOOD first; `Ctx::avatar_mood` does.)
    pub const AVATAR3D_MOOD: u8 = 68;
    /// slot u8 (255 = all), limb u8 (LIMB_*), weight f32 (0..1; 0
    /// lets the limb go back to the player's pose), target vec3 (world
    /// metres: a hand's palm centre, a foot's toe), normal vec3 (the
    /// surface's outward normal there: the palm presses against it and
    /// the toes point into it; zero: none), grip u8 (GRIP_*), blend f32
    /// (seconds a move to a new target takes: an arc that lifts off the
    /// surface, travels and places; 0 snaps). The engine bends the elbow
    /// or knee naturally (out and down, away from the surface), raises and
    /// brings forward the shoulder on a long reach, turns the wrist to the
    /// surface and curls the hand round a hold. The limb stays pinned
    /// while the body moves (as far as it reaches). (Added after protocol
    /// 1 shipped, a 3D op: check FLAG_AVATAR_LIMBS first.)
    pub const AVATAR3D_LIMB: u8 = 90;
    pub const LIMB_LEFT_HAND: u8 = 0;
    pub const LIMB_RIGHT_HAND: u8 = 1;
    pub const LIMB_LEFT_FOOT: u8 = 2;
    pub const LIMB_RIGHT_FOOT: u8 = 3;
    /// Hand shapes (AVATAR3D_LIMB): flat (pressing, pushing), curled round
    /// a hold, the fingertips only (a small edge).
    pub const GRIP_OPEN: u8 = 0;
    pub const GRIP_HOLD: u8 = 1;
    pub const GRIP_PINCH: u8 = 2;
    /// slot u8 (255 = all), lean f32 (radians: the upper body bent forward
    /// at the hips, toward where the figure faces; negative leans back),
    /// hips vec3 (metres, in the figure's frame: x to screen right, y up,
    /// z toward where it faces: the hips moved, e.g. into a wall or over a
    /// foot), shift f32 (0..1: how far the hips follow the pinned feet on
    /// their own, the weight over the foot that moved last), blend f32
    /// (seconds). Zeros: the player's own body. (FLAG_AVATAR_LIMBS.)
    pub const AVATAR3D_BODY: u8 = 91;
    /// Moods (AVATAR3D_MOOD); an unknown value is MOOD_AUTO.
    pub const MOOD_AUTO: u8 = 0;
    /// Relaxed lids, a soft smile.
    pub const MOOD_CALM: u8 = 1;
    /// The gentle smile (auto's default).
    pub const MOOD_HAPPY: u8 = 2;
    /// An open-mouth grin, raised brows, eyes squeezed into happy arcs.
    pub const MOOD_JOY: u8 = 3;
    /// Determined: brows down, flat upper lids, a set mouth.
    pub const MOOD_FOCUS: u8 = 4;
    /// Wide eyes, brows up, a round open mouth.
    pub const MOOD_SURPRISE: u8 = 5;
    /// Strain (climbing, pushing): eyes squeezed shut, gritted teeth.
    pub const MOOD_EFFORT: u8 = 6;
    pub const MOOD_LAST: u8 = MOOD_EFFORT;

    /// voice u8, flags u8 (SAYF_*), text str: speak a line (docs/SDK-SPEECH.md).
    /// The core plays the package's pre-rendered clip for it
    /// (`speech::clip_name`) when there is one, else the phone's own
    /// text-to-speech; on the desktop, without a clip, it is logged. One
    /// line at a time: a new one stops the last unless SAYF_QUEUE. Empty
    /// text stops speaking. (Added after protocol 1 shipped: check
    /// FLAG_SPEECH first.)
    pub const SAY: u8 = 70;
    /// Wait for the line before to finish instead of cutting it off.
    pub const SAYF_QUEUE: u8 = 1;
    /// A learning read (a question, its answers, its hint, read aloud for
    /// children who can't read yet): the core's no-repeat rule doesn't
    /// skip it, because the same question can come round again. The game
    /// spaces its own reads; one voice at a time still holds. (An older
    /// core ignores the bit: the line is then braked like any other.)
    pub const SAYF_READ: u8 = 2;
    /// How many main cameras CAMERA3D_VIEW can have.
    pub const MAX_VIEWS3D: u8 = 4;

    /// on u8: the game has ended (1) and the core shows its end-of-game
    /// choice over the game's celebration: two big buttons side by side,
    /// KEEP PLAYING and GO BACK (home). The game keeps running under it;
    /// its own buttons are hidden and take no hands meanwhile, and a ready
    /// check waits. KEEP PLAYING sets FLAG_KEEP_PLAYING (and passes a
    /// ready check the game has on); GO BACK leaves the game. 0 takes the
    /// choice away (the game moved on by itself); the core also takes it
    /// away when the game's seats go to SEATS_ROUND, and on leaving.
    /// (Added after protocol 1 shipped: check FLAG_END_CHOICE first.)
    /// 2: on, with the core's quiet time-out (FLAG_CARD): after
    /// END_QUIET_SECS with no choice the band closes and the core goes
    /// home (FLAG_END_TIMEOUT). An older core reads 2 as on.
    pub const END_CHOICE: u8 = 75;

    // ---- The Play Card's core pieces (docs/SETUP.md) ---------------------
    // Added after protocol 1 shipped, additively: check FLAG_CARD first
    // (an older core skips the rest of the frame at the first of these).
    // READY_CHECK takes the READY_* modes as its value (an older core
    // reads any of them as on).

    /// slot u8, ready u8: the player in that seat is ready (1) or not (0)
    /// in the ready check on now (READY_MARKED: holding their own choice).
    pub const READY_MARK: u8 = 76;
    /// line str (empty: none): the game's start line, shown big with the
    /// core's "Starting in N" while the ready check counts in ("Hop home,
    /// little frog!"). The game then runs no count-in of its own.
    pub const COUNT_IN_LINE: u8 = 77;
    /// key str, value str (empty: forget): a value the core keeps for this
    /// game in memory only, until the app closes (never written to the
    /// phone). It comes back in Input::memo on the game's first frame each
    /// time it's opened (the Play Card's answers).
    pub const MEMO_SET: u8 = 78;
    /// node u32, w f32, h f32 (0 x 0: none): the core's marks over a
    /// player's head (the host's IN CONTROL badge) keep off this area,
    /// centred on the node: a card that is the choice without being a
    /// button (a carousel's middle card on the last step).
    pub const KEEP_CLEAR: u8 = 79;

    // ---- 3D tier (docs/SDK3D.md) ----------------------------------------
    // Added after protocol 1 shipped, additively: an older core skips the
    // rest of a frame at the first of these, so check FLAG_3D before using
    // them. Vectors are f32s (vec3: x y z; quat: x y z w), colours are
    // linear RGBA f32 x4 (the SDK converts from sRGB `Color`), 3D units are
    // metres, +Y up, right-handed (the camera looks down its -Z).

    /// on u8, msaa u8 (1/2/4), render_scale f32 (0: the device's default),
    /// sharpen f32 (0..1), clear [f32;4]: the 3D scene behind the 2D layer.
    pub const SCENE3D: u8 = 32;
    /// pos [f32;3], rot [f32;4], fov_y_deg f32, near f32, far f32,
    /// layers u32: the one main camera, full screen (and back to one after
    /// CAMERA3D_VIEW's split screen).
    pub const CAMERA3D: u8 = 33;
    /// color [f32;4], brightness f32 (cd/m2-ish, as Bevy's AmbientLight).
    pub const AMBIENT3D: u8 = 34;
    /// mode u8 (FOG_*), color [f32;4], sun_color [f32;4], sun_exponent f32,
    /// a f32, b f32 (LINEAR: start, end; EXP/EXP2: density; ATMOSPHERIC:
    /// extinction, inscattering).
    pub const FOG3D: u8 = 35;
    /// tonemap u8 (TONEMAP_*), exposure_ev f32, bloom f32 (0: off),
    /// bloom_boost f32 (low-frequency boost), bloom_threshold f32.
    pub const POST3D: u8 = 36;
    /// lift [f32;3], gamma [f32;3], gain [f32;3], contrast f32,
    /// saturation f32, vignette f32, vignette_softness f32, tint [f32;3]:
    /// the colour grade, folded into the upscale pass (no extra pass).
    pub const GRADE3D: u8 = 37;
    /// id u32, source u8 (TEXSRC_*), flags u8 (TEXF_*), then by source:
    /// ASSET: name str; RGBA8: w u32, h u32, w*h*4 bytes (u32 length then
    /// the bytes, as a str).
    pub const TEXTURE3D: u8 = 38;
    /// id u32, flags u8 (MESHF_*), nverts u32, nidx u32, pos [f32;3]*n,
    /// nrm [f32;3]*n, then if flagged: uv [f32;2]*n, uv1 [f32;2]*n,
    /// col [f32;4]*n, tangent [f32;4]*n; then idx u32*m. Sending an id
    /// again replaces the mesh everywhere it is used (trails, ribbons).
    pub const MESH3D: u8 = 39;
    /// id u32, base [f32;4], emissive [f32;4] (rgb HDR), roughness f32,
    /// metallic f32, reflectance f32, alpha u8 (ALPHA_*), alpha_cutoff f32,
    /// flags u8 (MATF_*), base_tex u32, normal_tex u32, emissive_tex u32
    /// (0: none): a standard PBR / unlit / emissive material.
    pub const MATERIAL3D: u8 = 40;
    /// id u32, source u8 (SHADER_ASSET / SHADER_INLINE), shader str,
    /// alpha u8 (ALPHA_*), flags u8 (MATF_*), nparams u8 (<= 16),
    /// params [f32;4]*nparams, tex [u32;4]: a material whose look is game
    /// WGSL (docs/SDK3D.md "WGSL material contract"). A shader that fails
    /// to compile is logged and drawn with a default material.
    pub const MATERIAL_SHADER: u8 = 41;
    /// id u32, first u8, count u8, [f32;4]*count: update a shader
    /// material's params (or, on a standard one: 0 base, 1 emissive).
    pub const MATERIAL_PARAMS: u8 = 42;
    /// id u32, slot u8 (0..3), tex u32: a shader material's texture.
    pub const MATERIAL_TEXTURE: u8 = 43;
    /// id u32, parent u32 (0: the 3D root), mesh u32 (0: an empty group),
    /// material u32, pos [f32;3], rot [f32;4], scale [f32;3],
    /// flags u8 (NODEF_*), layers u32 (render layer bits; 0 = 1).
    /// VISIBLE and DESPAWN work on 3D nodes too.
    pub const SPAWN3D: u8 = 44;
    /// id u32, pos [f32;3], rot [f32;4], scale [f32;3]
    pub const TRANSFORM3D: u8 = 45;
    /// id u32, mesh u32 (0: keep), material u32 (0: keep)
    pub const SET_MESH3D: u8 = 46;
    /// id u32, parent u32, mesh u32, material u32, flags u8, layers u32,
    /// count u32, (pos [f32;3], rot [f32;4], scale [f32;3])*count: one
    /// group node of `count` copies drawn in one instanced draw.
    pub const INSTANCES3D: u8 = 47;
    /// id u32, first u32, count u32, (pos, rot, scale)*count: move some.
    pub const INSTANCES3D_SET: u8 = 48;
    /// id u32, parent u32, kind u8 (LIGHT_*), color [f32;4],
    /// intensity f32 (lux for the sun, lumens otherwise), range f32,
    /// radius f32, inner_deg f32, outer_deg f32, shadows u8 (sun: cascades
    /// 0..2; others: 0/1), shadow_distance f32, pos [f32;3], rot [f32;4]:
    /// a light node (lights look down their -Z).
    pub const LIGHT3D: u8 = 49;
    /// id u32 (a texture id), mode u8 (VIEW_*), scale f32 (of the main 3D
    /// target; 0: use w/h), w u32, h u32, flags u8 (VIEWF_*), clear [f32;4],
    /// layers u32, plane_y f32 (MIRROR), pos [f32;3], rot [f32;4],
    /// fov_y_deg f32: a secondary camera drawn into a texture before the
    /// main view. Send again to change; mode VIEW_OFF removes it.
    pub const VIEW3D: u8 = 50;
    /// id u32 (a texture id), w u32, h u32, clear [f32;4]: a paint target
    /// (8-bit sRGB RGBA) that the engine never clears.
    pub const PAINT_TARGET: u8 = 51;
    /// target u32, count u32, (uv [f32;2], size [f32;2] (uv units),
    /// angle f32, color [f32;4] (alpha = opacity), brush u32,
    /// seed u32, channel u8)*count: splat quads drawn into a paint target.
    pub const PAINT_STAMPS: u8 = 52;
    /// id u32 (>= 16), asset str: a brush (PNG; alpha, or luminance if
    /// opaque, is the mask).
    pub const PAINT_BRUSH: u8 = 53;
    /// target u32, region u32, rect [f32;4] (u0 v0 u1 v1): report this
    /// region's coverage per channel in the input (Input::paint).
    pub const PAINT_REGION: u8 = 54;
    /// target u32, color [f32;4]: refill (between rounds); coverage resets.
    pub const PAINT_CLEAR: u8 = 55;
    /// slot u8 (255: every slot), on u8, style u8 (AV3_*), view u8
    /// (AV3_BEHIND / AV3_FRONT), alpha f32 (body core opacity), rim f32,
    /// outline f32 (metres; 0 none), variant u8 (255: from the player),
    /// flags u8 (AV3F_*): the engine's sculpted, skinned 3D avatar posed
    /// from the player's keypoints. Hides the 2D avatars.
    pub const AVATAR3D: u8 = 56;
    /// slot u8, pos [f32;3] (between the feet, on the ground), rot [f32;4],
    /// scale f32 (1: the player's own size), follow f32 (metres the avatar
    /// moves across for the player crossing the whole camera image; 0:
    /// pinned): where a player's avatar (or card) stands in the world.
    pub const AVATAR3D_PLACE: u8 = 57;
    /// node u32, slot u8 (255: detach), joint u8 (JOINT_*), offset [f32;3]
    /// (metres, in the joint's frame), flags u8 (ATTACHF_*): a 3D node
    /// that follows a player's body (gloves, a balloon, a glow).
    pub const ATTACH3D: u8 = 58;
    /// slot u8 (255: every slot), mode u8 (CARD_*), height f32 (metres;
    /// 0: from the player), outline f32 (px, player colour), shadow f32
    /// (opacity), rim f32, paint u32 (a paint target on the card; 0 none):
    /// the player's relit camera cut-out standing in the scene.
    pub const PLAYER_CARD: u8 = 59;
    /// from_sun u8, key_dir [f32;3], key_col [f32;4], sky [f32;4],
    /// ground [f32;4], wrap f32: how the cut-outs are relit (from_sun: the
    /// scene's first sun and ambient; the rest is then ignored).
    pub const PLAYER_CARD_LIGHT: u8 = 60;

    pub const FOG_OFF: u8 = 0;
    pub const FOG_LINEAR: u8 = 1;
    pub const FOG_EXP: u8 = 2;
    pub const FOG_EXP2: u8 = 3;
    pub const FOG_ATMOSPHERIC: u8 = 4;

    pub const TONEMAP_NONE: u8 = 0;
    pub const TONEMAP_REINHARD: u8 = 1;
    pub const TONEMAP_ACES: u8 = 2;
    pub const TONEMAP_AGX: u8 = 3;
    pub const TONEMAP_TONY: u8 = 4;
    pub const TONEMAP_BLENDER: u8 = 5;

    pub const TEXSRC_ASSET: u8 = 0;
    pub const TEXSRC_RGBA8: u8 = 1;
    /// Texture flags: sRGB colour (else linear data), repeat (else clamp),
    /// nearest (else linear filtering).
    pub const TEXF_SRGB: u8 = 1;
    pub const TEXF_REPEAT: u8 = 2;
    pub const TEXF_NEAREST: u8 = 4;
    /// Engine textures, usable wherever a texture id goes: plain white,
    /// black, a tiling RGBA value-noise (4 octaves, one per channel), and
    /// each player's cut-out (rgb + matte; +slot).
    pub const TEX_WHITE: u32 = 0xFFFF_FF00;
    pub const TEX_BLACK: u32 = 0xFFFF_FF01;
    pub const TEX_NOISE: u32 = 0xFFFF_FF02;
    pub const TEX_PLAYER_CARD: u32 = 0xFFFF_FF10;

    pub const MESHF_UV: u8 = 1;
    pub const MESHF_UV1: u8 = 2;
    pub const MESHF_COLOR: u8 = 4;
    pub const MESHF_TANGENT: u8 = 8;
    /// Have the engine generate tangents (needs uvs).
    pub const MESHF_GEN_TANGENTS: u8 = 16;

    pub const ALPHA_OPAQUE: u8 = 0;
    pub const ALPHA_MASK: u8 = 1;
    pub const ALPHA_BLEND: u8 = 2;
    pub const ALPHA_PREMULTIPLIED: u8 = 3;
    pub const ALPHA_ADD: u8 = 4;
    pub const ALPHA_MULTIPLY: u8 = 5;

    /// Material flags: unlit (standard), double-sided, no fog, no depth
    /// write, no depth test (drawn over everything), has a vertex function
    /// (shader materials: the game's WGSL defines dad_vertex).
    pub const MATF_UNLIT: u8 = 1;
    pub const MATF_DOUBLE_SIDED: u8 = 2;
    pub const MATF_NO_FOG: u8 = 4;
    pub const MATF_NO_DEPTH_WRITE: u8 = 8;
    pub const MATF_NO_DEPTH_TEST: u8 = 16;
    pub const MATF_VERTEX: u8 = 32;

    pub const SHADER_ASSET: u8 = 0;
    pub const SHADER_INLINE: u8 = 1;

    /// Node flags: visible, casts / receives shadows, never culled (for
    /// meshes a vertex shader moves outside their bounds).
    pub const NODEF_VISIBLE: u8 = 1;
    pub const NODEF_CAST_SHADOW: u8 = 2;
    pub const NODEF_RECEIVE_SHADOW: u8 = 4;
    pub const NODEF_NO_CULL: u8 = 8;
    pub const NODEF_DEFAULT: u8 = NODEF_VISIBLE | NODEF_CAST_SHADOW | NODEF_RECEIVE_SHADOW;
    /// A parent id (SPAWN3D, INSTANCES3D, LIGHT3D): the main camera, so
    /// the node moves with it (full-screen composite quads, a headlight).
    pub const PARENT_CAMERA: u32 = 0xFFFF_FFFF;

    pub const LIGHT_SUN: u8 = 0;
    pub const LIGHT_POINT: u8 = 1;
    pub const LIGHT_SPOT: u8 = 2;

    pub const VIEW_OFF: u8 = 0;
    /// Same pose and lens as the main camera (e.g. a low-resolution pass).
    pub const VIEW_FOLLOW: u8 = 1;
    /// The main camera mirrored in the plane y = plane_y (a planar
    /// reflection; sample it at (screen_uv.x, 1 - screen_uv.y)).
    pub const VIEW_MIRROR: u8 = 2;
    /// Its own pose (pos, rot, fov).
    pub const VIEW_FREE: u8 = 3;
    /// View flags: HDR target (else 8-bit sRGB), a depth prepass (shader
    /// materials drawn in this view can read the depth: dad_scene_depth).
    pub const VIEWF_HDR: u8 = 1;
    pub const VIEWF_DEPTH: u8 = 2;
    /// Bits 4-5 of a view's flags: which main camera (CAMERA3D_VIEW's
    /// index, 0..3) a VIEW_FOLLOW or VIEW_MIRROR view follows, and whose
    /// part of the screen its `scale` is of (its aspect is that part's).
    /// 0, the default, is the main camera. (Split screen: a following view
    /// per camera.)
    pub const VIEWF_CAMERA_SHIFT: u8 = 4;
    pub const VIEWF_CAMERA: u8 = 0x30;

    /// Paint brushes (PAINT_STAMPS): a soft disc, a splat (seeded lobes
    /// and droplets), a drip (a run down the texture's v), and game
    /// brushes (PAINT_BRUSH ids from 16).
    pub const BRUSH_DISC: u32 = 0;
    pub const BRUSH_SPLAT: u32 = 1;
    pub const BRUSH_DRIP: u32 = 2;
    /// Paint channels: 0..7 counted for coverage; NONE paints without
    /// counting; ERASE restores the clear colour.
    pub const CHANNEL_NONE: u8 = 255;
    pub const CHANNEL_ERASE: u8 = 254;

    /// Avatar styles (AVATAR3D): a plain sculpted body, the hiker (a
    /// backpack; `AV3_EXPLORER` keeps its old name and value for
    /// compatibility), the flyer (wings along the arms), the boxer
    /// (gloves, headband), the painter (cap, overalls, a paint bucket).
    pub const AV3_PLAIN: u8 = 0;
    pub const AV3_EXPLORER: u8 = 1;
    pub const AV3_FLYER: u8 = 2;
    pub const AV3_BOXER: u8 = 3;
    pub const AV3_PAINTER: u8 = 4;
    pub const AV3_BEHIND: u8 = 0;
    pub const AV3_FRONT: u8 = 1;
    /// Avatar flags: casts a shadow, a contact shadow under the feet.
    pub const AV3F_SHADOW: u8 = 1;
    pub const AV3F_CONTACT: u8 = 2;
    /// Seated (a sled, a kart): AVATAR3D_PLACE's point is the seat under
    /// the hips; the legs lie forward along the seat whatever the player's
    /// legs do (bent a little at the knee, soles forward), the hips square
    /// to it; the upper body is still the player's (a body turn shows).
    /// (No contact shadow wanted: leave AV3F_CONTACT off.)
    pub const AV3F_SIT: u8 = 4;
    /// With AV3F_SIT: the hands hold the seat's sides (about 0.6 m apart,
    /// just ahead of the hips), the arms posed to reach them.
    pub const AV3F_SIT_HOLD: u8 = 8;
    /// The avatar's finish (the flags' high four bits): how the body is
    /// drawn, to match the game's art. Realistic by default.
    pub const AV3F_REALISTIC: u8 = 0 << 4;
    /// Cel-shaded with bold ink outlines and halftone shadows.
    pub const AV3F_COMIC: u8 = 1 << 4;
    /// Faceted low-poly planes, matte.
    pub const AV3F_LOWPOLY: u8 = 2 << 4;
    /// A see-through figure of starlight, glowing from within.
    pub const AV3F_STARLIGHT: u8 = 3 << 4;
    /// A dark figure traced in glowing neon edges.
    pub const AV3F_NEON: u8 = 4 << 4;
    /// Hard-edged blocks, like a toy-built city.
    pub const AV3F_BLOCKY: u8 = 5 << 4;

    /// Body joints (ATTACH3D, Input::avatar3d). Left/right as the pose's.
    pub const JOINT_HEAD: u8 = 0;
    pub const JOINT_CHEST: u8 = 1;
    pub const JOINT_HIPS: u8 = 2;
    pub const JOINT_LEFT_SHOULDER: u8 = 3;
    pub const JOINT_RIGHT_SHOULDER: u8 = 4;
    pub const JOINT_LEFT_ELBOW: u8 = 5;
    pub const JOINT_RIGHT_ELBOW: u8 = 6;
    pub const JOINT_LEFT_WRIST: u8 = 7;
    pub const JOINT_RIGHT_WRIST: u8 = 8;
    pub const JOINT_LEFT_KNEE: u8 = 9;
    pub const JOINT_RIGHT_KNEE: u8 = 10;
    pub const JOINT_LEFT_ANKLE: u8 = 11;
    pub const JOINT_RIGHT_ANKLE: u8 = 12;
    pub const JOINTS: usize = 13;
    /// Attach flags: follow the joint's rotation too (else position only).
    pub const ATTACHF_ROTATE: u8 = 1;
    /// On a wrist joint: follow the hand's centre (the palm) instead, the
    /// wrist moved on along the forearm by HAND_OF_FOREARM of its length;
    /// the offset is added in world space (something held in the hand).
    pub const ATTACHF_HAND: u8 = 2;
    /// The palm's centre past the wrist, as a share of the forearm (every
    /// 3D avatar design: about 0.065 m on a 0.215 m forearm).
    pub const HAND_OF_FOREARM: f32 = 0.3;

    pub const CARD_OFF: u8 = 0;
    /// The relit camera cut-out.
    pub const CARD_CUTOUT: u8 = 1;
    /// The matte only, as a dark silhouette with a player-colour rim.
    pub const CARD_SILHOUETTE: u8 = 2;

    /// Seats modes. OPEN: between rounds; every spot shows, empty seats
    /// can be taken. ROUND: playing; only empty seats' spots show (faint),
    /// and can be taken. HIDDEN: no spots, no joining.
    pub const SEATS_HIDDEN: u8 = 0;
    pub const SEATS_OPEN: u8 = 1;
    pub const SEATS_ROUND: u8 = 2;

    /// Avatar types (AVATAR_TYPE). 2D: the cartoon character, a shaded
    /// figure in each player's colours, a translucent glowing figure.
    pub const AVATAR_CARTOON: u8 = 0;
    pub const AVATAR_DANCER: u8 = 1;
    pub const AVATAR_MANNEQUIN: u8 = 2;
    /// 3D (a rigged character in each player's fingerprint): a dark suit
    /// with glowing lines, bold comic ink, liquid chrome, faceted glass, a
    /// swarm of glowing particles, a black silhouette with a bright rim.
    pub const AVATAR_NEON_SUIT: u8 = 3;
    pub const AVATAR_COMIC_INK: u8 = 4;
    pub const AVATAR_CHROME: u8 = 5;
    pub const AVATAR_CRYSTAL: u8 = 6;
    pub const AVATAR_PARTICLE_SWARM: u8 = 7;
    pub const AVATAR_SHADOW_DANCER: u8 = 8;
    /// Soft vinyl in the player's own outfit colours.
    pub const AVATAR_TOY: u8 = 9;

    pub const KIND_EMPTY: u8 = 0;
    pub const KIND_MESH: u8 = 1;
    pub const KIND_TEXT: u8 = 2;
    pub const KIND_IMAGE: u8 = 3;

    pub const MUSIC_PAUSE: u8 = 0;
    pub const MUSIC_RESUME: u8 = 1;
    pub const MUSIC_STOP: u8 = 2;
    pub const MUSIC_VOLUME: u8 = 3;
}

/// Little-endian writer.
#[derive(Default)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.buf.push(v);
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
        self
    }
    pub fn f32s(&mut self, v: &[f32]) -> &mut Self {
        for x in v {
            self.f32(*x);
        }
        self
    }
}

/// Little-endian reader; out-of-range reads return zero (a malformed
/// buffer cannot crash the core).
pub struct Reader<'a> {
    pub data: &'a [u8],
    pub at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }
    pub fn done(&self) -> bool {
        self.at >= self.data.len()
    }
    fn take(&mut self, n: usize) -> &'a [u8] {
        let end = (self.at + n).min(self.data.len());
        let s = &self.data[self.at.min(end)..end];
        self.at = self.at.saturating_add(n);
        s
    }
    pub fn u8(&mut self) -> u8 {
        self.take(1).first().copied().unwrap_or(0)
    }
    pub fn u32(&mut self) -> u32 {
        let b = self.take(4);
        if b.len() == 4 {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            0
        }
    }
    pub fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }
    pub fn str(&mut self) -> &'a str {
        let n = self.u32() as usize;
        core::str::from_utf8(self.take(n)).unwrap_or("")
    }
}

/// One frame's input, as both sides see it.
#[derive(Clone, Default)]
pub struct Input {
    /// Game time (s; stops while the core is paused, e.g. to cool down).
    pub time: f32,
    pub dt: f32,
    pub flags: u32,
    /// The play field in world units (1080 high; width follows the TV).
    pub field: [f32; 2],
    /// Per slot: joints in world units (1080 high, origin at the centre)
    /// with visibility, or None.
    pub players: [Option<[[f32; 3]; LANDMARKS]>; MAX_PLAYERS],
    /// Buttons pressed this frame (node ids).
    pub pressed: Vec<u32>,
    /// Button hover state: (node, progress 0..1, hovered).
    pub buttons: Vec<(u32, f32, bool)>,
    /// Gestures this frame: (kind, slot).
    pub gestures: Vec<(u8, u8)>,
    /// Music playback positions: (handle, seconds, playing).
    pub music: Vec<(u32, f32, bool)>,
    /// The players' own music (core import service): bumped on change.
    pub user_music: UserMusic,
    /// Start options for the game ("key=value key2=value2"; tests, demos).
    pub args: String,
    /// The phone's thermal level: 0 normal, 1 warm (ease effects off),
    /// 2 paused to cool down.
    pub thermal_level: u8,
    /// Per slot: the player's look, measured by the core (pose/looks.rs).
    pub looks: [Option<PlayerLook>; MAX_PLAYERS],
    /// The avatars' detail level (5 everything .. 1 flat; 0 from an older
    /// core), chosen by the core's thermal governor: games may scale their
    /// own effects with it.
    pub avatar_detail: u8,
    /// 3D tier: each PAINT_REGION's coverage (4 times a second).
    pub paint: Vec<PaintCoverage>,
    /// 3D tier: shader materials whose WGSL failed (drawn with the
    /// default material instead), reported once each.
    pub material_errors: Vec<u32>,
    /// 3D tier: per slot, where the engine drew that player's 3D avatar
    /// (or card) last frame: op::JOINTS world positions (metres).
    pub avatar3d: [Option<[[f32; 3]; op::JOINTS]>; MAX_PLAYERS],
    /// The core's frame load: the share of recent frames (smoothed over
    /// ~1 s) that missed the pacing deadline (a frame more than 1.5x the
    /// pace after the last: the camera's 1/30 s on the phone, 1/60 s on a
    /// desktop). 0: every frame on time; 0.5: every other one late; 1:
    /// none keeps up. Waiting for the camera never counts. 0 from an older
    /// core (no signal).
    pub frame_load: f32,
    /// Profiles: per slot, (guess, confirmed). `guess` is the family
    /// profile the core thinks the player is from their look (PROFILE_NONE
    /// if unsure); `confirmed` is who they said they are (op::IDENTIFY: an
    /// id or PROFILE_GUEST; PROFILE_NONE until then).
    pub identity: [(u32, u32); MAX_PLAYERS],
    /// Profiles: the family's profiles on this device (at most FAMILY_MAX).
    pub family: Vec<FamilyProfile>,
    /// Profiles: saved values answering op::SAVE_LOAD (once each).
    pub saves: Vec<SaveBlock>,
    /// Touch and mouse (an extra beside the players' hands): where the
    /// mouse is or a finger is down, in world units. None: no pointer
    /// (DeX's mouse on the phone shows only while pressed), or an older
    /// core.
    pub pointer: Option<[f32; 2]>,
    /// A tap or click this frame that no button took (a button's press
    /// arrives in `pressed`, at once, like a finished hold): where, in
    /// world units. For games whose scene itself is tappable.
    pub tap: Option<[f32; 2]>,
    /// The values this game kept with op::MEMO_SET since the app started
    /// (in memory only), on its first frame each time it's opened (empty on
    /// other frames, and from an older core).
    pub memo: Vec<(String, String)>,
}

/// At most this many session values a game keeps (op::MEMO_SET), each key
/// a save key (save_key_ok) and each value up to MEMO_VALUE_MAX bytes.
pub const MEMO_KEYS_MAX: usize = 64;
pub const MEMO_VALUE_MAX: usize = 256;

/// The pointer block's size on the wire (Input::pointer, Input::tap).
pub const POINTER_BYTES: usize = 1 + 4 * 4;
/// An empty session memory block on the wire (Input::memo: its count).
pub const MEMO_EMPTY_BYTES: usize = 4;

/// One family profile, as a game may show it: a name (may be empty: the
/// game then shows the picture) and enough of the person's likeness to
/// draw a little portrait. Colours are sRGB 0..1.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct FamilyProfile {
    pub id: u32,
    pub name: String,
    /// Their favourite colour, if they chose one (a quick profile).
    pub colour: Option<[f32; 3]>,
    pub skin: [f32; 3],
    pub hair: [f32; 3],
    pub top: [f32; 3],
    pub long_hair: bool,
    /// The personality they wore: always "" since personalities were
    /// removed (2026-11-16). Kept on the wire so games built against it
    /// (number-garden's who.rs) still read the family list.
    pub persona: String,
}

/// A profile's saved values for this game (op::SAVE_LOAD's answer).
#[derive(Clone, Default, PartialEq, Debug)]
pub struct SaveBlock {
    pub profile: u32,
    pub values: Vec<(String, String)>,
}

/// A save key the core accepts: 1..=SAVE_KEY_MAX of [A-Za-z0-9_.-].
pub fn save_key_ok(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= SAVE_KEY_MAX
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// How much of a paint region each channel covers (0..1 of its texels).
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct PaintCoverage {
    pub target: u32,
    pub region: u32,
    pub channels: [f32; 8],
}

/// What a player looks like, from the camera (the core's player
/// fingerprint): the colours they wear and their build. Colours are sRGB
/// 0..1; proportions are in torso lengths.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct PlayerLook {
    pub shirt: [f32; 3],
    pub trousers: [f32; 3],
    pub skin: [f32; 3],
    pub hair: [f32; 3],
    /// Shoulder width, arm, leg, height (nose to ankles).
    pub proportions: [f32; 4],
    /// Bumped when the colours change noticeably.
    pub version: u32,
}

/// The players' own imported music. When `ready`, the package assets
/// "user:music" (audio) and "user:chart:easy|normal|hard" (charts) exist.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct UserMusic {
    pub version: u32,
    pub ready: bool,
    pub title: String,
    /// Import progress or error, for display.
    pub status: String,
}

impl Input {
    pub fn encode(&self, w: &mut Writer) {
        w.u32(PROTOCOL_VERSION)
            .f32(self.time)
            .f32(self.dt)
            .u32(self.flags)
            .f32(self.field[0])
            .f32(self.field[1]);
        for slot in &self.players {
            match slot {
                Some(joints) => {
                    w.u8(1);
                    for j in joints {
                        w.f32s(j);
                    }
                }
                None => {
                    w.u8(0);
                }
            }
        }
        w.u32(self.pressed.len() as u32);
        for &p in &self.pressed {
            w.u32(p);
        }
        w.u32(self.buttons.len() as u32);
        for &(n, p, h) in &self.buttons {
            w.u32(n).f32(p).u8(h as u8);
        }
        w.u32(self.gestures.len() as u32);
        for &(k, s) in &self.gestures {
            w.u8(k).u8(s);
        }
        w.u32(self.music.len() as u32);
        for &(h, t, p) in &self.music {
            w.u32(h).f32(t).u8(p as u8);
        }
        let u = &self.user_music;
        w.u32(u.version)
            .u8(u.ready as u8)
            .str(&u.title)
            .str(&u.status);
        w.str(&self.args);
        w.u8(self.thermal_level);
        for slot in &self.looks {
            match slot {
                Some(l) => {
                    w.u8(1);
                    for v in l
                        .shirt
                        .iter()
                        .chain(&l.trousers)
                        .chain(&l.skin)
                        .chain(&l.hair)
                        .chain(&l.proportions)
                    {
                        w.f32(*v);
                    }
                    w.u32(l.version);
                }
                None => {
                    w.u8(0);
                }
            }
        }
        w.u8(self.avatar_detail);
        // 3D tier (appended: an older module stops reading before these).
        w.u32(self.paint.len() as u32);
        for p in &self.paint {
            w.u32(p.target).u32(p.region).f32s(&p.channels);
        }
        w.u32(self.material_errors.len() as u32);
        for &m in &self.material_errors {
            w.u32(m);
        }
        for slot in &self.avatar3d {
            match slot {
                Some(joints) => {
                    w.u8(1);
                    for j in joints {
                        w.f32s(j);
                    }
                }
                None => {
                    w.u8(0);
                }
            }
        }
        w.f32(self.frame_load);
        // Profiles and saves (appended after frame_load, likewise).
        for &(guess, confirmed) in &self.identity {
            w.u32(guess).u32(confirmed);
        }
        let family = &self.family[..self.family.len().min(FAMILY_MAX)];
        w.u32(family.len() as u32);
        for p in family {
            w.u32(p.id)
                .str(&p.name)
                .u8(p.colour.is_some() as u8)
                .f32s(&p.colour.unwrap_or_default());
            w.f32s(&p.skin)
                .f32s(&p.hair)
                .f32s(&p.top)
                .u8(p.long_hair as u8)
                .str(&p.persona);
        }
        w.u32(self.saves.len() as u32);
        for b in &self.saves {
            w.u32(b.profile).u32(b.values.len() as u32);
            for (k, v) in &b.values {
                w.str(k).str(v);
            }
        }
        // Touch and mouse (appended after the saves, likewise).
        w.u8(self.pointer.is_some() as u8 | (self.tap.is_some() as u8) << 1);
        w.f32s(&self.pointer.unwrap_or_default())
            .f32s(&self.tap.unwrap_or_default());
        // The session memory (appended after the pointer, likewise).
        let memo = &self.memo[..self.memo.len().min(MEMO_KEYS_MAX)];
        w.u32(memo.len() as u32);
        for (k, v) in memo {
            w.str(k).str(v);
        }
    }

    pub fn decode(r: &mut Reader) -> Option<Input> {
        if r.u32() != PROTOCOL_VERSION {
            return None;
        }
        let mut input = Input {
            time: r.f32(),
            dt: r.f32(),
            flags: r.u32(),
            field: [r.f32(), r.f32()],
            ..Default::default()
        };
        for slot in input.players.iter_mut() {
            if r.u8() == 1 {
                let mut joints = [[0.0; 3]; LANDMARKS];
                for j in joints.iter_mut() {
                    *j = [r.f32(), r.f32(), r.f32()];
                }
                *slot = Some(joints);
            }
        }
        for _ in 0..r.u32().min(256) {
            input.pressed.push(r.u32());
        }
        for _ in 0..r.u32().min(256) {
            input.buttons.push((r.u32(), r.f32(), r.u8() != 0));
        }
        for _ in 0..r.u32().min(256) {
            input.gestures.push((r.u8(), r.u8()));
        }
        for _ in 0..r.u32().min(64) {
            input.music.push((r.u32(), r.f32(), r.u8() != 0));
        }
        input.user_music = UserMusic {
            version: r.u32(),
            ready: r.u8() != 0,
            title: r.str().into(),
            status: r.str().into(),
        };
        input.args = r.str().into();
        input.thermal_level = r.u8();
        for slot in input.looks.iter_mut() {
            if r.u8() == 1 {
                let mut f = || [r.f32(), r.f32(), r.f32()];
                let (shirt, trousers, skin, hair) = (f(), f(), f(), f());
                let proportions = [r.f32(), r.f32(), r.f32(), r.f32()];
                *slot = Some(PlayerLook {
                    shirt,
                    trousers,
                    skin,
                    hair,
                    proportions,
                    version: r.u32(),
                });
            }
        }
        input.avatar_detail = r.u8();
        // 3D tier (absent from an older core: the counts read as zero).
        for _ in 0..r.u32().min(256) {
            let (target, region) = (r.u32(), r.u32());
            let mut channels = [0.0; 8];
            for c in channels.iter_mut() {
                *c = r.f32();
            }
            input.paint.push(PaintCoverage {
                target,
                region,
                channels,
            });
        }
        for _ in 0..r.u32().min(256) {
            input.material_errors.push(r.u32());
        }
        for slot in input.avatar3d.iter_mut() {
            if r.u8() == 1 {
                let mut joints = [[0.0; 3]; op::JOINTS];
                for j in joints.iter_mut() {
                    *j = [r.f32(), r.f32(), r.f32()];
                }
                *slot = Some(joints);
            }
        }
        input.frame_load = r.f32();
        // Profiles and saves (absent from an older core: all zero/empty).
        for id in input.identity.iter_mut() {
            *id = (r.u32(), r.u32());
        }
        for _ in 0..r.u32().min(FAMILY_MAX as u32) {
            fn v3(r: &mut Reader) -> [f32; 3] {
                [r.f32(), r.f32(), r.f32()]
            }
            let (id, name) = (r.u32(), r.str().to_string());
            let has_colour = r.u8() != 0;
            let colour = Some(v3(r)).filter(|_| has_colour);
            let (skin, hair, top) = (v3(r), v3(r), v3(r));
            let long_hair = r.u8() != 0;
            input.family.push(FamilyProfile {
                id,
                name,
                colour,
                skin,
                hair,
                top,
                long_hair,
                persona: r.str().to_string(),
            });
        }
        for _ in 0..r.u32().min(64) {
            let profile = r.u32();
            let n = r.u32().min(SAVE_KEYS_MAX as u32 * 2);
            let values = (0..n)
                .map(|_| (r.str().to_string(), r.str().to_string()))
                .collect();
            input.saves.push(SaveBlock { profile, values });
        }
        // Touch and mouse (absent from an older core: none).
        let has = r.u8();
        let (pointer, tap) = ([r.f32(), r.f32()], [r.f32(), r.f32()]);
        input.pointer = Some(pointer).filter(|_| has & 1 != 0);
        input.tap = Some(tap).filter(|_| has & 2 != 0);
        // Session memory (absent from an older core: none).
        for _ in 0..r.u32().min(MEMO_KEYS_MAX as u32) {
            let (k, v) = (r.str().to_string(), r.str().to_string());
            input.memo.push((k, v));
        }
        Some(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_round_trips() {
        let mut i = Input {
            time: 1.5,
            dt: 0.033,
            flags: FLAG_CAMERA,
            ..Default::default()
        };
        let mut j = [[0.0; 3]; LANDMARKS];
        j[15] = [10.0, -20.0, 0.9];
        i.players[2] = Some(j);
        i.pressed.push(7);
        i.buttons.push((7, 0.5, true));
        i.gestures.push((GESTURE_JUMP, 2));
        i.music.push((1, 12.25, true));
        i.thermal_level = 1;
        i.avatar_detail = 4;
        i.looks[1] = Some(PlayerLook {
            shirt: [0.1, 0.2, 0.3],
            hair: [0.5, 0.4, 0.3],
            proportions: [0.8, 1.1, 1.6, 3.0],
            version: 4,
            ..Default::default()
        });
        let mut w = Writer::default();
        i.encode(&mut w);
        let o = Input::decode(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(o.time, 1.5);
        assert_eq!(o.players[2].unwrap()[15], [10.0, -20.0, 0.9]);
        assert!(o.players[0].is_none());
        assert_eq!(o.pressed, vec![7]);
        assert_eq!(o.buttons, vec![(7, 0.5, true)]);
        assert_eq!(o.gestures, vec![(GESTURE_JUMP, 2)]);
        assert_eq!(o.music, vec![(1, 12.25, true)]);
        assert_eq!(o.thermal_level, 1);
        assert_eq!(o.avatar_detail, 4);
        assert_eq!(o.looks[1], i.looks[1]);
        assert!(o.looks[0].is_none());
    }

    #[test]
    fn input_3d_round_trips_and_old_input_reads_empty() {
        let mut i = Input {
            flags: FLAG_3D,
            frame_load: 0.75,
            ..Default::default()
        };
        i.paint.push(PaintCoverage {
            target: 3,
            region: 1,
            channels: [0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.125],
        });
        i.material_errors.push(9);
        let mut j = [[0.0; 3]; op::JOINTS];
        j[op::JOINT_LEFT_WRIST as usize] = [0.4, 1.2, -0.3];
        i.avatar3d[1] = Some(j);
        let mut w = Writer::default();
        i.encode(&mut w);
        let o = Input::decode(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(o.paint, i.paint);
        assert_eq!(o.material_errors, vec![9]);
        assert_eq!(
            o.avatar3d[1].unwrap()[op::JOINT_LEFT_WRIST as usize],
            [0.4, 1.2, -0.3]
        );
        assert!(o.avatar3d[0].is_none());
        // An input block from an older core ends at avatar_detail.
        // (paint: count + one 40-byte entry; errors: count + one; four
        // avatar flags + one slot's joints)
        assert_eq!(o.frame_load, 0.75);
        // (… and frame_load's 4 bytes, and the profiles' identity, family
        // and saves after it)
        let n = w.buf.len()
            - (4 + 40 + 4 + 4 + 4 + op::JOINTS * 12 + 4)
            - (MAX_PLAYERS * 8 + 4 + 4)
            - POINTER_BYTES
            - MEMO_EMPTY_BYTES;
        let old = Input::decode(&mut Reader::new(&w.buf[..n])).unwrap();
        assert!(
            old.paint.is_empty()
                && old.material_errors.is_empty()
                && old.avatar3d.iter().all(|a| a.is_none())
                && old.frame_load == 0.0
        );
    }

    #[test]
    fn profiles_and_saves_round_trip_and_old_input_reads_none() {
        let mut i = Input {
            flags: FLAG_PROFILES,
            frame_load: 0.25,
            ..Default::default()
        };
        i.identity[1] = (3, PROFILE_NONE);
        i.identity[2] = (0, PROFILE_GUEST);
        i.family.push(FamilyProfile {
            id: 3,
            name: "Maya".into(),
            colour: Some([0.2, 0.6, 1.0]),
            skin: [0.6, 0.45, 0.35],
            hair: [0.1, 0.05, 0.02],
            top: [0.9, 0.2, 0.3],
            long_hair: true,
            persona: "Wizard".into(),
        });
        i.family.push(FamilyProfile {
            id: 4,
            ..Default::default()
        });
        i.saves.push(SaveBlock {
            profile: 3,
            values: vec![
                ("skills".into(), "0:4;1:2".into()),
                ("seeds".into(), "12".into()),
            ],
        });
        i.saves.push(SaveBlock {
            profile: 4,
            values: vec![],
        });
        let mut w = Writer::default();
        i.encode(&mut w);
        let o = Input::decode(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(o.identity, i.identity);
        assert_eq!(o.family, i.family);
        assert_eq!(o.saves, i.saves);
        assert_eq!(o.frame_load, 0.25);
        // An input block from a core before profiles ends at frame_load.
        let mut old = Input {
            frame_load: 0.25,
            ..Default::default()
        };
        let mut w = Writer::default();
        old.encode(&mut w);
        let n = w.buf.len() - (MAX_PLAYERS * 8 + 4 + 4) - POINTER_BYTES - MEMO_EMPTY_BYTES;
        old = Input::decode(&mut Reader::new(&w.buf[..n])).unwrap();
        assert_eq!(old.frame_load, 0.25);
        assert!(
            old.identity
                .iter()
                .all(|&(g, c)| g == PROFILE_NONE && c == PROFILE_NONE)
        );
        assert!(old.family.is_empty() && old.saves.is_empty());
    }

    #[test]
    fn pointer_round_trips_and_old_input_reads_none() {
        let i = Input {
            pointer: Some([120.0, -40.5]),
            tap: Some([-300.0, 200.0]),
            ..Default::default()
        };
        let mut w = Writer::default();
        i.encode(&mut w);
        let o = Input::decode(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!((o.pointer, o.tap), (i.pointer, i.tap));
        // A mouse over the window, nothing tapped.
        let i = Input {
            pointer: Some([1.0, 2.0]),
            ..Default::default()
        };
        let mut w = Writer::default();
        i.encode(&mut w);
        let o = Input::decode(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!((o.pointer, o.tap), (Some([1.0, 2.0]), None));
        // An input block from a core before the pointer ends at the saves.
        let n = w.buf.len() - POINTER_BYTES - MEMO_EMPTY_BYTES;
        let old = Input::decode(&mut Reader::new(&w.buf[..n])).unwrap();
        assert_eq!((old.pointer, old.tap), (None, None));
    }

    #[test]
    fn memo_round_trips_and_old_input_reads_none() {
        let i = Input {
            tap: Some([1.0, 2.0]),
            memo: vec![
                ("card.pond".into(), "creek".into()),
                ("card.played".into(), "1".into()),
            ],
            ..Default::default()
        };
        let mut w = Writer::default();
        i.encode(&mut w);
        let o = Input::decode(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(o.memo, i.memo);
        assert_eq!(o.tap, Some([1.0, 2.0]));
        // An input block from a core before the memo ends at the pointer.
        let i = Input {
            tap: Some([1.0, 2.0]),
            ..Default::default()
        };
        let mut w = Writer::default();
        i.encode(&mut w);
        let old =
            Input::decode(&mut Reader::new(&w.buf[..w.buf.len() - MEMO_EMPTY_BYTES])).unwrap();
        assert!(old.memo.is_empty());
        assert_eq!(old.tap, Some([1.0, 2.0]));
    }

    #[test]
    fn save_keys_are_short_and_plain() {
        assert!(save_key_ok("skills") && save_key_ok("buddy.hat-2_x"));
        assert!(
            !save_key_ok("")
                && !save_key_ok("a=b")
                && !save_key_ok("two words")
                && !save_key_ok("line\nbreak")
        );
        assert!(!save_key_ok(&"k".repeat(SAVE_KEY_MAX + 1)));
    }

    #[test]
    fn short_buffers_read_as_zero() {
        let mut r = Reader::new(&[1, 2]);
        assert_eq!(r.u32(), 0);
        assert_eq!(r.str(), "");
    }
}
