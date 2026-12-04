//! Body-pose input.
//!
//! Pose sources (the Android camera via JNI, a desktop webcam via UDP, or
//! the built-in simulator) all drop raw frames into a single shared inbox
//! with [`submit_frame`]. Every Bevy frame, [`ingest_frames`] takes the
//! latest frame, maps it from normalized camera coordinates into world
//! space, matches each detected body to a stable player slot (MediaPipe
//! does not keep person order between frames) and smooths every joint with
//! a One-Euro filter, into [`Tracked`]: everyone the camera follows.
//!
//! Game code only ever reads the [`Players`] resource: who is *playing*,
//! which seats.rs derives from [`Tracked`] each frame (everyone on the home
//! screen; in a game, only the players seated in it).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32};

use bevy::prelude::*;
use bevy::window::PrimaryWindow;

// Where the camera looks: auto-exposure metering, the "tip the phone
// down" hint.
pub mod aim;
mod filter;
pub mod looks;
// The camera pipeline's frame downscale.
pub mod posture;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub(crate) mod scale;
pub mod sim;
// The pose pipeline's pure parts (rustpipe/ runs them on Android): MoveNet
// decoding (quantized NPU heads, float LiteRT heads), latency-priority
// exposure, colour sampling, recordings; tested on any platform.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod blazepose;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod exposure;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod movenet;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod movenet_float;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub(crate) mod replay;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod sampler;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod sides;
// Left / right: every shared stage against its mirror image.
#[cfg(test)]
mod symmetry;

#[cfg(target_os = "android")]
pub mod android;
#[cfg(target_os = "android")]
pub(crate) mod rustpipe;
#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
mod udp;
// Laptop play: the webcam and pose models in the engine (DAD_CAMERA).
#[cfg(windows)]
mod desktop;

/// The desktop camera pipeline's timing summary (DAD_STATS), while it runs.
pub fn camera_pipeline_stats() -> Option<String> {
    #[cfg(windows)]
    return desktop::stats_line();
    #[cfg(not(windows))]
    None
}

/// The engine's own webcam was asked for (DAD_CAMERA, not `none`): the
/// desktop simulator never stands in for players, not even before the
/// camera's first frame.
pub fn camera_expected() -> bool {
    static EXPECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXPECTED.get_or_init(|| {
        cfg!(windows)
            && std::env::var("DAD_CAMERA")
                .is_ok_and(|v| !v.is_empty() && !v.eq_ignore_ascii_case("none"))
    })
}

use filter::{OneEuro2, OneEuroParams};

/// MediaPipe Pose Landmarker reports 33 landmarks per person.
pub const LANDMARK_COUNT: usize = 33;
/// Floats per landmark in the flat wire format: x, y, visibility.
// The browser build has no camera source, only the simulator.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub const FLOATS_PER_LANDMARK: usize = 3;
pub const MAX_PLAYERS: usize = 4;

/// World height is fixed; world width follows the window's aspect ratio.
pub const WORLD_HEIGHT: f32 = 1080.0;

/// MediaPipe landmark indices used by the game. "Left" is the person's own
/// left side.
pub mod landmark {
    pub const NOSE: usize = 0;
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

    /// Shoulders and hips: the joints used to locate a body.
    pub const CORE: [usize; 4] = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP];
}

/// A joint counts as seen at or above this visibility...
pub const VISIBLE: f32 = 0.5;
/// ...and stops counting once under this one for HIDE_AFTER_SECS.
const HIDDEN: f32 = 0.3;
const HIDE_AFTER_SECS: f32 = 0.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoseSourceKind {
    Camera,
    Simulated,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Landmark {
    /// Normalized image coordinates: (0,0) top-left, (1,1) bottom-right.
    pub pos: Vec2,
    pub visibility: f32,
}

#[derive(Clone, Debug)]
pub struct RawPose {
    pub landmarks: [Landmark; LANDMARK_COUNT],
    /// Colour samples of this person (looks.rs), when the source has them.
    pub look: Option<[f32; looks::LOOK_FLOATS]>,
}

#[derive(Clone, Debug)]
pub struct PoseFrame {
    pub poses: Vec<RawPose>,
    /// True for raw camera images, which must be flipped horizontally so
    /// the players see themselves as in a mirror.
    pub mirror: bool,
    pub source: PoseSourceKind,
}

impl PoseFrame {
    /// Builds a frame from the flat wire format shared by the JNI and UDP
    /// sources: `pose_count * 33 * [x, y, visibility]`.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub fn from_flat(
        data: &[f32],
        pose_count: usize,
        mirror: bool,
        source: PoseSourceKind,
    ) -> Self {
        let stride = LANDMARK_COUNT * FLOATS_PER_LANDMARK;
        let pose_count = pose_count.min(data.len() / stride);
        let poses = data
            .chunks_exact(stride)
            .take(pose_count)
            .map(|chunk| {
                let mut landmarks = [Landmark::default(); LANDMARK_COUNT];
                for (i, lm) in landmarks.iter_mut().enumerate() {
                    let f = &chunk[i * FLOATS_PER_LANDMARK..];
                    lm.pos = Vec2::new(f[0], f[1]);
                    lm.visibility = f[2];
                }
                RawPose {
                    landmarks,
                    look: None,
                }
            })
            .collect();
        Self {
            poses,
            mirror,
            source,
        }
    }
}

/// Latest frame from any source. Sources overwrite it; only the newest
/// frame matters for a motion game.
static INBOX: Mutex<Option<PoseFrame>> = Mutex::new(None);

/// How many people the camera pipeline should look for. Each extra pose
/// costs MediaPipe a person-detector pass per frame, so the game asks for
/// the number of players in a round and the maximum only between rounds.
pub static WANTED_POSES: AtomicU32 = AtomicU32::new(MAX_PLAYERS as u32);

/// Whether the debug view (camera image behind the skeletons) is on; the
/// camera pipeline only sends preview frames while it is.
pub static DEBUG_VIEW: AtomicBool = AtomicBool::new(false);

/// An upright, un-mirrored RGBA camera frame for the debug view.
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

static PREVIEW: Mutex<Option<PreviewFrame>> = Mutex::new(None);

#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn submit_preview(frame: PreviewFrame) {
    if let Ok(mut slot) = PREVIEW.lock() {
        *slot = Some(frame);
    }
}

pub fn take_preview() -> Option<PreviewFrame> {
    PREVIEW.lock().ok().and_then(|mut slot| slot.take())
}

/// Wakes Bevy's event loop (set up by `capture_waker`).
type Waker = Box<dyn Fn() + Send>;
static WAKER: Mutex<Option<Waker>> = Mutex::new(None);

/// Hands a frame to the game and wakes the game loop so the frame is drawn
/// right away. Safe to call from any thread.
pub fn submit_frame(frame: PoseFrame) {
    if let Ok(mut slot) = INBOX.lock() {
        *slot = Some(frame);
    }
    if let Ok(waker) = WAKER.lock() {
        if let Some(wake) = waker.as_ref() {
            wake();
        }
    }
}

/// On the phone the game renders reactively: without a wake-up, a new
/// pose would wait for the next update timer (up to a frame, ~17 ms on
/// average) before being drawn.
fn capture_waker(proxy: Option<Res<bevy::winit::EventLoopProxyWrapper<bevy::winit::WakeUp>>>) {
    if let (Some(proxy), Ok(mut waker)) = (proxy, WAKER.lock()) {
        let proxy = (**proxy).clone();
        *waker = Some(Box::new(move || {
            let _ = proxy.send_event(bevy::winit::WakeUp);
        }));
    }
}

fn take_frame() -> Option<PoseFrame> {
    INBOX.lock().ok().and_then(|mut slot| slot.take())
}

/// Size of the visible world in world units, kept in sync with the window.
#[derive(Resource, Clone, Copy)]
pub struct PlayField {
    pub size: Vec2,
}

impl Default for PlayField {
    fn default() -> Self {
        Self {
            size: Vec2::new(WORLD_HEIGHT * 16.0 / 9.0, WORLD_HEIGHT),
        }
    }
}

impl PlayField {
    pub fn half(&self) -> Vec2 {
        self.size * 0.5
    }

    /// The camera image is stretched over the whole screen.
    pub fn to_world(self, normalized: Vec2) -> Vec2 {
        Vec2::new(
            (normalized.x - 0.5) * self.size.x,
            (0.5 - normalized.y) * self.size.y,
        )
    }

    pub fn to_normalized(self, world: Vec2) -> Vec2 {
        Vec2::new(world.x / self.size.x + 0.5, 0.5 - world.y / self.size.y)
    }
}

/// One tracked person, in world space, smoothed.
#[derive(Clone)]
pub struct TrackedPlayer {
    pub joints: [Vec2; LANDMARK_COUNT],
    pub visibility: [f32; LANDMARK_COUNT],
    /// `Time::elapsed_secs` of the last frame this player was seen in.
    pub last_seen: f32,
    filters: [OneEuro2; LANDMARK_COUNT],
    /// Filtered positions, and their smoothed velocity (slot matching).
    smoothed: [Vec2; LANDMARK_COUNT],
    velocity: [Vec2; LANDMARK_COUNT],
    /// Per joint: counts as seen (with hysteresis, see `update_seen`), and
    /// for how long its visibility has been under HIDDEN.
    seen: [bool; LANDMARK_COUNT],
    hidden_for: [f32; LANDMARK_COUNT],
    /// How well the camera sees this person, smoothed over ~QUALITY_SECS:
    /// the mean shoulder / hip confidence, and the keypoints at HIDDEN or
    /// more (of KEYPOINTS). The furniture check reads them.
    quality: f32,
    keypoints: f32,
    /// Where the body centre came to rest, and for how long it has stayed
    /// within STILL torso lengths of it.
    rest: Vec2,
    still_for: f32,
}

impl TrackedPlayer {
    /// A new track from its first detection.
    fn born(
        joints: [Vec2; LANDMARK_COUNT],
        visibility: [f32; LANDMARK_COUNT],
        anchor: Vec2,
        ev: &Evidence,
        now: f32,
    ) -> Self {
        Self {
            joints,
            visibility,
            last_seen: now,
            filters: [OneEuro2::default(); LANDMARK_COUNT],
            smoothed: joints,
            velocity: [Vec2::ZERO; LANDMARK_COUNT],
            seen: [false; LANDMARK_COUNT],
            hidden_for: [0.0; LANDMARK_COUNT],
            quality: ev.core,
            keypoints: ev.keypoints as f32,
            rest: anchor,
            still_for: 0.0,
        }
    }

    /// Furniture, not a person: still (within jitter) for FURNITURE_SECS
    /// and seen only faintly all that while (low torso confidence and few
    /// keypoints). A person sitting still is seen far better (0.6 and ~15
    /// keypoints on the S10e's couch recording against 0.30 and ~5 for the
    /// desk the model took for someone), so a confident person never is.
    fn furniture(&self) -> bool {
        self.still_for >= FURNITURE_SECS
            && self.quality < BIRTH_CORE
            && self.keypoints < BIRTH_KEYPOINTS
    }

    /// Tracking quality and stillness, every frame the body is matched.
    fn observe(&mut self, anchor: Vec2, ev: &Evidence, dt: f32) {
        let a = 1.0 - (-dt / QUALITY_SECS).exp();
        self.quality += (ev.core - self.quality) * a;
        self.keypoints += (ev.keypoints as f32 - self.keypoints) * a;
        let torso = ev.torso.unwrap_or_else(|| self.torso_length());
        if anchor.distance(self.rest) > (STILL * torso).max(12.0) {
            self.rest = anchor;
            self.still_for = 0.0;
        } else {
            self.still_for += dt;
        }
    }

    pub fn joint(&self, index: usize) -> Option<Vec2> {
        self.seen[index].then_some(self.joints[index])
    }

    /// A joint the camera has at all this frame (faintly is enough: its
    /// position is kept up to date from HIDDEN on), or seen. For reading
    /// gestures and postures, never for drawing: a small child's joints
    /// often score 0.3-0.5 (2026-11-11: the smallest players struggled to
    /// join with a hand clearly raised), under VISIBLE.
    pub fn faint(&self, index: usize) -> Option<Vec2> {
        (self.seen[index] || self.visibility[index] >= HIDDEN).then_some(self.joints[index])
    }

    /// A joint becomes seen at VISIBLE and stays seen until its visibility
    /// has been under HIDDEN for HIDE_AFTER_SECS. Visibility hovering
    /// around one threshold (MoveNet's wrists sit near 0.5) otherwise flips
    /// the joint in and out several times a second, and the bowl, which
    /// anchors differently with two, one or no hands, flickers between
    /// positions.
    fn update_seen(&mut self, dt: f32) {
        for i in 0..LANDMARK_COUNT {
            let v = self.visibility[i];
            if v >= VISIBLE {
                self.seen[i] = true;
                self.hidden_for[i] = 0.0;
            } else if v < HIDDEN || !self.seen[i] {
                self.hidden_for[i] += dt;
                if self.hidden_for[i] > HIDE_AFTER_SECS {
                    self.seen[i] = false;
                }
            } else {
                self.hidden_for[i] = 0.0;
            }
        }
    }

    /// Centre of the visible shoulders and hips.
    pub fn anchor(&self) -> Vec2 {
        average(landmark::CORE.iter().filter_map(|&i| self.joint(i)))
            .unwrap_or(self.joints[landmark::NOSE])
    }

    /// Where the body centre should be `dt` from now at its current
    /// velocity: two players crossing are matched by where each was
    /// heading, not just by who is nearest at the moment they meet.
    fn expected_anchor(&self, dt: f32) -> Vec2 {
        let v = average(
            landmark::CORE
                .iter()
                .filter(|&&i| self.joint(i).is_some())
                .map(|&i| self.velocity[i]),
        )
        .unwrap_or(Vec2::ZERO);
        self.anchor() + v * dt
    }

    /// A person with every joint clearly seen at these places (tests:
    /// synthetic poses for the gestures and seats).
    #[cfg(test)]
    pub(crate) fn posed(joints: [Vec2; LANDMARK_COUNT]) -> Self {
        Self {
            joints,
            visibility: [0.99; LANDMARK_COUNT],
            last_seen: 0.0,
            filters: [OneEuro2::default(); LANDMARK_COUNT],
            smoothed: joints,
            velocity: [Vec2::ZERO; LANDMARK_COUNT],
            seen: [true; LANDMARK_COUNT],
            hidden_for: [0.0; LANDMARK_COUNT],
            quality: 0.99,
            keypoints: KEYPOINTS.len() as f32,
            rest: Vec2::ZERO,
            still_for: 0.0,
        }
    }

    /// A person at these places with these scores (tests): seen at
    /// VISIBLE, as the tracker has it on a joint's first frame.
    #[cfg(test)]
    pub(crate) fn scored(joints: [Vec2; LANDMARK_COUNT], scores: [f32; LANDMARK_COUNT]) -> Self {
        let mut p = Self::posed(joints);
        p.visibility = scores;
        p.seen = std::array::from_fn(|i| scores[i] >= VISIBLE);
        p
    }

    /// Tests: this joint unseen.
    #[cfg(test)]
    pub(crate) fn hide(&mut self, index: usize) {
        self.seen[index] = false;
        self.visibility[index] = 0.0;
    }

    /// Shoulder-to-hip distance: a per-person scale for gesture thresholds.
    pub fn torso_length(&self) -> f32 {
        let shoulders = average(
            [landmark::LEFT_SHOULDER, landmark::RIGHT_SHOULDER]
                .iter()
                .filter_map(|&i| self.joint(i)),
        );
        let hips = average(
            [landmark::LEFT_HIP, landmark::RIGHT_HIP]
                .iter()
                .filter_map(|&i| self.joint(i)),
        );
        match (shoulders, hips) {
            (Some(s), Some(h)) => s.distance(h).max(40.0),
            _ => {
                // Faintly seen shoulders and hips (a small child's) before
                // a grown-up's torso: thresholds scaled by 200 put a
                // child's raised hand out of their reach.
                let faint =
                    |a: usize, b: usize| average([a, b].into_iter().filter_map(|i| self.faint(i)));
                match (
                    faint(landmark::LEFT_SHOULDER, landmark::RIGHT_SHOULDER),
                    faint(landmark::LEFT_HIP, landmark::RIGHT_HIP),
                ) {
                    (Some(s), Some(h)) => s.distance(h).max(40.0),
                    _ => 200.0,
                }
            }
        }
    }
}

/// Everyone the camera follows, one slot each. A slot keeps its index while
/// that person stays in view. (Games read [`Players`], seats.rs's view.)
#[derive(Resource, Default)]
pub struct Tracked {
    pub slots: [Option<TrackedPlayer>; MAX_PLAYERS],
    /// Bodies not yet given a slot, gathering evidence (see [`Candidate`]).
    pending: Vec<Candidate>,
    /// Where players were lost lately (centre, torso, when): someone back
    /// there soon is them, and returns as quickly as before (JOIN_FRAMES).
    lost: Vec<(Vec2, f32, f32)>,
    /// Places found to be furniture (centre, torso, until when): a body
    /// there needs the clear evidence to become someone.
    furniture: Vec<(Vec2, f32, f32)>,
    /// Bodies held back from tracking so far (aggregates for the logs and
    /// the replay test): frames with a candidate that wasn't born, births,
    /// and tracks dropped as furniture.
    pub held_back: u32,
    pub births: u32,
    pub furniture_drops: u32,
    /// Two slots whose players' outfits say they swapped places, and on
    /// how many sample frames in a row.
    swap_votes: Option<((usize, usize), u32)>,
    /// Pairs of slots whose bodies overlap now (they may come apart in
    /// each other's slots).
    overlapping: [[bool; MAX_PLAYERS]; MAX_PLAYERS],
    /// The last time two players' bodies came apart after overlapping, and
    /// which: when their slots are most likely to be mixed up (an
    /// appearance check would run then).
    pub last_crossing: Option<(usize, usize, f32)>,
}

impl Tracked {
    pub fn iter(&self) -> impl Iterator<Item = (usize, &TrackedPlayer)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|p| (i, p)))
    }
}

/// Who is playing, by player slot (colour): everyone tracked on the home
/// screen, the seated players in a game (seats.rs writes it each frame,
/// at the end of [`PoseSystems`]). Everything after the pose systems reads
/// this, so people who aren't playing aren't drawn and press nothing.
#[derive(Resource, Default)]
pub struct Players {
    pub slots: [Option<TrackedPlayer>; MAX_PLAYERS],
    /// Seated players the ready check is still waiting for: the avatars
    /// draw them grey and see-through (seats.rs adds a reminder).
    pub waiting: [bool; MAX_PLAYERS],
    /// People standing on free seat `i`'s spot who haven't joined: drawn
    /// grey in that seat's place, but not playing (nothing else reads them).
    pub joining: [Option<TrackedPlayer>; MAX_PLAYERS],
}

impl Players {
    /// A player as the avatars draw them, and whether grey (not joined or
    /// not ready yet).
    pub fn drawn(&self, slot: usize) -> Option<(&TrackedPlayer, bool)> {
        match &self.slots[slot] {
            Some(p) => Some((p, self.waiting[slot])),
            None => self.joining[slot].as_ref().map(|p| (p, true)),
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, &TrackedPlayer)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|p| (i, p)))
    }

    pub fn count(&self) -> usize {
        self.slots.iter().filter(|p| p.is_some()).count()
    }
}

/// Where poses come from and how fast, for the status line.
#[derive(Resource)]
pub struct PoseStats {
    pub source: Option<PoseSourceKind>,
    pub fps: f32,
    last_frame: f32,
    /// Last time a real camera frame arrived; the simulator stays quiet
    /// while a camera is active.
    pub last_camera_frame: f32,
}

impl Default for PoseStats {
    fn default() -> Self {
        Self {
            source: None,
            fps: 0.0,
            last_frame: 0.0,
            last_camera_frame: f32::NEG_INFINITY,
        }
    }
}

impl PoseStats {
    pub fn camera_active(&self, now: f32) -> bool {
        now - self.last_camera_frame < 2.0
    }
}

/// Systems that update [`Players`]. Game systems run after this set.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct PoseSystems;

/// A player is dropped after this long out of view.
const LOST_AFTER_SECS: f32 = 1.5;
/// A detected body further than this from a slot's last position starts a
/// new slot instead.
const MATCH_RADIUS: f32 = 450.0;
/// Visible shoulders + hips needed to accept a detected body.
const MIN_CORE_JOINTS: usize = 3;
/// ... or all four at least faintly (HIDDEN), averaging this.
const FAINT_CORE: f32 = 0.35;
/// Two detected bodies whose centres are closer than this are one person.
const DUPLICATE_RADIUS: f32 = 120.0;
/// Matching a body to a slot: world units added per 100% of size difference
/// (a body half again as big as the slot's person costs 150 units).
const SIZE_COST: f32 = 300.0;
/// A player lost moments ago (RETURN_SECS) takes a slot again after this
/// many consecutive frames with a strong torso (~0.1 s). Anyone else needs
/// the birth evidence below.
const JOIN_FRAMES: u32 = 3;

// Births (2026-11-16, the S10e: the camera found one or two extra bodies
// in an empty room): a dim room under ceiling lights, and
// MoveNet MultiPose finds a person in a desk with a lamp and a monitor
// (torso confidence ~0.30, ~5 of 17 keypoints) and in a leather recliner
// (~0.05). The real person on the couch: ~0.62 and ~15 keypoints. Keeping
// a person stays as easy as before; becoming one takes clearly more.

/// COCO's 17 keypoints in the BlazePose layout: the ones MoveNet gives.
const KEYPOINTS: [usize; 17] = [
    0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
];
/// A new person: their mean shoulder / hip confidence and their keypoints
/// at HIDDEN or more, averaged over BIRTH_FRAMES (~0.8 s), at least these.
/// A faint small child (joints 0.3-0.55: ~0.42, ~15 keypoints), a far
/// grown-up or someone on the sofa with their legs hidden (~13) pass; the
/// desk's best 0.8 s on the recording was 0.34 and 6.3.
const BIRTH_CORE: f32 = 0.36;
const BIRTH_KEYPOINTS: f32 = 8.0;
const BIRTH_FRAMES: u32 = 24;
/// Someone seen clearly is followed sooner: CLEAR_FRAMES (0.5 s) at these.
const CLEAR_CORE: f32 = 0.5;
const CLEAR_KEYPOINTS: f32 = 10.0;
const CLEAR_FRAMES: u32 = 15;
/// The share of a candidate's frames with a plausible skeleton ([`Evidence`]).
const BIRTH_PLAUSIBLE: f32 = 0.8;
/// A candidate's averages cover about this many frames (older ones fade).
const BIRTH_WINDOW: f32 = 45.0;
/// A candidate missing this many frames in a row is forgotten.
const CANDIDATE_MISS: u32 = 5;
/// Someone back within this long where a player was lost (and their size)
/// returns in JOIN_FRAMES, as before.
const RETURN_SECS: f32 = 5.0;
/// Furniture ([`TrackedPlayer::furniture`]): still this long, the body
/// centre within STILL torso lengths (the desk's centre jittered ~0.07)...
const FURNITURE_SECS: f32 = 4.0;
const STILL: f32 = 0.35;
/// ... and the place remembered this long.
const FURNITURE_MEMORY: f32 = 60.0;
/// Tracking quality is smoothed over this many seconds.
const QUALITY_SECS: f32 = 2.0;
/// A body too faint to be born may still continue a player's slot, but
/// only within this many of their torso lengths of where they were heading
/// (MATCH_RADIUS otherwise): a player who walks off doesn't hand their
/// slot (seat, colour) to a phantom nearby.
const WEAK_MATCH: f32 = 1.5;

/// What one detection says about being a person.
#[derive(Clone, Copy, Debug, Default)]
struct Evidence {
    /// Mean shoulder / hip confidence.
    core: f32,
    /// Keypoints (of KEYPOINTS) at HIDDEN or more.
    keypoints: u32,
    /// A body's shape: shoulders over the hips, and every limb seen at
    /// least faintly no longer than a person's (a fraction of the torso).
    plausible: bool,
    torso: Option<f32>,
}

impl Evidence {
    fn of(joints: &[Vec2; LANDMARK_COUNT], visibility: &[f32; LANDMARK_COUNT]) -> Self {
        use landmark::*;
        let core = CORE.iter().map(|&i| visibility[i]).sum::<f32>() / CORE.len() as f32;
        let keypoints = KEYPOINTS
            .iter()
            .filter(|&&i| visibility[i] >= HIDDEN)
            .count() as u32;
        let torso = core_torso(joints, visibility);
        let seen = |i: usize| visibility[i] >= HIDDEN;
        let plausible = torso.is_some_and(|t| {
            let mid = |a: usize, b: usize| (joints[a] + joints[b]) * 0.5;
            // World y is up: the shoulders over the hips, by a fair part
            // of the torso (someone bending right over is rare in play).
            let upright =
                mid(LEFT_SHOULDER, RIGHT_SHOULDER).y - mid(LEFT_HIP, RIGHT_HIP).y > 0.3 * t;
            // Limbs and widths against the torso: an upper arm or forearm
            // is ~0.5-0.7 of it, a thigh or shin ~0.8-0.9 (children's
            // shorter), shoulders ~0.7 wide, hips ~0.5, the nose ~0.4-0.6
            // over the shoulders. Generous: foreshortening only shortens.
            let limbs = [
                (LEFT_SHOULDER, LEFT_ELBOW, 1.3),
                (RIGHT_SHOULDER, RIGHT_ELBOW, 1.3),
                (LEFT_ELBOW, LEFT_WRIST, 1.3),
                (RIGHT_ELBOW, RIGHT_WRIST, 1.3),
                (LEFT_HIP, LEFT_KNEE, 1.6),
                (RIGHT_HIP, RIGHT_KNEE, 1.6),
                (LEFT_KNEE, LEFT_ANKLE, 1.6),
                (RIGHT_KNEE, RIGHT_ANKLE, 1.6),
                (LEFT_SHOULDER, RIGHT_SHOULDER, 1.6),
                (LEFT_HIP, RIGHT_HIP, 1.3),
            ];
            let sized = limbs.iter().all(|&(a, b, most)| {
                !(seen(a) && seen(b)) || joints[a].distance(joints[b]) <= most * t
            });
            let head =
                !seen(NOSE) || joints[NOSE].distance(mid(LEFT_SHOULDER, RIGHT_SHOULDER)) <= 1.5 * t;
            upright && sized && head
        });
        Evidence {
            core,
            keypoints,
            plausible,
            torso,
        }
    }
}

/// A body not (yet) tracked: its evidence so far, over about BIRTH_WINDOW
/// frames. It becomes a tracked person once that evidence is clearly a
/// person's for long enough ([`Candidate::ready`]).
#[derive(Clone, Debug)]
struct Candidate {
    anchor: Vec2,
    torso: f32,
    frames: u32,
    /// Weighted frames, and the weighted sums of the evidence.
    weight: f32,
    core: f32,
    keypoints: f32,
    plausible: f32,
    /// Frames in a row the old way's strong torso showed (the returning
    /// player's quick way back), and frames in a row missed.
    strong_run: u32,
    missed: u32,
    updated: bool,
}

impl Candidate {
    fn new(anchor: Vec2, ev: &Evidence, strong: bool) -> Self {
        let mut c = Candidate {
            anchor,
            torso: 0.0,
            frames: 0,
            weight: 0.0,
            core: 0.0,
            keypoints: 0.0,
            plausible: 0.0,
            strong_run: 0,
            missed: 0,
            updated: false,
        };
        c.add(anchor, ev, strong);
        c
    }

    fn add(&mut self, anchor: Vec2, ev: &Evidence, strong: bool) {
        let keep = 1.0 - 1.0 / BIRTH_WINDOW;
        self.weight = self.weight * keep + 1.0;
        self.core = self.core * keep + ev.core;
        self.keypoints = self.keypoints * keep + ev.keypoints as f32;
        self.plausible = self.plausible * keep + ev.plausible as u32 as f32;
        self.frames += 1;
        self.strong_run = if strong { self.strong_run + 1 } else { 0 };
        self.missed = 0;
        self.anchor = anchor;
        if let Some(t) = ev.torso {
            self.torso = if self.torso > 0.0 {
                self.torso + (t - self.torso) * 0.2
            } else {
                t
            };
        }
        self.updated = true;
    }

    /// A person: plausible, and either clearly seen for CLEAR_FRAMES or
    /// seen well enough for BIRTH_FRAMES. At a place found to be furniture,
    /// only clearly.
    fn ready(&self, at_furniture: bool) -> bool {
        let (core, keypoints, plausible) = (
            self.core / self.weight,
            self.keypoints / self.weight,
            self.plausible / self.weight,
        );
        if plausible < BIRTH_PLAUSIBLE {
            return false;
        }
        let clear =
            self.frames >= CLEAR_FRAMES && core >= CLEAR_CORE && keypoints >= CLEAR_KEYPOINTS;
        let enough = !at_furniture
            && self.frames >= BIRTH_FRAMES
            && core >= BIRTH_CORE
            && keypoints >= BIRTH_KEYPOINTS;
        clear || enough
    }

    /// Near enough to be the same body as last frame.
    fn near(&self, anchor: Vec2) -> bool {
        self.anchor.distance(anchor) < self.torso.max(80.0)
    }
}

/// Colour-sample frames in a row (~2 a second) that must say two players
/// swapped places before their slots follow them (looks.rs `swapped`).
const SWAP_VOTES: u32 = 2;

const FILTER: OneEuroParams = OneEuroParams {
    min_cutoff: 1.5,
    beta: 0.004,
    d_cutoff: 1.0,
};
/// Hands (wrists and fingers) steer the bucket and buttons, so they get a
/// lighter, faster filter: on recorded wrist tracks the body setting
/// doubled the error against the reference (lag, ~13 vs 7 units of a
/// 1080-high field); this one is ~8-10 with half the raw jitter.
const HAND_FILTER: OneEuroParams = OneEuroParams {
    min_cutoff: 3.0,
    beta: 0.015,
    d_cutoff: 1.5,
};

/// Each joint's velocity, low-passed at 3 Hz: the slot matching uses it to
/// follow players who cross (`expected_anchor`). Joints are drawn where
/// they were filtered, not ahead along it: a 30-50 ms lead (tried
/// and withdrawn) made legs jitter visibly while
/// the player stood still.
const VELOCITY_CUTOFF: f32 = 3.0;

fn filter_for(landmark: usize) -> &'static OneEuroParams {
    if (landmark::LEFT_WRIST..=22).contains(&landmark) {
        &HAND_FILTER
    } else {
        &FILTER
    }
}

pub struct PosePlugin;

impl Plugin for PosePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PlayField>()
            .init_resource::<Tracked>()
            .init_resource::<Players>()
            .init_resource::<looks::TrackedLooks>()
            .init_resource::<looks::PlayerLooks>()
            .init_resource::<posture::Postures>()
            .init_resource::<PoseStats>()
            .add_plugins(sim::SimPlugin)
            // bevy_winit forwards each wake-up into the app as an event;
            // unregistered, it logs an error (3 log lines) on every pose frame.
            .add_event::<bevy::winit::WakeUp>()
            .add_systems(Startup, capture_waker)
            .add_systems(
                Update,
                (
                    update_play_field,
                    sim::run_simulator,
                    ingest_frames,
                    expire_players,
                    looks::update_looks,
                    posture::update_postures,
                    crate::seats::update_players,
                )
                    .chain()
                    .in_set(PoseSystems),
            );

        #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
        udp::start_listener();
        #[cfg(windows)]
        desktop::start_from_env();
    }
}

/// The field has the shape of what's drawn: the 2D camera's viewport when
/// it has one (on a phone's own screen the content rect leaves out the
/// camera cut-out's strip, 2026-11-23: the corner chip sat past the S10e's
/// visible edge), else the window.
fn update_play_field(
    windows: Query<&Window, With<PrimaryWindow>>,
    cameras: Query<&Camera, With<Camera2d>>,
    mut field: ResMut<PlayField>,
) {
    let Ok(window) = windows.get_single() else {
        return;
    };
    let viewport = cameras
        .iter()
        .find_map(|c| c.viewport.as_ref().map(|v| v.physical_size))
        .filter(|s| s.x > 0 && s.y > 0);
    let (w, h) = viewport.map_or((window.width(), window.height()), |s| {
        (s.x as f32, s.y as f32)
    });
    if w > 0.0 && h > 0.0 {
        let size = Vec2::new(WORLD_HEIGHT * w / h, WORLD_HEIGHT);
        if field.size != size {
            field.size = size;
        }
    }
}

fn ingest_frames(
    time: Res<Time>,
    field: Res<PlayField>,
    mut players: ResMut<Tracked>,
    mut stats: ResMut<PoseStats>,
    mut player_looks: ResMut<looks::TrackedLooks>,
) {
    let Some(frame) = take_frame() else {
        return;
    };
    let now = time.elapsed_secs();
    let dt = (now - stats.last_frame).clamp(1e-3, 0.5);
    stats.fps = if stats.fps == 0.0 {
        1.0 / dt
    } else {
        stats.fps + (1.0 / dt - stats.fps) * 0.1
    };
    stats.last_frame = now;
    stats.source = Some(frame.source);
    if frame.source == PoseSourceKind::Camera {
        stats.last_camera_frame = now;
    }

    // Map every pose into world space and find its body centre.
    type Detected = (
        [Vec2; LANDMARK_COUNT],
        [f32; LANDMARK_COUNT],
        Vec2,
        bool,
        Option<[f32; looks::LOOK_FLOATS]>,
        Evidence,
    );
    let poses: Vec<Detected> = frame
        .poses
        .iter()
        .filter_map(|pose| {
            let mut joints = [Vec2::ZERO; LANDMARK_COUNT];
            let mut visibility = [0.0; LANDMARK_COUNT];
            for (i, lm) in pose.landmarks.iter().enumerate() {
                let mut n = lm.pos;
                if frame.mirror {
                    n.x = 1.0 - n.x;
                }
                joints[i] = field.to_world(n);
                visibility[i] = lm.visibility;
            }
            // Phantom poses (a chair, a poster, a toy) rarely have most of
            // a torso: a new player needs 3 of the 4 shoulder/hip joints
            // clearly visible. A player already in a slot only needs 2
            // faintly visible, so a couch or table hiding the hips doesn't
            // freeze them.
            // (Or all four seen at least faintly, 0.35 on average: a small
            // child's torso often scores 0.3-0.5, so they took long to be
            // followed at all, or never were.)
            let strong = landmark::CORE
                .iter()
                .filter(|&&i| visibility[i] >= VISIBLE)
                .count()
                >= MIN_CORE_JOINTS
                || (landmark::CORE.iter().all(|&i| visibility[i] >= HIDDEN)
                    && landmark::CORE.iter().map(|&i| visibility[i]).sum::<f32>()
                        >= FAINT_CORE * landmark::CORE.len() as f32);
            let core = landmark::CORE.iter().filter(|&&i| visibility[i] >= HIDDEN);
            if core.clone().count() < 2 {
                return None;
            }
            let anchor = average(core.map(|&i| joints[i]))?;
            let ev = Evidence::of(&joints, &visibility);
            Some((joints, visibility, anchor, strong, pose.look, ev))
        })
        .fold(Vec::new(), |mut kept: Vec<Detected>, pose| {
            // When asked for several people, MediaPipe sometimes reports
            // the same person twice; keep the first of two reports of one
            // body (a small child in front of a grown-up is two bodies,
            // however close their centres).
            if kept
                .iter()
                .all(|k| !same_body(&k.0, &k.1, &pose.0, &pose.1))
            {
                kept.push(pose);
            }
            kept
        });

    // Greedy nearest matching of detected bodies to existing slots, by
    // where each was heading and how big each is: a slot keeps its person
    // (a small child keeps theirs when a grown-up stands near or behind).
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (pi, (joints, visibility, anchor, _, _, ev)) in poses.iter().enumerate() {
        let size = core_torso(joints, visibility);
        // A body too faint to become someone continues a slot only close
        // to where its player was heading.
        let faint =
            !(ev.plausible && ev.core >= BIRTH_CORE && ev.keypoints as f32 >= BIRTH_KEYPOINTS);
        for (si, player) in players.iter() {
            let expected = player.expected_anchor(dt);
            if faint && anchor.distance(expected) > WEAK_MATCH * player.torso_length() {
                continue;
            }
            pairs.push((
                anchor.distance(expected) + size_cost(size, player.torso_length()),
                pi,
                si,
            ));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut pose_slot: Vec<Option<usize>> = vec![None; poses.len()];
    let mut slot_taken = [false; MAX_PLAYERS];
    for (dist, pi, si) in pairs {
        if dist < MATCH_RADIUS && pose_slot[pi].is_none() && !slot_taken[si] {
            pose_slot[pi] = Some(si);
            slot_taken[si] = true;
        }
    }
    // Unmatched bodies are candidates: each gathers evidence near where it
    // was last frame, and takes the first free slot once it is clearly a
    // person (Candidate::ready), or right away (JOIN_FRAMES strong frames)
    // where a player of its size was lost moments ago.
    players.lost.retain(|l| now - l.2 < RETURN_SECS);
    players.furniture.retain(|f| now < f.2);
    let mut candidates = std::mem::take(&mut players.pending);
    for c in &mut candidates {
        c.updated = false;
    }
    for (pi, slot) in pose_slot
        .iter_mut()
        .enumerate()
        .filter(|(_, s)| s.is_none())
    {
        let (_, _, anchor, strong, _, ev) = poses[pi];
        let ci = match candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.updated && c.near(anchor))
            .min_by(|a, b| {
                a.1.anchor
                    .distance(anchor)
                    .total_cmp(&b.1.anchor.distance(anchor))
            }) {
            Some((ci, _)) => {
                candidates[ci].add(anchor, &ev, strong);
                ci
            }
            None => {
                candidates.push(Candidate::new(anchor, &ev, strong));
                candidates.len() - 1
            }
        };
        let c = &candidates[ci];
        let size_fits = |t: f32| c.torso <= 0.0 || (0.6..1.6).contains(&(c.torso / t.max(1.0)));
        let back = players
            .lost
            .iter()
            .position(|l| l.0.distance(anchor) < (1.5 * l.1).max(120.0) && size_fits(l.1));
        let returning = back.is_some() && c.strong_run >= JOIN_FRAMES;
        let at_furniture = players
            .furniture
            .iter()
            .any(|f| f.0.distance(anchor) < f.1.max(80.0));
        if !returning && !c.ready(at_furniture) {
            players.held_back += 1;
            continue;
        }
        if let Some(free) = (0..MAX_PLAYERS).find(|&i| players.slots[i].is_none() && !slot_taken[i])
        {
            *slot = Some(free);
            slot_taken[free] = true;
            candidates.remove(ci);
            if let Some(b) = back.filter(|_| returning) {
                players.lost.remove(b);
            }
            players.births += 1;
        }
    }
    for c in &mut candidates {
        if !c.updated {
            c.missed += 1;
        }
    }
    candidates.retain(|c| c.missed <= CANDIDATE_MISS);
    players.pending = candidates;

    // Players who crossed or traded places: matching follows positions,
    // so it can hand each one the other's slot (their colour, avatar and
    // progress). On frames with colour samples (~2 a second) their outfits
    // say who is who; two such frames in a row (~1 s) swap them back. A
    // few comparisons twice a second: no cost to speak of.
    let sampled: Vec<(usize, usize)> = pose_slot
        .iter()
        .enumerate()
        .filter_map(|(pi, s)| Some((pi, (*s)?)))
        .filter(|&(pi, _)| poses[pi].4.is_some())
        .collect();
    let mut fresh = [false; MAX_PLAYERS];
    let mut hold_samples = [false; MAX_PLAYERS];
    if sampled.len() >= 2 {
        let mut vote = None;
        // Outfits and builds (ratios to the torso: children's heads are
        // larger and legs shorter for their torso), so players dressed
        // alike are still told apart when their builds differ.
        let build = |pi: usize| looks::Build::of(&poses[pi].0, &poses[pi].1);
        'pairs: for (i, &(p, a)) in sampled.iter().enumerate() {
            for &(q, b) in &sampled[i + 1..] {
                if player_looks.swapped(
                    a,
                    poses[p].4.as_ref(),
                    build(p),
                    b,
                    poses[q].4.as_ref(),
                    build(q),
                ) {
                    vote = Some((a.min(b), a.max(b)));
                    break 'pairs;
                }
            }
        }
        players.swap_votes = match (vote, players.swap_votes) {
            (Some(v), Some((w, n))) if v == w => Some((v, n + 1)),
            (Some(v), _) => Some((v, 1)),
            (None, _) => None,
        };
        if let Some(((a, b), n)) = players.swap_votes {
            if n >= SWAP_VOTES {
                for s in pose_slot.iter_mut() {
                    *s = match *s {
                        Some(x) if x == a => Some(b),
                        Some(x) if x == b => Some(a),
                        other => other,
                    };
                }
                // Their skeletons jump to the other body: start fresh.
                fresh[a] = true;
                fresh[b] = true;
                players.swap_votes = None;
                info!(
                    "players {} and {} swapped places: slots follow them",
                    a + 1,
                    b + 1
                );
            } else {
                // Keep these samples out of both outfits until decided.
                hold_samples[a] = true;
                hold_samples[b] = true;
            }
        }
    }
    // Nor do their builds learn meanwhile (looks::update_looks).
    player_looks.held = hold_samples;

    // Bodies that overlapped and came apart: the moment their slots are
    // most likely mixed up. A few distance checks a frame.
    let anchors: [Option<(Vec2, f32)>; MAX_PLAYERS] = std::array::from_fn(|i| {
        players.slots[i]
            .as_ref()
            .map(|p| (p.anchor(), p.torso_length()))
    });
    for a in 0..MAX_PLAYERS {
        for b in a + 1..MAX_PLAYERS {
            let near = match (anchors[a], anchors[b]) {
                (Some((pa, ta)), Some((pb, tb))) => pa.distance(pb) < looks::OVERLAP * ta.max(tb),
                _ => false,
            };
            if players.overlapping[a][b] && !near {
                players.last_crossing = Some((a, b, now));
                debug!("players {} and {} came apart", a + 1, b + 1);
            }
            players.overlapping[a][b] = near;
        }
    }

    // Players not seen in this frame: their joints fade out through the
    // visibility hysteresis (~0.2 s) instead of staying "visible" at a
    // frozen position until the slot expires, where a left-behind hand
    // could keep catching popcorn or holding a button.
    let matched: Vec<usize> = pose_slot.iter().flatten().copied().collect();
    for (i, slot) in players.slots.iter_mut().enumerate() {
        if let Some(player) = slot.as_mut().filter(|_| !matched.contains(&i)) {
            player.visibility = [0.0; LANDMARK_COUNT];
            player.update_seen(dt);
        }
    }

    for ((joints, visibility, anchor, _, look, ev), slot) in poses.into_iter().zip(pose_slot) {
        let Some(slot) = slot else {
            continue;
        };
        if let Some(sample) = look.as_ref().filter(|_| !hold_samples[slot]) {
            player_looks.observe(slot, sample);
        }
        if fresh[slot] {
            players.slots[slot] = None;
        }
        // Stillness by all four shoulders and hips wherever the model puts
        // them (`anchor` averages those seen this frame, which change).
        let body = average(landmark::CORE.iter().map(|&i| joints[i])).unwrap_or(anchor);
        let player = players.slots[slot]
            .get_or_insert_with(|| TrackedPlayer::born(joints, visibility, body, &ev, now));
        player.observe(body, &ev, dt);
        if player.furniture() {
            // Still and faint for seconds: a chair or a desk the model
            // took for someone. Dropped, and the place remembered.
            let (at, torso) = (player.rest, player.torso_length());
            players.slots[slot] = None;
            players.furniture.push((at, torso, now + FURNITURE_MEMORY));
            players.furniture_drops += 1;
            info!(
                "tracking: dropped a still, faint body at ({:.0}, {:.0}) as furniture",
                at.x, at.y
            );
            continue;
        }
        let Some(player) = players.slots[slot].as_mut() else {
            continue;
        };
        for i in 0..LANDMARK_COUNT {
            // Keep the last smoothed position of joints that drop out so the
            // skeleton doesn't jump; their visibility tells callers to
            // ignore them.
            if visibility[i] >= HIDDEN {
                let back = player.visibility[i] < HIDDEN;
                if back {
                    // Back after a gap: start from where it is now rather
                    // than sliding in from where it was last seen.
                    player.filters[i] = OneEuro2::default();
                }
                let filtered = player.filters[i].filter(joints[i], dt, filter_for(i));
                let raw_velocity = if back {
                    Vec2::ZERO
                } else {
                    (filtered - player.smoothed[i]) / dt
                };
                player.velocity[i] = if back {
                    Vec2::ZERO
                } else {
                    player.velocity[i].lerp(raw_velocity, filter::alpha(dt, VELOCITY_CUTOFF))
                };
                player.smoothed[i] = filtered;
                player.joints[i] = filtered;
            }
            player.visibility[i] = visibility[i];
        }
        player.update_seen(dt);
        player.last_seen = now;
    }
}

/// A detected body's torso (shoulder centre to hip centre) from its joints
/// seen at least faintly; None without both pairs.
fn core_torso(joints: &[Vec2; LANDMARK_COUNT], visibility: &[f32; LANDMARK_COUNT]) -> Option<f32> {
    let pair = |a: usize, b: usize| {
        (visibility[a] >= HIDDEN && visibility[b] >= HIDDEN).then(|| (joints[a] + joints[b]) * 0.5)
    };
    let (s, h) = (
        pair(landmark::LEFT_SHOULDER, landmark::RIGHT_SHOULDER)?,
        pair(landmark::LEFT_HIP, landmark::RIGHT_HIP)?,
    );
    Some(s.distance(h).max(1.0))
}

/// Two detected bodies are one person reported twice: their centres within
/// DUPLICATE_RADIUS and every shoulder and hip seen in both within a
/// third of a torso of its twin. Two people overlapping in the picture
/// (a child in front of a grown-up on the sofa) differ in size and where
/// their shoulders are, so both are kept.
fn same_body(
    a: &[Vec2; LANDMARK_COUNT],
    av: &[f32; LANDMARK_COUNT],
    b: &[Vec2; LANDMARK_COUNT],
    bv: &[f32; LANDMARK_COUNT],
) -> bool {
    let centre = |j: &[Vec2; LANDMARK_COUNT], v: &[f32; LANDMARK_COUNT]| {
        average(
            landmark::CORE
                .iter()
                .filter(|&&i| v[i] >= HIDDEN)
                .map(|&i| j[i]),
        )
    };
    let (Some(ca), Some(cb)) = (centre(a, av), centre(b, bv)) else {
        return false;
    };
    if ca.distance(cb) > DUPLICATE_RADIUS {
        return false;
    }
    let torso = core_torso(a, av)
        .into_iter()
        .chain(core_torso(b, bv))
        .fold(80.0f32, f32::max);
    landmark::CORE
        .iter()
        .filter(|&&i| av[i] >= HIDDEN && bv[i] >= HIDDEN)
        .all(|&i| a[i].distance(b[i]) < torso / 3.0)
}

/// The cost of matching a body of torso `size` to a slot whose person's is
/// `slot` (added to the distance): bodies of another size are another
/// person, so a slot keeps its own across a near miss.
fn size_cost(size: Option<f32>, slot: f32) -> f32 {
    size.map_or(0.0, |s| {
        SIZE_COST * (s.max(slot) / s.min(slot).max(1.0) - 1.0).min(2.0)
    })
}

fn expire_players(time: Res<Time>, mut players: ResMut<Tracked>) {
    let now = time.elapsed_secs();
    let mut lost = Vec::new();
    for slot in players.slots.iter_mut() {
        if let Some(p) = slot
            .as_ref()
            .filter(|p| now - p.last_seen > LOST_AFTER_SECS)
        {
            lost.push((p.anchor(), p.torso_length(), now));
            *slot = None;
        }
    }
    players.lost.extend(lost);
}

fn average(points: impl Iterator<Item = Vec2>) -> Option<Vec2> {
    let (sum, n) = points.fold((Vec2::ZERO, 0), |(s, n), p| (s + p, n + 1));
    (n > 0).then(|| sum / n as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim::skeleton_reaching;

    fn body(x: f32, scale: f32, sitting: bool) -> [Vec2; LANDMARK_COUNT] {
        let f = sim::body_frame(x, scale, sitting);
        skeleton_reaching(
            x,
            scale,
            sitting,
            [f[landmark::LEFT_HIP], f[landmark::RIGHT_HIP]],
        )
    }

    #[test]
    fn a_small_child_in_front_of_a_grown_up_is_two_people() {
        let seen = [0.99; LANDMARK_COUNT];
        // A small child standing in front of a grown-up on the sofa: their
        // centres close in the picture, their shoulders and sizes not.
        // (The sofa raised a little: from a phone on a stand, someone
        // further back sits higher in the picture.)
        let (child, mut sofa) = (body(-192.0, 0.5, false), body(-170.0, 0.7, true));
        for j in &mut sofa {
            j.y += 90.0;
        }
        let centre =
            |j: &[Vec2; LANDMARK_COUNT]| average(landmark::CORE.iter().map(|&i| j[i])).unwrap();
        assert!(
            centre(&child).distance(centre(&sofa)) < DUPLICATE_RADIUS,
            "the hard case: centres within the old radius"
        );
        assert!(!same_body(&child, &seen, &sofa, &seen));
        // One person reported twice (a few units apart) is one.
        let mut twice = child;
        for j in &mut twice {
            *j += Vec2::new(6.0, -4.0);
        }
        assert!(same_body(&child, &seen, &twice, &seen));
        // Matching keeps a slot with the body of its own size: the
        // grown-up costs the child's slot more than their distance.
        let (c, g) = (
            core_torso(&child, &seen).unwrap(),
            core_torso(&sofa, &seen).unwrap(),
        );
        assert!(size_cost(Some(g), c) > 100.0);
        assert!(size_cost(Some(c * 1.05), c) < 20.0);
    }

    /// The whole pose pipeline on a world of its own, as the app runs it
    /// (the simulator, the tracker, looks, postures, seats), at 30 frames
    /// a second, `bots` autoplay bots in a game of `seats` seats (`zones`)
    /// for `secs`: how long until every bot was seated, and how long at
    /// most any seat was then without its bot.
    fn bots_seated(bots: usize, seats: usize, zones: usize, secs: f32) -> (Option<f32>, f32) {
        use bevy::ecs::system::RunSystemOnce;
        let mut world = World::new();
        world.insert_resource(Time::<()>::default());
        world.insert_resource(PlayField::default());
        world.init_resource::<ButtonInput<KeyCode>>();
        world.init_resource::<PoseStats>();
        world.init_resource::<Tracked>();
        world.init_resource::<Players>();
        world.init_resource::<looks::TrackedLooks>();
        world.init_resource::<looks::PlayerLooks>();
        world.init_resource::<posture::Postures>();
        let mut sim = sim::SimState::default();
        for i in 0..MAX_PLAYERS {
            sim.present[i] = i < bots;
            sim.bot[i] = i < bots;
        }
        world.insert_resource(sim);
        let mut s = crate::seats::Seats::default();
        s.start(seats, zones);
        s.set_autoplay();
        world.insert_resource(s);
        let (mut all, mut short, mut worst) = (None, 0.0f32, 0.0f32);
        for k in 0..(secs * 30.0) as usize {
            world
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_secs_f32(1.0 / 30.0));
            world.run_system_once(sim::run_simulator).unwrap();
            world.run_system_once(ingest_frames).unwrap();
            world.run_system_once(expire_players).unwrap();
            world.run_system_once(looks::update_looks).unwrap();
            world.run_system_once(posture::update_postures).unwrap();
            world.run_system_once(crate::seats::update_players).unwrap();
            let seated = world.resource::<crate::seats::Seats>().seated();
            if seated == bots {
                all.get_or_insert(k as f32 / 30.0);
                short = 0.0;
            } else if all.is_some() {
                short += 1.0 / 30.0;
                worst = worst.max(short);
            }
        }
        (all, worst)
    }

    /// Tests that feed frames through the one inbox take turns.
    static INBOX_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn every_autoplay_bot_takes_a_seat_and_keeps_it() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // (The simulator hands frames over through the one inbox: these
        // games run one after another in this test.) The bots start where
        // the simulator puts them and walk home, crossing on the way.
        for (bots, seats, zones) in [
            (1, 4, 0),
            (2, 4, 0),
            (3, 4, 0),
            (4, 4, 0),
            (2, 2, 2),
            (2, 4, 2),
            (4, 4, 2),
            (2, 2, 0),
        ] {
            let (t, gap) = bots_seated(bots, seats, zones, 20.0);
            assert!(
                t.is_some_and(|t| t < 3.0),
                "{bots} bots, {seats} seats, {zones} zones: all seated at {t:?}"
            );
            assert!(
                gap < 2.0,
                "{bots} bots, {seats} seats, {zones} zones: a seat without its bot for {gap} s"
            );
        }
    }

    #[test]
    fn a_faintly_seen_small_child_is_followed_and_joins() {
        use bevy::ecs::system::RunSystemOnce;
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // 2026-11-11: the smallest players struggled to join with a hand
        // clearly raised. A grown-up at the
        // spots as the phone has them (a torso of about 185: the
        // simulator's 0.75), clearly seen, takes seat 1; then a small child
        // (40% of their size) beside them, on Blue's spot, holds a bent arm
        // up by their head, every joint scoring 0.3-0.55 (under VISIBLE
        // four frames in five), wrists, knees and ankles lost one frame in
        // eight, a shoulder or hip one in twenty, all jittering.
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let mut world = World::new();
        world.insert_resource(Time::<()>::default());
        world.insert_resource(field);
        world.init_resource::<PoseStats>();
        world.init_resource::<Tracked>();
        world.init_resource::<Players>();
        world.init_resource::<looks::TrackedLooks>();
        world.init_resource::<looks::PlayerLooks>();
        world.init_resource::<posture::Postures>();
        let mut seats = crate::seats::Seats::default();
        seats.start(4, 0);
        world.insert_resource(seats);
        let (grown, child) = (0.75, 0.3);
        let grown_up = |hand_up: bool| {
            let f = sim::body_frame(-576.0, grown, false);
            let right = if hand_up {
                f[landmark::RIGHT_SHOULDER] + Vec2::new(20.0, 240.0)
            } else {
                f[landmark::RIGHT_HIP]
            };
            skeleton_reaching(-576.0, grown, false, [f[landmark::LEFT_HIP], right])
        };
        // The child: on the grown-up's floor, the hand by the head.
        let t = 250.0 * child;
        let mut kid = sim::body_frame(-192.0, child, false);
        for j in &mut kid {
            j.y += (child - grown) * 500.0;
        }
        let rs = kid[landmark::RIGHT_SHOULDER];
        kid[landmark::RIGHT_ELBOW] = rs + Vec2::new(0.2, 0.05) * t;
        kid[landmark::RIGHT_WRIST] = rs + Vec2::new(0.05, 0.55) * t;
        kid[landmark::LEFT_ELBOW] = kid[landmark::LEFT_SHOULDER] + Vec2::new(-0.05, -0.5) * t;
        kid[landmark::LEFT_WRIST] = kid[landmark::LEFT_SHOULDER] + Vec2::new(-0.08, -1.0) * t;
        let mut seed = 99u64;
        let mut rand = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let raw = |joints: &[Vec2; LANDMARK_COUNT], score: &mut dyn FnMut(usize) -> f32| RawPose {
            landmarks: std::array::from_fn(|i| Landmark {
                pos: field.to_normalized(joints[i]),
                visibility: score(i),
            }),
            look: None,
        };
        let mut run = |world: &mut World, poses: Vec<RawPose>| {
            submit_frame(PoseFrame {
                poses,
                mirror: false,
                source: PoseSourceKind::Simulated,
            });
            world
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_secs_f32(1.0 / 30.0));
            world.run_system_once(ingest_frames).unwrap();
            world.run_system_once(expire_players).unwrap();
            world.run_system_once(looks::update_looks).unwrap();
            world.run_system_once(posture::update_postures).unwrap();
            world.run_system_once(crate::seats::update_players).unwrap();
        };
        // (Two seconds: followed in CLEAR_FRAMES, then the claim.)
        for _ in 0..90 {
            run(&mut world, vec![raw(&grown_up(true), &mut |_| 0.9)]);
        }
        assert_eq!(
            world.resource::<crate::seats::Seats>().tracked_of(0),
            Some(0)
        );
        let mut followed = None;
        let mut joined = None;
        for k in 0..120 {
            let mut j = kid;
            for p in &mut j {
                *p += Vec2::new(rand() - 0.5, rand() - 0.5) * 0.06 * t;
            }
            let mut score = |i: usize| {
                let lose = match i {
                    landmark::LEFT_WRIST
                    | landmark::RIGHT_WRIST
                    | landmark::LEFT_KNEE
                    | landmark::RIGHT_KNEE
                    | landmark::LEFT_ANKLE
                    | landmark::RIGHT_ANKLE => 0.12,
                    landmark::LEFT_SHOULDER
                    | landmark::RIGHT_SHOULDER
                    | landmark::LEFT_HIP
                    | landmark::RIGHT_HIP => 0.05,
                    _ => 0.0,
                };
                if rand() < lose {
                    0.1
                } else {
                    0.3 + 0.25 * rand()
                }
            };
            let kid_pose = raw(&j, &mut score);
            run(
                &mut world,
                vec![raw(&grown_up(false), &mut |_| 0.9), kid_pose],
            );
            let slot = world
                .resource::<Tracked>()
                .slots
                .iter()
                .position(|p| p.as_ref().is_some_and(|p| p.torso_length() < 120.0));
            if slot.is_some() {
                followed.get_or_insert(k);
            }
            if world
                .resource::<crate::seats::Seats>()
                .tracked_of(1)
                .is_some_and(|s| Some(s) == slot)
            {
                joined = Some(k);
                break;
            }
        }
        // Followed once the birth evidence is in (BIRTH_FRAMES, 0.8 s: a
        // faint body has to show it is someone, 2026-11-16); Blue's seat
        // CLAIM_SECS (1.6 s) and a little after.
        assert!(
            followed.is_some_and(|k| k < BIRTH_FRAMES as usize + 6),
            "followed at frame {followed:?}"
        );
        assert!(
            joined.is_some_and(|k| k < 100),
            "joined at frame {joined:?}"
        );
    }

    // ---- phantoms (2026-11-16, the S10e) ----------------------------------

    /// A world with the pose systems and seats, at 30 frames a second.
    fn tracker_world(field: PlayField, seats: Option<(usize, usize)>) -> World {
        let mut world = World::new();
        world.insert_resource(Time::<()>::default());
        world.insert_resource(field);
        world.init_resource::<PoseStats>();
        world.init_resource::<Tracked>();
        world.init_resource::<Players>();
        world.init_resource::<looks::TrackedLooks>();
        world.init_resource::<looks::PlayerLooks>();
        world.init_resource::<posture::Postures>();
        let mut s = crate::seats::Seats::default();
        if let Some((n, zones)) = seats {
            s.start(n, zones);
        }
        world.insert_resource(s);
        world
    }

    fn step(world: &mut World, poses: Vec<RawPose>) {
        use bevy::ecs::system::RunSystemOnce;
        submit_frame(PoseFrame {
            poses,
            mirror: false,
            source: PoseSourceKind::Camera,
        });
        world
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(1.0 / 30.0));
        world.run_system_once(ingest_frames).unwrap();
        world.run_system_once(expire_players).unwrap();
        world.run_system_once(looks::update_looks).unwrap();
        world.run_system_once(posture::update_postures).unwrap();
        world.run_system_once(crate::seats::update_players).unwrap();
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// A detection of `joints` (world), each joint jittered by `jitter`
    /// world units and scored by `score`.
    fn detect(
        field: PlayField,
        joints: &[Vec2; LANDMARK_COUNT],
        jitter: f32,
        rng: &mut Rng,
        score: &mut dyn FnMut(usize, &mut Rng) -> f32,
    ) -> RawPose {
        RawPose {
            landmarks: std::array::from_fn(|i| {
                let j = joints[i] + Vec2::new(rng.next() - 0.5, rng.next() - 0.5) * 2.0 * jitter;
                Landmark {
                    pos: field.to_normalized(j),
                    visibility: score(i, rng),
                }
            }),
            look: None,
        }
    }

    /// A tracked body's centre from its shoulders and hips seen at least
    /// faintly (`anchor` wants them seen: a faint far grown-up's falls
    /// back to the nose).
    fn centre_of(p: &TrackedPlayer) -> Vec2 {
        average(landmark::CORE.iter().filter_map(|&i| p.faint(i)))
            .unwrap_or(p.joints[landmark::NOSE])
    }

    const LIMBS: [usize; 6] = [
        landmark::LEFT_WRIST,
        landmark::RIGHT_WRIST,
        landmark::LEFT_KNEE,
        landmark::RIGHT_KNEE,
        landmark::LEFT_ANKLE,
        landmark::RIGHT_ANKLE,
    ];

    /// The room's real people and its phantoms, each frame: (real
    /// people, phantoms), with the real ones' body centres.
    fn living_room(
        field: PlayField,
        rng: &mut Rng,
        t: f32,
    ) -> (Vec<RawPose>, Vec<RawPose>, Vec<Vec2>) {
        let mut real = Vec::new();
        let mut centres = Vec::new();
        // A grown-up on the couch, legs out of view under a blanket, still
        // but breathing and shifting a little: torso 0.5-0.7 (the S10e
        // recording's 0.62), arms and head 0.4-0.7.
        let mut couch = body(560.0, 0.55, true);
        for j in &mut couch {
            j.y += 4.0 * (t * 1.3).sin();
        }
        real.push(detect(field, &couch, 2.0, rng, &mut |i, r| match i {
            landmark::LEFT_KNEE
            | landmark::RIGHT_KNEE
            | landmark::LEFT_ANKLE
            | landmark::RIGHT_ANKLE => 0.1 * r.next(),
            _ if landmark::CORE.contains(&i) => 0.5 + 0.2 * r.next(),
            _ => 0.35 + 0.35 * r.next(),
        }));
        centres.push(average(landmark::CORE.iter().map(|&i| couch[i])).unwrap());
        // A grown-up far back, walking slowly across: everything 0.33-0.5.
        let far = body(-300.0 + 40.0 * (t * 0.5).sin(), 0.4, false);
        real.push(detect(field, &far, 3.0, rng, &mut |_, r| {
            0.33 + 0.17 * r.next()
        }));
        centres.push(average(landmark::CORE.iter().map(|&i| far[i])).unwrap());
        // A small child, faint (0.3-0.55), limbs lost one frame in eight.
        let kid = body(-750.0, 0.3, false);
        real.push(detect(field, &kid, 0.06 * 75.0, rng, &mut |i, r| {
            let lose = if LIMBS.contains(&i) {
                0.12
            } else if landmark::CORE.contains(&i) {
                0.05
            } else {
                0.0
            };
            if r.next() < lose {
                0.1
            } else {
                0.3 + 0.25 * r.next()
            }
        }));
        centres.push(average(landmark::CORE.iter().map(|&i| kid[i])).unwrap());

        let mut phantoms = Vec::new();
        // The desk with a lamp and a monitor: static, torso 0.17-0.51
        // (mean ~0.30), a few head points ~0.3, limbs ~0.1-0.25 (as
        // measured on the S10e recording).
        let desk = body(-60.0, 0.4, true);
        phantoms.push(detect(field, &desk, 6.0, rng, &mut |i, r| {
            if landmark::CORE.contains(&i) {
                0.17 + 0.3 * r.next() * r.next().sqrt() + 0.05
            } else if i <= 8 {
                0.2 + 0.2 * r.next()
            } else {
                0.05 + 0.2 * r.next()
            }
        }));
        // The leather recliner: 0.02-0.18 everywhere, jumping about.
        let chair = body(250.0, 0.25, true);
        phantoms.push(detect(field, &chair, 40.0, rng, &mut |_, r| {
            0.02 + 0.16 * r.next()
        }));
        // A coat on a door: confident (0.55-0.7, every keypoint) but no
        // person's shape: arms three torsos long, legs four.
        let mut coat = body(900.0, 0.35, false);
        let t0 = 250.0 * 0.35;
        for (s, e, w) in [
            (
                landmark::LEFT_SHOULDER,
                landmark::LEFT_ELBOW,
                landmark::LEFT_WRIST,
            ),
            (
                landmark::RIGHT_SHOULDER,
                landmark::RIGHT_ELBOW,
                landmark::RIGHT_WRIST,
            ),
        ] {
            coat[e] = coat[s] + Vec2::new(0.0, -1.5 * t0);
            coat[w] = coat[s] + Vec2::new(0.0, -3.0 * t0);
        }
        for (h, k, a) in [
            (
                landmark::LEFT_HIP,
                landmark::LEFT_KNEE,
                landmark::LEFT_ANKLE,
            ),
            (
                landmark::RIGHT_HIP,
                landmark::RIGHT_KNEE,
                landmark::RIGHT_ANKLE,
            ),
        ] {
            coat[k] = coat[h] + Vec2::new(0.0, -2.0 * t0);
            coat[a] = coat[h] + Vec2::new(0.0, -4.0 * t0);
        }
        phantoms.push(detect(field, &coat, 2.0, rng, &mut |_, r| {
            0.55 + 0.15 * r.next()
        }));
        (real, phantoms, centres)
    }

    #[test]
    fn phantoms_are_never_followed_and_real_people_always_are() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        // The home screen (everyone tracked is shown), 3 minutes.
        let mut world = tracker_world(field, None);
        let mut rng = Rng(7);
        let (mut followed_from, mut missing, mut phantom_frames) =
            ([None::<usize>; 3], [0u32; 3], 0u32);
        let frames = 30 * 180;
        for k in 0..frames {
            let (real, phantoms, centres) = living_room(field, &mut rng, k as f32 / 30.0);
            let mut poses = phantoms;
            // The model's order: phantoms first or last, by turns.
            if k % 2 == 0 {
                poses.extend(real)
            } else {
                poses.splice(0..0, real);
            }
            step(&mut world, poses);
            let players = world.resource::<Players>();
            let near = |c: Vec2| {
                players
                    .iter()
                    .any(|(_, p)| centre_of(p).distance(c) < 0.6 * p.torso_length())
            };
            for (r, &c) in centres.iter().enumerate() {
                if near(c) {
                    followed_from[r].get_or_insert(k);
                } else if followed_from[r].is_some() {
                    missing[r] += 1;
                }
            }
            let extra = players
                .iter()
                .filter(|(_, p)| {
                    !centres
                        .iter()
                        .any(|&c| centre_of(p).distance(c) < 0.6 * p.torso_length())
                })
                .count();
            phantom_frames += (extra > 0) as u32;
        }
        let tracked = world.resource::<Tracked>();
        eprintln!(
            "followed from {followed_from:?}, missing {missing:?}, phantom frames {phantom_frames}, births {}, furniture {}",
            tracked.births, tracked.furniture_drops
        );
        assert_eq!(phantom_frames, 0, "a phantom was followed");
        for r in 0..3 {
            // Each real person within a second, and then in every frame.
            assert!(
                followed_from[r].is_some_and(|k| k <= 30),
                "person {r} followed from {:?}",
                followed_from[r]
            );
            assert_eq!(missing[r], 0, "person {r} lost in {} frames", missing[r]);
        }
        assert_eq!(tracked.births, 3, "births: one per real person");
    }

    #[test]
    fn plausible_skeletons() {
        let seen = [0.9; LANDMARK_COUNT];
        for (scale, sitting) in [(1.0, false), (0.75, false), (0.3, false), (0.6, true)] {
            let j = body(0.0, scale, sitting);
            assert!(
                Evidence::of(&j, &seen).plausible,
                "scale {scale} sitting {sitting}"
            );
        }
        // Upside down (hips over the shoulders).
        let mut j = body(0.0, 0.7, false);
        for i in landmark::CORE {
            j[i].y = -j[i].y;
        }
        assert!(!Evidence::of(&j, &seen).plausible);
        // A forearm three torsos long.
        let mut j = body(0.0, 0.7, false);
        j[landmark::LEFT_WRIST] = j[landmark::LEFT_ELBOW] + Vec2::new(0.0, 3.0 * 250.0 * 0.7);
        assert!(!Evidence::of(&j, &seen).plausible);
        // ... unless the camera barely sees that wrist.
        let mut faint = seen;
        faint[landmark::LEFT_WRIST] = 0.1;
        assert!(Evidence::of(&j, &faint).plausible);
    }

    #[test]
    fn a_still_faint_body_that_got_in_is_dropped_as_furniture_but_a_still_person_is_not() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let mut world = tracker_world(field, None);
        let mut rng = Rng(3);
        let (chair, person) = (body(-400.0, 0.45, true), body(500.0, 0.55, true));
        // For a second the chair looks like someone (a lucky stretch: the
        // light changed), then it's its faint self again; the person on
        // the couch sits perfectly still the whole time, seen as well as
        // a person is (0.5-0.7).
        let mut chair_tracked_at = Vec::new();
        for k in 0..30 * 20 {
            let lucky = k < 30;
            let c = detect(field, &chair, 1.0, &mut rng, &mut |i, r| {
                if lucky {
                    0.55 + 0.1 * r.next()
                } else if landmark::CORE.contains(&i) || i == 0 {
                    0.25 + 0.1 * r.next()
                } else {
                    0.1
                }
            });
            let p = detect(field, &person, 1.0, &mut rng, &mut |_, r| {
                0.5 + 0.2 * r.next()
            });
            step(&mut world, vec![c, p]);
            let tracked = world.resource::<Tracked>();
            let at = |x: f32| {
                tracked
                    .iter()
                    .any(|(_, t)| (centre_of(t).x - x).abs() < 100.0)
            };
            if at(-400.0) {
                chair_tracked_at.push(k);
            }
            if k > 30 {
                assert!(at(500.0), "the still person was dropped at frame {k}");
            }
        }
        let tracked = world.resource::<Tracked>();
        let last = chair_tracked_at.last().copied();
        eprintln!(
            "chair tracked {} frames, last {last:?}; furniture drops {}",
            chair_tracked_at.len(),
            tracked.furniture_drops
        );
        // Born from the lucky stretch, then dropped FURNITURE_SECS into
        // being still and faint (its quality takes ~2 s to fall), and not
        // followed again.
        assert!(
            last.is_some_and(|k| k < 30 * 9),
            "the chair is still followed at {last:?}"
        );
        assert_eq!(tracked.furniture_drops, 1);
    }

    #[test]
    fn phantoms_never_take_a_seat_or_show_while_joining() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let mut world = tracker_world(field, Some((4, 0)));
        let mut rng = Rng(11);
        // Phantoms with a "hand up" on every seat's spot: the desk's faint
        // scores, and the coat's confident but impossible shape.
        for k in 0..30 * 30 {
            let mut poses = Vec::new();
            for (n, x) in [-720.0f32, -240.0, 240.0, 720.0].into_iter().enumerate() {
                let f = sim::body_frame(x, 0.7, false);
                let mut j = skeleton_reaching(
                    x,
                    0.7,
                    false,
                    [
                        f[landmark::LEFT_HIP],
                        f[landmark::RIGHT_SHOULDER] + Vec2::new(20.0, 240.0),
                    ],
                );
                if n % 2 == 1 {
                    let s = j[landmark::LEFT_SHOULDER];
                    j[landmark::LEFT_WRIST] = s + Vec2::new(0.0, -4.0 * 175.0);
                    j[landmark::LEFT_ANKLE] = s + Vec2::new(0.0, -6.0 * 175.0);
                    poses.push(detect(field, &j, 2.0, &mut rng, &mut |_, r| {
                        0.55 + 0.15 * r.next()
                    }));
                } else {
                    poses.push(detect(field, &j, 5.0, &mut rng, &mut |i, r| {
                        if landmark::CORE.contains(&i) || i <= 8 || i == landmark::RIGHT_WRIST {
                            0.2 + 0.25 * r.next()
                        } else {
                            0.1 * r.next()
                        }
                    }));
                }
            }
            step(&mut world, poses);
            let players = world.resource::<Players>();
            assert!(
                players.slots.iter().all(Option::is_none),
                "a phantom plays at frame {k}"
            );
            assert!(
                players.joining.iter().all(Option::is_none),
                "a phantom shows as joining at frame {k}"
            );
            assert_eq!(world.resource::<crate::seats::Seats>().seated(), 0);
        }
    }

    // ---- the furniture rule (TrackedPlayer::furniture) --------------------

    /// A track for the rule's own tests, born from `ev` at the origin.
    fn track(ev: &Evidence) -> TrackedPlayer {
        TrackedPlayer::born(
            body(0.0, 0.4, false),
            [0.3; LANDMARK_COUNT],
            Vec2::ZERO,
            ev,
            0.0,
        )
    }

    #[test]
    fn furniture_takes_still_and_faint_and_few_keypoints_all_three() {
        let mut p = track(&Evidence::default());
        let mut at = |still: f32, quality: f32, keypoints: f32| {
            (p.still_for, p.quality, p.keypoints) = (still, quality, keypoints);
            p.furniture()
        };
        assert!(at(FURNITURE_SECS, 0.35, 7.9));
        assert!(at(60.0, 0.0, 0.0));
        assert!(
            !at(FURNITURE_SECS - 0.01, 0.0, 0.0),
            "not still for long enough"
        );
        assert!(!at(60.0, BIRTH_CORE, 0.0), "torso seen well enough");
        assert!(!at(60.0, 0.0, BIRTH_KEYPOINTS), "enough keypoints");
    }

    #[test]
    fn moving_restarts_the_furniture_clock_and_jitter_does_not() {
        let dt = 1.0 / 30.0;
        // Faint all along (0.25, 4 keypoints), torso 100: still is the body
        // centre within STILL torso lengths (35) of where it came to rest.
        let ev = Evidence {
            core: 0.25,
            keypoints: 4,
            plausible: true,
            torso: Some(100.0),
        };
        let mut rng = Rng(5);
        // Up to 14 off each frame (pairs at most 28 apart): jitter.
        let mut hold = |p: &mut TrackedPlayer, at: Vec2, frames: usize| {
            let mut dropped = false;
            for _ in 0..frames {
                p.observe(
                    at + Vec2::new(rng.next() - 0.5, rng.next() - 0.5) * 20.0,
                    &ev,
                    dt,
                );
                dropped |= p.furniture();
            }
            dropped
        };
        let mut p = track(&ev);
        assert!(!hold(&mut p, Vec2::ZERO, 117), "3.9 s still");
        // A shift of 40 (over 35): the clock starts again.
        assert!(
            !hold(&mut p, Vec2::new(40.0, 0.0), 117),
            "3.9 s still after the shift"
        );
        assert!(
            hold(&mut p, Vec2::new(40.0, 0.0), 6),
            "4.1 s still: dropped"
        );
        // A faint body that shifts every 3 s is never dropped.
        let mut p = track(&ev);
        for n in 0..20 {
            assert!(
                !hold(&mut p, Vec2::new(40.0 * (n % 2) as f32, 0.0), 90),
                "shifting, at {n}"
            );
        }
        // A tiny torso (20): still within at least 12, not 7.
        let ev = Evidence {
            torso: Some(20.0),
            ..ev
        };
        let mut p = track(&ev);
        for (k, x) in (0..150).map(|k| (k, if k % 2 == 0 { 0.0 } else { 10.0 })) {
            p.observe(Vec2::new(x, 0.0), &ev, dt);
            assert_eq!(p.furniture(), k >= 120, "10 off and back, frame {k}");
        }
    }

    /// One body that walked in and then kept still, through the tracker.
    #[derive(Debug)]
    struct StillRun {
        /// Followed when it stopped.
        followed: bool,
        /// The still frame (30 a second) it was first not followed at.
        lost_at: Option<usize>,
        drops: u32,
        /// Its smoothed tracking quality and keypoints, last seen.
        quality: f32,
        keypoints: f32,
    }

    /// `others` each frame (e.g. the player whose turn it is) and one body:
    /// 2 s walking in sideways to `joints`, seen well (0.6-0.8, legs too),
    /// then `secs` still there, jittered by `jitter`, scored by `score`.
    fn walk_in_then_keep_still(
        seed: u64,
        joints: &[Vec2; LANDMARK_COUNT],
        jitter: f32,
        secs: f32,
        others: &mut dyn FnMut(usize, &mut Rng) -> Vec<RawPose>,
        score: &mut dyn FnMut(usize, &mut Rng) -> f32,
    ) -> StillRun {
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let mut world = tracker_world(field, None);
        let mut rng = Rng(seed);
        let centre = average(landmark::CORE.iter().map(|&i| joints[i])).unwrap();
        let find = |world: &World| {
            world
                .resource::<Tracked>()
                .iter()
                .find(|(_, p)| centre_of(p).distance(centre) < 0.6 * p.torso_length().max(60.0))
                .map(|(_, p)| (p.quality, p.keypoints))
        };
        let lead = 60;
        for k in 0..lead {
            let shift = Vec2::new(-200.0 * (1.0 - k as f32 / lead as f32), 0.0);
            let mut poses = others(k, &mut rng);
            poses.push(detect(
                field,
                &joints.map(|j| j + shift),
                2.0,
                &mut rng,
                &mut |_, r| 0.6 + 0.2 * r.next(),
            ));
            step(&mut world, poses);
        }
        let mut run = StillRun {
            followed: find(&world).is_some(),
            lost_at: None,
            drops: 0,
            quality: 0.0,
            keypoints: 0.0,
        };
        for k in 0..(secs * 30.0) as usize {
            let mut poses = others(lead + k, &mut rng);
            poses.push(detect(field, joints, jitter, &mut rng, score));
            step(&mut world, poses);
            match find(&world) {
                Some((q, n)) => (run.quality, run.keypoints) = (q, n),
                None => {
                    run.lost_at.get_or_insert(k);
                }
            }
        }
        run.drops = world.resource::<Tracked>().furniture_drops;
        run
    }

    fn kept(run: &StillRun) -> bool {
        run.followed && run.lost_at.is_none() && run.drops == 0
    }

    const LEGS: [usize; 4] = [
        landmark::LEFT_KNEE,
        landmark::RIGHT_KNEE,
        landmark::LEFT_ANKLE,
        landmark::RIGHT_ANKLE,
    ];

    #[test]
    fn a_small_child_standing_still_and_seen_is_never_dropped() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // A small child (scale 0.3, torso 75) standing still for a minute,
        // jittered 1.5: seen as a near child is (every joint 0.45-0.65),
        // and faintly (0.3-0.55, the faint child of the birth gate).
        for (name, lo, span) in [("clear", 0.45, 0.2), ("faint", 0.3, 0.25)] {
            let run = walk_in_then_keep_still(
                21,
                &body(-500.0, 0.3, false),
                1.5,
                60.0,
                &mut |_, _| Vec::new(),
                &mut |_, r| lo + span * r.next(),
            );
            eprintln!("small child standing, {name}: {run:?}");
            assert!(kept(&run), "{name}: {run:?}");
        }
    }

    #[test]
    fn a_grown_up_sitting_still_on_the_sofa_is_never_dropped() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // The S10e couch recording's person, perfectly still for a minute:
        // torso 0.5-0.7, head and arms 0.35-0.7, legs under a blanket 0-0.1.
        let run = walk_in_then_keep_still(
            22,
            &body(560.0, 0.55, true),
            2.0,
            60.0,
            &mut |_, _| Vec::new(),
            &mut |i, r| {
                if LEGS.contains(&i) {
                    0.1 * r.next()
                } else if landmark::CORE.contains(&i) {
                    0.5 + 0.2 * r.next()
                } else {
                    0.35 + 0.35 * r.next()
                }
            },
        );
        eprintln!("grown-up on the sofa: {run:?}");
        assert!(kept(&run), "{run:?}");
    }

    #[test]
    fn a_player_waiting_for_their_turn_is_never_dropped() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        // The player whose turn it is, moving about on the left (0.7-0.9).
        let mut active = |k: usize, rng: &mut Rng| {
            let t = k as f32 / 30.0;
            let j = body(-450.0 + 150.0 * (t * 0.8).sin(), 0.7, false)
                .map(|j| j + Vec2::new(0.0, 20.0 * (t * 3.0).sin()));
            vec![detect(field, &j, 2.0, rng, &mut |_, r| {
                0.7 + 0.2 * r.next()
            })]
        };
        // Waiting on the right, standing still with arms down for a
        // minute, seen well (0.55-0.8).
        let run = walk_in_then_keep_still(
            23,
            &body(450.0, 0.7, false),
            2.0,
            60.0,
            &mut active,
            &mut |_, r| 0.55 + 0.25 * r.next(),
        );
        eprintln!("waiting, in view: {run:?}");
        assert!(kept(&run), "in view: {run:?}");
        // Waiting at the picture's edge, only the right half in it: the
        // nose and the right side 0.45-0.65, the left side 0.05. Torso mean
        // ~0.3 (under BIRTH_CORE): kept by its 9 keypoints (8 needed).
        // (MediaPipe's left side: 1-3, and the odd landmarks from 7.)
        let run = walk_in_then_keep_still(
            24,
            &body(850.0, 0.7, false),
            2.0,
            60.0,
            &mut active,
            &mut |i, r| {
                if (1..=3).contains(&i) || (i >= 7 && i % 2 == 1) {
                    0.05
                } else {
                    0.45 + 0.2 * r.next()
                }
            },
        );
        eprintln!("waiting, half in view: {run:?}");
        assert!(kept(&run), "half in view: {run:?}");
    }

    #[test]
    fn a_dim_partly_hidden_child_on_the_sofa() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // A small child sitting still on the sofa at the back of the room
        // (scale 0.25, torso 62), legs hidden behind the coffee table
        // (0-0.1), every other joint `b` +- 0.075 in a dim room, for 30 s.
        // Kept down to 0.325 (torso ~0.33, ~8.8 keypoints: kept by the
        // keypoints alone); at 0.30 dropped (see the ignored test below).
        for b in [0.45, 0.4, 0.375, 0.35, 0.325] {
            let run = dim_sofa_child(b);
            eprintln!(
                "dim child on the sofa, joints {b:.3} +- 0.075: kept {}, {run:?}",
                kept(&run)
            );
            assert!(kept(&run), "joints {b}: {run:?}");
        }
    }

    fn dim_sofa_child(b: f32) -> StillRun {
        walk_in_then_keep_still(
            25,
            &body(600.0, 0.25, true),
            2.0,
            30.0,
            &mut |_, _| Vec::new(),
            &mut |i, r| {
                if LEGS.contains(&i) {
                    0.1 * r.next()
                } else {
                    b - 0.075 + 0.15 * r.next()
                }
            },
        )
    }

    /// A REAL PERSON THE RULE DROPS (2026-11-23, an open decision;
    /// the rule is unchanged): the child of the test above, sitting still
    /// on the sofa in a dimmer room, every seen joint 0.225-0.375 (mean
    /// 0.30), legs 0-0.1. Followed after walking in, then dropped as
    /// furniture ~6.6 s into sitting still (frame 199): the torso's
    /// smoothed quality ~0.30-0.35 (under BIRTH_CORE 0.36) and ~6.5
    /// keypoints at 0.3 or more (under BIRTH_KEYPOINTS 8). That is the
    /// desk phantom's own evidence (~0.30, ~5), so the rule can't tell
    /// them apart; and at a furniture place only a clear birth (0.5, 10
    /// keypoints) brings the child back for FURNITURE_MEMORY (60 s).
    #[test]
    #[ignore = "a dim still child on the sofa is dropped as furniture: maintainer to decide"]
    fn a_dimmer_still_child_on_the_sofa_is_kept() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let run = dim_sofa_child(0.3);
        eprintln!("dim child on the sofa, joints 0.300 +- 0.075: {run:?}");
        assert!(kept(&run), "{run:?}");
    }

    #[test]
    fn a_still_faint_phantom_is_dropped_and_its_place_remembered() {
        let _turn = INBOX_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let mut world = tracker_world(field, None);
        let mut rng = Rng(26);
        // A coat on a chair: for 1.5 s it looks like someone (0.55-0.65,
        // the light changed) and is followed; then its faint self, torso
        // and head 0.2-0.35, the rest 0.05-0.15 (the desk's ~0.3 and ~5
        // keypoints). Later a weaker lucky stretch (0.40-0.48 for 1.5 s:
        // enough for an ordinary birth, not a clear one).
        let coat = body(-300.0, 0.45, true);
        let (lucky, faint_until, second, end) = (
            45,
            45 + 30 * 12,
            45 + 30 * 12 + 45,
            45 + 30 * 12 + 45 + 30 * 5,
        );
        let mut tracked_frames = Vec::new();
        for k in 0..end {
            let pose = detect(field, &coat, 2.0, &mut rng, &mut |i, r| {
                if k < lucky {
                    0.55 + 0.1 * r.next()
                } else if (faint_until..second).contains(&k) {
                    0.4 + 0.08 * r.next()
                } else if landmark::CORE.contains(&i) || i <= 8 {
                    0.2 + 0.15 * r.next()
                } else {
                    0.05 + 0.1 * r.next()
                }
            });
            step(&mut world, vec![pose]);
            if world.resource::<Tracked>().iter().next().is_some() {
                tracked_frames.push(k);
            }
        }
        let drops = world.resource::<Tracked>().furniture_drops;
        let last = tracked_frames.last().copied();
        eprintln!(
            "coat tracked {} frames, last {last:?}; furniture drops {drops}",
            tracked_frames.len()
        );
        assert!(
            tracked_frames.first().is_some_and(|&k| k < lucky),
            "the coat was never followed: the test needs it to be"
        );
        // Dropped some seconds after turning faint (frame 277 at seed 26:
        // 7.7 s, as its smoothed quality and keypoints fall), and not
        // followed again at that place after the second lucky stretch.
        assert!(
            last.is_some_and(|k| k < lucky + 30 * 10),
            "still followed at {last:?}"
        );
        assert!(
            tracked_frames.iter().all(|&k| k < faint_until),
            "followed again after the drop"
        );
        assert_eq!(drops, 1);
    }
}

/// Recordings through the tracker, for phantoms:
/// `DAD_PHANTOM_REPLAY="<rec>/poses.csv;<rec2>/poses.csv" cargo test --lib
/// phantom_replay -- --ignored --nocapture`. Recordings stay on the machine
/// (personal data): this prints aggregates only. Each recording plays as
/// recorded, then for 10 minutes of its frames drawn at random (a long
/// evening in the same room), with the real person taken to be each
/// frame's best-seen body. Also counts what the old join gate (3 frames
/// in a row with a strong torso) would have let in besides that person.
#[cfg(test)]
#[test]
#[ignore]
fn phantom_replay() {
    use bevy::ecs::system::RunSystemOnce;
    let Ok(paths) = std::env::var("DAD_PHANTOM_REPLAY") else {
        return;
    };
    let field = PlayField {
        size: Vec2::new(1920.0, 1080.0),
    };
    for path in paths.split(';').filter(|p| !p.is_empty()) {
        let text = std::fs::read_to_string(path).expect("poses.csv");
        let frames: Vec<PoseFrame> = text
            .lines()
            .filter_map(|line| {
                let v: Vec<f32> = line
                    .split(',')
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                (v.len() >= 2).then(|| {
                    PoseFrame::from_flat(&v[2..], v[1] as usize, true, PoseSourceKind::Camera)
                })
            })
            .collect();
        let name = std::path::Path::new(path)
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut seed = 12345u64;
        let boot = 30 * 600;
        for (pass, n) in [
            ("as recorded", frames.len()),
            ("10 min drawn at random", boot),
        ] {
            let mut world = World::new();
            world.insert_resource(Time::<()>::default());
            world.insert_resource(field);
            world.init_resource::<PoseStats>();
            world.init_resource::<Tracked>();
            world.init_resource::<Players>();
            world.init_resource::<looks::TrackedLooks>();
            world.init_resource::<looks::PlayerLooks>();
            world.init_resource::<posture::Postures>();
            world.init_resource::<crate::seats::Seats>();
            let (mut raw, mut hist, mut main_frames, mut main_kept, mut extra_frames, mut first) =
                (0usize, [0u32; MAX_PLAYERS + 1], 0u32, 0u32, 0u32, None);
            // The old gate: (centre, frames in a row strong) per body.
            let (mut old_pending, mut old_admits): (Vec<(Vec2, u32)>, u32) = (Vec::new(), 0);
            for k in 0..n {
                let f = if pass == "as recorded" {
                    k
                } else {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as usize % frames.len()
                };
                let frame = &frames[f];
                raw += frame.poses.len();
                let world_of = |p: &RawPose, i: usize| {
                    field.to_world(Vec2::new(1.0 - p.landmarks[i].pos.x, p.landmarks[i].pos.y))
                };
                let core = |p: &RawPose| {
                    landmark::CORE
                        .iter()
                        .map(|&i| p.landmarks[i].visibility)
                        .sum::<f32>()
                        / 4.0
                };
                let centre =
                    |p: &RawPose| average(landmark::CORE.iter().map(|&i| world_of(p, i))).unwrap();
                let main = frame
                    .poses
                    .iter()
                    .max_by(|a, b| core(a).total_cmp(&core(b)))
                    .filter(|p| core(p) >= 0.3)
                    .map(|p| (centre(p), p));
                // The old gate on everything but the real person.
                let mut next = Vec::new();
                for p in frame
                    .poses
                    .iter()
                    .filter(|p| main.is_none_or(|(c, _)| centre(p).distance(c) > 120.0))
                {
                    let v: Vec<f32> = landmark::CORE
                        .iter()
                        .map(|&i| p.landmarks[i].visibility)
                        .collect();
                    let strong = v.iter().filter(|&&x| x >= VISIBLE).count() >= MIN_CORE_JOINTS
                        || (v.iter().all(|&x| x >= HIDDEN)
                            && v.iter().sum::<f32>() >= FAINT_CORE * 4.0);
                    if !strong {
                        continue;
                    }
                    let c = centre(p);
                    let seen = old_pending
                        .iter()
                        .filter(|(a, _)| a.distance(c) < MATCH_RADIUS)
                        .map(|&(_, n)| n)
                        .max()
                        .unwrap_or(0)
                        + 1;
                    if seen >= JOIN_FRAMES {
                        old_admits += 1;
                    } else {
                        next.push((c, seen));
                    }
                }
                old_pending = next;
                submit_frame(PoseFrame {
                    poses: frame.poses.clone(),
                    mirror: frame.mirror,
                    source: frame.source,
                });
                world
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_secs_f32(1.0 / 30.0));
                world.run_system_once(ingest_frames).unwrap();
                world.run_system_once(expire_players).unwrap();
                world.run_system_once(looks::update_looks).unwrap();
                world.run_system_once(posture::update_postures).unwrap();
                world.run_system_once(crate::seats::update_players).unwrap();
                let tracked = world.resource::<Tracked>();
                hist[tracked.iter().count()] += 1;
                let centre_of = |p: &TrackedPlayer| {
                    average(landmark::CORE.iter().filter_map(|&i| p.faint(i)))
                        .unwrap_or(p.joints[landmark::NOSE])
                };
                let near = |c: Vec2, p: &TrackedPlayer| {
                    centre_of(p).distance(c) < 0.6 * p.torso_length().max(60.0)
                };
                if let Some((c, _)) = main {
                    if tracked.iter().any(|(_, p)| near(c, p)) {
                        first.get_or_insert(k);
                    }
                    if first.is_some() {
                        main_frames += 1;
                        main_kept += tracked.iter().any(|(_, p)| near(c, p)) as u32;
                    }
                }
                extra_frames += tracked
                    .iter()
                    .any(|(_, p)| main.is_none_or(|(c, _)| !near(c, p)))
                    as u32;
            }
            let t = world.resource::<Tracked>();
            eprintln!(
                "{name} [{pass}]: {n} frames, {:.2} raw poses/frame; tracked 0/1/2/3/4: {:?}; real person followed from frame {first:?}, then kept {main_kept}/{main_frames}; frames with anyone else tracked {extra_frames}; births {}, furniture drops {}, candidate-frames held back {}; the old gate would have let others in {old_admits} times",
                raw as f32 / n as f32,
                hist,
                t.births,
                t.furniture_drops,
                t.held_back
            );
        }
    }
}
