//! Gestures: a shared catalogue of body and hand motions, read robustly
//! from the phone's 2D keypoints, for every game (docs/GESTURES.md).
//!
//! At sofa distance a torso is about 60 px tall in the phone's 640x360
//! ultra-wide picture, so a pixel of keypoint jitter is about 2% of it;
//! small children are smaller still and often cut off at the bottom of the
//! picture; grown-ups near the camera lose their heads at the top. So:
//! - everything is measured in the player's own torso lengths from the
//!   middle of their shoulders ([`frame`]), learnt per player;
//! - motions are read from their shape over the last second (size, axis,
//!   straightness, roundness, reversals, rate: [`track`]), never from one
//!   frame, with the player's own jitter learnt and taken off;
//! - every gesture has a continuous strength (0..1) and a discrete moment
//!   it starts (`fired`), with hysteresis and a short dwell, so it neither
//!   flickers nor fires on jitter;
//! - the rhythmic hand motions compete (one wins), so a pat is never also
//!   a stroke; a game can narrow what it listens for ([`Recognizer::listen`])
//!   and the closest of those wins;
//! - missing joints are bridged (a wrist gone for a few frames), faint
//!   joints beyond the picture's edge still count where it matters (both
//!   arms up out of the top), and nothing needs the feet or the head.
//!
//! ```ignore
//! // One per seat, in the game's state:
//! readers: [dadtainment_sdk::gestures::Recognizer; 4],
//! // Each frame:
//! let r = self.readers[slot].update(ctx.player(slot).as_ref(), ctx.dt());
//! if r.fired(Gesture::Clap) { /* ... */ }
//! let s = r.get(Gesture::Pat); // s.active, s.strength, s.vigor, s.rate, s.beat
//! ```
//!
//! The catalogue ([`Gesture`]) and how each is told apart are in
//! docs/GESTURES.md; the synthetic corpus and the test battery are in
//! [`synth`] and `tests/gesture_battery.rs`; real recordings replay with
//! [`corpus`].

pub mod corpus;
mod detect;
pub mod frame;
pub mod synth;
pub mod track;

use crate::{Body, Turning, Vec2, landmark as lm};

pub use frame::Frame;

/// How many gestures the catalogue has.
pub const COUNT: usize = 21;

/// The catalogue. Each is one clear motion that makes physical sense, told
/// apart from the others (docs/GESTURES.md has the table).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Gesture {
    /// A hand up by the head, swinging side to side.
    Wave,
    /// A hand bobbing down and up at chest or tummy height.
    Pat,
    /// A hand sweeping along a line, again and again (brushing, stroking).
    Stroke,
    /// A hand making small quick circles (scrubbing, shampoo).
    Scrub,
    /// A hand making big slow circles (stirring a big pot).
    Stir,
    /// A raised hand shaking quickly (a feather wand, a rattle).
    Wiggle,
    /// Hands fluttering quickly down low (tickling a tummy).
    Tickle,
    /// Both hands rubbing side to side together (drying with a towel).
    Towel,
    /// Arms cradled in front, swaying (rocking a baby).
    Rock,
    /// Hands meeting in front (each clap fires).
    Clap,
    /// A hand up by the shoulder flung forward and down.
    Throw,
    /// Both hands low together, lifted up quickly.
    Scoop,
    /// A hand held out towards the screen, still (offering, feeding).
    Offer,
    /// Arms opened wide, then closed round the chest and held.
    Hug,
    /// One arm held straight out to the side.
    Point,
    /// Both arms up high (a V; never one arm alone).
    ArmsUp,
    /// Both arms out wide at shoulder height.
    ArmsWide,
    /// A jump (each fires).
    Jump,
    /// Crouching down low.
    Squat,
    /// Marching or jogging on the spot.
    March,
    /// Turning the body to a side (held).
    Turn,
}

/// How a gesture behaves in time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Repeated: active while it goes on; `beat` each swing or turn.
    Rhythm,
    /// A pose held: active while held.
    Hold,
    /// A moment: fires once each time.
    Moment,
}

impl Gesture {
    pub const ALL: [Gesture; COUNT] = [
        Gesture::Wave,
        Gesture::Pat,
        Gesture::Stroke,
        Gesture::Scrub,
        Gesture::Stir,
        Gesture::Wiggle,
        Gesture::Tickle,
        Gesture::Towel,
        Gesture::Rock,
        Gesture::Clap,
        Gesture::Throw,
        Gesture::Scoop,
        Gesture::Offer,
        Gesture::Hug,
        Gesture::Point,
        Gesture::ArmsUp,
        Gesture::ArmsWide,
        Gesture::Jump,
        Gesture::Squat,
        Gesture::March,
        Gesture::Turn,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Gesture::Wave => "wave",
            Gesture::Pat => "pat",
            Gesture::Stroke => "stroke",
            Gesture::Scrub => "scrub",
            Gesture::Stir => "stir",
            Gesture::Wiggle => "wiggle",
            Gesture::Tickle => "tickle",
            Gesture::Towel => "towel",
            Gesture::Rock => "rock",
            Gesture::Clap => "clap",
            Gesture::Throw => "throw",
            Gesture::Scoop => "scoop",
            Gesture::Offer => "offer",
            Gesture::Hug => "hug",
            Gesture::Point => "point",
            Gesture::ArmsUp => "arms up",
            Gesture::ArmsWide => "arms wide",
            Gesture::Jump => "jump",
            Gesture::Squat => "squat",
            Gesture::March => "march",
            Gesture::Turn => "turn",
        }
    }

    pub fn kind(self) -> Kind {
        match self {
            Gesture::Wave
            | Gesture::Pat
            | Gesture::Stroke
            | Gesture::Scrub
            | Gesture::Stir
            | Gesture::Wiggle
            | Gesture::Tickle
            | Gesture::Towel
            | Gesture::Rock
            | Gesture::March => Kind::Rhythm,
            Gesture::Clap | Gesture::Throw | Gesture::Scoop | Gesture::Jump => Kind::Moment,
            _ => Kind::Hold,
        }
    }

    /// The rhythmic hand motions that compete (one wins at a time).
    pub fn is_hand_rhythm(self) -> bool {
        self.kind() == Kind::Rhythm && self != Gesture::March
    }
}

/// One gesture's reading this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Signal {
    /// 0..1: how clearly it's being done (smoothed, continuous).
    pub strength: f32,
    /// It's going on (after its dwell, with hysteresis; a moment stays
    /// active for a moment after it fires).
    pub active: bool,
    /// It started (or, for a moment, happened) this frame.
    pub fired: bool,
    /// How long it's been active (s).
    pub held_for: f32,
    /// Rhythms: how vigorously, 1 typical (0.5 gentle, 2 hard).
    pub vigor: f32,
    /// Rhythms: repeats a second.
    pub rate: f32,
    /// Rhythms: one swing (or half a turn) happened this frame.
    pub beat: bool,
    /// Where it acts (torso lengths from the middle of the shoulders, y up).
    pub at: Option<Vec2>,
    /// Which hand (0 the player's left, 1 their right; None: both or body).
    pub hand: Option<usize>,
}

/// Everything read from a player this frame.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub signals: [Signal; COUNT],
    /// A body is being read (shoulders seen).
    pub tracked: bool,
    /// A new pose arrived this frame (the camera is slower than the game).
    pub fresh: bool,
    /// Each hand where it is (torso lengths from the middle of the
    /// shoulders, y up), lightly smoothed.
    pub hands: [Option<Vec2>; 2],
    /// The middle of the shoulders (world units).
    pub origin: Vec2,
    /// World units per torso length.
    pub scale: f32,
}

impl Default for Reading {
    fn default() -> Self {
        Reading {
            signals: [Signal::default(); COUNT],
            tracked: false,
            fresh: false,
            hands: [None; 2],
            origin: Vec2::ZERO,
            scale: 0.0,
        }
    }
}

impl Reading {
    pub fn get(&self, g: Gesture) -> Signal {
        self.signals[g.index()]
    }
    pub fn fired(&self, g: Gesture) -> bool {
        self.signals[g.index()].fired
    }
    pub fn active(&self, g: Gesture) -> bool {
        self.signals[g.index()].active
    }
    pub fn strength(&self, g: Gesture) -> f32 {
        self.signals[g.index()].strength
    }
    /// The strongest active gesture, if any.
    pub fn best(&self) -> Option<Gesture> {
        Gesture::ALL
            .into_iter()
            .filter(|g| self.active(*g))
            .max_by(|a, b| self.strength(*a).total_cmp(&self.strength(*b)))
    }
    /// A body-frame point back in world units.
    pub fn to_world(&self, u: Vec2) -> Vec2 {
        self.origin + u * self.scale
    }
}

/// Hysteresis and dwell for one gesture.
#[derive(Clone, Copy, Debug, Default)]
struct Trigger {
    on: bool,
    edge: f32,
    held: f32,
    moment: f32,
}

/// (on, off, dwell on, dwell off).
fn trigger_params(g: Gesture) -> (f32, f32, f32, f32) {
    match g {
        Gesture::March => (0.5, 0.25, 0.25, 0.8),
        Gesture::Offer => (0.55, 0.3, 0.3, 0.25),
        Gesture::Hug => (0.5, 0.3, 0.1, 0.3),
        // (Arms wide held a little longer: a hug opens wide on its way.)
        Gesture::ArmsWide => (0.6, 0.35, 0.4, 0.2),
        Gesture::Point | Gesture::ArmsUp => (0.6, 0.35, 0.2, 0.2),
        Gesture::Squat => (0.6, 0.35, 0.15, 0.2),
        Gesture::Turn => (0.6, 0.35, 0.2, 0.3),
        _ => (0.5, 0.2, 0.05, 0.5),
    }
}

/// One player's gesture reader. Feed it every frame (None when the player
/// isn't seen); it learns the player as they play.
#[derive(Clone, Debug)]
pub struct Recognizer {
    t: f32,
    last_fresh: f32,
    key: [f32; 8],
    framer: frame::Framer,
    det: detect::Detect,
    turning: Turning,
    triggers: [Trigger; COUNT],
    listen: [bool; COUNT],
    reading: Reading,
    smooth_hands: [Option<Vec2>; 2],
}

impl Default for Recognizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Recognizer {
    pub fn new() -> Self {
        Recognizer {
            t: 0.0,
            last_fresh: 0.0,
            key: [f32::NAN; 8],
            framer: frame::Framer::default(),
            det: detect::Detect::default(),
            turning: Turning::new(),
            triggers: [Trigger::default(); COUNT],
            listen: [true; COUNT],
            reading: Reading::default(),
            smooth_hands: [None; 2],
        }
    }

    /// Forget the player (a new one sat down).
    pub fn reset(&mut self) {
        let listen = self.listen;
        *self = Recognizer::new();
        self.listen = listen;
    }

    /// Listen only for these (others read nothing). The rhythmic hand
    /// motions compete among those listened for, so a game asking for a
    /// pat gets a pat even from a child whose pat looks a little like a
    /// stroke. Empty: everything.
    pub fn listen(&mut self, only: &[Gesture]) {
        self.listen = [only.is_empty(); COUNT];
        for g in only {
            self.listen[g.index()] = true;
        }
    }

    /// Facing the TV again (a new round): the turn's neutral relearnt.
    pub fn calibrate(&mut self, body: &Body) {
        self.turning.calibrate(body);
    }

    /// The last reading.
    pub fn reading(&self) -> &Reading {
        &self.reading
    }

    /// Reads one frame.
    pub fn update(&mut self, body: Option<&Body>, dt: f32) -> &Reading {
        self.t += dt;
        let t = self.t;
        let mut out = detect::Out::default();
        let mut fresh = false;
        let mut frame = None;
        if let Some(b) = body {
            let key = [
                lm::LEFT_SHOULDER,
                lm::RIGHT_SHOULDER,
                lm::LEFT_WRIST,
                lm::RIGHT_WRIST,
            ]
            .map(|i| b.joint_raw(i).0);
            let key = [
                key[0].x, key[0].y, key[1].x, key[1].y, key[2].x, key[2].y, key[3].x, key[3].y,
            ];
            fresh = key != self.key;
            self.key = key;
            if fresh {
                let sdt = (t - self.last_fresh).clamp(1.0 / 120.0, 0.5);
                self.last_fresh = t;
                frame = self.framer.update(b, sdt);
                let turn = self.turning.update(b, sdt);
                if let Some(f) = &frame {
                    out = self.det.read(t, sdt, f, turn, &self.listen);
                }
            } else if self.reading.tracked {
                out = self.det.hold(t);
            }
        }
        let tracked = frame.is_some() || (!fresh && body.is_some() && self.reading.tracked);
        if body.is_none() || (fresh && frame.is_none()) {
            self.det.lost(t);
        }

        let mut r = Reading {
            tracked,
            fresh,
            ..Reading::default()
        };
        if let Some(f) = &frame {
            r.origin = f.origin;
            r.scale = f.scale;
            for k in 0..2 {
                self.smooth_hands[k] = match (f.hand[k], self.smooth_hands[k]) {
                    (Some(h), Some(s)) if s.distance(h) < 0.6 => Some(s + (h - s) * 0.6),
                    (h, _) => h,
                };
            }
        } else if !tracked {
            self.smooth_hands = [None; 2];
        } else {
            r.origin = self.reading.origin;
            r.scale = self.reading.scale;
        }
        r.hands = self.smooth_hands;

        for g in Gesture::ALL {
            let i = g.index();
            let listened = self.listen[i];
            let (e_on, e_hold) = if listened && tracked {
                (out.on[i], out.hold[i])
            } else {
                (0.0, 0.0)
            };
            let prev = self.reading.signals[i];
            let tr = &mut self.triggers[i];
            let mut s = Signal {
                hand: out.hand[i],
                at: out.at[i],
                vigor: out.vigor[i],
                rate: out.rate[i],
                ..Signal::default()
            };
            s.strength =
                prev.strength + (e_hold.min(1.0) - prev.strength) * (1.0 - (-dt / 0.12).exp());
            if g.kind() == Kind::Moment {
                tr.moment = (tr.moment - dt).max(0.0);
                if listened && out.moment[i] {
                    s.fired = true;
                    tr.moment = 0.35;
                    s.strength = s.strength.max(out.hold[i].max(0.8));
                }
                s.active = tr.moment > 0.0;
            } else {
                let (on, off, dwell_on, dwell_off) = trigger_params(g);
                if tr.on {
                    tr.edge = if e_hold < off { tr.edge + dt } else { 0.0 };
                    if tr.edge > dwell_off {
                        tr.on = false;
                        tr.edge = 0.0;
                    }
                } else {
                    tr.edge = if e_on >= on { tr.edge + dt } else { 0.0 };
                    if tr.edge >= dwell_on {
                        tr.on = true;
                        tr.edge = 0.0;
                        tr.held = 0.0;
                        s.fired = true;
                    }
                }
                s.active = tr.on;
                s.beat = tr.on && out.beat[i];
            }
            tr.held = if s.active { tr.held + dt } else { 0.0 };
            s.held_for = tr.held;
            if !s.active && s.at.is_none() {
                s.at = None;
            }
            r.signals[i] = s;
        }
        self.reading = r;
        &self.reading
    }

    /// The shapes of the last moment's motion (left hand, right hand, their
    /// middle, their difference), for tuning and debug overlays.
    pub fn shapes(&self) -> [Option<track::Shape>; 4] {
        self.det.shapes()
    }

    /// A one-line summary of what's read (for traces and debugging).
    pub fn describe(&self) -> String {
        let mut s = format!("[{}] ", self.det.debug);
        for g in Gesture::ALL {
            let x = self.reading.get(g);
            if x.active || x.strength > 0.3 {
                s.push_str(&format!(
                    "{}{}:{:.2} ",
                    g.name(),
                    if x.active { "*" } else { "" },
                    x.strength
                ));
            }
        }
        s
    }
}
