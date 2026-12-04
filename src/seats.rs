//! Seats: who plays a game, out of everyone the camera sees.
//!
//! A game has as many seats as its manifest's `max_players` (Popcorn 4,
//! Francci and Balloon Bop 2), shown as spots along the bottom of the
//! screen, one per stretch of floor. To take a free seat, stand in front of
//! its spot and hold a hand up, still, for CLAIM_SECS (CLAIM_SECS_ROUND
//! mid-round): a ring in the seat's colour fills over you, "Join?". Only
//! someone standing to play can (standing_to_play: on their feet, not on
//! the sofa, and at playing distance), so people watching from the sofa or
//! the back, pointing or waving, never join. The seated people are the game's
//! players, by seat (seat 1 is player 1, in player 1's colour). Everyone
//! else isn't drawn and can't press or catch anything: [`update_players`]
//! writes the [`Players`] view that the rest of the app reads. On the home
//! screen (and in the avatar creator) there are no seats and everyone is
//! shown.
//!
//! A seated player keeps their seat wherever they move. The tracker keeps
//! their slot while they stay in view; the seat keeps their look (a
//! fingerprint, looks.rs) and checks it: if the tracker hands their slot
//! to someone else (a spectator walking across in front), the seat follows
//! whoever looks like them, or waits for them, and never takes on the
//! other person. Lost, they're found again by their look, or as someone
//! new right where they were whose look fits. Someone in view without a
//! seat for SPECTATOR_AFTER is a spectator: never given a seat but by
//! joining. A seat whose player has been gone for SEAT_FREE_AFTER reopens
//! for someone else, mid-round too.
//!
//! The ready check: a game about to start a round asks for it
//! (op::READY_CHECK). Each seated player raises a hand once (taking a seat
//! counts) and stays ready; until then they're drawn muted, with a raised
//! hand bobbing over them as a reminder. Someone standing on a free spot
//! who hasn't joined yet is drawn the same way, and the start waits for
//! them (up to PENDING_WAIT). Once everyone is ready a short count-in
//! (GRACE_SECS) leaves room for one more to join, then the game is told
//! once (FLAG_ALL_READY).
//!
//! Zones (manifest `zones`, for games of big swings): the spots spread
//! wide, a line shows where one player's floor ends, and while a round
//! plays, a player who comes up to the line holds the game ("Back to your
//! side!") until they step back. Nobody loses anything; the game just
//! waits. `zones: true` gives each seat its own zone; a number N fewer
//! than the seats shares them out (seat i in zone i % N: the Game Room's
//! two lanes, two bowlers each), the zone's seats side by side in it and
//! no line between partners.
//!
//! A game may put only its first seats in play for a while
//! (op::SEAT_LIMIT: table tennis is for two). Nobody seated is shut out
//! while there's room: someone in a seat out of play moves into a free
//! seat in play (their own zone's first: P3 to P1, P4 to P2), keeping
//! their look, in the new seat's colour, and stays there when the limit
//! lifts. Only those with no free seat to go to wait out of play until
//! the limit is lifted: not drawn, not host, their spots hidden, never
//! freed while out of play.

use bevy::prelude::*;

use crate::art::{ArtMaterial, Shape, mix};
use crate::gesture::{HoldTimer, Seen};
use crate::launcher::AUTOPLAY;
use crate::pose::looks::{Fingerprint, PlayerLooks, TrackedLooks};
use crate::pose::{MAX_PLAYERS, PlayField, Players, Tracked, TrackedPlayer, landmark as lm};
use crate::theme::{CREAM, GameFont, PLAYER_COLORS, set_label, spawn_label, z};
use dadtainment_sdk::protocol::{READY_CHOOSING, READY_HANDS, READY_MARKED};

/// Raise a hand this long, still, on a free seat's spot to take it...
const CLAIM_SECS: f32 = 1.6;
/// ... and this long while a round plays (nobody joins by accident then).
const CLAIM_SECS_ROUND: f32 = 2.0;
/// The claim's ring and "Join?" show once a hand has been up this long.
const CLAIM_SHOW: f32 = 0.25;
/// A raised hand moving more than this (torso lengths, against the
/// shoulders) from where it has been resting starts the claim again:
/// waving, pointing about and stretching don't join...
const CLAIM_STILL: f32 = 0.45;
/// ... where it rests following the hand slowly (seconds), so a hand that
/// settles higher after going up, or sags as the arm tires, holds on
/// (2026-11-22: the ring filled and then reset at the last moment: against
/// where it first went up, a slow sag reset it late).
const CLAIM_FOLLOW: f32 = 1.0;
/// A claim carries on, counting, through the hand (or the spot, or
/// standing) going missing this long (seconds; as the pause gesture's
/// PAUSE_GRACE)...
const CLAIM_GRACE: f32 = 0.35;
/// ... and after that drains at this rate (seconds a second) rather than
/// starting again: a longer dropout (a wrist lost against the light for
/// half a second, a child's ankles on the rug) costs its own length, not
/// the whole hold...
const CLAIM_DRAIN: f32 = 1.0;
/// ... but the hand seen down (both wrists in view, under the shoulders) drains
/// it at this rate at once: a hand going up and down (dancing, a game's
/// moves) never adds up to a join.
const CLAIM_DROP: f32 = 4.0;
/// ... and through the hand seen elsewhere this long (a stray frame or
/// three; waving is longer).
const CLAIM_STRAY: f32 = 0.12;
/// Only someone at playing distance may join: their torso at least this
/// long (world units of a 1080-high field; people far back are smaller)...
const MIN_TORSO: f32 = 90.0;
/// ... and at least this much of the seated players' (their median: a
/// small child beside a grown-up is about half their size, someone far
/// back less).
const NEAR_PLAYERS: f32 = 0.4;
/// Someone smaller (a small child) joins with their feet down on the
/// playing floor (the ankles in the picture's lowest FEET_LOW: someone
/// further back stands higher in it), their torso still at least
/// MIN_CHILD_TORSO and NEAR_CHILD of the seated players'.
const FEET_LOW: f32 = 0.3;
const MIN_CHILD_TORSO: f32 = 55.0;
const NEAR_CHILD: f32 = 0.25;
/// A raised hand (hand_up), in torso lengths: a wrist this far over the
/// shoulders is raised whatever the arm...
const HAND_HIGH: f32 = 1.0;
/// ... from this far, with the arm raised: the elbow no more than
/// ELBOW_DROP under its shoulder (or the wrist HAND_UP_LOW_ELBOW over the
/// shoulders and clear of the head), the forearm rising at least
/// FOREARM_RISE and leaning in over the head no more than LEAN_IN of that,
/// unless the hand is OFF_HEAD across from the head's middle.
const HAND_UP: f32 = 0.4;
const HAND_UP_LOW_ELBOW: f32 = 0.55;
const ELBOW_DROP: f32 = 0.1;
const FOREARM_RISE: f32 = 0.15;
const LEAN_IN: f32 = 0.7;
const OFF_HEAD: f32 = 0.35;
/// Someone in view without a seat this long is a spectator: never given a
/// seat by where they stand (only by joining).
const SPECTATOR_AFTER: f32 = 3.0;
/// A seat's tracked person whose look stops matching its player's (this
/// many typical spreads, looks.rs)...
const MISMATCH: f32 = 2.5;
/// ... while someone else's matches well (this close, and under half as
/// far) for SWAP_SECS: the seat moves to them (the tracker swapped a
/// player and a spectator who crossed).
const SAME_LOOK: f32 = 1.5;
const SWAP_SECS: f32 = 0.5;
/// A seat's tracked person who looks clearly like someone else (this many
/// spreads: another outfit, not the light changing) for STRANGER_SECS,
/// with nobody in view who looks like its player (hidden behind the one
/// who took their slot): the seat waits for its player instead, as if
/// they'd left the camera, so the other person isn't drawn as them.
const STRANGER: f32 = 4.0;
const STRANGER_SECS: f32 = 1.5;
/// Someone new where a lost player was, whose look is known, inherits the
/// seat only within this many spreads of the player's look.
const LOOSE_LOOK: f32 = 3.0;
/// A seated player's look learns this fast (per second) while it matches.
const LOOK_LEARN: f32 = 0.3;
/// A seat reopens after its player has been gone this long.
const SEAT_FREE_AFTER: f32 = 5.0;
/// The active gauge (pose::posture): at least this is clearly playing...
const ACTIVE: f32 = 0.5;
/// ... under this, not playing (still, and not both facing the camera and
/// on the playing floor).
const INACTIVE: f32 = 0.3;
/// A seat whose player has been inactive this long (still in view: on the
/// sofa now) can be handed on to someone standing on its spot, clearly
/// playing, who holds a hand up (as joining).
const HANDOVER_IDLE: f32 = 10.0;
/// Time on the playing floor fills (and empties) the gauge's share of it
/// over this long (seconds).
const ZONE_TAU: f32 = 2.0;
/// The person in a seat whose size suddenly differs this much from its
/// player's (a small child's slot handed to a grown-up behind them) is
/// someone else, if their look doesn't say otherwise.
const SIZE_JUMP: f32 = 0.4;
/// A seat's player's size learns this fast (per second).
const SIZE_LEARN: f32 = 1.0;
/// A seated player's hand up this long makes them ready.
const READY_SECS: f32 = 0.6;
/// Everyone ready: the count-in before the game starts (room for one more).
const GRACE_SECS: f32 = 3.0;
/// ... and when every seat is taken.
const FULL_GRACE: f32 = 1.0;
/// Someone likely to join (on a free spot, coming up to one, raising a
/// hand by one) who doesn't holds the start this long at most (2026-11-09:
/// the youngest players are often slower to join: 10 s, only for someone
/// already on a spot, was too eager).
const PENDING_WAIT: f32 = 15.0;
/// While the start waits, a seated (ready) player holding a hand up this
/// much longer than it takes to be ready starts without them.
const SKIP_SECS: f32 = 2.0;
/// Someone closing on a free spot at this many torso lengths a second (or
/// faster), from no more than APPROACH_FROM away, is coming to join...
const APPROACH_SPEED: f32 = 0.25;
const APPROACH_FROM: f32 = 4.0;
/// ... and someone this near one (torso lengths) who raises a hand or
/// warms up (the gauge at LIVELY and rising) may be about to.
const NEAR_SPOT: f32 = 2.5;
const LIVELY: f32 = 0.45;
/// Zones: a player this close to their line (or over it) holds the round...
const ZONE_HOLD_AT: f32 = 70.0;
/// ... until they're this far back from it, for ZONE_CLEAR_SECS.
const ZONE_CLEAR_AT: f32 = 150.0;
const ZONE_CLEAR_SECS: f32 = 0.5;
/// The line starts to glow from this far.
const ZONE_WARN: f32 = 280.0;
const SPOT_Y: f32 = -478.0;
/// The line over the spots during the ready check: above the "READY!"
/// marks (SPOT_Y + 52, 30 px), not on them.
const HINT_OVER_READY: f32 = 112.0;
/// Markers over a head (the raised-hand reminder, "Join?", the host's
/// badge) stay at least this far under the top edge: clear of it, and of
/// the Play Card's goal line along the top (docs/SETUP.md).
pub const HEAD_MARK_TOP: f32 = 190.0;

/// Desktop development (DAD_SEAT=<1..4>, dev.rs): the first person in view
/// takes this seat at once (0: off). Reproduces someone alone in a seat a
/// game's limit leaves out (P4 in table tennis).
pub static DEV_SEAT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// What a game shows of its seats (op::SEATS_*).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum SeatMode {
    /// No spots, no joining.
    Hidden,
    /// Between rounds: every spot shows; free seats can be taken.
    #[default]
    Open,
    /// Playing: only free seats' spots show (faint), and can be taken.
    Round,
}

impl SeatMode {
    pub fn from_op(mode: u8) -> Self {
        match mode {
            0 => Self::Hidden,
            2 => Self::Round,
            _ => Self::Open,
        }
    }
}

#[derive(Clone, Copy)]
struct Holder {
    /// Their slot in [`Tracked`].
    tracked: usize,
    /// Their identity (looks.rs), once known: finds them again.
    seed: Option<u32>,
    /// Out of view since (None while in view).
    gone_since: Option<f32>,
    /// Where they last stood (across the floor).
    last_x: f32,
    /// What they look like (looks.rs), kept by the seat itself: it learns
    /// only while it matches, so it stays theirs when the tracker hands
    /// their slot to someone else.
    print: Option<Fingerprint>,
    /// Someone else (tracked slot) has matched their look better than the
    /// person in the seat, for this long.
    doubt: Option<(usize, f32)>,
    /// The person in the seat has looked like a stranger for this long.
    stranger: f32,
    /// Their torso (world units, learned while they're in the seat): a
    /// sudden change is someone else in their slot.
    torso: Option<f32>,
    /// A slot found to be someone else (stranger): never taken for them
    /// again until it looks like them, or empties.
    shunned: Option<usize>,
    /// How long they've been inactive (the gauge under INACTIVE) in view.
    idle_for: f32,
}

impl Holder {
    fn new(tracked: usize, seed: Option<u32>, last_x: f32, print: Option<Fingerprint>) -> Self {
        Self {
            tracked,
            seed,
            gone_since: None,
            last_x,
            print,
            doubt: None,
            stranger: 0.0,
            torso: None,
            shunned: None,
            idle_for: 0.0,
        }
    }
}

/// Someone raising a hand on a free seat's spot.
#[derive(Clone, Copy)]
struct Claim {
    seat: usize,
    held: f32,
    /// Where the hand has been resting (against the shoulders, torso
    /// lengths; following it over CLAIM_FOLLOW).
    start: Vec2,
    /// How long it has been missing or astray (CLAIM_GRACE, CLAIM_STRAY).
    gap: f32,
}

/// A lost player who reappears as a new person (the tracker dropped them,
/// e.g. hidden behind someone) this close to where they were is them.
const RETURN_RADIUS: f32 = 300.0;

/// A ready check in progress.
#[derive(Clone, Copy, Default)]
struct Check {
    /// Per seat: raised a hand since the check began (or sat down during it).
    ready: [bool; MAX_PLAYERS],
    /// Per seat: how long their hand has been up (through the camera
    /// losing it a moment: gesture::HoldTimer).
    up_for: [HoldTimer; MAX_PLAYERS],
    /// The count-in so far (everyone ready, nobody left to wait for).
    settled: f32,
    /// Everyone seated is ready, but someone on a spot hasn't joined: how
    /// long they've been waited for.
    waited: f32,
    /// The seated players chose to start without them (a hand held up).
    skipped: bool,
}

#[derive(Resource, Default)]
pub struct Seats {
    /// The running game's seats (0: no game, everyone is shown).
    capacity: usize,
    /// Each player keeps to their own stretch of floor (manifest `zones`):
    /// how many zones (0: none).
    zones: usize,
    /// The game has only its first seats in play (op::SEAT_LIMIT; 0: all).
    limit: usize,
    /// When the limit was last lifted: a seat back in play whose player
    /// is away gets its full SEAT_FREE_AFTER from then.
    lifted_at: f32,
    pub mode: SeatMode,
    holders: [Option<Holder>; MAX_PLAYERS],
    /// Per tracked slot: the free seat they're claiming, and for how long.
    claims: [Option<Claim>; MAX_PLAYERS],
    /// Per tracked slot: how long since they last read as standing to play
    /// (None: not lately), so a frame or a few of flickering joints don't
    /// stop a join (CLAIM_GRACE).
    join_lost: [Option<f32>; MAX_PLAYERS],
    /// Per tracked slot: since when someone has been in it.
    seen_since: [Option<f32>; MAX_PLAYERS],
    /// Per tracked slot: since when they've been in view without a seat
    /// (SPECTATOR_AFTER of it makes them a spectator).
    unseated_since: [Option<f32>; MAX_PLAYERS],
    /// Per tracked slot: how much they've been on the playing floor,
    /// standing (0..1, ZONE_TAU): the gauge's share of it.
    in_zone: [f32; MAX_PLAYERS],
    /// Per tracked slot: the active gauge (pose::posture) as of this frame.
    gauge: [f32; MAX_PLAYERS],
    /// Per tracked slot: the gauge's trend (per second, smoothed) and how
    /// fast they're closing on the nearest free spot (torso lengths a
    /// second, smoothed), and how far it was last frame.
    gauge_trend: [f32; MAX_PLAYERS],
    closing: [f32; MAX_PLAYERS],
    gap: [Option<f32>; MAX_PLAYERS],
    /// Which seats in play were taken last frame (FLAG_PLAYERS_CHANGED).
    taken_was: [bool; MAX_PLAYERS],
    players_changed: bool,
    /// The ready check is waiting for someone likely to join: the seat
    /// they'd take.
    waiting_for: Option<usize>,
    check: Option<Check>,
    /// It passed this frame (read once by the game's frame).
    all_ready: bool,
    /// Per tracked slot: drawn muted in this seat's colour (seated and not
    /// ready yet, or on a free spot and not joined).
    ghosts: [Option<usize>; MAX_PLAYERS],
    /// Per tracked slot: standing on a free spot, not joined.
    pending: [bool; MAX_PLAYERS],
    /// Zones: per seat, at (or over) the line.
    over: [bool; MAX_PLAYERS],
    /// Zones: how close anyone is to a line (0 far .. 1 on it).
    near_line: f32,
    /// Zones: the round is held until everyone steps back.
    hold: bool,
    /// Zones: the players are all in one zone (or nobody's seated), so the
    /// floor is all theirs and a round shows no line.
    lone: bool,
    clear_for: f32,
    last_run: Option<f32>,
    /// A taken seat's spot hides (the avatar creator: its one spot would
    /// sit under the choices).
    pub quiet_taken: bool,
    /// Tests: autoplay for these seats alone (the static is shared by every
    /// test running at once).
    #[cfg(test)]
    autoplay: bool,
    /// Tests: every visible join hold that reset (why, and how far along).
    #[cfg(test)]
    resets: Vec<(&'static str, f32)>,
    /// op::ZONE_CENTRE: while a round plays, each seated player is shown
    /// (and given to the game) with their hips at the middle of their own
    /// zone, or of the screen when they play alone.
    centre: bool,
    /// Per seat: the hips' x, smoothed, that the centring moves across.
    centre_from: [Option<f32>; MAX_PLAYERS],
    /// The ready check's mode (protocol::READY_*: the Play Card's; 0 or 1:
    /// raised hands, as ever).
    ready_mode: u8,
    /// The game's start line, shown big with "Starting in N"
    /// (op::COUNT_IN_LINE).
    count_line: String,
    /// The host and their cursor as of the last frame (control.rs), for
    /// READY_CHOOSING: a raise that drives the cursor isn't a ready.
    host: HostView,
}

/// The host as the ready check needs them (control.rs writes it).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct HostView {
    /// The host's seat (None: nobody hosts, or someone without a seat).
    pub seat: Option<usize>,
    /// Somebody hosts (seated or not).
    pub hosting: bool,
    /// The host's cursor is up and resting off every choice.
    pub cursor_free: bool,
    /// The host's cursor is holding a choice now.
    pub choosing: bool,
}

impl Seats {
    /// A game starts: its seats, all free, open for joining, with `zones`
    /// zones (0: none).
    pub fn start(&mut self, capacity: usize, zones: usize) {
        let capacity = capacity.clamp(1, MAX_PLAYERS);
        *self = Self {
            capacity,
            zones: zones.min(capacity),
            ..default()
        };
    }

    /// Only the first `limit` seats in play (0 or the capacity: all). The
    /// rest keep their people, out of play until it's lifted.
    pub fn set_limit(&mut self, limit: usize) {
        let limit = if limit >= self.capacity { 0 } else { limit };
        if limit == self.limit {
            return;
        }
        if self.limit != 0 && (limit == 0 || limit > self.limit) {
            self.lifted_at = self.last_run.unwrap_or(0.0);
        }
        info!(
            "seats: {} in play",
            if limit == 0 {
                "every seat".to_string()
            } else {
                format!("{limit} seats")
            }
        );
        self.limit = limit;
        self.claims = Default::default();
        self.move_in();
        let active = self.active();
        if let Some(c) = &mut self.check {
            for i in active..MAX_PLAYERS {
                c.ready[i] = false;
                c.up_for[i] = HoldTimer::default();
            }
        }
    }

    /// Under a limit: everyone in view in a seat out of play moves into a
    /// free seat in play, their own zone's first (seat i is in zone
    /// i % zones), else any. Their holder (tracked slot, identity) goes
    /// with them, and so does their readiness. Those with nowhere to go
    /// stay out of play.
    fn move_in(&mut self) {
        let active = self.active();
        if self.limit == 0 {
            return;
        }
        for i in active..self.capacity {
            let Some(h) = self.holders[i].filter(|h| h.gone_since.is_none()) else {
                continue;
            };
            let free = |j: usize| self.holders[j].is_none();
            let same_zone = (self.zones > 0)
                .then(|| {
                    (i % self.zones..active)
                        .step_by(self.zones)
                        .find(|&j| free(j))
                })
                .flatten();
            let Some(j) = same_zone.or_else(|| (0..active).find(|&j| free(j))) else {
                continue;
            };
            info!(
                "seats: seat {}'s player moves to seat {} ({} seats in play)",
                i + 1,
                j + 1,
                active
            );
            self.holders[j] = Some(h);
            self.holders[i] = None;
            if let Some(c) = &mut self.check {
                c.ready[j] = c.ready[i];
                c.up_for[j] = c.up_for[i];
                c.ready[i] = false;
                c.up_for[i] = HoldTimer::default();
            }
            for claim in &mut self.claims {
                if claim.is_some_and(|c| c.seat == j) {
                    *claim = None;
                }
            }
        }
    }

    /// The seats in play: all of them, or the game's limit.
    fn active(&self) -> usize {
        if self.limit > 0 {
            self.limit.min(self.capacity)
        } else {
            self.capacity
        }
    }

    /// The zones in play (0: none): never more than the seats in play,
    /// and one zone is the whole floor.
    fn zoned(&self) -> usize {
        let z = self.zones.min(self.active());
        if z > 1 { z } else { 0 }
    }

    /// Back to the home screen: no seats, everyone shown.
    pub fn end(&mut self) {
        *self = Self::default();
    }

    /// op::ZONE_CENTRE (off by default, and when the game ends).
    pub fn set_centre(&mut self, on: bool) {
        if self.centre != on {
            self.centre = on;
            self.centre_from = [None; MAX_PLAYERS];
        }
    }

    /// Where seat `i`'s player is held when centring: the middle of the
    /// screen alone (or all in one zone), else their zone's middle.
    fn centre_x(&self, i: usize, field: &PlayField) -> f32 {
        let z = self.zoned();
        if self.lone || z == 0 {
            0.0
        } else {
            self.zone(i % z, field).0
        }
    }

    pub fn set_ready_check(&mut self, on: bool) {
        if !on {
            self.check = None;
        } else if self.check.is_none() {
            self.check = Some(Check::default());
        }
    }

    /// The ready check's mode (protocol::READY_*; 0 leaves it): a new mode
    /// starts the check afresh (readiness for one isn't for another).
    pub fn set_ready_mode(&mut self, mode: u8) {
        if mode == 0 || mode == self.ready_mode.max(READY_HANDS) {
            return;
        }
        self.ready_mode = mode;
        if self.check.is_some() {
            self.check = Some(Check::default());
        }
    }

    /// The game marks a seated player ready, or not (op::READY_MARK: they
    /// held their own choice on a per-player step).
    pub fn mark_ready(&mut self, seat: usize, ready: bool) {
        if let Some(c) = self.check.as_mut().filter(|_| seat < MAX_PLAYERS) {
            c.ready[seat] = ready;
            if !ready {
                c.up_for[seat] = HoldTimer::default();
            }
        }
    }

    /// The game's start line for the count-in (op::COUNT_IN_LINE).
    pub fn set_count_line(&mut self, line: &str) {
        if self.count_line != line {
            self.count_line = line.chars().take(80).collect();
        }
    }

    /// The host as of this frame (control.rs).
    pub(crate) fn set_host_view(&mut self, view: HostView) {
        if self.host != view {
            self.host = view;
        }
    }

    /// Taking a seat counts as ready only for the plain check: on a card
    /// with choices left (or a per-player step), a second raise (or the
    /// player's own hold) is the ready.
    fn join_is_ready(&self) -> bool {
        self.ready_mode <= READY_HANDS
    }

    /// The ready check passed (once).
    pub fn take_all_ready(&mut self) -> bool {
        std::mem::take(&mut self.all_ready)
    }

    /// Someone took or gave up a seat in play since this was last read
    /// (FLAG_PLAYERS_CHANGED: the game re-lays out at once).
    pub fn take_players_changed(&mut self) -> bool {
        std::mem::take(&mut self.players_changed)
    }

    /// Whom the start is waiting for (the seat they'd take), if anyone.
    pub fn waiting_for(&self) -> Option<usize> {
        self.waiting_for
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The person (tracked slot) in a seat (in play).
    pub fn tracked_of(&self, seat: usize) -> Option<usize> {
        self.holders
            .get(seat)
            .filter(|_| seat < self.active())?
            .filter(|h| h.gone_since.is_none())
            .map(|h| h.tracked)
    }

    /// Tests elsewhere: how many seats (in play or not) have a player in
    /// view now.
    #[cfg(test)]
    pub(crate) fn seated(&self) -> usize {
        self.holders
            .iter()
            .flatten()
            .filter(|h| h.gone_since.is_none())
            .count()
    }

    /// Tests elsewhere: autoplay for these seats (not the shared static).
    #[cfg(test)]
    pub(crate) fn set_autoplay(&mut self) {
        self.autoplay = true;
    }

    /// Tests elsewhere (control.rs): seat someone straight down.
    #[cfg(test)]
    pub(crate) fn sit(&mut self, seat: usize, tracked: usize) {
        self.holders[seat] = Some(Holder::new(tracked, None, 0.0, None));
    }

    /// The seat (in play) a person (tracked slot) holds.
    pub fn seat_of(&self, tracked: usize) -> Option<usize> {
        (0..self.active()).find(|&i| self.tracked_of(i) == Some(tracked))
    }

    /// Zones: the round waits while someone is at the line.
    pub fn zone_hold(&self) -> bool {
        self.hold
    }

    /// Where seat `i`'s spot shows: in the middle for someone playing alone
    /// (the game is theirs: its play area is centred on them), else its
    /// place in the layout ([`Seats::layout_x`]).
    pub fn spot_x(&self, i: usize, field: &PlayField) -> f32 {
        if self.lone_seat() == Some(i) {
            0.0
        } else {
            self.layout_x(i, field)
        }
    }

    /// The one seat (in play) that's taken, if just one is (held while
    /// they're briefly out of view, so the spot doesn't jump).
    fn lone_seat(&self) -> Option<usize> {
        let mut taken = (0..self.active()).filter(|&i| self.holders[i].is_some());
        let first = taken.next()?;
        taken.next().is_none().then_some(first)
    }

    /// The centre of seat `i`'s place in the layout (and, a zone per seat,
    /// its stretch of floor), whoever is seated.
    fn layout_x(&self, i: usize, field: &PlayField) -> f32 {
        let (n, z) = (self.active(), self.zoned());
        if z == 0 || z == n {
            return (i as f32 - (n as f32 - 1.0) * 0.5) * self.spacing(field);
        }
        // Several seats to a zone: side by side in it, its first seat
        // (P1, P2) outermost, so the halves mirror each other.
        let k = i % z;
        let members = (k..n).step_by(z).count();
        let j = (i / z) as f32 - (members as f32 - 1.0) * 0.5;
        let (centre, half) = self.zone(k, field);
        let out = if centre < 0.0 { -1.0 } else { 1.0 };
        centre - out * j * (half * 0.66).min(340.0)
    }

    fn spacing(&self, field: &PlayField) -> f32 {
        let n = self.active();
        if self.zoned() == n && n > 1 {
            // Far apart: the outer spots at 30% in from the edges' middle.
            return field.size.x * 0.6 / (n - 1) as f32;
        }
        (field.size.x * 0.8 / n.max(1) as f32).min(520.0)
    }

    /// Zone `k`'s middle and half its width (a zone per seat: the seat's
    /// spot and stretch; else the floor in equal parts).
    fn zone(&self, k: usize, field: &PlayField) -> (f32, f32) {
        let (n, z) = (self.active(), self.zoned());
        if z == n {
            return (self.layout_x(k, field), self.spacing(field) * 0.5);
        }
        let w = field.size.x / z.max(1) as f32;
        (-field.size.x * 0.5 + (k as f32 + 0.5) * w, w * 0.5)
    }

    /// The seat (in play, and `free(seat)`) someone at `x` would take:
    /// whose stretch of floor it is; with zones, the nearest such spot in
    /// the zone they're in.
    fn seat_at(&self, x: f32, field: &PlayField, free: impl Fn(usize) -> bool) -> Option<usize> {
        let (n, z) = (self.active(), self.zoned());
        if z == 0 {
            let half = self.spacing(field) * 0.5;
            return (0..n)
                .find(|&i| (x - self.layout_x(i, field)).abs() <= half)
                .filter(|&i| free(i));
        }
        let k = (0..z).find(|&k| {
            let (c, h) = self.zone(k, field);
            (x - c).abs() <= h
        })?;
        let away = |i: usize| (x - self.layout_x(i, field)).abs();
        (k..n)
            .step_by(z)
            .filter(|&i| free(i))
            .min_by(|&a, &b| away(a).total_cmp(&away(b)))
    }

    /// Zones: how far `x` is inside seat `i`'s zone from its nearest line
    /// with a neighbouring zone (negative: over it).
    fn from_line(&self, i: usize, x: f32, field: &PlayField) -> f32 {
        let z = self.zoned().max(1);
        let k = i % z;
        let (centre, half) = self.zone(k, field);
        let left = (k > 0).then(|| x - (centre - half));
        let right = (k + 1 < z).then(|| centre + half - x);
        left.into_iter().chain(right).fold(f32::INFINITY, f32::min)
    }

    /// The lines between neighbouring zones (none without zones, and none
    /// during a round played in one zone: it's all theirs).
    fn lines(&self, field: &PlayField) -> impl Iterator<Item = f32> + '_ {
        let z = self.zoned();
        let on =
            z > 1 && self.mode != SeatMode::Hidden && !(self.mode == SeatMode::Round && self.lone);
        let field = *field;
        (1..z).filter(move |_| on).map(move |k| {
            let (c, h) = self.zone(k, &field);
            c - h
        })
    }

    /// The ready check's count-in: seconds left, once everyone is ready.
    fn count_in(&self) -> Option<f32> {
        let c = self.check?;
        (c.settled > 0.0).then(|| self.grace() - c.settled)
    }

    fn grace(&self) -> f32 {
        if self.holders.iter().take(self.active()).all(|h| h.is_some()) {
            FULL_GRACE
        } else {
            GRACE_SECS
        }
    }

    /// How long a hand must be up to take a free seat now.
    fn claim_secs(&self) -> f32 {
        if self.mode == SeatMode::Round {
            CLAIM_SECS_ROUND
        } else {
            CLAIM_SECS
        }
    }

    /// Someone (tracked slot) has been in view without a seat for a while.
    pub fn spectator(&self, tracked: usize, now: f32) -> bool {
        self.unseated_since[tracked].is_some_and(|t| now - t >= SPECTATOR_AFTER)
    }

    /// Someone's (tracked slot) active gauge, 0..1 (pose::posture, with the
    /// time they've spent on the playing floor).
    pub fn gauge(&self, tracked: usize) -> f32 {
        self.gauge[tracked]
    }
}

/// Standing to play: upright, on their feet (not on the sofa: hips well
/// above the knees, the shins under them), and at playing distance (their
/// torso at least MIN_TORSO, and comparable to the seated players'
/// `seated` torsos; a small child, smaller still, with their feet down on
/// the playing floor: FEET_LOW). Only they can take a free seat or hold the
/// start. Joints the camera has faintly count (a small child's often
/// score under VISIBLE).
pub(crate) fn standing_to_play(p: &TrackedPlayer, seated: &[f32], field: &PlayField) -> bool {
    let pair = |a: usize, b: usize| -> Option<Vec2> {
        match (p.faint(a), p.faint(b)) {
            (Some(a), Some(b)) => Some((a + b) * 0.5),
            (a, b) => a.or(b),
        }
    };
    let (Some(sc), Some(hc)) = (
        pair(lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER),
        pair(lm::LEFT_HIP, lm::RIGHT_HIP),
    ) else {
        return false;
    };
    // (Upright, below, only with both of each: one shoulder over the
    // other side's hip leans by the body's width.)
    let whole = [
        lm::LEFT_SHOULDER,
        lm::RIGHT_SHOULDER,
        lm::LEFT_HIP,
        lm::RIGHT_HIP,
    ]
    .iter()
    .all(|&i| p.faint(i).is_some());
    let torso = sc.distance(hc);
    let mut sizes = seated.to_vec();
    sizes.sort_by(f32::total_cmp);
    let median = sizes.get(sizes.len() / 2).copied().unwrap_or(0.0);
    // Size alone can't tell a small child at the spots from a grown-up far
    // back (2026-11-11: grown-ups at the spots measure 160-200 on the
    // phone, so a 3-5 year old beside them is 70-100, around MIN_TORSO:
    // their join kept failing or starting again). Their feet can: at the
    // spots they're as low in the picture as anyone's there.
    let feet_low = pair(lm::LEFT_ANKLE, lm::RIGHT_ANKLE)
        .is_some_and(|a| a.y < -field.half().y + FEET_LOW * field.size.y);
    if torso < MIN_CHILD_TORSO || torso < NEAR_CHILD * median {
        return false;
    }
    if !feet_low && (torso < MIN_TORSO || torso < NEAR_PLAYERS * median) {
        return false;
    }
    let up = sc.y - hc.y;
    if up <= 0.0 || (whole && (sc.x - hc.x).abs() > 0.4 * up) {
        return false;
    }
    match pair(lm::LEFT_KNEE, lm::RIGHT_KNEE) {
        Some(knees) => {
            hc.y - knees.y >= 0.5 * torso
                && pair(lm::LEFT_ANKLE, lm::RIGHT_ANKLE)
                    .is_none_or(|a| knees.y - a.y >= 0.4 * torso)
        }
        // No knees in view: only someone so near that their legs are out
        // of the picture (else they're hidden behind something: sitting).
        None => hc.y < -field.half().y + 0.2 * field.size.y,
    }
}

/// The highest raised hand (seats::hand_up), against the shoulders' centre
/// in torso lengths: where a claim's hand is held.
fn raised_hand(p: &TrackedPlayer) -> Option<Vec2> {
    let torso = p.torso_length();
    let shoulders = shoulder_centre(p)?;
    let w = [
        (lm::LEFT_WRIST, lm::LEFT_ELBOW, lm::LEFT_SHOULDER),
        (lm::RIGHT_WRIST, lm::RIGHT_ELBOW, lm::RIGHT_SHOULDER),
    ]
    .into_iter()
    .filter_map(|(w, e, s)| raised(p, w, e, s, shoulders, torso))
    .max_by(|a, b| a.y.total_cmp(&b.y))?;
    Some((w - shoulders) / torso)
}

/// Either shoulder, or between both (faintly seen is enough).
fn shoulder_centre(p: &TrackedPlayer) -> Option<Vec2> {
    match (p.faint(lm::LEFT_SHOULDER), p.faint(lm::RIGHT_SHOULDER)) {
        (Some(a), Some(b)) => Some((a + b) * 0.5),
        (a, b) => a.or(b),
    }
}

/// One arm's wrist, if that hand is raised (seats::hand_up).
fn raised(
    p: &TrackedPlayer,
    wrist: usize,
    elbow: usize,
    shoulder: usize,
    shoulders: Vec2,
    torso: f32,
) -> Option<Vec2> {
    let w = p.faint(wrist)?;
    let over = (w.y - shoulders.y) / torso;
    // Well over any head (a grown-up's crown is about 0.6 torso over the
    // shoulders, a small child's 0.8): raised, however the arm looks.
    if over > HAND_HIGH {
        return Some(w);
    }
    if over < HAND_UP {
        return None;
    }
    // The head's middle: the nose, else between the ears.
    let head = p
        .faint(lm::NOSE)
        .or_else(|| p.faint(7).zip(p.faint(8)).map(|(a, b)| (a + b) * 0.5))
        .map_or(shoulders.x, |h| h.x);
    let beside = (w.x - head).abs() / torso;
    match (p.faint(elbow), p.faint(shoulder)) {
        (Some(e), Some(s)) => {
            // The upper arm out at least level, the forearm up from it and
            // not leaning in over the head (scratching it, a hand on the
            // head: the forearm lies across towards its middle).
            let rise = (w.y - e.y) / torso;
            let inward = (e.x - w.x) * (e.x - head).signum() / torso;
            let forearm = rise >= FOREARM_RISE && (inward <= LEAN_IN * rise || beside >= OFF_HEAD);
            // (With the elbow lower, as high as before 2026-11-11 and
            // clear of the head: a hand held up by the shoulder.)
            let arm = e.y >= s.y - ELBOW_DROP * torso
                || (over >= HAND_UP_LOW_ELBOW && beside >= OFF_HEAD);
            (forearm && arm).then_some(w)
        }
        // No elbow to go by: clear of the head.
        _ => (beside >= OFF_HEAD).then_some(w),
    }
}

/// A hand raised: either one (a small child's flickering joints, faintly
/// seen, count), and in the person's own torso lengths. A small child's
/// arms are short and their head big (2026-11-11: the smallest players
/// struggled to join with a hand clearly raised): a bent arm
/// with the hand by the head counts, as long as the hand isn't on it.
///
/// - the wrist over HAND_HIGH torso above the shoulders: raised;
/// - over HAND_UP, with the elbow seen: the upper arm at least about level
///   (the elbow no more than ELBOW_DROP under its shoulder: not a hand at
///   the face or ear with the elbow down), the forearm rising (FOREARM_RISE)
///   and leaning in over the head no more than LEAN_IN of its rise, unless
///   the hand is clear of the head (OFF_HEAD across from its middle);
/// - over HAND_UP, with no elbow: clear of the head.
pub fn hand_up(p: &TrackedPlayer) -> bool {
    let torso = p.torso_length();
    let Some(shoulders) = shoulder_centre(p) else {
        return false;
    };
    [
        (lm::LEFT_WRIST, lm::LEFT_ELBOW, lm::LEFT_SHOULDER),
        (lm::RIGHT_WRIST, lm::RIGHT_ELBOW, lm::RIGHT_SHOULDER),
    ]
    .into_iter()
    .any(|(w, e, s)| raised(p, w, e, s, shoulders, torso).is_some())
}

/// Both hands seen down: each wrist in view (faintly is enough) and under
/// the shoulders (a hand hovering at the "raised" line, a child's bent arm,
/// is only unclear: gesture::Seen).
pub fn hand_down(p: &TrackedPlayer) -> bool {
    let (Some(sh), torso) = (shoulder_centre(p), p.torso_length()) else {
        return false;
    };
    [lm::LEFT_WRIST, lm::RIGHT_WRIST]
        .iter()
        .all(|&w| p.faint(w).is_some_and(|w| (w.y - sh.y) / torso < 0.1))
}

/// Where someone stands across the floor (between their hips, else their
/// shoulders).
fn body_x(p: &TrackedPlayer) -> Option<f32> {
    // (Faintly seen is enough: a small child's hips and shoulders often
    // score under VISIBLE, and they were "on no spot".)
    let pair = |f: fn(&TrackedPlayer, usize) -> Option<Vec2>, a: usize, b: usize| {
        f(p, a).zip(f(p, b)).map(|(a, b)| (a.x + b.x) * 0.5)
    };
    pair(TrackedPlayer::joint, lm::LEFT_HIP, lm::RIGHT_HIP)
        .or_else(|| pair(TrackedPlayer::joint, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER))
        .or_else(|| pair(TrackedPlayer::faint, lm::LEFT_HIP, lm::RIGHT_HIP))
        .or_else(|| pair(TrackedPlayer::faint, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER))
}

pub struct SeatsPlugin;

impl Plugin for SeatsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Seats>()
            .add_systems(Startup, (spawn_spots, spawn_ghosts, spawn_zone_marks))
            .add_systems(
                Update,
                (
                    show_spots,
                    show_join,
                    show_ghosts,
                    show_zone_marks,
                    send_bots_home,
                    show_count_line,
                )
                    .after(crate::pose::PoseSystems)
                    .after(crate::marks::KeepOutSystems),
            );
    }
}

/// Autoplay where there are zones (the Game Room's lanes, Kitchen Crew's
/// stations): each bot stands at its own seat's spot, so the bowlers stand
/// at their lanes and each cook in their own half.
/// (Bots sit in the order the tracker meets them, so a seat's tracked slot
/// needn't be the simulated body of that number: each seat's spot goes to
/// the body standing where its player is tracked. Sending it by tracked
/// slot sent two bots to each other's spots, across each other, and the
/// one in front took the other's tracked slot: the sled's 2026-11-27
/// "Red briefly off screen" after a return.) Elsewhere they keep their
/// usual places. Desktop simulator only.
fn send_bots_home(
    field: Res<PlayField>,
    seats: Res<Seats>,
    tracked: Res<Tracked>,
    sim: Option<ResMut<crate::pose::sim::SimState>>,
) {
    let Some(mut sim) = sim else { return };
    // (Or under a seat limit: table tennis's two, a half each; alone, to
    // the middle; or a zone each, like Kitchen Crew's stations: each bot
    // in its own half, at the station in front of its spot.)
    let shared = seats.zoned() > 0;
    let mut home = [None; MAX_PLAYERS];
    if shared && AUTOPLAY.load(std::sync::atomic::Ordering::Relaxed) {
        let mut taken = [false; MAX_PLAYERS];
        let mut want = [None; MAX_PLAYERS];
        for i in 0..seats.active() {
            let Some(h) = seats.holders[i].filter(|h| h.gone_since.is_none()) else {
                continue;
            };
            let Some(x) = tracked.slots[h.tracked].as_ref().and_then(body_x) else {
                continue;
            };
            let body = (0..MAX_PLAYERS)
                .filter(|&b| sim.present[b] && !sim.spectator[b] && !taken[b])
                .min_by(|&a, &b| {
                    (sim.body_x[a] - x)
                        .abs()
                        .total_cmp(&(sim.body_x[b] - x).abs())
                });
            if let Some(b) = body {
                taken[b] = true;
                want[b] = Some(seats.spot_x(i, &field));
            }
        }
        home = want;
    }
    if sim.home != home {
        sim.home = home;
    }
}

/// Keeps the seats (who holds which, claims, the ready check, zones) and
/// writes the [`Players`] view: the end of the pose systems.
#[allow(clippy::too_many_arguments)]
pub fn update_players(
    time: Res<Time>,
    field: Res<PlayField>,
    tracked: Res<Tracked>,
    tracked_looks: Res<TrackedLooks>,
    mut seats: ResMut<Seats>,
    mut players: ResMut<Players>,
    mut looks: ResMut<PlayerLooks>,
    postures: Res<crate::pose::posture::Postures>,
    sim: Option<Res<crate::pose::sim::SimState>>,
) {
    let now = time.elapsed_secs();
    // Since this last ran (the timers below count real time, whatever the
    // frame rate).
    let dt = seats.last_run.map_or(0.0, |t| (now - t).min(0.1));
    seats.last_run = Some(now);
    let seed = |slot: usize| tracked_looks.slots[slot].map(|l| l.seed);

    // No game: everyone in view is shown, slot for slot.
    if seats.capacity == 0 {
        players.slots.clone_from(&tracked.slots);
        players.waiting = [false; MAX_PLAYERS];
        players.joining = Default::default();
        let settled = std::array::from_fn(|s| tracked_looks.settled(s));
        looks.set(tracked_looks.slots, settled, [None; MAX_PLAYERS], now);
        return;
    }

    let seats = &mut *seats;
    let active = seats.active();
    for s in 0..MAX_PLAYERS {
        seats.seen_since[s] = tracked.slots[s]
            .as_ref()
            .map(|_| seats.seen_since[s].unwrap_or(now));
    }
    // Who has been in view without a seat, and since when (spectators).
    let held_now: Vec<usize> = seats
        .holders
        .iter()
        .flatten()
        .filter(|o| o.gone_since.is_none())
        .map(|o| o.tracked)
        .collect();
    for s in 0..MAX_PLAYERS {
        let unseated = tracked.slots[s].is_some() && !held_now.contains(&s);
        seats.unseated_since[s] = unseated.then(|| seats.unseated_since[s].unwrap_or(now));
    }
    // Sitting, standing (pose::posture), and the active gauge: motion,
    // facing the camera and time on the playing floor (standing on a seat's
    // stretch of it), all in each person's own size.
    let sitting = |s: usize| postures.0[s].sitting;
    let standing = |s: usize| postures.0[s].standing;
    for s in 0..MAX_PLAYERS {
        let Some(p) = tracked.slots[s].as_ref() else {
            seats.in_zone[s] = 0.0;
            seats.gauge[s] = 0.0;
            seats.gauge_trend[s] = 0.0;
            continue;
        };
        let on_floor =
            standing(s) && body_x(p).is_some_and(|x| seats.seat_at(x, &field, |_| true).is_some());
        seats.in_zone[s] += (on_floor as u8 as f32 - seats.in_zone[s]) * (dt / ZONE_TAU).min(1.0);
        let was = seats.gauge[s];
        seats.gauge[s] = postures.0[s].gauge(seats.in_zone[s]);
        if dt > 0.0 {
            seats.gauge_trend[s] +=
                ((seats.gauge[s] - was) / dt - seats.gauge_trend[s]) * (dt / 0.5).min(1.0);
        }
    }
    let gauge = seats.gauge;
    let print = |slot: usize| tracked_looks.fingerprint(slot);
    // How unlike a seat's player someone (tracked slot) looks (None: not
    // known yet, either side).
    let unlike = |h: &Holder, slot: usize| {
        h.print
            .as_ref()
            .zip(print(slot))
            .and_then(|(a, b)| a.distance(&b))
    };
    // Seated players: still tracked (the tracker keeps a person's slot,
    // correcting swaps by their look; the seat checks the look too, and
    // follows its player if the tracker handed their slot to someone
    // else), found again after being lost (by their look; or as someone
    // new right where they were, whose look fits), or gone. (Seats out of
    // play are kept the same way, and never freed.)
    for i in 0..seats.capacity {
        let Some(mut h) = seats.holders[i] else {
            continue;
        };
        // A slot shunned as someone else is theirs again once it looks like
        // them (or someone new comes into it).
        if h.shunned.is_some_and(|s| {
            tracked.slots[s].is_none() || unlike(&h, s).is_some_and(|d| d < SAME_LOOK)
        }) {
            h.shunned = None;
        }
        let mut tracking = h.gone_since.is_none()
            && tracked.slots[h.tracked].is_some()
            && h.shunned != Some(h.tracked);
        let held: Vec<usize> = seats
            .holders
            .iter()
            .flatten()
            .filter(|o| o.gone_since.is_none())
            .map(|o| o.tracked)
            .collect();
        let shunned = h.shunned;
        let free =
            |s: usize| !held.contains(&s) && tracked.slots[s].is_some() && Some(s) != shunned;
        if tracking {
            // The person in the seat no longer looks like its player, and
            // someone not seated does (much better): for SWAP_SECS, the
            // seat moves to them.
            // (Or someone seated, whose own seat's look the person in this
            // seat has: the two seats trade.)
            let seat_of_slot = |s: usize| {
                (0..seats.capacity).find(|&j| {
                    j != i
                        && seats.holders[j]
                            .is_some_and(|o| o.gone_since.is_none() && o.tracked == s)
                })
            };
            // (A seat whose look isn't known yet trades too: two players who
            // crossed as they arrived.)
            let trades = |s: usize| {
                seat_of_slot(s).is_none_or(|j| {
                    seats.holders[j].is_some_and(|o| {
                        o.print.is_none() || unlike(&o, h.tracked).is_some_and(|e| e < SAME_LOOK)
                    })
                })
            };
            let now_unlike = unlike(&h, h.tracked);
            let better = now_unlike.filter(|&d| d > MISMATCH).and_then(|d| {
                (0..MAX_PLAYERS)
                    // (Never someone sitting who isn't seated: the sofa.)
                    .filter(|&s| {
                        s != h.tracked
                            && tracked.slots[s].is_some()
                            && trades(s)
                            && (seat_of_slot(s).is_some() || !sitting(s))
                    })
                    .filter_map(|s| Some((s, unlike(&h, s)?)))
                    .filter(|&(_, e)| e < SAME_LOOK && e < 0.5 * d)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(s, _)| s)
            });
            h.doubt = better.map(|s| (s, h.doubt.filter(|d| d.0 == s).map_or(0.0, |d| d.1 + dt)));
            if let Some((s, _)) = h.doubt.filter(|d| d.1 >= SWAP_SECS) {
                info!(
                    "seats: seat {}'s player is tracked slot {s} (slot {} looks like someone else now)",
                    i + 1,
                    h.tracked
                );
                let other = seat_of_slot(s);
                if let Some(j) = other {
                    info!(
                        "seats: seat {}'s player is tracked slot {} (the two seats' slots were mixed up)",
                        j + 1,
                        h.tracked
                    );
                    if let Some(o) = seats.holders[j].as_mut() {
                        o.tracked = h.tracked;
                        o.doubt = None;
                    }
                }
                // Whoever was in the seat's slot was watching: a spectator
                // from now (autoplay never seats them; nor would a seat
                // by where they stand).
                if other.is_none() {
                    seats.unseated_since[h.tracked] = Some(now - SPECTATOR_AFTER);
                }
                h.tracked = s;
                h.doubt = None;
                h.torso = None;
            } else if let Some(look) = print(h.tracked) {
                // Learning their look while it fits (not while the tracker
                // is deciding a swap of this slot), from when it's known.
                let fits =
                    now_unlike.is_some_and(|d| d < SAME_LOOK) && !tracked_looks.held[h.tracked];
                match &mut h.print {
                    None if !tracked_looks.held[h.tracked] => h.print = Some(look),
                    Some(p) if fits => p.learn(&look, (LOOK_LEARN * dt).min(1.0)),
                    _ => {}
                }
            }
            // Nobody in view looks like them, and the person in their slot
            // clearly doesn't: they're hidden behind whoever took their
            // slot (or gone). The seat waits for them, and the other person
            // is a spectator. Clearly: another outfit; or a poor match and
            // sitting (a seated player who sits down, in a ball pit, still
            // looks like themselves), or suddenly another size (a small
            // child's slot handed to a grown-up behind them).
            let size = tracked.slots[h.tracked]
                .as_ref()
                .map_or(0.0, |p| p.torso_length());
            let resized = h.torso.is_some_and(|t| (size / t - 1.0).abs() > SIZE_JUMP);
            let stranger = h.doubt.is_none()
                && match unlike(&h, h.tracked) {
                    Some(d) => d > STRANGER || (d > MISMATCH && (sitting(h.tracked) || resized)),
                    None => resized,
                };
            h.stranger = if stranger { h.stranger + dt } else { 0.0 };
            if h.stranger >= STRANGER_SECS {
                info!(
                    "seats: seat {}'s tracked slot {} is someone else now: waiting for its player",
                    i + 1,
                    h.tracked
                );
                seats.unseated_since[h.tracked] = Some(now - SPECTATOR_AFTER);
                h.stranger = 0.0;
                h.shunned = Some(h.tracked);
                tracking = false;
            } else if h.stranger == 0.0 {
                // Their size, while they're themselves.
                h.torso = Some(
                    h.torso
                        .map_or(size, |t| t + (size - t) * (SIZE_LEARN * dt).min(1.0)),
                );
            }
            // Playing, or not (a seat can be handed on from someone who has
            // been inactive a long while: HANDOVER_IDLE).
            h.idle_for = if gauge[h.tracked] < INACTIVE {
                h.idle_for + dt
            } else {
                0.0
            };
        }
        let found = tracking || {
            // Their identity seed (looks.rs gives a returning person theirs
            // back), unless their look says it's someone else.
            // (Someone sitting only on a close match: a player who sat down.)
            let fits_seated =
                |s: usize| !sitting(s) || unlike(&h, s).is_some_and(|d| d < SAME_LOOK);
            let by_seed = h.seed.and_then(|want| {
                (0..MAX_PLAYERS).find(|&s| {
                    free(s)
                        && seed(s) == Some(want)
                        && unlike(&h, s).is_none_or(|d| d < LOOSE_LOOK)
                        && fits_seated(s)
                })
            });
            // By their look: the one who matches it best, well and clearly.
            let by_look = || {
                let mut fits: Vec<(usize, f32)> = (0..MAX_PLAYERS)
                    .filter(|&s| free(s))
                    .filter_map(|s| Some((s, unlike(&h, s)?)))
                    .collect();
                fits.sort_by(|a, b| a.1.total_cmp(&b.1));
                fits.first()
                    .filter(|best| {
                        best.1 < SAME_LOOK && fits.get(1).is_none_or(|next| next.1 > 1.5 * best.1)
                    })
                    .map(|best| best.0)
            };
            // Someone who appeared since they were lost (never a person
            // already in view), where they were: if their look fits, or
            // isn't known yet and they're the only one about who isn't
            // seated. A look that doesn't fit never inherits.
            let lost_at = h.gone_since.unwrap_or(now);
            // (Standing, never someone sitting or whose legs are hidden.)
            let by_place = || {
                let s = (0..MAX_PLAYERS)
                    .filter(|&s| {
                        free(s) && standing(s) && seats.seen_since[s].is_some_and(|t| t >= lost_at)
                    })
                    .filter_map(|s| {
                        Some((s, (body_x(tracked.slots[s].as_ref()?)? - h.last_x).abs()))
                    })
                    .filter(|&(_, d)| d <= RETURN_RADIUS)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(s, _)| s)?;
                let alone = (0..MAX_PLAYERS).all(|o| o == s || !free(o));
                // (Without a look to go by, their size must fit too: a
                // child stepping onto a grown-up's spot isn't them.)
                let size_fits = h.torso.is_none_or(|t| {
                    tracked.slots[s]
                        .as_ref()
                        .is_some_and(|p| (p.torso_length() / t - 1.0).abs() < SIZE_JUMP * 0.6)
                });
                match (h.print.is_some(), print(s)) {
                    (false, _) => size_fits.then_some(s),
                    (true, Some(_)) => unlike(&h, s).is_some_and(|d| d < LOOSE_LOOK).then_some(s),
                    (true, None) => (alone && size_fits).then_some(s),
                }
            };
            match by_seed.or_else(by_look).or_else(by_place) {
                Some(s) => {
                    info!("seats: seat {}'s player is back (tracked slot {s})", i + 1);
                    h.tracked = s;
                    h.doubt = None;
                    h.torso = None;
                    h.idle_for = 0.0;
                    true
                }
                None => false,
            }
        };
        if found {
            h.gone_since = None;
            // Their identity as it stands now (it can settle late).
            h.seed = seed(h.tracked).or(h.seed);
            if let Some(x) = tracked.slots[h.tracked].as_ref().and_then(body_x) {
                h.last_x = x;
            }
            seats.holders[i] = Some(h);
            continue;
        }
        let gone = *h.gone_since.get_or_insert(now);
        if i < active && now - gone.max(seats.lifted_at) > SEAT_FREE_AFTER {
            info!("seats: seat {} is free again (its player left)", i + 1);
            seats.holders[i] = None;
            if let Some(c) = &mut seats.check {
                c.ready[i] = false;
            }
        } else {
            seats.holders[i] = Some(h);
        }
    }

    // Claims: someone not seated, in front of a free seat's spot, with a
    // hand up. (Tests and demos with autoplay: everyone sits at once.)
    let joining = seats.mode != SeatMode::Hidden;
    #[allow(unused_mut)]
    let mut autoplay = AUTOPLAY.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    {
        autoplay |= seats.autoplay;
    }
    // DAD_SEAT: the first person in view sits straight down in that seat
    // (in play or not), once.
    let dev_seat = DEV_SEAT.load(std::sync::atomic::Ordering::Relaxed);
    if dev_seat > 0 && joining && seats.holders.iter().all(|h| h.is_none()) {
        if let Some(s) = (0..MAX_PLAYERS).find(|&s| tracked.slots[s].is_some()) {
            DEV_SEAT.store(0, std::sync::atomic::Ordering::Relaxed);
            let seat = (dev_seat - 1).min(seats.capacity - 1);
            info!(
                "seats: seat {} taken (DAD_SEAT, tracked slot {s})",
                seat + 1
            );
            let last_x = tracked.slots[s].as_ref().and_then(body_x).unwrap_or(0.0);
            seats.holders[seat] = Some(Holder::new(s, seed(s), last_x, print(s)));
            if let Some(c) = &mut seats.check {
                c.ready[seat] = true;
            }
        }
    }
    let held: Vec<usize> = seats
        .holders
        .iter()
        .flatten()
        .filter(|h| h.gone_since.is_none())
        .map(|h| h.tracked)
        .collect();
    // The seated players' sizes: someone joining stands as near as they do.
    let seated: Vec<f32> = held
        .iter()
        .filter_map(|&s| tracked.slots[s].as_ref())
        .map(|p| p.torso_length())
        .collect();
    // (Never anyone sitting, or whose legs are hidden: pose::posture.)
    // (Through a moment's dropout of a small child's flickering joints:
    // CLAIM_GRACE; never once they sit.)
    for s in 0..MAX_PLAYERS {
        let now_can = standing(s)
            && !sitting(s)
            && tracked.slots[s]
                .as_ref()
                .is_some_and(|p| standing_to_play(p, &seated, &field));
        seats.join_lost[s] = if now_can {
            Some(0.0)
        } else {
            seats.join_lost[s]
                .map(|t| t + dt)
                .filter(|&t| t <= CLAIM_GRACE && !sitting(s) && tracked.slots[s].is_some())
        };
    }
    let can_join: [bool; MAX_PLAYERS] = std::array::from_fn(|s| seats.join_lost[s].is_some());
    // Seats whose player, in view, has been inactive a long while: someone
    // clearly playing may take them over by joining on their spot.
    let idle_seat: [bool; MAX_PLAYERS] = std::array::from_fn(|i| {
        i < active
            && seats.holders[i]
                .is_some_and(|h| h.gone_since.is_none() && h.idle_for >= HANDOVER_IDLE)
    });
    // Mid-round, only someone clearly playing joins at all.
    let round_now = seats.mode == SeatMode::Round;
    // Autoplay's bots: everyone standing to play.
    // (The simulator's spectators, DAD_SPECTATORS, are known by their
    // outfits: someone walking across in front can come back into view
    // under a new slot, with no history of watching.)
    let watchers: Vec<Fingerprint> = sim
        .as_ref()
        .map(|sim| {
            (0..MAX_PLAYERS)
                .filter(|&i| sim.spectator[i])
                .map(|i| Fingerprint::of_sample(&crate::pose::looks::sim_look(i)))
                .collect()
        })
        .unwrap_or_default();
    let watcher = |s: usize| {
        !watchers.is_empty()
            && print(s).is_none_or(|p| {
                watchers
                    .iter()
                    .any(|w| w.distance(&p).is_some_and(|d| d < SAME_LOOK))
            })
    };
    // (Not by the spectator mark: a bot whose slot a seat once judged to be
    // someone else, after two bots crossed as they arrived, is a bot still
    // and must get a seat again; the simulator's own spectators are known
    // by their outfits.)
    let bots: Vec<usize> = (0..MAX_PLAYERS)
        .filter(|&s| held.contains(&s) || (can_join[s] && !watcher(s)))
        .collect();
    let claim_secs = seats.claim_secs();
    // Someone new since a seat lost its player, whose look isn't known
    // yet, may be that player: they take no other seat meanwhile.
    // Nor does someone who looks like a seat's player while that seat's
    // person doesn't (or it's lost): the seat is about to follow them.
    let awaiting = |s: usize| {
        seats.holders.iter().flatten().any(|h| {
            let new = h
                .gone_since
                .is_some_and(|g| seats.seen_since[s].is_some_and(|t| t >= g));
            let theirs = unlike(h, s).is_some_and(|d| d < SAME_LOOK)
                && (h.gone_since.is_some() || unlike(h, h.tracked).is_some_and(|d| d > MISMATCH));
            (h.print.is_some() && new && print(s).is_none()) || theirs
        })
    };
    let awaiting: [bool; MAX_PLAYERS] = std::array::from_fn(awaiting);
    for s in 0..MAX_PLAYERS {
        // Only someone standing to play (on their feet, at playing
        // distance) can join, or hold the start as if about to.
        let person = tracked.slots[s]
            .as_ref()
            .filter(|_| joining && !held.contains(&s) && can_join[s] && !awaiting[s]);
        let free = |i: usize| i < active && seats.holders[i].is_none();
        // (Mid-round, clearly playing to start a claim; holding the hand up
        // still then lowers the gauge, which must not stop the claim.)
        let playing = gauge[s] >= ACTIVE || seats.claims[s].is_some();
        // On a free seat's spot (whether or not their hand is up); someone
        // clearly playing, on an idle player's spot too.
        let on_spot = person
            .and_then(body_x)
            .and_then(|x| seats.seat_at(x, &field, |i| free(i) || (playing && idle_seat[i])));
        seats.pending[s] = on_spot.is_some_and(free) && seats.mode == SeatMode::Open;
        let on_spot = on_spot.filter(|_| !round_now || playing || autoplay);
        // Why this frame doesn't carry the hold (logged when a ring the
        // player could see resets: what to fix next).
        let why = || -> &'static str {
            let Some(p) = tracked.slots[s].as_ref() else {
                return "out of view";
            };
            if sitting(s) {
                "sitting"
            } else if !can_join[s] {
                if !standing(s) {
                    "not standing (legs)"
                } else {
                    "not at playing distance / upright"
                }
            } else if awaiting[s] {
                "may be a lost player"
            } else if body_x(p).is_none() {
                "no hips or shoulders"
            } else if on_spot.is_none() {
                if round_now && !playing {
                    "not active enough (mid-round)"
                } else {
                    "not on a free spot"
                }
            } else if raised_hand(p).is_none() {
                "hand not up"
            } else {
                "hand moved"
            }
        };
        let claim = if !autoplay {
            // A hand held up, still, on the spot. A moment's dropout (the
            // hand, the spot or the standing lost for under CLAIM_GRACE; a
            // stray frame or two of the hand elsewhere, under CLAIM_STRAY)
            // carries on with the time counting: a small child's joints
            // flicker, and every lost frame used to start them again. Not
            // across sitting down, nor to completion: that takes a frame
            // with it all there.
            let seen = person.and_then(|p| Some((on_spot?, raised_hand(p)?)));
            let keep = joining && tracked.slots[s].is_some() && !held.contains(&s) && !sitting(s);
            // A moment's loss counts on; a longer one drains the hold; the
            // hand seen down drains it fast.
            // (Down: both wrists seen under the shoulders; a hand hovering at
            // the "raised" line, a child's bent arm, is no more than unclear.)
            let down = person.is_some_and(hand_down);
            let lost = |c: Claim| {
                if down {
                    Some(Claim {
                        held: c.held - CLAIM_DROP * dt,
                        gap: c.gap + dt,
                        ..c
                    })
                    .filter(|c| c.held > 0.0)
                } else if c.gap + dt <= CLAIM_GRACE {
                    Some(Claim {
                        held: c.held + dt,
                        gap: c.gap + dt,
                        ..c
                    })
                } else {
                    Some(Claim {
                        held: c.held - CLAIM_DRAIN * dt,
                        gap: c.gap + dt,
                        ..c
                    })
                    .filter(|c| c.held > 0.0)
                }
            };
            let new = |seat: usize, hand: Vec2| {
                Some(Claim {
                    seat,
                    held: 0.0,
                    start: hand,
                    gap: 0.0,
                })
            };
            match (seats.claims[s].filter(|_| keep), seen) {
                // Held still on the spot: counts, the rest following the hand.
                (Some(c), Some((seat, hand)))
                    if c.seat == seat && c.start.distance(hand) <= CLAIM_STILL =>
                {
                    Some(Claim {
                        held: c.held + dt,
                        gap: 0.0,
                        start: c.start.lerp(hand, (dt / CLAIM_FOLLOW).min(1.0)),
                        ..c
                    })
                }
                // A stray frame or three of the hand elsewhere.
                (Some(c), Some((seat, _))) if c.seat == seat && c.gap + dt <= CLAIM_STRAY => {
                    Some(Claim {
                        held: c.held + dt,
                        gap: c.gap + dt,
                        ..c
                    })
                }
                // Moved clearly (waving, pointing about): from here again.
                (Some(c), Some((seat, hand))) if c.seat == seat => new(seat, hand),
                // Read on the next spot (standing between two): as lost,
                // until it has drained, then a claim there.
                (Some(c), Some((seat, hand))) => lost(c).or_else(|| new(seat, hand)),
                (None, Some((seat, hand))) => new(seat, hand),
                (Some(c), None) => lost(c),
                (None, None) => None,
            }
        } else {
            person.and_then(|p| {
                if !bots.contains(&s) {
                    return None;
                }
                let at_once = |seat: usize| Claim {
                    seat,
                    held: claim_secs,
                    start: Vec2::ZERO,
                    gap: 0.0,
                };
                // Shared zones: the first seats (two bots are P1 and P2, a
                // lane each) by where the bots stand, left to right, so none
                // crosses another on its way to its spot (send_bots_home).
                let z = seats.zoned();
                if z > 0 && z < active {
                    let mut order: Vec<usize> = (0..bots.len().min(active)).collect();
                    order.sort_by(|&a, &b| {
                        seats
                            .layout_x(a, &field)
                            .total_cmp(&seats.layout_x(b, &field))
                    });
                    let x = body_x(p).unwrap_or(0.0);
                    let rank = bots
                        .iter()
                        .filter_map(|&b| tracked.slots[b].as_ref())
                        .filter(|q| body_x(q).is_some_and(|qx| qx < x))
                        .count();
                    if let Some(&i) = order.get(rank).filter(|&&i| free(i)) {
                        return Some(at_once(i));
                    }
                }
                (0..active).find(|&i| free(i)).map(at_once)
            })
        };
        if let Some(prev) = seats.claims[s].filter(|c| c.held >= CLAIM_SHOW) {
            // (Ended, or started again; not draining a little through a dropout.)
            if claim.is_none_or(|c| c.held == 0.0) {
                let reason = match claim {
                    Some(c) if c.seat != prev.seat => "on another spot",
                    _ if autoplay => "autoplay",
                    _ => why(),
                };
                info!(
                    "seats: join hold for seat {} (tracked slot {s}) reset at {:.1} of {:.1} s: {reason}",
                    prev.seat + 1,
                    prev.held,
                    claim_secs
                );
                #[cfg(test)]
                seats.resets.push((reason, prev.held));
            }
        }
        seats.claims[s] = claim;
        if let Some(Claim {
            seat,
            held: held_for,
            gap,
            ..
        }) = claim
        {
            if held_for >= claim_secs
                && gap == 0.0
                && (seats.holders[seat].is_none() || idle_seat[seat])
            {
                if let Some(old) = seats.holders[seat] {
                    // Handed on: whoever had it is watching now.
                    info!(
                        "seats: seat {} handed on (its player, tracked slot {}, idle for {:.0} s)",
                        seat + 1,
                        old.tracked,
                        old.idle_for
                    );
                    seats.unseated_since[old.tracked] = Some(now - SPECTATOR_AFTER);
                }
                let p = tracked.slots[s].as_ref();
                info!(
                    "seats: seat {} taken (tracked slot {s}, identity {:?}, at x {:.0}, torso {:.0}, in view {:.1} s)",
                    seat + 1,
                    seed(s),
                    p.and_then(body_x).unwrap_or(0.0),
                    p.map_or(0.0, |p| p.torso_length()),
                    seats.seen_since[s].map_or(0.0, |t| now - t)
                );
                let last_x = tracked.slots[s].as_ref().and_then(body_x).unwrap_or(0.0);
                seats.holders[seat] = Some(Holder::new(s, seed(s), last_x, print(s)));
                seats.claims[s] = None;
                seats.pending[s] = false;
                // Their raised hand counts: they're ready too (unless the
                // card still has choices: then a second raise is).
                // (Autoplay too, except on a per-player step: there the
                // game's own bots reach for their cards, and mark.)
                let join_ready =
                    seats.join_is_ready() || (autoplay && seats.ready_mode != READY_MARKED);
                if let Some(c) = seats.check.as_mut().filter(|_| join_ready) {
                    c.ready[seat] = true;
                }
            }
        }
    }

    // Anyone back in view (or just seated by DAD_SEAT) in a seat out of
    // play moves into a free one in play.
    seats.move_in();

    // The view: seat i is player i (the seats in play).
    let mut slots: [Option<TrackedPlayer>; MAX_PLAYERS] = Default::default();
    let mut seat_looks = [None; MAX_PLAYERS];
    let mut seat_settled = [false; MAX_PLAYERS];
    for i in 0..active {
        if let Some(h) = seats.holders[i].filter(|h| h.gone_since.is_none()) {
            slots[i] = tracked.slots[h.tracked].clone();
            seat_looks[i] = tracked_looks.slots[h.tracked];
            seat_settled[i] = tracked_looks.settled(h.tracked);
        }
    }

    // Who looks likely to join (2026-11-09: watch for players who look
    // interested and wait while they get ready): standing to
    // play, not seated, and on a free spot, claiming it, closing in on one,
    // or near one raising a hand or warming up. The nearest such seat.
    let mut likely: Option<(usize, f32)> = None;
    for s in 0..MAX_PLAYERS {
        let near = tracked.slots[s].as_ref().and_then(|p| {
            let x = body_x(p)?;
            let torso = p.torso_length();
            (0..active)
                .filter(|&i| seats.holders[i].is_none())
                .map(|i| (i, (seats.spot_x(i, &field) - x).abs() / torso))
                .min_by(|a, b| a.1.total_cmp(&b.1))
        });
        let Some((seat, gap)) = near else {
            seats.gap[s] = None;
            seats.closing[s] = 0.0;
            continue;
        };
        if let Some(was) = seats.gap[s].filter(|_| dt > 0.0) {
            seats.closing[s] += ((was - gap) / dt - seats.closing[s]) * (dt / 0.5).min(1.0);
        }
        seats.gap[s] = Some(gap);
        let Some(p) = tracked.slots[s]
            .as_ref()
            .filter(|_| !held.contains(&s) && can_join[s])
        else {
            continue;
        };
        let arm_up = shoulder_centre(p).is_some_and(|shoulders| {
            [lm::LEFT_WRIST, lm::RIGHT_WRIST]
                .into_iter()
                .filter_map(|w| p.faint(w))
                .any(|w| w.y > shoulders.y)
        });
        let warming = gauge[s] >= LIVELY && seats.gauge_trend[s] > 0.0;
        let coming = seats.closing[s] >= APPROACH_SPEED && gap < APPROACH_FROM;
        let here = seats.pending[s]
            || seats.claims[s].is_some()
            || coming
            || (gap < NEAR_SPOT && (arm_up || warming));
        if here && likely.is_none_or(|(_, g)| gap < g) {
            likely = Some((seat, gap));
        }
    }

    // The ready check: each seated player raises a hand once; then, with
    // nobody else likely to join, the count-in (it starts again whenever
    // someone looks like joining).
    let pending = seats.pending.iter().any(|&p| p) || likely.is_some();
    let grace = seats.grace();
    let mut waiting = [false; MAX_PLAYERS];
    seats.waiting_for = None;
    // The Play Card (protocol::READY_*): on a card with choices left, a
    // raise that takes or drives the host's cursor isn't a ready (the
    // 2026-11-27 setup audit: the 0.6 s ready beat the 1.0 s control, so a
    // solo host reaching for a choice started the count-in); on a
    // per-player step only the game's marks count.
    let choosing_mode = seats.ready_mode == READY_CHOOSING && !autoplay;
    // (Autoplay's bots count as ready at once, but on a per-player step
    // the game's own marks decide even then: its bots reach for their
    // cards like people.)
    let hands_count = seats.ready_mode != READY_MARKED;
    let host = seats.host;
    if let Some(mut c) = seats.check {
        for i in 0..active {
            match slots[i].as_ref() {
                Some(_) if !hands_count => c.up_for[i] = HoldTimer::default(),
                // The host holding a choice: not readying.
                Some(_) if choosing_mode && host.seat == Some(i) && host.choosing => {
                    c.up_for[i] = HoldTimer::default()
                }
                Some(p) => {
                    let seen = if hand_up(p) || autoplay {
                        Seen::Held
                    } else if hand_down(p) {
                        Seen::Broken
                    } else {
                        Seen::Unclear
                    };
                    // A raise that is (about to be) the host's cursor: it
                    // neither counts nor drains until the cursor rests.
                    let cursor_raise = choosing_mode
                        && match host.seat {
                            Some(h) => h == i && !host.cursor_free,
                            None => !host.hosting,
                        };
                    if !(cursor_raise && seen == Seen::Held) {
                        c.up_for[i].step(seen, dt);
                    }
                    c.ready[i] |= c.up_for[i].done(READY_SECS);
                }
                None => c.up_for[i] = HoldTimer::default(),
            }
            waiting[i] = slots[i].is_some() && !c.ready[i];
        }
        let seated = slots.iter().flatten().count();
        let everyone = seated > 0 && !waiting.iter().any(|&w| w);
        c.waited = if everyone && pending {
            c.waited + dt
        } else {
            0.0
        };
        // Waiting, a seated player keeps a hand up: start without them.
        if everyone
            && pending
            && (0..active).any(|i| c.ready[i] && c.up_for[i].done(READY_SECS + SKIP_SECS))
            && !c.skipped
        {
            info!("seats: starting without the one about to join (a player held a hand up)");
            c.skipped = true;
        }
        let held_up = pending && c.waited < PENDING_WAIT && !autoplay && !c.skipped;
        if held_up && everyone {
            seats.waiting_for = likely.map(|l| l.0).or_else(|| {
                (0..MAX_PLAYERS)
                    .filter(|&s| seats.pending[s])
                    .find_map(|s| {
                        tracked.slots[s]
                            .as_ref()
                            .and_then(body_x)
                            .and_then(|x| seats.seat_at(x, &field, |i| seats.holders[i].is_none()))
                    })
            });
        }
        // (Nobody's count-in runs while the host holds a choice: it starts
        // again once they let go.)
        let busy = choosing_mode && host.choosing;
        c.settled = if everyone && !held_up && !busy {
            c.settled + dt
        } else {
            0.0
        };
        if c.settled >= grace {
            seats.check = None;
            seats.all_ready = true;
            waiting = [false; MAX_PLAYERS];
        } else {
            seats.check = Some(c);
        }
    }

    // Who's drawn grey, with a reminder: seated players not ready yet, and
    // people on a free spot who haven't joined (drawn in that seat's place).
    seats.ghosts = [None; MAX_PLAYERS];
    for i in 0..active {
        if let Some(h) = seats.holders[i].filter(|h| waiting[i] && h.gone_since.is_none()) {
            seats.ghosts[h.tracked] = Some(i);
        }
    }
    let mut joining: [Option<TrackedPlayer>; MAX_PLAYERS] = Default::default();
    let mut joining_looks = [None; MAX_PLAYERS];
    for s in 0..MAX_PLAYERS {
        if seats.pending[s] {
            let free = |i: usize| seats.holders[i].is_none();
            let seat = tracked.slots[s]
                .as_ref()
                .and_then(body_x)
                .and_then(|x| seats.seat_at(x, &field, free));
            seats.ghosts[s] = seat;
            if let Some(i) = seat.filter(|&i| slots[i].is_none() && joining[i].is_none()) {
                joining[i] = tracked.slots[s].clone();
                joining_looks[i] = tracked_looks.slots[s];
            }
        }
    }

    // Zones: how near each player is to their line; while a round plays,
    // anyone at it holds the game until they're back.
    // (Someone playing alone, or with only their zone's partners, has the
    // whole floor.)
    seats.near_line = 0.0;
    seats.over = [false; MAX_PLAYERS];
    let z = seats.zoned();
    let zones_taken = (0..z)
        .filter(|&k| (k..active).step_by(z).any(|i| slots[i].is_some()))
        .count();
    seats.lone = zones_taken <= 1;
    if zones_taken > 1 {
        let at = if seats.hold {
            ZONE_CLEAR_AT
        } else {
            ZONE_HOLD_AT
        };
        for (i, p) in slots.iter().enumerate() {
            let Some(x) = p.as_ref().and_then(body_x) else {
                continue;
            };
            let d = seats.from_line(i, x, &field);
            seats.near_line = seats.near_line.max((1.0 - d / ZONE_WARN).clamp(0.0, 1.0));
            seats.over[i] = d < at;
        }
    }
    let round = seats.mode == SeatMode::Round && !autoplay;
    if round && seats.over.iter().any(|&o| o) {
        if !seats.hold {
            info!("seats: round held (a player is at the line)");
        }
        seats.hold = true;
        seats.clear_for = 0.0;
    } else if seats.hold {
        seats.clear_for += dt;
        if seats.clear_for >= ZONE_CLEAR_SECS || !round {
            seats.hold = false;
        }
    }

    // Seats in play taken or given up this frame: the game hears of it in
    // this frame's input (FLAG_PLAYERS_CHANGED), with the players already in.
    let taken: [bool; MAX_PLAYERS] =
        std::array::from_fn(|i| i < active && seats.holders[i].is_some());
    if taken != seats.taken_was {
        seats.taken_was = taken;
        seats.players_changed = true;
    }

    // A trace for tuning (RUST_LOG=dadtainment::seats=debug), twice a second:
    // each person in view and each seat, with how unlike its player each
    // person looks.
    if (now * 2.0).floor() != ((now - dt) * 2.0).floor() {
        let people: Vec<String> = tracked
            .iter()
            .map(|(s, p)| {
                let x = body_x(p).unwrap_or(0.0);
                let tag = if held.contains(&s) {
                    "seated"
                } else if seats.spectator(s, now) {
                    "spectator"
                } else {
                    "unseated"
                };
                let pose = if sitting(s) {
                    "sitting"
                } else if standing(s) {
                    "standing"
                } else {
                    "legs unseen"
                };
                format!(
                    "{s}: x {x:.0} torso {:.0} {tag} {pose} gauge {:.2}{}",
                    p.torso_length(),
                    gauge[s],
                    if can_join[s] { " can join" } else { "" }
                )
            })
            .collect();
        let seated: Vec<String> = (0..seats.capacity)
            .filter_map(|i| {
                let h = seats.holders[i]?;
                let d: Vec<String> = (0..MAX_PLAYERS)
                    .map(|s| unlike(&h, s).map_or("-".into(), |d| format!("{d:.1}")))
                    .collect();
                Some(format!(
                    "seat {} slot {}{} unlike [{}]",
                    i + 1,
                    h.tracked,
                    if h.gone_since.is_some() {
                        " (lost)"
                    } else {
                        ""
                    },
                    d.join(" ")
                ))
            })
            .collect();
        debug!("seats trace: {} | {}", people.join(", "), seated.join(", "));
    }

    // Centring (op::ZONE_CENTRE, Francci): in a round, each seated player
    // moved across so their hips sit at their zone's middle (alone: the
    // screen's), for the avatars and the game alike. The hips' x is
    // smoothed (0.25 s), so a lean still shows, then settles back, and the
    // tracker's jitter doesn't shake the whole body. The zone hold above
    // still works on where they really stand.
    let mut slots = slots;
    if seats.centre && seats.mode == SeatMode::Round {
        for (i, p) in slots.iter_mut().enumerate().take(active) {
            let Some(x) = p.as_ref().and_then(body_x) else {
                seats.centre_from[i] = None;
                continue;
            };
            let from = seats.centre_from[i].map_or(x, |f| f + (x - f) * (dt / 0.25).min(1.0));
            seats.centre_from[i] = Some(from);
            let dx = seats.centre_x(i, &field) - from;
            if let Some(p) = p.as_mut() {
                for j in p.joints.iter_mut() {
                    j.x += dx;
                }
            }
        }
    } else {
        seats.centre_from = [None; MAX_PLAYERS];
    }
    players.slots = slots;
    players.waiting = waiting;
    players.joining = joining;
    looks.set(seat_looks, seat_settled, joining_looks, now);
}

#[derive(Component)]
struct Spot(usize);

/// A spot's fill: grows with a claim, full when seated.
#[derive(Component)]
struct SpotFill(usize);

/// Over a seated player's spot during the ready check: they're ready.
#[derive(Component)]
struct ReadyMark(usize);

#[derive(Component)]
struct SeatHint;

/// The game's start line during the count-in.
#[derive(Component)]
struct CountLine;

/// Where the start line sits: over the count-in's "Starting in N".
const COUNT_LINE_Y: f32 = SPOT_Y + HINT_OVER_READY + 86.0;

fn spawn_spots(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<GameFont>,
) {
    for i in 0..MAX_PLAYERS {
        let c = PLAYER_COLORS[i];
        let mut ring = Shape::new();
        ring.glow(
            Vec2::ZERO,
            Vec2::new(150.0, 52.0),
            c.with_alpha(0.35),
            c.with_alpha(0.0),
        );
        ring.ellipse(Vec2::ZERO, Vec2::new(112.0, 34.0), c);
        ring.ellipse(
            Vec2::ZERO,
            Vec2::new(102.0, 27.0),
            Color::srgba(0.05, 0.05, 0.08, 0.85),
        );
        let mut fill = Shape::new();
        fill.ellipse(
            Vec2::ZERO,
            Vec2::new(102.0, 27.0),
            mix(c, Color::WHITE, 0.15),
        );
        commands
            .spawn((
                Spot(i),
                Mesh2d(meshes.add(ring.mesh())),
                MeshMaterial2d(material.0.clone()),
                Transform::from_xyz(0.0, SPOT_Y, z::HUD + 1.0),
                Visibility::Hidden,
            ))
            .with_children(|p| {
                p.spawn((
                    SpotFill(i),
                    Mesh2d(meshes.add(fill.mesh())),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(0.0, 0.0, 0.1).with_scale(Vec3::ZERO),
                ));
            });
        // No number on the spot: players are told apart by colour alone.
        let mark = spawn_label(
            &mut commands,
            &font,
            "READY!",
            30.0,
            mix(c, Color::WHITE, 0.4),
            3.5,
            Vec3::new(0.0, SPOT_Y + 52.0, z::HUD + 1.5),
        );
        commands
            .entity(mark)
            .insert((ReadyMark(i), Visibility::Hidden));
    }
    let hint = spawn_label(
        &mut commands,
        &font,
        "",
        36.0,
        CREAM,
        4.0,
        Vec3::new(0.0, SPOT_Y + 70.0, z::HUD + 1.5),
    );
    commands.entity(hint).insert((SeatHint, Visibility::Hidden));
    // The game's start line over "Starting in N" (op::COUNT_IN_LINE).
    let line = spawn_label(
        &mut commands,
        &font,
        "",
        62.0,
        CREAM,
        6.0,
        Vec3::new(0.0, COUNT_LINE_Y, z::HUD + 1.6),
    );
    commands
        .entity(line)
        .insert((CountLine, Visibility::Hidden));

    // Over someone claiming a seat (by tracked slot): a ring in each seat's
    // colour that fills as they hold, and "Join?" over it.
    let (outer, inner) = (
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(46.0), 40),
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(37.0), 40),
    );
    let mut fill = Shape::new();
    fill.circle(Vec2::ZERO, 37.0, CREAM);
    let fill = meshes.add(fill.mesh());
    for i in 0..MAX_PLAYERS {
        let c = PLAYER_COLORS[i];
        let mut ring = Shape::new();
        ring.glow(
            Vec2::ZERO,
            Vec2::splat(76.0),
            c.with_alpha(0.4),
            c.with_alpha(0.0),
        );
        for k in 0..outer.len() {
            let j = (k + 1) % outer.len();
            ring.quad([outer[k], outer[j], inner[j], inner[k]], [c; 4]);
        }
        let mut seat_fill = Shape::new();
        seat_fill.circle(Vec2::ZERO, 37.0, mix(c, Color::WHITE, 0.15));
        commands.spawn((JoinRingArt(
            i,
            meshes.add(ring.mesh()),
            meshes.add(seat_fill.mesh()),
        ),));
    }
    for s in 0..MAX_PLAYERS {
        commands
            .spawn((
                JoinRing(s),
                Mesh2d(fill.clone()),
                MeshMaterial2d(material.0.clone()),
                Transform::from_xyz(0.0, 0.0, z::HUD + 2.5),
                Visibility::Hidden,
            ))
            .with_children(|p| {
                p.spawn((
                    JoinFill(s),
                    Mesh2d(fill.clone()),
                    MeshMaterial2d(material.0.clone()),
                    Transform::from_xyz(0.0, 0.0, 0.05).with_scale(Vec3::ZERO),
                ));
            });
        let label = spawn_label(&mut commands, &font, "Join?", 40.0, CREAM, 4.0, Vec3::ZERO);
        commands
            .entity(label)
            .insert((JoinLabel(s), Visibility::Hidden));
    }
}

/// A seat's colour for the join ring: its ring and fill meshes.
#[derive(Component)]
struct JoinRingArt(usize, Handle<Mesh>, Handle<Mesh>);

/// Over someone claiming a seat (by tracked slot), in that seat's colour.
#[derive(Component)]
struct JoinRing(usize);

#[derive(Component)]
struct JoinFill(usize);

#[derive(Component)]
struct JoinLabel(usize);

/// The join ring over anyone holding a hand up on a free spot: in the
/// seat's colour, filling as they hold, "Join?" over it.
#[allow(clippy::type_complexity)]
fn show_join(
    field: Res<PlayField>,
    seats: Res<Seats>,
    tracked: Res<Tracked>,
    art: Query<&JoinRingArt>,
    mut rings: Query<(&JoinRing, &mut Mesh2d, &mut Transform, &mut Visibility)>,
    mut fills: Query<(&JoinFill, &mut Mesh2d, &mut Transform), Without<JoinRing>>,
    mut labels: Query<
        (&JoinLabel, &mut Transform, &mut Visibility),
        (Without<JoinRing>, Without<JoinFill>),
    >,
    keep: Res<crate::marks::KeepOut>,
    time: Res<Time>,
    mut places: Local<[crate::marks::Place; MAX_PLAYERS]>,
) {
    let hidden = crate::intro::running() || crate::leave::open();
    let claim = |s: usize| {
        seats.claims[s].filter(|c| !hidden && c.held >= CLAIM_SHOW && c.held < seats.claim_secs())
    };
    // Over their head, or under the top of the screen for someone tall
    // (its words over it); off the game's cards and buttons (marks.rs:
    // beside the head, under the cards, or tucked away), gliding.
    let mut placed: [Option<(Vec2, f32)>; MAX_PLAYERS] = [None; MAX_PLAYERS];
    for (s, place) in places.iter_mut().enumerate() {
        let body = tracked.slots[s]
            .as_ref()
            .filter(|_| claim(s).is_some())
            .and_then(|p| Some((p.joint(lm::NOSE)?, p.torso_length().clamp(60.0, 400.0))));
        let Some((nose, torso)) = body else {
            place.hide();
            continue;
        };
        let over = Vec2::new(
            nose.x,
            (nose.y + torso * 0.75 + 60.0).min(field.half().y - HEAD_MARK_TOP - 50.0),
        );
        placed[s] = Some(place.step(
            over,
            nose,
            torso * 0.5 + 120.0,
            field.half(),
            JOIN_FOOT,
            &keep,
            time.delta_secs(),
        ));
    }
    let up = |s: usize| placed[s].filter(|&(_, k)| crate::marks::Place::visible(k));
    let art_of = |seat: usize| art.iter().find(|a| a.0 == seat);
    for (r, mut mesh, mut tf, mut vis) in &mut rings {
        let at = up(r.0);
        vis.set_if_neq(if at.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let (Some((at, k)), Some(a)) = (at, claim(r.0).and_then(|c| art_of(c.seat))) {
            tf.translation = at.extend(z::HUD + 2.5);
            tf.scale = Vec3::splat(k);
            if mesh.0 != a.1 {
                mesh.0 = a.1.clone();
            }
        }
    }
    for (f, mut mesh, mut tf) in &mut fills {
        let Some(c) = claim(f.0) else { continue };
        let s = ((c.held - CLAIM_SHOW) / (seats.claim_secs() - CLAIM_SHOW)).clamp(0.0, 1.0);
        if tf.scale.x != s {
            tf.scale = Vec3::splat(s);
        }
        if let Some(a) = art_of(c.seat).filter(|a| mesh.0 != a.2) {
            mesh.0 = a.2.clone();
        }
    }
    for (l, mut tf, mut vis) in &mut labels {
        let at = up(l.0);
        vis.set_if_neq(if at.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some((at, k)) = at {
            tf.translation = (at + Vec2::new(0.0, 78.0 * k)).extend(z::HUD + 2.6);
            tf.scale = Vec3::splat(k);
        }
    }
}

/// The join ring (radius 46) and "Join?" over it, around the ring's centre.
const JOIN_FOOT: crate::marks::Foot = crate::marks::Foot {
    min: Vec2::new(-62.0, -50.0),
    max: Vec2::new(62.0, 104.0),
};
/// The raised-hand reminder: its bubble (radius 52), the arrow over it, and
/// how high it bobs (26).
const REMINDER_FOOT: crate::marks::Foot = crate::marks::Foot {
    min: Vec2::new(-56.0, -56.0),
    max: Vec2::new(56.0, 110.0),
};

/// The seats' spoken lines this visit (show_spots).
#[derive(Default)]
struct Spoken {
    said: bool,
    mode: SeatMode,
    waiting_since: Option<f32>,
}

/// "Everyone raise a hand to start!" is said only after nobody has been
/// ready this long (the line is on screen from the start).
const READY_SPEAK_AFTER: f32 = 10.0;

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn show_spots(
    field: Res<PlayField>,
    seats: Res<Seats>,
    tracked: Res<Tracked>,
    players: Res<Players>,
    mut spots: Query<(&Spot, &mut Transform, &mut Visibility)>,
    mut fills: Query<(&SpotFill, &mut Transform), Without<Spot>>,
    mut marks: Query<
        (&ReadyMark, &mut Transform, &mut Visibility),
        (Without<Spot>, Without<SpotFill>),
    >,
    hint: Query<Entity, With<SeatHint>>,
    mut hint_vis: Query<&mut Visibility, (With<SeatHint>, Without<Spot>, Without<ReadyMark>)>,
    mut texts: Query<&mut Text2d>,
    mut hint_tf: Query<
        &mut Transform,
        (
            With<SeatHint>,
            Without<Spot>,
            Without<SpotFill>,
            Without<ReadyMark>,
        ),
    >,
    children: Query<&Children>,
    mut commands: Commands,
    mut spoken: Local<Spoken>,
    time: Res<Time>,
    keep: Res<crate::marks::KeepOut>,
) {
    let seated = |i: usize| seats.holders[i].is_some();
    // (No spoken hello to each new player any more: the chime and the
    // coloured ring say it. 2026-11-27: at most one core line a visit.)
    let shown = |i: usize| {
        i < seats.active()
            && match seats.mode {
                SeatMode::Hidden => false,
                SeatMode::Open => !(seats.quiet_taken && seated(i)),
                SeatMode::Round => !seated(i),
            }
    };
    let progress = |i: usize| {
        if seated(i) {
            return 1.0;
        }
        seats
            .claims
            .iter()
            .flatten()
            .filter(|c| c.seat == i)
            .map(|c| c.held / seats.claim_secs())
            .fold(0.0f32, f32::max)
            .min(1.0)
    };
    for (spot, mut tf, mut vis) in &mut spots {
        let i = spot.0;
        vis.set_if_neq(if shown(i) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        let x = seats.spot_x(i, &field);
        if tf.translation.x != x {
            tf.translation.x = x;
        }
        // Faint while a round plays (a free seat anyone may take).
        let s = if seats.mode == SeatMode::Round {
            0.75
        } else {
            1.0
        };
        if tf.scale.x != s {
            tf.scale = Vec3::splat(s);
        }
    }
    for (fill, mut tf) in &mut fills {
        let s = progress(fill.0);
        if tf.scale.x != s {
            tf.scale = Vec3::splat(s);
        }
    }
    for (mark, mut tf, mut vis) in &mut marks {
        let i = mark.0;
        let ready = seats.check.is_some_and(|c| c.ready[i]) && players.slots[i].is_some();
        vis.set_if_neq(if ready && shown(i) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        tf.translation.x = seats.spot_x(i, &field);
    }
    // The line over the spots: what to do now.
    let seated_now = players.iter().count();
    let unseated = tracked.iter().count() > seated_now;
    let free = (0..seats.active()).any(|i| !seated(i));
    let count_in;
    let text = if seats.capacity == 0 || seats.mode != SeatMode::Open {
        ""
    } else if seats.check.is_some() && seated_now > 0 {
        if let Some(left) = seats.count_in() {
            count_in = format!("Starting in {}", left.ceil().max(1.0));
            &count_in
        } else if players.waiting.iter().any(|&w| w) && seats.ready_mode == READY_MARKED {
            // (A per-player step: holding your own card is your ready, and
            // the card says so under each player's own row. Nothing here.)
            ""
        } else if players.waiting.iter().any(|&w| w) && seated_now == 1 {
            // (One player: "everyone" is just them.)
            "Raise a hand to start!"
        } else if players.waiting.iter().any(|&w| w) {
            "Everyone raise a hand to start!"
        } else if let Some(seat) = seats.waiting_for {
            // Someone's on their way: the start waits (a player holding a
            // hand up starts without them).
            count_in = format!(
                "Waiting for {}...",
                ["Red", "Blue", "Green", "Purple"][seat % 4]
            );
            &count_in
        } else {
            "Raise a hand to join!"
        }
    } else if free && (unseated || seated_now == 0) {
        // (The same words as the spoken line.)
        crate::tts::lines::JOIN
    } else {
        ""
    };
    // Spoken (tts.rs), sparingly (2026-11-27): at most one of
    // the seats' lines a visit to the game's card (a visit: from entering
    // the game, or from a round back to the card), never back to back.
    // The join line only while nobody is seated; the ready line only if
    // nobody is ready after READY_SPEAK_AFTER.
    let now = time.elapsed_secs();
    let visit = seats.capacity > 0 && seats.mode == SeatMode::Open;
    if !visit || (spoken.mode != SeatMode::Open && seats.mode == SeatMode::Open) {
        spoken.said = false;
        spoken.waiting_since = None;
    }
    spoken.mode = seats.mode;
    let nobody_ready = seats
        .check
        .is_some_and(|c| (0..seats.active()).all(|i| !c.ready[i]));
    let asking = text == "Everyone raise a hand to start!" && nobody_ready;
    spoken.waiting_since = if asking {
        Some(spoken.waiting_since.unwrap_or(now))
    } else {
        None
    };
    if visit && !spoken.said {
        if text == crate::tts::lines::JOIN && seated_now == 0 {
            spoken.said = true;
            crate::tts::prompt_every(&mut commands, crate::tts::lines::JOIN, 45.0);
        } else if spoken
            .waiting_since
            .is_some_and(|t| now - t >= READY_SPEAK_AFTER)
        {
            spoken.said = true;
            crate::tts::prompt(&mut commands, crate::tts::lines::READY);
        }
    }
    if let Ok(h) = hint.get_single() {
        set_label(h, text, &mut texts, &children);
        // During the ready check the "READY!" marks sit over the spots
        // (SPOT_Y + 52): the line goes up clear of them, so the two never
        // overlap ("Starting in 3" over a solo player's "READY!").
        let y = SPOT_Y
            + if seats.check.is_some() {
                HINT_OVER_READY
            } else {
                70.0
            };
        if let Ok(mut tf) = hint_tf.get_mut(h) {
            if tf.translation.y != y {
                tf.translation.y = y;
            }
        }
        if let Ok(mut v) = hint_vis.get_mut(h) {
            // (Not through a game's panel over the whole screen.)
            v.set_if_neq(if text.is_empty() || keep.modal {
                Visibility::Hidden
            } else {
                Visibility::Inherited
            });
        }
    }
}

/// The game's start line, big, over "Starting in N" while the count-in
/// runs (op::COUNT_IN_LINE: the game runs no count-in of its own).
fn show_count_line(
    seats: Res<Seats>,
    players: Res<Players>,
    line: Query<Entity, With<CountLine>>,
    mut vis: Query<&mut Visibility, With<CountLine>>,
    mut texts: Query<&mut Text2d>,
    children: Query<&Children>,
    mut shown: Local<String>,
) {
    let Ok(e) = line.get_single() else { return };
    let on = seats.capacity > 0
        && seats.mode == SeatMode::Open
        && seats.count_in().is_some()
        && players.iter().count() > 0
        && !seats.count_line.is_empty();
    let text = if on { seats.count_line.as_str() } else { "" };
    if *shown != text {
        set_label(e, text, &mut texts, &children);
        *shown = text.to_string();
    }
    if let Ok(mut v) = vis.get_mut(e) {
        v.set_if_neq(if on {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

// ---- waiting figures --------------------------------------------------------

// (The figures themselves are the players' own avatars, drawn grey and
// see-through: Players::drawn.)

/// The raised hand bobbing over a waiting figure (by tracked slot).
#[derive(Component)]
struct Reminder(usize);

fn spawn_ghosts(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
) {
    // The reminder: a raised hand in a bubble, with an arrow up.
    let mut r = Shape::new();
    r.glow(
        Vec2::ZERO,
        Vec2::splat(80.0),
        CREAM.with_alpha(0.35),
        CREAM.with_alpha(0.0),
    );
    r.circle(Vec2::ZERO, 52.0, CREAM);
    r.circle(Vec2::ZERO, 46.0, Color::srgb(0.2, 0.2, 0.24));
    let hand = CREAM;
    r.rounded_rect(
        Vec2::new(0.0, -12.0),
        Vec2::new(36.0, 34.0),
        12.0,
        hand,
        hand,
    );
    for (x, len) in [(-13.0, 22.0), (-4.5, 28.0), (4.5, 27.0), (13.0, 21.0)] {
        r.capsule(Vec2::new(x, 0.0), Vec2::new(x, len), 8.0, hand);
    }
    r.capsule(Vec2::new(-16.0, -14.0), Vec2::new(-27.0, 2.0), 9.0, hand);
    r.poly(
        &[
            Vec2::new(0.0, 82.0),
            Vec2::new(-18.0, 62.0),
            Vec2::new(18.0, 62.0),
        ],
        CREAM,
    );
    let reminder = meshes.add(r.mesh());
    let mat = || MeshMaterial2d(material.0.clone());
    for s in 0..MAX_PLAYERS {
        commands.spawn((
            Reminder(s),
            Mesh2d(reminder.clone()),
            mat(),
            Transform::from_xyz(0.0, 0.0, z::HUD + 2.0),
            Visibility::Hidden,
        ));
    }
}

fn show_ghosts(
    time: Res<Time>,
    field: Res<PlayField>,
    seats: Res<Seats>,
    tracked: Res<Tracked>,
    mut reminders: Query<(&Reminder, &mut Transform, &mut Visibility)>,
    keep: Res<crate::marks::KeepOut>,
    mut places: Local<[crate::marks::Place; MAX_PLAYERS]>,
) {
    let hidden = crate::intro::running() || crate::leave::open();
    // (Not over someone already claiming: their join ring is there.)
    let claiming = |s: usize| seats.claims[s].is_some_and(|c| c.held >= CLAIM_SHOW);
    // (On a per-player step, READY_MARKED, a seated player's ready is
    // holding their own card, not a raised hand: no hand over them.)
    let marked = |s: usize| seats.ready_mode == READY_MARKED && seats.seat_of(s).is_some();
    let figure = |s: usize| {
        seats.ghosts[s]
            .filter(|_| !hidden && !claiming(s) && !marked(s))
            .and_then(|_| tracked.slots[s].as_ref())
    };
    let t = time.elapsed_secs();
    for (r, mut tf, mut vis) in &mut reminders {
        let head = figure(r.0)
            .and_then(|p| Some((p.joint(lm::NOSE)?, p.torso_length().clamp(60.0, 400.0))));
        let place = &mut places[r.0 % MAX_PLAYERS];
        let Some((nose, torso)) = head else {
            place.hide();
            vis.set_if_neq(Visibility::Hidden);
            continue;
        };
        // Over their head, or under the top of the screen for someone tall;
        // off the game's cards and buttons (marks.rs), gliding.
        let over = Vec2::new(
            nose.x,
            (nose.y + torso * 0.75 + 60.0).min(field.half().y - HEAD_MARK_TOP),
        );
        let (at, k) = place.step(
            over,
            nose,
            torso * 0.5 + 120.0,
            field.half(),
            REMINDER_FOOT,
            &keep,
            time.delta_secs(),
        );
        // Bobs up, like a hand going up.
        let bob = ((t * 3.2 + r.0 as f32).sin() * 0.5 + 0.5) * 26.0;
        tf.translation = Vec3::new(at.x, at.y + bob, z::HUD + 2.0);
        tf.scale = Vec3::splat(k * (1.0 + 0.06 * (t * 6.4).sin()));
        vis.set_if_neq(if crate::marks::Place::visible(k) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

// ---- zones -----------------------------------------------------------------

/// A line between two zones (and its glow as someone comes near).
#[derive(Component)]
struct ZoneLine(usize);

#[derive(Component)]
struct ZoneGlow(usize);

/// "Back to your side!" while a round is held.
#[derive(Component)]
struct ZoneBanner;

/// An arrow over a player at the line, pointing back to their spot.
#[derive(Component)]
struct ZoneArrow(usize);

fn spawn_zone_marks(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<GameFont>,
) {
    let mat = || MeshMaterial2d(material.0.clone());
    // A dotted line up the floor, and a soft glow (unit height, scaled).
    let mut line = Shape::new();
    for k in 0..24 {
        let y = -0.5 + (k as f32 + 0.25) / 24.0;
        line.rounded_rect(
            Vec2::new(0.0, y),
            Vec2::new(8.0, 0.022),
            0.0,
            CREAM.with_alpha(0.35),
            CREAM.with_alpha(0.35),
        );
    }
    let line = meshes.add(line.mesh());
    let mut glow = Shape::new();
    glow.quad(
        [
            Vec2::new(-0.5, 0.5),
            Vec2::new(0.0, 0.5),
            Vec2::new(0.0, -0.5),
            Vec2::new(-0.5, -0.5),
        ],
        [
            CREAM.with_alpha(0.0),
            CREAM.with_alpha(0.3),
            CREAM.with_alpha(0.3),
            CREAM.with_alpha(0.0),
        ],
    );
    glow.quad(
        [
            Vec2::new(0.0, 0.5),
            Vec2::new(0.5, 0.5),
            Vec2::new(0.5, -0.5),
            Vec2::new(0.0, -0.5),
        ],
        [
            CREAM.with_alpha(0.3),
            CREAM.with_alpha(0.0),
            CREAM.with_alpha(0.0),
            CREAM.with_alpha(0.3),
        ],
    );
    let glow = meshes.add(glow.mesh());
    let mut arrow = Shape::new();
    arrow.glow(
        Vec2::ZERO,
        Vec2::new(110.0, 80.0),
        CREAM.with_alpha(0.4),
        CREAM.with_alpha(0.0),
    );
    arrow.poly(
        &[
            Vec2::new(-70.0, 0.0),
            Vec2::new(-10.0, 52.0),
            Vec2::new(-10.0, -52.0),
        ],
        CREAM,
    );
    arrow.rounded_rect(
        Vec2::new(25.0, 0.0),
        Vec2::new(80.0, 40.0),
        12.0,
        CREAM,
        CREAM,
    );
    let arrow = meshes.add(arrow.mesh());
    for k in 0..MAX_PLAYERS - 1 {
        // Behind the players (and the games' notes and balloons): nothing
        // veils the play.
        commands.spawn((
            ZoneLine(k),
            Mesh2d(line.clone()),
            mat(),
            Transform::from_xyz(0.0, 0.0, z::AVATAR - 1.0),
            Visibility::Hidden,
        ));
        commands.spawn((
            ZoneGlow(k),
            Mesh2d(glow.clone()),
            mat(),
            Transform::from_xyz(0.0, 0.0, z::AVATAR - 1.1),
            Visibility::Hidden,
        ));
    }
    for i in 0..MAX_PLAYERS {
        commands.spawn((
            ZoneArrow(i),
            Mesh2d(arrow.clone()),
            mat(),
            Transform::from_xyz(0.0, 0.0, z::HUD + 4.0),
            Visibility::Hidden,
        ));
    }
    let banner = spawn_label(
        &mut commands,
        &font,
        "Back to your side!",
        72.0,
        CREAM,
        6.0,
        Vec3::new(0.0, 260.0, z::HUD + 4.0),
    );
    commands
        .entity(banner)
        .insert((ZoneBanner, Visibility::Hidden));
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn show_zone_marks(
    time: Res<Time>,
    field: Res<PlayField>,
    seats: Res<Seats>,
    players: Res<Players>,
    mut lines: Query<(&ZoneLine, &mut Transform, &mut Visibility)>,
    mut glows: Query<(&ZoneGlow, &mut Transform, &mut Visibility), Without<ZoneLine>>,
    mut arrows: Query<
        (&ZoneArrow, &mut Transform, &mut Visibility),
        (Without<ZoneLine>, Without<ZoneGlow>),
    >,
    mut banner: Query<
        &mut Visibility,
        (
            With<ZoneBanner>,
            Without<ZoneLine>,
            Without<ZoneGlow>,
            Without<ZoneArrow>,
        ),
    >,
) {
    let hidden = crate::intro::running() || crate::leave::open();
    let xs: Vec<f32> = seats.lines(&field).collect();
    let height = field.size.y;
    // A 3D game's scene (scene3d): no standing lines cutting through it;
    // the glow only comes up when the round is held.
    let scene_3d = crate::avatar::scene_3d_on();
    for (l, mut tf, mut vis) in &mut lines {
        let x = xs.get(l.0).filter(|_| !hidden && !scene_3d);
        vis.set_if_neq(if x.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some(&x) = x {
            tf.translation.x = x;
            tf.scale = Vec3::new(1.0, height, 1.0);
        }
    }
    let pulse = 0.85 + 0.15 * (time.elapsed_secs() * 6.0).sin();
    let strength = if seats.hold { pulse } else { seats.near_line };
    for (g, mut tf, mut vis) in &mut glows {
        // In a 3D scene only while the round is held (a player over the line).
        let x = xs
            .get(g.0)
            .filter(|_| !hidden && strength > 0.05 && (!scene_3d || seats.hold));
        vis.set_if_neq(if x.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some(&x) = x {
            tf.translation.x = x;
            tf.scale = Vec3::new(30.0 + 90.0 * strength, height, 1.0);
        }
    }
    for (a, mut tf, mut vis) in &mut arrows {
        let i = a.0;
        let at = players.slots[i]
            .as_ref()
            .filter(|_| seats.hold && seats.over[i] && !hidden)
            .and_then(|p| {
                Some((
                    p.joint(lm::NOSE)?,
                    p.torso_length().clamp(60.0, 400.0),
                    body_x(p)?,
                ))
            });
        vis.set_if_neq(if at.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some((nose, torso, x)) = at {
            // Points from where they are back towards their own spot.
            let home = if seats.spot_x(i, &field) < x {
                1.0
            } else {
                -1.0
            };
            let nudge = (time.elapsed_secs() * 5.0).sin() * 14.0;
            tf.translation =
                (nose + Vec2::new(-home * nudge, torso * 0.9 + 70.0)).extend(z::HUD + 4.0);
            tf.scale = Vec3::new(home, 1.0, 1.0);
        }
    }
    for mut v in &mut banner {
        v.set_if_neq(if seats.hold && !hidden {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spots_spread_across_the_floor() {
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let mut s = Seats::default();
        s.start(2, 0);
        let any = |_: usize| true;
        assert_eq!([s.spot_x(0, &field), s.spot_x(1, &field)], [-260.0, 260.0]);
        assert_eq!(s.seat_at(-500.0, &field, any), Some(0));
        assert_eq!(s.seat_at(10.0, &field, any), Some(1));
        assert_eq!(s.seat_at(700.0, &field, any), None);
        s.start(4, 0);
        assert_eq!(s.spot_x(0, &field), -576.0);
        assert_eq!(s.seat_at(-100.0, &field, any), Some(1));
        assert_eq!(s.seat_at(100.0, &field, any), Some(2));
        // A taken seat's stretch isn't anyone else's.
        assert_eq!(s.seat_at(100.0, &field, |i| i != 2), None);
        assert!(s.lines(&field).next().is_none());
    }

    #[test]
    fn zones_spread_wide_and_measure_the_line() {
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let mut s = Seats::default();
        s.start(2, 2);
        let any = |_: usize| true;
        assert_eq!([s.spot_x(0, &field), s.spot_x(1, &field)], [-576.0, 576.0]);
        assert_eq!(s.lines(&field).collect::<Vec<_>>(), vec![0.0]);
        // Seat 1 standing on their spot is 576 from the line; over it, negative.
        assert_eq!(s.from_line(0, -576.0, &field), 576.0);
        assert_eq!(s.from_line(0, 50.0, &field), -50.0);
        assert_eq!(s.from_line(1, 100.0, &field), 100.0);
        // Anyone across the floor is on someone's stretch.
        assert_eq!(s.seat_at(-900.0, &field, any), Some(0));
        assert_eq!(s.seat_at(900.0, &field, any), Some(1));
        // A zone per seat for four (the manifest's `true`), as before.
        s.start(4, 4);
        assert_eq!(s.spot_x(0, &field), -576.0);
        assert_eq!(s.spot_x(1, &field), -192.0);
        assert_eq!(
            s.lines(&field).collect::<Vec<_>>(),
            vec![-384.0, 0.0, 384.0]
        );
    }

    /// The Game Room: four seats, two zones (a lane's half each).
    fn game_room() -> (Seats, PlayField) {
        let mut s = Seats::default();
        s.start(4, 2);
        (
            s,
            PlayField {
                size: Vec2::new(1920.0, 1080.0),
            },
        )
    }

    #[test]
    fn shared_zones_put_partners_side_by_side() {
        let (s, field) = game_room();
        let x: Vec<f32> = (0..4).map(|i| s.spot_x(i, &field).round()).collect();
        // P1 and P3 on the left half, P2 and P4 mirrored on the right; the
        // first bowlers outermost.
        assert_eq!(x, vec![-638.0, 638.0, -322.0, 322.0]);
        // One line, between the halves; partners have none between them.
        assert_eq!(s.lines(&field).collect::<Vec<_>>(), vec![0.0]);
        assert_eq!(s.from_line(0, -322.0, &field), 322.0);
        assert_eq!(s.from_line(2, -600.0, &field), 600.0);
        assert_eq!(s.from_line(3, -40.0, &field), -40.0);
        // Joining: the nearest free spot in the half you're standing in.
        let any = |_: usize| true;
        assert_eq!(s.seat_at(-900.0, &field, any), Some(0));
        assert_eq!(s.seat_at(-200.0, &field, any), Some(2));
        assert_eq!(s.seat_at(-200.0, &field, |i| i != 2), Some(0));
        assert_eq!(s.seat_at(-200.0, &field, |i| i != 0 && i != 2), None);
        assert_eq!(s.seat_at(400.0, &field, any), Some(3));
        assert_eq!(s.seat_at(400.0, &field, |i| i == 1), Some(1));
    }

    #[test]
    fn three_seats_in_two_zones() {
        let mut s = Seats::default();
        s.start(3, 2);
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        // The right half's only seat sits in its middle.
        assert_eq!(s.spot_x(1, &field), 480.0);
        assert!(s.spot_x(0, &field) < s.spot_x(2, &field));
        assert_eq!(s.lines(&field).collect::<Vec<_>>(), vec![0.0]);
    }

    #[test]
    fn a_lone_player_stands_in_the_middle() {
        let (mut s, field) = game_room();
        let seat = |s: &mut Seats, i: usize| s.holders[i] = Some(Holder::new(i, None, 0.0, None));
        let outer = s.spot_x(3, &field);
        seat(&mut s, 3);
        // Alone (on any seat): their spot is the middle; the free ones stay.
        assert_eq!(s.spot_x(3, &field), 0.0);
        assert_eq!(s.spot_x(0, &field).round(), -638.0);
        // Still claimed by where it is in the layout.
        assert_eq!(s.seat_at(outer, &field, |i| i != 3), Some(1));
        // Briefly out of view: still in the middle.
        s.holders[3].as_mut().unwrap().gone_since = Some(1.0);
        assert_eq!(s.spot_x(3, &field), 0.0);
        // Someone joins: back to the layout.
        seat(&mut s, 0);
        assert_eq!(s.spot_x(3, &field), outer);
        assert_eq!(s.spot_x(0, &field).round(), -638.0);
    }

    #[test]
    fn a_seat_limit_keeps_the_others_seats() {
        let (mut s, field) = game_room();
        for i in 0..4 {
            s.holders[i] = Some(Holder::new(i, None, 0.0, None));
        }
        s.set_limit(2);
        // Two in play (every seat taken, so P3 and P4 have nowhere to
        // move): the two-zone layout of a game for two.
        assert_eq!([s.spot_x(0, &field), s.spot_x(1, &field)], [-576.0, 576.0]);
        assert_eq!(s.lines(&field).collect::<Vec<_>>(), vec![0.0]);
        assert_eq!(s.tracked_of(1), Some(1));
        // Seats 3 and 4 keep their people but aren't in play.
        assert_eq!(s.tracked_of(2), None);
        assert_eq!(s.seat_of(3), None);
        assert!(s.holders[2].is_some() && s.holders[3].is_some());
        assert_eq!(s.seat_at(-200.0, &field, |_| true), Some(0));
        // Lifted: everyone's back in their own seat.
        s.set_limit(0);
        assert_eq!(s.tracked_of(2), Some(2));
        assert_eq!(s.seat_of(3), Some(3));
        assert_eq!(s.spot_x(2, &field).round(), -322.0);
        // A limit at (or over) the capacity is no limit.
        s.set_limit(4);
        assert_eq!(s.active(), 4);
    }

    fn seat(s: &mut Seats, i: usize, tracked: usize) {
        s.holders[i] = Some(Holder::new(tracked, Some(100 + tracked as u32), 0.0, None));
    }

    #[test]
    fn a_seat_limit_moves_people_into_free_seats() {
        // Alone on P4 (the inner right spot): table tennis's limit of two
        // moves them to P2, their zone's seat, identity and all.
        let (mut s, _) = game_room();
        seat(&mut s, 3, 0);
        s.set_ready_check(true);
        s.check.as_mut().unwrap().ready[3] = true;
        s.set_limit(2);
        assert_eq!(s.seat_of(0), Some(1));
        assert!(s.holders[3].is_none());
        assert_eq!(s.holders[1].unwrap().seed, Some(100));
        assert!(s.check.unwrap().ready[1]);
        // Alone, a round shows no line: the floor's all theirs.
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        s.mode = SeatMode::Round;
        s.lone = true;
        assert!(s.lines(&field).next().is_none());
        s.mode = SeatMode::Open;
        assert_eq!(s.lines(&field).count(), 1);
        // Lifted: they keep their new seat.
        s.set_limit(0);
        assert_eq!(s.seat_of(0), Some(1));

        // P3 and P4: to P1 and P2.
        let (mut s, _) = game_room();
        seat(&mut s, 2, 5);
        seat(&mut s, 3, 6);
        s.set_limit(2);
        assert_eq!([s.tracked_of(0), s.tracked_of(1)], [Some(5), Some(6)]);
        assert!(s.holders[2].is_none() && s.holders[3].is_none());

        // P1 and P3 with P2 free: P3's zone is taken, so any free seat.
        let (mut s, _) = game_room();
        seat(&mut s, 0, 1);
        seat(&mut s, 2, 2);
        s.set_limit(2);
        assert_eq!([s.tracked_of(0), s.tracked_of(1)], [Some(1), Some(2)]);

        // Everyone seated: no room, so P3 and P4 wait out of play.
        let (mut s, _) = game_room();
        for i in 0..4 {
            seat(&mut s, i, i);
        }
        s.set_limit(2);
        assert_eq!([s.tracked_of(0), s.tracked_of(1)], [Some(0), Some(1)]);
        assert!(s.holders[2].is_some() && s.holders[3].is_some());
        assert_eq!(s.seat_of(2), None);

        // Someone out of view isn't moved until they're back.
        let (mut s, _) = game_room();
        seat(&mut s, 3, 0);
        s.holders[3].as_mut().unwrap().gone_since = Some(1.0);
        s.set_limit(2);
        assert!(s.holders[3].is_some() && s.holders[1].is_none());
        s.holders[3].as_mut().unwrap().gone_since = None;
        s.move_in();
        assert_eq!(s.seat_of(0), Some(1));
    }

    // ---- players and spectators (the seat rules, frame by frame) ----------

    use crate::pose::sim::{body_frame, skeleton_reaching};
    use bevy::ecs::system::RunSystemOnce;

    /// A simulated body (sim.rs): at `x`, `scale` its size (1 at playing
    /// distance), sitting or standing, its right hand raised (at `wave`
    /// across from straight up, torso lengths) or both down.
    fn body(x: f32, scale: f32, sitting: bool, hand: Option<f32>) -> TrackedPlayer {
        let f = body_frame(x, scale, sitting);
        let (ls, rs) = (f[lm::LEFT_SHOULDER], f[lm::RIGHT_SHOULDER]);
        let right = match hand {
            Some(wave) => rs + Vec2::new(30.0 + wave * 250.0, 300.0) * scale,
            None => rs + Vec2::new(10.0, -250.0) * scale,
        };
        TrackedPlayer::posed(skeleton_reaching(
            x,
            scale,
            sitting,
            [ls + Vec2::new(-10.0, -250.0) * scale, right],
        ))
    }

    /// The pose systems' last two steps (looks, seats) on a world of their
    /// own, at 30 frames a second: who is where (tracked slot: body and
    /// outfit, sim.rs's; an outfit of None has no colour samples yet).
    struct Rig {
        world: World,
        bodies: [Option<(TrackedPlayer, Option<usize>)>; MAX_PLAYERS],
    }

    impl Rig {
        fn new(capacity: usize) -> Self {
            let mut world = World::new();
            world.insert_resource(Time::<()>::default());
            world.insert_resource(PlayField {
                size: Vec2::new(1920.0, 1080.0),
            });
            world.init_resource::<Tracked>();
            world.init_resource::<TrackedLooks>();
            world.init_resource::<Players>();
            world.init_resource::<PlayerLooks>();
            world.init_resource::<crate::pose::posture::Postures>();
            let mut seats = Seats::default();
            seats.start(capacity, 0);
            world.insert_resource(seats);
            Self {
                world,
                bodies: Default::default(),
            }
        }

        fn put(&mut self, slot: usize, p: Option<TrackedPlayer>, outfit: Option<usize>) {
            self.bodies[slot] = p.map(|p| (p, outfit));
        }

        fn run(&mut self, secs: f32) {
            for _ in 0..(secs * 30.0).round() as usize {
                self.world
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_secs_f32(1.0 / 30.0));
                let mut tracked = self.world.resource_mut::<Tracked>();
                for s in 0..MAX_PLAYERS {
                    tracked.slots[s] = self.bodies[s].as_ref().map(|b| b.0.clone());
                }
                let mut looks = self.world.resource_mut::<TrackedLooks>();
                for s in 0..MAX_PLAYERS {
                    if let Some((_, Some(outfit))) = &self.bodies[s] {
                        looks.observe(s, &crate::pose::looks::sim_look(*outfit));
                    }
                }
                self.world
                    .run_system_once(crate::pose::looks::update_looks)
                    .unwrap();
                self.world
                    .run_system_once(crate::pose::posture::update_postures)
                    .unwrap();
                self.world.run_system_once(update_players).unwrap();
            }
        }

        fn seats(&self) -> &Seats {
            self.world.resource::<Seats>()
        }
    }

    #[test]
    fn only_someone_standing_to_play_can_join() {
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        assert!(standing_to_play(&body(0.0, 1.0, false, None), &[], &field));
        // On the sofa: their knees just under their hips.
        assert!(!standing_to_play(&body(0.0, 1.0, true, None), &[], &field));
        // Far back: too small.
        assert!(!standing_to_play(
            &body(0.0, 0.33, false, None),
            &[],
            &field
        ));
        // A small child at the spots (a torso of 100) is not.
        assert!(standing_to_play(&body(0.0, 0.4, false, None), &[], &field));
        // A little back is fine alone, but not when the players stand
        // much nearer (a torso of 250); a small child beside them is.
        assert!(standing_to_play(&body(0.0, 0.38, false, None), &[], &field));
        assert!(!standing_to_play(
            &body(0.0, 0.38, false, None),
            &[250.0],
            &field
        ));
        assert!(standing_to_play(
            &body(0.0, 0.5, false, None),
            &[250.0],
            &field
        ));
        assert!(standing_to_play(
            &body(0.0, 0.8, false, None),
            &[250.0, 240.0],
            &field
        ));
        // Close enough for the legs to be out of the picture still counts;
        // legs hidden higher up (behind a table) doesn't.
        let no_legs = |mut p: TrackedPlayer| {
            for j in [
                lm::LEFT_KNEE,
                lm::RIGHT_KNEE,
                lm::LEFT_ANKLE,
                lm::RIGHT_ANKLE,
            ] {
                p.hide(j);
            }
            p
        };
        let mut low = body(0.0, 1.0, false, None).joints;
        for j in &mut low {
            j.y -= 300.0;
        }
        assert!(standing_to_play(
            &no_legs(TrackedPlayer::posed(low)),
            &[],
            &field
        ));
        assert!(!standing_to_play(
            &no_legs(body(0.0, 1.0, false, None)),
            &[],
            &field
        ));
    }

    #[test]
    fn joining_takes_a_hand_held_up_and_still() {
        let mut rig = Rig::new(4);
        // Seat 1's spot (x -576), a hand up: not after a second...
        rig.put(0, Some(body(-576.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(1.2);
        assert!(rig.seats().holders[0].is_none());
        // ... but by 1.6 s.
        rig.run(0.6);
        assert_eq!(rig.seats().tracked_of(0), Some(0));

        // Waving on a free spot never joins.
        let mut rig = Rig::new(4);
        for k in 0..20 {
            let wave = if k % 2 == 0 { -0.5 } else { 0.5 };
            rig.put(0, Some(body(-576.0, 1.0, false, Some(wave))), Some(0));
            rig.run(0.25);
        }
        assert!(rig.seats().holders[0].is_none());

        // Nor does a hand up on the sofa, or far back; neither holds the start.
        let mut rig = Rig::new(4);
        rig.world.resource_mut::<Seats>().set_ready_check(true);
        rig.put(0, Some(body(-576.0, 1.0, true, Some(0.0))), Some(0));
        rig.put(1, Some(body(192.0, 0.33, false, Some(0.0))), Some(1));
        rig.run(4.0);
        assert!(rig.seats().holders.iter().all(|h| h.is_none()));
        assert!(!rig.seats().pending.iter().any(|&p| p));

        // While a round plays it takes 2 s, and someone clearly playing
        // (dancing about first, then the hand held up).
        let mut rig = Rig::new(4);
        rig.world.resource_mut::<Seats>().mode = SeatMode::Round;
        dance(&mut rig, 0, -576.0, 1.0, 0, 2.0);
        rig.put(0, Some(body(-576.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(1.8);
        assert!(rig.seats().holders[0].is_none());
        rig.run(0.4);
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        // Someone standing still all along (watching) doesn't join mid-round.
        let mut rig = Rig::new(4);
        rig.world.resource_mut::<Seats>().mode = SeatMode::Round;
        rig.put(0, Some(body(-576.0, 1.0, false, None)), Some(0));
        rig.run(3.0);
        rig.put(0, Some(body(-576.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(4.0);
        assert!(rig.seats().holders[0].is_none());
    }

    /// Someone (tracked slot `s`, outfit `outfit`) at `x` dancing about for
    /// `secs`: arms swinging.
    fn dance(rig: &mut Rig, s: usize, x: f32, scale: f32, outfit: usize, secs: f32) {
        for k in 0..(secs * 30.0) as usize {
            rig.put(
                s,
                Some(body(
                    x,
                    scale,
                    false,
                    Some(if k % 8 < 4 { -0.6 } else { 0.6 }),
                )),
                Some(outfit),
            );
            rig.run(1.0 / 30.0);
        }
    }

    /// A rig with a player seated in seat 1 (tracked slot 0, outfit 0, at
    /// x -576) and a spectator on the sofa behind (slot 1, outfit 1).
    fn with_spectator() -> Rig {
        let mut rig = Rig::new(4);
        rig.put(0, Some(body(-576.0, 1.0, false, Some(0.0))), Some(0));
        rig.put(1, Some(body(-300.0, 0.55, true, None)), Some(1));
        rig.run(2.0);
        rig.put(0, Some(body(-576.0, 1.0, false, None)), Some(0));
        rig.run(3.0);
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        assert!(rig.seats().holders[0].unwrap().print.is_some());
        assert!(rig.seats().spectator(1, 5.0));
        rig
    }

    #[test]
    fn a_spectator_never_takes_a_lost_players_seat() {
        let mut rig = with_spectator();
        // The player is lost (behind someone); the spectator stands up and
        // steps where they were, standing to play.
        rig.put(0, None, None);
        rig.put(1, Some(body(-560.0, 1.0, false, None)), Some(1));
        rig.run(3.0);
        assert_eq!(rig.seats().tracked_of(0), None);
        assert!(
            rig.seats().holders[0].is_some(),
            "the seat waits for its player"
        );
        // The player comes back (a new slot): theirs again, by their look.
        rig.put(2, Some(body(-700.0, 1.0, false, None)), Some(0));
        rig.run(0.5);
        assert_eq!(rig.seats().tracked_of(0), Some(2));
    }

    #[test]
    fn someone_new_inherits_a_seat_only_if_they_look_like_its_player() {
        // Someone who looks different appears where the lost player was.
        let mut rig = with_spectator();
        rig.put(0, None, None);
        rig.run(0.5);
        rig.put(2, Some(body(-576.0, 1.0, false, None)), Some(2));
        rig.run(2.0);
        assert_eq!(rig.seats().tracked_of(0), None);
        // Their own look returns: seated again.
        rig.put(3, Some(body(-400.0, 1.0, false, None)), Some(0));
        rig.run(0.5);
        assert_eq!(rig.seats().tracked_of(0), Some(3));

        // Nobody else about and no look yet (the camera hasn't sampled
        // them): someone new where they were is them, at once (as before).
        let mut rig = Rig::new(4);
        rig.put(0, Some(body(-576.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(2.0);
        rig.put(0, None, None);
        rig.run(0.5);
        rig.put(1, Some(body(-560.0, 1.0, false, None)), None);
        rig.run(0.1);
        assert_eq!(rig.seats().tracked_of(0), Some(1));
        // With a spectator about, the same newcomer waits for their look.
        let mut rig = with_spectator();
        rig.put(0, None, None);
        rig.run(0.5);
        rig.put(2, Some(body(-560.0, 1.0, false, None)), None);
        rig.run(0.5);
        assert_eq!(rig.seats().tracked_of(0), None);
        rig.put(2, Some(body(-560.0, 1.0, false, None)), Some(0));
        rig.run(0.5);
        assert_eq!(rig.seats().tracked_of(0), Some(2));
    }

    #[test]
    fn a_seat_follows_its_player_when_the_tracker_mixes_them_up() {
        // The spectator walks across in front; the tracker gives them the
        // player's slot (0), and the player, out from behind, a new one.
        let mut rig = with_spectator();
        rig.put(1, None, None);
        rig.put(0, Some(body(-560.0, 1.0, false, None)), Some(1));
        rig.put(2, Some(body(-700.0, 1.0, false, None)), Some(0));
        rig.run(0.5);
        // Not at once (looks settle over a few samples)...
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        rig.run(1.5);
        // ... but the seat soon follows its player.
        assert_eq!(rig.seats().tracked_of(0), Some(2));
        // And stays there.
        rig.run(3.0);
        assert_eq!(rig.seats().tracked_of(0), Some(2));
    }

    #[test]
    fn a_seat_waits_for_its_player_hidden_behind_someone_in_their_slot() {
        // The spectator walks in front of the player and the tracker gives
        // them the player's slot; the player, behind, isn't seen at all.
        let mut rig = with_spectator();
        rig.put(1, None, None);
        rig.put(0, Some(body(-560.0, 1.0, false, None)), Some(1));
        rig.run(1.0);
        // Not at once...
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        rig.run(1.0);
        // ... but soon the spectator isn't drawn as them; the seat waits.
        assert_eq!(rig.seats().tracked_of(0), None);
        assert!(rig.seats().holders[0].is_some());
        assert!(rig.seats().spectator(0, 7.0));
        // The player steps out from behind: theirs again.
        rig.put(2, Some(body(-700.0, 1.0, false, None)), Some(0));
        rig.run(0.3);
        assert_eq!(rig.seats().tracked_of(0), Some(2));
    }

    // ---- sitting, and the active gauge (2026-11-08) -------------------------

    /// Arms swinging, for frame `k`.
    fn swing(k: usize) -> Option<f32> {
        Some(if k % 8 < 4 { -0.6 } else { 0.6 })
    }

    /// A rig whose seat `seat` (spot at `x`) a player (slot 0, outfit 0,
    /// `scale`) took by dancing about and holding a hand up; a round on.
    fn seated(seat: usize, x: f32, scale: f32) -> Rig {
        let mut rig = Rig::new(4);
        dance(&mut rig, 0, x, scale, 0, 1.0);
        rig.put(0, Some(body(x, scale, false, Some(0.0))), Some(0));
        rig.run(1.8);
        assert_eq!(rig.seats().tracked_of(seat), Some(0));
        rig.world.resource_mut::<Seats>().mode = SeatMode::Round;
        rig
    }

    #[test]
    fn a_small_child_keeps_their_seat_while_a_grown_up_on_the_sofa_behind_waves() {
        // A small child (half a grown-up's size) plays on seat 2's spot; a
        // grown-up on the sofa right behind them, bigger in the picture,
        // waves, then holds a hand up, for 6 s.
        let mut rig = seated(1, -192.0, 0.5);
        for k in 0..180 {
            let hand = if k < 60 {
                Some(if k % 10 < 5 { -0.5 } else { 0.5 })
            } else {
                Some(0.0)
            };
            rig.put(1, Some(body(-150.0, 0.7, true, hand)), Some(1));
            rig.put(0, Some(body(-192.0, 0.5, false, swing(k))), Some(0));
            rig.run(1.0 / 30.0);
            assert_eq!(rig.seats().tracked_of(1), Some(0), "frame {k}");
        }
        assert!(
            rig.seats()
                .holders
                .iter()
                .enumerate()
                .all(|(i, h)| i == 1 || h.is_none())
        );
        // Between rounds, the same hand up over a free spot: no seat, and
        // it doesn't hold up the start.
        rig.world.resource_mut::<Seats>().mode = SeatMode::Open;
        rig.put(1, Some(body(-576.0, 0.7, true, Some(0.0))), Some(1));
        rig.run(4.0);
        assert!(rig.seats().holders[0].is_none());
        assert!(!rig.seats().pending[1]);
        // The tracker hands the child's slot to the grown-up (the child out
        // of sight a moment): not them (sitting, another size and look), so
        // the seat waits, and the child is theirs again on coming back.
        rig.put(1, None, None);
        rig.put(0, Some(body(-150.0, 0.7, true, None)), Some(1));
        rig.run(2.0);
        assert_eq!(rig.seats().tracked_of(1), None);
        rig.put(2, Some(body(-192.0, 0.5, false, swing(0))), Some(0));
        rig.run(0.5);
        assert_eq!(rig.seats().tracked_of(1), Some(2));
    }

    #[test]
    fn someone_sitting_never_joins() {
        // A grown-up on the sofa, near or further back, holding a hand up
        // over free spots, between rounds and in one; and with their legs
        // hidden (behind a table).
        for (scale, mode) in [
            (1.0, SeatMode::Open),
            (0.6, SeatMode::Open),
            (1.0, SeatMode::Round),
        ] {
            let mut rig = Rig::new(4);
            rig.world.resource_mut::<Seats>().mode = mode;
            rig.put(0, Some(body(-576.0, scale, true, Some(0.0))), Some(0));
            rig.run(5.0);
            assert!(
                rig.seats().holders.iter().all(|h| h.is_none()),
                "{scale} {mode:?}"
            );
        }
        let mut rig = Rig::new(4);
        let mut p = body(-576.0, 0.7, true, Some(0.0));
        for j in [
            lm::LEFT_KNEE,
            lm::RIGHT_KNEE,
            lm::LEFT_ANKLE,
            lm::RIGHT_ANKLE,
        ] {
            p.hide(j);
        }
        rig.put(0, Some(p), Some(0));
        rig.run(5.0);
        assert!(rig.seats().holders.iter().all(|h| h.is_none()));
    }

    #[test]
    fn a_player_who_sits_down_in_the_ball_pit_keeps_their_seat() {
        let mut rig = seated(0, -576.0, 1.0);
        // They sit down, still playing (arms going), for 12 s; a child
        // standing on their spot, dancing, then holding a hand up, can't
        // take it from them.
        for k in 0..360 {
            rig.put(0, Some(body(-576.0, 1.0, true, swing(k))), Some(0));
            let hand = if k < 60 { swing(k) } else { Some(0.0) };
            rig.put(1, Some(body(-540.0, 0.5, false, hand)), Some(2));
            rig.run(1.0 / 30.0);
            assert_eq!(rig.seats().tracked_of(0), Some(0), "frame {k}");
        }
    }

    #[test]
    fn a_seat_is_handed_on_only_from_someone_gone_or_no_longer_playing() {
        // The player leaves; a child (another look) steps onto their spot,
        // dancing: not theirs by place, and the seat waits 5 s...
        let mut rig = seated(0, -576.0, 1.0);
        rig.put(0, None, None);
        dance(&mut rig, 1, -560.0, 0.5, 2, 3.0);
        assert_eq!(rig.seats().tracked_of(0), None);
        assert!(rig.seats().holders[0].is_some());
        dance(&mut rig, 1, -560.0, 0.5, 2, 2.5);
        assert!(rig.seats().holders[0].is_none());
        // ... then the child, clearly playing, joins it the usual way.
        rig.put(1, Some(body(-560.0, 0.5, false, Some(0.0))), Some(2));
        rig.run(2.2);
        assert_eq!(rig.seats().tracked_of(0), Some(1));

        // The player stays in view but sits down at the side, still, for a
        // long while: after HANDOVER_IDLE, a child on the spot, playing,
        // holding a hand up, takes the seat; the player is watching now.
        let mut rig = seated(0, -576.0, 1.0);
        rig.put(0, Some(body(-760.0, 1.0, true, None)), Some(0));
        rig.run(HANDOVER_IDLE - 3.0);
        dance(&mut rig, 1, -560.0, 0.5, 2, 1.0);
        rig.put(1, Some(body(-560.0, 0.5, false, Some(0.0))), Some(2));
        rig.run(2.2);
        assert_eq!(
            rig.seats().tracked_of(0),
            Some(0),
            "not before HANDOVER_IDLE"
        );
        // (Their motion fades over MOTION_DECAY before the idle time counts.)
        rig.run(6.0);
        dance(&mut rig, 1, -560.0, 0.5, 2, 1.0);
        rig.put(1, Some(body(-560.0, 0.5, false, Some(0.0))), Some(2));
        rig.run(2.2);
        assert_eq!(rig.seats().tracked_of(0), Some(1));
        assert!(rig.seats().spectator(0, 30.0));
    }

    // ---- a patient start (2026-11-09) --------------------------------------

    /// A ready check with one player (slot 0, seat 1) seated and ready,
    /// their hand down again.
    fn one_ready() -> Rig {
        let mut rig = Rig::new(4);
        rig.world.resource_mut::<Seats>().set_ready_check(true);
        rig.put(0, Some(body(-576.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(1.8);
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        assert!(rig.world.resource_mut::<Seats>().take_players_changed());
        rig.put(0, Some(body(-576.0, 1.0, false, None)), Some(0));
        rig
    }

    fn started(rig: &Rig) -> bool {
        rig.seats().check.is_none() && rig.seats().all_ready
    }

    #[test]
    fn the_start_waits_for_a_child_on_their_way() {
        // Alone, the count-in runs its 3 s and the game starts.
        let mut rig = one_ready();
        rig.run(3.5);
        assert!(started(&rig));

        // A small child walks up from the side towards the free spot next
        // to them (Blue's, x -192): the start waits, saying for whom...
        let mut rig = one_ready();
        for k in 0..60 {
            rig.put(
                1,
                Some(body(400.0 - k as f32 * 8.0, 0.5, false, None)),
                Some(2),
            );
            rig.run(1.0 / 30.0);
        }
        rig.put(1, Some(body(-80.0, 0.5, false, None)), Some(2));
        rig.run(0.5);
        assert!(!started(&rig));
        assert_eq!(rig.seats().waiting_for(), Some(1));
        // ... a while, as they get there and get their hand up, slowly.
        rig.put(1, Some(body(-192.0, 0.5, false, None)), Some(2));
        rig.run(2.0);
        assert!(!started(&rig));
        rig.put(1, Some(body(-192.0, 0.5, false, Some(0.0))), Some(2));
        rig.run(1.8);
        assert_eq!(rig.seats().tracked_of(1), Some(1));
        // The game hears of it in that frame's input.
        assert!(rig.world.resource_mut::<Seats>().take_players_changed());
        // Both in: the count-in, then the start.
        rig.put(1, Some(body(-192.0, 0.5, false, None)), Some(2));
        rig.run(GRACE_SECS - 0.5);
        assert!(!started(&rig));
        rig.run(0.8);
        assert!(started(&rig));
    }

    // ---- the Play Card (2026-11-27 setup audit) -----------------------------

    /// How long until the start (FLAG_ALL_READY), from `rig` as it is.
    fn secs_to_start(rig: &mut Rig, limit: f32) -> Option<f32> {
        let mut t = 0.0;
        while t < limit {
            rig.run(1.0 / 30.0);
            t += 1.0 / 30.0;
            if started(rig) {
                return Some(t);
            }
        }
        None
    }

    #[test]
    fn a_lone_player_plays_a_game_with_no_steps_within_six_seconds() {
        // A two-seat game with nothing to choose (the card is the ready
        // check alone): someone walks up to the first spot and holds a hand
        // up. Taking the seat is their ready; then the count-in.
        let mut rig = Rig::new(2);
        rig.world.resource_mut::<Seats>().set_ready_check(true);
        rig.put(0, Some(body(-260.0, 1.0, false, Some(0.0))), Some(0));
        let t = secs_to_start(&mut rig, 8.0).expect("the round starts");
        assert!(t <= 6.0, "playing after {t:.1} s");
        assert_eq!(rig.seats().tracked_of(0), Some(0));
    }

    #[test]
    fn a_raise_that_drives_the_hosts_cursor_is_not_ready() {
        let mut rig = Rig::new(2);
        {
            let mut s = rig.world.resource_mut::<Seats>();
            s.set_ready_check(true);
            s.set_ready_mode(READY_CHOOSING);
        }
        // Taking a seat on a card with choices left isn't the ready.
        rig.put(0, Some(body(-260.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(1.8);
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        rig.put(0, Some(body(-260.0, 1.0, false, None)), Some(0));
        rig.run(0.5);
        assert!(rig.seats().check.is_some_and(|c| !c.ready[0]));
        // They raise a hand to take the cursor (not host yet): no ready,
        // however long (the old 0.6 s ready beat the 1.0 s control).
        rig.put(0, Some(body(-260.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(2.0);
        assert!(rig.seats().check.is_some_and(|c| !c.ready[0]));
        // Host now, their cursor holding a choice (a carousel's side card):
        // still not ready.
        let view = |cursor_free, choosing| HostView {
            seat: Some(0),
            hosting: true,
            cursor_free,
            choosing,
        };
        rig.world
            .resource_mut::<Seats>()
            .set_host_view(view(false, true));
        rig.run(1.5);
        assert!(rig.seats().check.is_some_and(|c| !c.ready[0]));
        // The cursor rests off the choices, the hand still up: ready, then
        // the count-in and the start.
        rig.world
            .resource_mut::<Seats>()
            .set_host_view(view(true, false));
        rig.run(READY_SECS + 0.2);
        assert!(rig.seats().check.is_some_and(|c| c.ready[0]));
        // Back on a choice mid count-in: the count-in waits.
        rig.run(1.0);
        rig.world
            .resource_mut::<Seats>()
            .set_host_view(view(false, true));
        rig.run(GRACE_SECS + 0.5);
        assert!(!started(&rig));
        rig.world
            .resource_mut::<Seats>()
            .set_host_view(view(true, false));
        rig.put(0, Some(body(-260.0, 1.0, false, None)), Some(0));
        let t = secs_to_start(&mut rig, 5.0).expect("the round starts");
        assert!(
            t > GRACE_SECS - 0.2,
            "the count-in ran again in full ({t:.1} s)"
        );
    }

    #[test]
    fn on_a_per_player_step_only_the_games_marks_are_ready() {
        let mut rig = Rig::new(2);
        {
            let mut s = rig.world.resource_mut::<Seats>();
            s.set_ready_check(true);
            s.set_ready_mode(READY_MARKED);
        }
        rig.put(0, Some(body(-260.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(4.0);
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        // A raised hand (reaching for a card) doesn't count...
        assert!(!started(&rig) && rig.seats().check.is_some_and(|c| !c.ready[0]));
        // ... holding their own card does (the game marks them).
        rig.world.resource_mut::<Seats>().mark_ready(0, true);
        let t = secs_to_start(&mut rig, 5.0).expect("the round starts");
        assert!(t <= GRACE_SECS + 0.2);
    }

    #[test]
    fn the_start_waits_only_so_long_and_can_be_cut_short() {
        // Someone standing on a free spot who never joins: at most
        // PENDING_WAIT, then the count-in.
        let mut rig = one_ready();
        rig.put(1, Some(body(-192.0, 1.0, false, None)), Some(2));
        rig.run(PENDING_WAIT - 1.0);
        assert!(!started(&rig));
        rig.run(1.0 + GRACE_SECS + 0.5);
        assert!(started(&rig));
        // A seated player holds a hand up a while: start without them.
        let mut rig = one_ready();
        rig.put(1, Some(body(-192.0, 1.0, false, None)), Some(2));
        rig.run(1.0);
        rig.put(0, Some(body(-576.0, 1.0, false, Some(0.0))), Some(0));
        rig.run(READY_SECS + SKIP_SECS + 0.2);
        rig.put(0, Some(body(-576.0, 1.0, false, None)), Some(0));
        rig.run(GRACE_SECS + 0.2);
        assert!(started(&rig));
        // Someone on the sofa behind never holds it up.
        let mut rig = one_ready();
        rig.put(1, Some(body(-192.0, 0.7, true, Some(0.0))), Some(2));
        rig.run(3.5);
        assert!(started(&rig));
    }

    // ---- the smallest player joining (2026-11-11) ---------------------------
    //
    // The smallest players struggled to join with a hand clearly raised:
    // they weren't recognised consistently. As the phone has it:
    // grown-ups at the spots have a torso of about 185 (the simulator's
    // scale 0.75; seat logs 158-197), a small child beside them 40% of
    // that, their joints scoring 0.3-0.55 and flickering.

    /// Grown-ups at the spots, as the phone sees them...
    const GROWN: f32 = 0.75;
    /// ... and a small child beside them.
    const CHILD: f32 = 0.3;

    /// How someone holds their right arm (the left hangs down).
    #[derive(Clone, Copy, Debug)]
    enum Arm {
        Down,
        /// Raised with the elbow bent, the hand by the head (a small
        /// child's usual hand up: short arms, a big head).
        Bent,
        /// Raised straight up.
        Straight,
        /// Scratching the top of the head, the elbow out.
        Scratch,
        /// A hand on the side of the head, the elbow out.
        HeadSide,
        /// On the phone: the hand at the ear, the elbow down.
        Ear,
    }

    /// Someone at `x`, `scale` their size, standing on the floor of
    /// someone of size `floor` (the simulator puts smaller people further
    /// back: a small child beside a grown-up stands where they do), with a
    /// child's big head if `child`, their right arm `arm`.
    fn person(
        x: f32,
        scale: f32,
        floor: f32,
        sitting: bool,
        child: bool,
        arm: Arm,
    ) -> [Vec2; crate::pose::LANDMARK_COUNT] {
        let mut j = body_frame(x, scale, sitting);
        let t = 250.0 * scale;
        for p in j.iter_mut() {
            p.y += (scale - floor) * 500.0;
        }
        if child {
            for i in [lm::NOSE, 2, 5, 7, 8] {
                j[i].y += 0.12 * t;
            }
        }
        let (ls, rs, nose) = (j[lm::LEFT_SHOULDER], j[lm::RIGHT_SHOULDER], j[lm::NOSE]);
        j[lm::LEFT_ELBOW] = ls + Vec2::new(-0.05, -0.5) * t;
        j[lm::LEFT_WRIST] = ls + Vec2::new(-0.08, -1.0) * t;
        let (elbow, wrist) = match arm {
            Arm::Down => (
                rs + Vec2::new(0.05, -0.5) * t,
                rs + Vec2::new(0.08, -1.0) * t,
            ),
            Arm::Bent => (
                rs + Vec2::new(0.2, 0.05) * t,
                rs + Vec2::new(0.05, 0.55) * t,
            ),
            Arm::Straight => (
                rs + Vec2::new(0.05, 0.55) * t,
                rs + Vec2::new(0.05, 1.05) * t,
            ),
            Arm::Scratch => (
                rs + Vec2::new(0.3, 0.2) * t,
                nose + Vec2::new(0.05, 0.3) * t,
            ),
            Arm::HeadSide => (rs + Vec2::new(0.3, 0.2) * t, nose + Vec2::new(0.2, 0.2) * t),
            Arm::Ear => (
                rs + Vec2::new(0.05, -0.45) * t,
                nose + Vec2::new(0.2, 0.0) * t,
            ),
        };
        j[lm::RIGHT_ELBOW] = elbow;
        j[lm::RIGHT_WRIST] = wrist;
        j
    }

    /// A small, repeatable random sequence (0..1).
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// One frame of `joints` as the phone has a small child: every joint
    /// scoring 0.3-0.55 (under VISIBLE about four frames in five), the
    /// wrists, knees and ankles lost now and then (12% of frames), a
    /// shoulder or hip now and then (5%), all jittering by up to 0.05 torso.
    fn flicker(
        joints: [Vec2; crate::pose::LANDMARK_COUNT],
        torso: f32,
        noise: &mut Noise,
    ) -> TrackedPlayer {
        let mut j = joints;
        let mut scores = [0.0; crate::pose::LANDMARK_COUNT];
        for i in 0..crate::pose::LANDMARK_COUNT {
            j[i] += Vec2::new(noise.next() - 0.5, noise.next() - 0.5) * 0.1 * torso;
            let lose = match i {
                lm::LEFT_WRIST
                | lm::RIGHT_WRIST
                | lm::LEFT_KNEE
                | lm::RIGHT_KNEE
                | lm::LEFT_ANKLE
                | lm::RIGHT_ANKLE => 0.12,
                lm::LEFT_SHOULDER | lm::RIGHT_SHOULDER | lm::LEFT_HIP | lm::RIGHT_HIP => 0.05,
                _ => 0.0,
            };
            scores[i] = if noise.next() < lose {
                0.1
            } else {
                0.3 + 0.25 * noise.next()
            };
        }
        TrackedPlayer::scored(j, scores)
    }

    /// A grown-up (slot 0) seated in seat 1, their hand down again.
    fn grown_up_seated() -> Rig {
        let mut rig = Rig::new(4);
        rig.put(0, Some(body(-576.0, GROWN, false, Some(0.0))), Some(0));
        rig.run(1.8);
        assert_eq!(rig.seats().tracked_of(0), Some(0));
        rig.put(0, Some(body(-576.0, GROWN, false, None)), Some(0));
        rig
    }

    /// Frames (at 30 a second, up to `secs`) until slot 1 holds a seat,
    /// each made by `frame`.
    fn frames_to_join(
        rig: &mut Rig,
        secs: f32,
        mut frame: impl FnMut(usize) -> TrackedPlayer,
    ) -> Option<usize> {
        for k in 0..(secs * 30.0) as usize {
            rig.put(1, Some(frame(k)), Some(2));
            rig.run(1.0 / 30.0);
            if rig.seats().seat_of(1).is_some() {
                return Some(k + 1);
            }
        }
        None
    }

    #[test]
    fn a_small_child_beside_a_grown_up_joins_however_their_joints_flicker() {
        let torso = 250.0 * CHILD;
        for arm in [Arm::Bent, Arm::Straight] {
            for seed in 0..8 {
                let mut rig = grown_up_seated();
                let mut noise = Noise(seed);
                let pose = person(-192.0, CHILD, GROWN, false, true, arm);
                let frames = frames_to_join(&mut rig, 4.0, |_| flicker(pose, torso, &mut noise));
                // CLAIM_SECS (1.6 s), and a little for the tracker's frames
                // without them.
                assert!(
                    frames.is_some_and(|f| f <= 75),
                    "{arm:?} seed {seed}: {frames:?}"
                );
                assert_eq!(rig.seats().tracked_of(1), Some(1), "{arm:?} seed {seed}");
            }
        }
        // Alone too (nobody seated to compare with), and clearly seen.
        for arm in [Arm::Bent, Arm::Straight] {
            let mut rig = Rig::new(4);
            let pose = TrackedPlayer::posed(person(-192.0, CHILD, GROWN, false, true, arm));
            let frames = frames_to_join(&mut rig, 3.0, |_| pose.clone());
            assert!(frames.is_some_and(|f| f <= 50), "{arm:?}: {frames:?}");
        }
    }

    #[test]
    fn a_small_childs_raised_hand_and_standing_hold_through_flicker() {
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let torso = 250.0 * CHILD;
        let mut noise = Noise(7);
        let (mut up, mut standing) = (0, 0);
        let mut posture = crate::pose::posture::Posture::default();
        let frames = 300;
        for k in 0..frames {
            let p = flicker(
                person(-192.0, CHILD, GROWN, false, true, Arm::Bent),
                torso,
                &mut noise,
            );
            up += hand_up(&p) as usize;
            posture.step(Some(&p), -540.0, 1.0 / 30.0);
            if k >= 15 {
                standing += (posture.standing
                    && !posture.sitting
                    && standing_to_play(&p, &[250.0 * GROWN], &field))
                    as usize;
            }
        }
        // The hand reads as up whenever the wrist is there at all (lost on
        // about one frame in eight); standing, nearly always.
        assert!(up as f32 >= 0.8 * frames as f32, "hand up {up} of {frames}");
        assert!(
            standing as f32 >= 0.9 * (frames - 15) as f32,
            "standing {standing} of {}",
            frames - 15
        );
    }

    #[test]
    fn small_and_near_or_small_and_far_back() {
        let field = PlayField {
            size: Vec2::new(1920.0, 1080.0),
        };
        let grown = [250.0 * GROWN];
        // A small child at the spots (40% of the grown-up's size, a torso
        // of 75, under MIN_TORSO): their feet are on the playing floor.
        let near = TrackedPlayer::posed(person(-192.0, CHILD, GROWN, false, true, Arm::Down));
        assert!(standing_to_play(&near, &grown, &field));
        assert!(standing_to_play(&near, &[], &field));
        // The same size in the picture, standing far back (feet high in
        // it): not at playing distance.
        let far = TrackedPlayer::posed(person(-192.0, CHILD, CHILD, false, false, Arm::Down));
        assert!(!standing_to_play(&far, &grown, &field));
        assert!(!standing_to_play(&far, &[], &field));
        // Tinier still (a fifth of the grown-up's size): not even at the spots.
        let tiny = TrackedPlayer::posed(person(-192.0, 0.2, GROWN, false, true, Arm::Down));
        assert!(!standing_to_play(&tiny, &grown, &field));
    }

    #[test]
    fn a_hand_on_the_head_or_at_the_ear_is_not_raised() {
        for (scale, child) in [(GROWN, false), (1.0, false), (CHILD, true)] {
            let up = |arm: Arm| {
                hand_up(&TrackedPlayer::posed(person(
                    0.0, scale, GROWN, false, child, arm,
                )))
            };
            assert!(up(Arm::Bent) && up(Arm::Straight), "{scale}");
            assert!(
                !up(Arm::Down) && !up(Arm::Scratch) && !up(Arm::HeadSide) && !up(Arm::Ear),
                "{scale}"
            );
        }
        // Nor through flicker: a grown-up scratching their head, frame by frame.
        let mut noise = Noise(3);
        let torso = 250.0 * GROWN;
        let raised = (0..300)
            .filter(|_| {
                hand_up(&flicker(
                    person(0.0, GROWN, GROWN, false, false, Arm::Scratch),
                    torso,
                    &mut noise,
                ))
            })
            .count();
        assert!(raised < 30, "{raised} of 300");
        // Both hands on the head (the pause gesture) isn't a hand up either.
        let mut j = person(0.0, GROWN, GROWN, false, false, Arm::Scratch);
        let (ls, nose) = (j[lm::LEFT_SHOULDER], j[lm::NOSE]);
        j[lm::LEFT_ELBOW] = ls + Vec2::new(-0.3, 0.2) * torso;
        j[lm::LEFT_WRIST] = nose + Vec2::new(-0.05, 0.3) * torso;
        assert!(!hand_up(&TrackedPlayer::posed(j)));
    }

    #[test]
    fn grown_ups_scratching_their_heads_or_on_the_sofa_never_join() {
        // Standing on a free spot scratching their head (clearly seen, and
        // flickering), or on the phone: never a seat, however long.
        for arm in [Arm::Scratch, Arm::HeadSide, Arm::Ear] {
            let mut rig = grown_up_seated();
            let clean = TrackedPlayer::posed(person(-192.0, GROWN, GROWN, false, false, arm));
            assert_eq!(
                frames_to_join(&mut rig, 6.0, |_| clean.clone()),
                None,
                "{arm:?}"
            );
            let mut rig = grown_up_seated();
            let mut noise = Noise(11);
            let pose = person(-192.0, GROWN, GROWN, false, false, arm);
            assert_eq!(
                frames_to_join(&mut rig, 6.0, |_| flicker(pose, 250.0 * GROWN, &mut noise)),
                None,
                "{arm:?} flickering"
            );
        }
        // On the sofa behind the spots, a hand raised straight up, faintly
        // seen and flickering: never a seat, never holding the start.
        for scale in [0.6, GROWN] {
            let mut rig = grown_up_seated();
            rig.world.resource_mut::<Seats>().set_ready_check(true);
            let mut noise = Noise(5);
            let pose = person(-192.0, scale, scale, true, false, Arm::Straight);
            assert_eq!(
                frames_to_join(&mut rig, 6.0, |_| flicker(pose, 250.0 * scale, &mut noise)),
                None,
                "sofa {scale}"
            );
            assert!(!rig.seats().pending[1]);
        }
        // A small child sitting on the floor at the spots, hand up: no.
        let mut rig = grown_up_seated();
        let pose = TrackedPlayer::posed(person(-192.0, CHILD, GROWN, true, true, Arm::Straight));
        assert_eq!(
            frames_to_join(&mut rig, 6.0, |_| pose.clone()),
            None,
            "child sitting"
        );
    }

    // ---- a join as it really happens (2026-11-22) ----------------------------
    //
    // Joining was hard for small children and reset repeatedly even for
    // grown-ups: the ring filled and then reset at the last moment. The
    // tests above hold one pose still, with
    // each frame's jitter and dropouts independent. A real hand goes up
    // (passing the "raised" line on its way), settles, then sags as the arm
    // tires; the body sways; and the camera loses a joint for a run of
    // frames (a wrist against the ceiling light, a child's ankles on the rug),
    // not a frame here and there.

    /// How someone holds their hand up, as it really goes.
    #[derive(Clone, Copy)]
    struct RealJoin {
        child: bool,
        arm: Arm,
        /// How far the hand sags over the hold (torso lengths at 2 s).
        sag: f32,
        seed: u64,
    }

    /// A join's frames: frame `k` of someone at `x` (a grown-up, or a small
    /// child beside grown-ups), their hand going up from frame 0.
    struct RealFrames {
        j: RealJoin,
        x: f32,
        noise: Noise,
        /// Per joint: frames left of a dropout run.
        lost: [u32; crate::pose::LANDMARK_COUNT],
    }

    impl RealFrames {
        fn new(j: RealJoin, x: f32) -> Self {
            Self {
                j,
                x,
                noise: Noise(j.seed),
                lost: [0; crate::pose::LANDMARK_COUNT],
            }
        }

        fn frame(&mut self, k: usize) -> TrackedPlayer {
            let (scale, floor) = if self.j.child {
                (CHILD, GROWN)
            } else {
                (GROWN, GROWN)
            };
            let t = 250.0 * scale;
            let n = &mut self.noise;
            // Swaying a little where they stand.
            let sway = (k as f32 / 30.0 * 3.0).sin() * 0.06 * t;
            let down = person(self.x + sway, scale, floor, false, self.j.child, Arm::Down);
            let up = person(self.x + sway, scale, floor, false, self.j.child, self.j.arm);
            // The hand rises over 8 frames (a quarter of a second), then sags.
            let rise = (k as f32 / 8.0).min(1.0);
            let sag = (k as f32 / 60.0).min(1.5) * self.j.sag * t;
            let mut joints = down;
            for i in [lm::RIGHT_ELBOW, lm::RIGHT_WRIST] {
                joints[i] = down[i].lerp(up[i], rise);
            }
            joints[lm::RIGHT_WRIST].y -= sag;
            joints[lm::RIGHT_ELBOW].y -= 0.5 * sag;
            let mut scores = [0.0; crate::pose::LANDMARK_COUNT];
            let jitter = if self.j.child { 0.05 } else { 0.03 };
            for i in 0..crate::pose::LANDMARK_COUNT {
                joints[i] += Vec2::new(n.next() - 0.5, n.next() - 0.5) * 2.0 * jitter * t;
                // Runs of lost frames: wrists, knees and ankles (a child's
                // more often), a shoulder or hip now and then.
                let (start, len) = match i {
                    lm::LEFT_ANKLE | lm::RIGHT_ANKLE | lm::LEFT_KNEE | lm::RIGHT_KNEE => {
                        (if self.j.child { 0.05 } else { 0.015 }, 12.0)
                    }
                    lm::LEFT_WRIST | lm::RIGHT_WRIST => {
                        (if self.j.child { 0.03 } else { 0.012 }, 9.0)
                    }
                    lm::LEFT_SHOULDER | lm::RIGHT_SHOULDER | lm::LEFT_HIP | lm::RIGHT_HIP => {
                        (0.006, 5.0)
                    }
                    _ => (0.0, 0.0),
                };
                if self.lost[i] == 0 && n.next() < start {
                    self.lost[i] = (len * (0.5 + n.next())) as u32;
                }
                let base = if self.j.child {
                    0.3 + 0.25 * n.next()
                } else {
                    0.55 + 0.4 * n.next()
                };
                scores[i] = if self.lost[i] > 0 { 0.1 } else { base };
                self.lost[i] = self.lost[i].saturating_sub(1);
            }
            TrackedPlayer::scored(joints, scores)
        }
    }

    /// The joins of `cases`, before a round (Open) or mid-round after
    /// dancing about: how many joined within `limit` seconds, and the
    /// slowest (frames).
    fn real_joins(cases: &[RealJoin], round: bool, limit: f32) -> (usize, usize, Vec<String>) {
        let (mut joined, mut slowest, mut failed) = (0, 0, Vec::new());
        let (mut reasons, mut late) = (
            std::collections::BTreeMap::new(),
            std::collections::BTreeMap::new(),
        );
        for &j in cases {
            let mut rig = grown_up_seated();
            if round {
                rig.world.resource_mut::<Seats>().mode = SeatMode::Round;
                let scale = if j.child { CHILD } else { GROWN };
                // (Dancing about on the spot first: clearly playing.)
                for k in 0..60 {
                    let swing = if (k / 6) % 2 == 0 {
                        Arm::Down
                    } else {
                        Arm::Straight
                    };
                    rig.put(
                        1,
                        Some(TrackedPlayer::posed(person(
                            -192.0, scale, GROWN, false, j.child, swing,
                        ))),
                        Some(2),
                    );
                    rig.run(1.0 / 30.0);
                }
            }
            rig.world.resource_mut::<Seats>().resets.clear();
            let mut frames = RealFrames::new(j, -192.0);
            let result = frames_to_join(&mut rig, limit, |k| frames.frame(k));
            for (why, at) in &rig.seats().resets {
                *reasons.entry(*why).or_insert(0) += 1;
                if *at > 1.0 {
                    *late.entry(*why).or_insert(0) += 1;
                }
            }
            match result {
                Some(f) => {
                    joined += 1;
                    slowest = slowest.max(f);
                }
                None => failed.push(format!(
                    "child {} {:?} sag {} seed {}",
                    j.child, j.arm, j.sag, j.seed
                )),
            }
        }
        eprintln!("  resets by reason {reasons:?}; of them past 1 s {late:?}");
        (joined, slowest, failed)
    }

    fn real_cases() -> Vec<RealJoin> {
        let mut v = Vec::new();
        for child in [false, true] {
            for arm in [Arm::Bent, Arm::Straight] {
                // (A bent arm's hand is only a little over the "raised" line
                // to start with: sagging further it's no longer raised.)
                let sags: &[f32] = if matches!(arm, Arm::Bent) {
                    &[0.0, 0.1]
                } else {
                    &[0.0, 0.25, 0.45]
                };
                for &sag in sags {
                    for seed in 0..6 {
                        v.push(RealJoin {
                            child,
                            arm,
                            sag,
                            seed,
                        });
                    }
                }
            }
        }
        v
    }

    #[test]
    fn a_real_hand_up_joins_through_rising_sagging_and_dropouts() {
        let cases = real_cases();
        for round in [false, true] {
            // CLAIM_SECS (1.6 s, 2 s mid-round) and the rise; allow 3.5 s.
            let (joined, slowest, failed) = real_joins(&cases, round, 3.5);
            eprintln!(
                "round {round}: joined {joined}/{} (slowest {slowest} frames); failed: {failed:?}",
                cases.len()
            );
            assert_eq!(joined, cases.len(), "round {round}: {failed:?}");
        }
    }

    #[test]
    fn a_hand_going_up_and_down_never_adds_up_to_a_join() {
        // Half a second up, half a second down, again and again (dancing, a
        // game's moves), before a round and in one: never a seat.
        for round in [false, true] {
            let mut rig = grown_up_seated();
            if round {
                rig.world.resource_mut::<Seats>().mode = SeatMode::Round;
            }
            let up =
                TrackedPlayer::posed(person(-192.0, GROWN, GROWN, false, false, Arm::Straight));
            let down = TrackedPlayer::posed(person(-192.0, GROWN, GROWN, false, false, Arm::Down));
            let joined = frames_to_join(&mut rig, 10.0, |k| {
                if (k / 15) % 2 == 0 {
                    up.clone()
                } else {
                    down.clone()
                }
            });
            assert_eq!(joined, None, "round {round}");
        }
    }

    #[test]
    fn the_start_waits_for_a_small_child_whose_joints_flicker() {
        // One player ready; a small child on Blue's spot, joints
        // flickering, takes a while to get their hand up: the start waits
        // ("Waiting for Blue..."), then they join.
        let mut rig = one_ready();
        let mut noise = Noise(21);
        let torso = 250.0 * CHILD;
        let down = person(-192.0, CHILD, 1.0, false, true, Arm::Down);
        for _ in 0..(5.0 * 30.0) as usize {
            rig.put(1, Some(flicker(down, torso, &mut noise)), Some(2));
            rig.run(1.0 / 30.0);
        }
        assert!(!started(&rig));
        assert_eq!(rig.seats().waiting_for(), Some(1));
        let up = person(-192.0, CHILD, 1.0, false, true, Arm::Bent);
        assert!(frames_to_join(&mut rig, 3.0, |_| flicker(up, torso, &mut noise)).is_some());
    }
}
