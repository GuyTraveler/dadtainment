//! The host: one person at a time works the menus.
//!
//! With several people in front of the camera, any hand pressing anything
//! made choices trigger by accident. Now:
//!
//! - **Taking control.** The one person with a hand raised (about head
//!   height, seats::hand_up) for TAKE_SECS becomes the host. While two or
//!   more hands are up, nobody gets control ("One hand at a time") until
//!   only one is left.
//! - **The host** is marked: a glow behind them and an amber badge over
//!   their head. Only their hand drives the cursor; everyone else's hands
//!   press nothing (gesture.rs's buttons follow the cursor).
//! - **The cursor** follows the host's hand relative to their own
//!   shoulders, like a small touchpad in front of them, so a comfortable
//!   reach covers the whole screen wherever they stand. Holding it still
//!   on a choice fills the ring and chooses it.
//! - **Handing over.** Once the host's hands have been down (below the
//!   chest) for RELEASE_AFTER, or they leave the camera, control is free
//!   and their badge goes; the next lone raised hand takes it. The last
//!   host takes it back at once by raising a hand (no wait). A host who
//!   has chosen nothing for IDLE_RELEASE (a child waving about) keeps it
//!   only until someone else's lone hand goes up: that takes it as if free.
//! - **Taking over.** Anyone in view, seated or not (a grown-up watching),
//!   who holds both arms up in a V over their head, still, for
//!   TAKEOVER_SECS is host at once, whoever had it: a ring with the host's
//!   star fills over them, "Taking control". (Both arms, high and wide: no
//!   single raised arm, never anything salute-like.) The mouse and
//!   keyboard (DeX) always work too, host or not.
//! - **Carried over.** The host is a person, not a place on one screen:
//!   from the home screen into a game's title, into their seat, through a
//!   round and back to the menus, they stay host without choosing again.
//! - **No host while a round plays.** Everyone's hands are busy playing,
//!   so nobody drives a cursor; to pause, a player puts both hands on their
//!   head (leave.rs). Under the pause panel, control works again.
//!
//! Who can be host follows [`Players`]: anyone on the home screen, only a
//! seated player inside a game (seats.rs), or whoever took over. In a game
//! nobody has sat down in yet, anyone in view standing to play may take
//! control by hand (so the room can still choose or leave; someone on the
//! sofa pointing at something doesn't contend).

use bevy::prelude::*;

use crate::art::{ArtMaterial, Shape, mix};
use crate::gesture::{HoldTimer, HoverButton, Seen, reaching_wrists};
use crate::pose::{
    MAX_PLAYERS, PlayField, Players, PoseSystems, Tracked, TrackedPlayer, landmark as lm,
};
use crate::seats::{SeatMode, Seats, hand_up};
use crate::theme::{BRAND_AMBER, GameFont, spawn_label, z};

/// A lone raised hand held this long takes control.
const TAKE_SECS: f32 = 1.0;
/// The host's hands down this long frees control.
const RELEASE_AFTER: f32 = 3.0;
/// The host choosing nothing this long (no choice held on, hands up or
/// not: a child waving) frees control too, and they don't get it back at
/// once: the next lone raised hand takes it.
const IDLE_RELEASE: f32 = 8.0;
/// A choice held this far counts as using the menus (passing over one
/// while waving doesn't).
const IDLE_USE: f32 = 0.25;
/// Both arms up in a V over the head, held this long and still, takes
/// control at once, whoever has it (a grown-up taking over from a child).
const TAKEOVER_SECS: f32 = 2.0;
/// Its ring shows once a hold is this far along.
const TAKEOVER_SHOW: f32 = 0.3;
/// A wrist moving more than this (torso lengths, against the head) from
/// where the hands have been resting starts the hold again (cheering,
/// jumping about)...
const TAKEOVER_STILL: f32 = 0.35;
/// ... against where they've been resting, following them over this long
/// (seconds), so arms settling after going up hold on (as joining's).
const TAKEOVER_FOLLOW: f32 = 1.0;
/// A hand counts as pointing above this, in torso lengths below its
/// shoulder (about the chest); a lowered arm, or a hand on the tummy, rests.
const POINTING_BELOW_SHOULDER: f32 = 0.55;
/// The host's reach that spans the screen, in torso lengths.
const REACH: Vec2 = Vec2::new(1.5, 1.2);
/// Dots around the cursor that fill as a choice is held.
const DOTS: usize = 12;
/// Over the games and the leave panel; under the start-up screen.
const Z_CURSOR: f32 = z::OVERLAY + 8.0;

#[derive(Resource, Default)]
pub struct Host {
    /// The host's player slot.
    pub slot: Option<usize>,
    /// The lone raised hand that will take control, and for how long.
    candidate: Option<(usize, HoldTimer)>,
    /// How long the host's hands have been down.
    down_for: f32,
    /// Several hands up and control is free: nobody gets it until one is left.
    pub contention: bool,
    /// The host's pointing wrist (landmark).
    hand: Option<usize>,
    /// The cursor, in world space (None while the host's hands are down).
    pub cursor: Option<Vec2>,
    /// How long the pointing wrist has been missing.
    cursor_lost: f32,
    /// Control is among everyone tracked (a game with nobody seated), not
    /// the players: `slot` is a [`Tracked`] slot then.
    open_to_all: bool,
    /// The host as a person (their tracked slot), kept from screen to
    /// screen: while a round plays, and when the slots change meaning
    /// (home, a game's title, seats), they stay host. After they let go
    /// (hands down), they're still first to take it back: a raised hand
    /// does it at once.
    person: Option<usize>,
    /// The host let go (hands down): `person` takes it back by hand only.
    released: bool,
    /// The host took over (both arms up) without a seat in the game: `slot`
    /// is a [`Tracked`] slot, as with `open_to_all`.
    outside: bool,
    /// How long the host has chosen nothing (IDLE_RELEASE).
    idle_for: f32,
    /// Per tracked slot: how long they've held the take-over pose, and
    /// where their hands have been resting (following them slowly).
    pub takeover: [f32; MAX_PLAYERS],
    takeover_hold: [HoldTimer; MAX_PLAYERS],
    takeover_start: [Option<[Vec2; 2]>; MAX_PLAYERS],
}

impl Host {
    /// The people who may control now, by the slots `slot` refers to.
    fn people<'a>(
        &self,
        players: &'a Players,
        tracked: &'a Tracked,
    ) -> &'a [Option<TrackedPlayer>; MAX_PLAYERS] {
        if self.open_to_all || self.outside {
            &tracked.slots
        } else {
            &players.slots
        }
    }

    /// Control is free; the last host is kept to take it back.
    fn clear(&mut self, open_to_all: bool, released: bool) {
        *self = Host {
            open_to_all,
            person: self.person,
            released: self.released || released,
            takeover: self.takeover,
            takeover_hold: self.takeover_hold,
            takeover_start: self.takeover_start,
            ..default()
        };
    }

    /// The host's slot is a [`Tracked`] slot.
    fn by_tracked(&self) -> bool {
        self.open_to_all || self.outside
    }
}

/// A slot of the people who may control (as `open_to_all`) to a person
/// (tracked slot), and back.
fn to_person(slot: usize, open_to_all: bool, seats: &Seats) -> Option<usize> {
    if open_to_all || seats.capacity() == 0 {
        Some(slot)
    } else {
        seats.tracked_of(slot)
    }
}

fn to_slot(person: usize, open_to_all: bool, seats: &Seats) -> Option<usize> {
    if open_to_all || seats.capacity() == 0 {
        Some(person)
    } else {
        seats.seat_of(person)
    }
}

/// A player slot to make host on the next frame the menus work (usize::MAX:
/// none): the player who paused with their hands on their head.
static GIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

pub fn give_to(slot: usize) {
    GIVE.store(slot, std::sync::atomic::Ordering::Relaxed);
}

/// Updates the host and the cursor, before the buttons read it.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct HostSystems;

pub struct ControlPlugin;

impl Plugin for ControlPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Host>()
            .init_resource::<crate::marks::KeepOut>()
            .add_systems(Startup, spawn_marks)
            .add_systems(
                Update,
                (update_host, host_view)
                    .chain()
                    .in_set(HostSystems)
                    .after(PoseSystems),
            )
            .add_systems(
                Update,
                crate::marks::gather.in_set(crate::marks::KeepOutSystems),
            )
            .add_systems(
                Update,
                (show_marks, show_takeover)
                    .after(HostSystems)
                    .after(crate::marks::KeepOutSystems),
            );
    }
}

/// Tells the seats' ready check who hosts and what their cursor is doing
/// (seats::HostView): on a Play Card with choices left, the raise that
/// drives the cursor isn't a ready (protocol::READY_CHOOSING). The
/// buttons' hover is last frame's (gesture.rs runs after this).
fn host_view(host: Res<Host>, buttons: Query<&HoverButton>, mut seats: ResMut<Seats>) {
    let hosting = host.slot.is_some();
    let seat = host
        .slot
        .filter(|_| !host.by_tracked() && seats.capacity() > 0);
    let over = host.cursor.is_some() && buttons.iter().any(|b| b.hovered);
    let choosing = host.cursor.is_some() && buttons.iter().any(|b| b.hovered && b.progress > 0.0);
    seats.set_host_view(crate::seats::HostView {
        seat,
        hosting,
        cursor_free: host.cursor.is_some() && !over,
        choosing,
    });
}

#[allow(clippy::too_many_arguments)]
fn update_host(
    time: Res<Time>,
    players: Res<Players>,
    tracked: Res<Tracked>,
    seats: Res<Seats>,
    field: Res<PlayField>,
    buttons: Query<&HoverButton>,
    postures: Res<crate::pose::posture::Postures>,
    mut host: ResMut<Host>,
) {
    let dt = time.delta_secs();
    // While a round plays nobody hosts (pausing is a pose: leave.rs).
    // The host's person left the camera: nobody to carry over.
    if host.person.is_some_and(|p| tracked.slots[p].is_none()) {
        host.person = None;
    }
    // (Under the leave panel or the end-of-game choice, control works.)
    if seats.mode == SeatMode::Round && !crate::leave::modal() {
        if host.slot.is_some() || host.candidate.is_some() || host.contention || host.outside {
            let open = host.open_to_all;
            host.clear(open, false);
        }
        host.takeover = [0.0; MAX_PLAYERS];
        host.takeover_hold = default();
        host.takeover_start = [None; MAX_PLAYERS];
        return;
    }
    // In a game nobody has sat down in, anyone may control.
    let open_to_all = seats.capacity() > 0 && players.count() == 0;
    // The slots changed meaning (home, a game's title, seats): the same
    // person stays host, under their new slot.
    let by_tracked = open_to_all || host.outside;
    if open_to_all != host.open_to_all
        || host.slot.and_then(|s| to_person(s, by_tracked, &seats))
            != host.person.filter(|_| host.slot.is_some())
    {
        host.clear(open_to_all, false);
    }
    // The player who just paused (hands on head) chooses on the panel at
    // once, without raising a hand first.
    let give = GIVE.swap(usize::MAX, std::sync::atomic::Ordering::Relaxed);
    if give < MAX_PLAYERS && !open_to_all && players.slots[give].is_some() {
        info!("control: player {} paused: theirs to choose", give + 1);
        *host = Host {
            slot: Some(give),
            open_to_all,
            person: to_person(give, open_to_all, &seats),
            ..default()
        };
    }

    // Taking over: anyone in view (seated or not: a grown-up watching)
    // with both arms up in a V, held still for TAKEOVER_SECS, is host at
    // once, whoever had it (a grown-up must be able to override the host
    // and take control). The host themself needn't.
    let hosting = host
        .slot
        .and_then(|s| to_person(s, host.by_tracked(), &seats));
    let mut took: Option<(usize, f32)> = None;
    for s in 0..MAX_PLAYERS {
        // (Never anyone sitting, or whose legs are hidden: someone on the
        // sofa stretching their arms up takes nothing.)
        // (Held still against where the hands have been resting, which
        // follows them slowly; through the camera losing a wrist or the
        // nose a moment: gesture::HoldTimer.)
        let person = tracked.slots[s]
            .as_ref()
            .filter(|_| Some(s) != hosting && postures.0[s].standing);
        let seen = match (person.and_then(arms_up), host.takeover_start[s]) {
            (Some(h), Some(start))
                if start[0].distance(h[0]) <= TAKEOVER_STILL
                    && start[1].distance(h[1]) <= TAKEOVER_STILL =>
            {
                let k = (dt / TAKEOVER_FOLLOW).min(1.0);
                host.takeover_start[s] = Some([start[0].lerp(h[0], k), start[1].lerp(h[1], k)]);
                Some(Seen::Held)
            }
            (Some(h), _) => {
                host.takeover_hold[s] = HoldTimer::default();
                host.takeover_start[s] = Some(h);
                Some(Seen::Held)
            }
            (None, _) => person.map(|p| {
                if arms_up_unclear(p) {
                    Seen::Unclear
                } else {
                    Seen::Broken
                }
            }),
        };
        match seen {
            Some(seen) => {
                host.takeover_hold[s].step(seen, dt);
            }
            None => host.takeover_hold[s] = HoldTimer::default(),
        }
        if host.takeover_hold[s].held == 0.0 {
            host.takeover_start[s] = None;
        }
        host.takeover[s] = host.takeover_hold[s].held;
        if host.takeover_hold[s].done(TAKEOVER_SECS) && took.is_none_or(|t| host.takeover[s] > t.1)
        {
            took = Some((s, host.takeover[s]));
        }
    }
    if let Some((s, _)) = took {
        // By their seat when they have one in play; else as themselves.
        let seat = (seats.capacity() > 0 && !open_to_all)
            .then(|| seats.seat_of(s))
            .flatten();
        let (slot, outside) = match seat {
            Some(seat) => (seat, false),
            None => (s, seats.capacity() > 0 && !open_to_all),
        };
        info!(
            "control: tracked slot {s} took over (both arms up){}",
            if outside { ", not seated" } else { "" }
        );
        *host = Host {
            slot: Some(slot),
            open_to_all,
            outside,
            person: Some(s),
            ..default()
        };
    }

    let people = host.people(&players, &tracked);
    let carried = host
        .person
        .and_then(|p| to_slot(p, host.by_tracked(), &seats))
        .filter(|&s| people[s].is_some());
    if host.slot.is_none() && !host.released {
        if let Some(s) = carried {
            host.slot = Some(s);
            host.down_for = 0.0;
        }
    }
    // The host left the camera (or, in a game, their seat).
    if host.slot.is_some_and(|s| people[s].is_none()) {
        host.clear(open_to_all, false);
    }
    let host_player = host.slot.and_then(|s| people[s].as_ref());
    let active = host_player.is_some_and(|p| pointing_wrists(p).next().is_some());
    host.down_for = if active { 0.0 } else { host.down_for + dt };
    // Hands down long enough: control is free again (and the badge goes).
    if host.slot.is_some() && host.down_for >= RELEASE_AFTER {
        host.clear(open_to_all, true);
    }

    // The last host raises a hand: theirs again at once.
    if host.slot.is_none() && host.released {
        if let Some(s) = carried.filter(|&s| people[s].as_ref().is_some_and(hand_up)) {
            *host = Host {
                slot: Some(s),
                open_to_all,
                person: host.person,
                ..default()
            };
        }
    }
    // A host choosing nothing (a child waving, or just watching) keeps
    // control only while nobody else asks for it: after IDLE_RELEASE, the
    // next lone raised hand takes it as if it were free.
    let using = buttons.iter().any(|b| b.hovered && b.progress >= IDLE_USE);
    host.idle_for = if host.slot.is_some() && !using {
        host.idle_for + dt
    } else {
        0.0
    };
    // Taking control: it's free (or its host idle), and exactly one other
    // hand is up (among those who may control: the seated players in a game).
    // (In a game nobody has sat down in, those standing to play: someone
    // on the sofa raising a hand to point at something doesn't contend.)
    let choosers = if open_to_all {
        &tracked.slots
    } else {
        &players.slots
    };
    let may = |i: usize, p: &TrackedPlayer| {
        hand_up(p)
            && (!open_to_all
                || (postures.0[i].standing && crate::seats::standing_to_play(p, &[], &field)))
    };
    let hosting = host
        .slot
        .and_then(|s| to_person(s, host.by_tracked(), &seats));
    let raised: Vec<usize> = (0..MAX_PLAYERS)
        .filter(|&i| {
            choosers[i].as_ref().is_some_and(|p| may(i, p))
                && (hosting.is_none() || to_person(i, open_to_all, &seats) != hosting)
        })
        .collect();
    let free = host.slot.is_none() || host.idle_for >= IDLE_RELEASE;
    host.contention = host.slot.is_none() && raised.len() >= 2;
    // (A lone hand held up through the camera losing it a moment; another
    // hand going up too, or theirs seen down, drains it: gesture::HoldTimer.)
    host.candidate = match (free, raised.as_slice()) {
        (false, _) => None,
        (true, &[one]) => {
            let mut t = host
                .candidate
                .filter(|c| c.0 == one)
                .map_or_else(HoldTimer::default, |c| c.1);
            t.step(Seen::Held, dt);
            Some((one, t))
        }
        (true, others) => host.candidate.and_then(|(one, mut t)| {
            let seen = match choosers[one].as_ref() {
                Some(p) if others.is_empty() && !crate::seats::hand_down(p) => Seen::Unclear,
                _ => Seen::Broken,
            };
            (t.step(seen, dt) > 0.0).then_some((one, t))
        }),
    };
    if let Some((one, held)) = host.candidate {
        if held.done(TAKE_SECS) {
            if host.slot.is_some() {
                info!(
                    "control: passed on (the host chose nothing for {IDLE_RELEASE} s and another hand was up)"
                );
            }
            *host = Host {
                slot: Some(one),
                open_to_all,
                person: to_person(one, open_to_all, &seats),
                ..default()
            };
        }
    }
    let people = host.people(&players, &tracked);

    // The cursor: the host's pointing hand, relative to its own shoulder.
    let Some(p) = host.slot.and_then(|s| people[s].as_ref()) else {
        host.cursor = None;
        return;
    };
    let hands: Vec<(usize, Vec2)> = pointing_wrists(p).collect();
    let hand = hands
        .iter()
        .find(|h| Some(h.0) == host.hand)
        .or_else(|| hands.iter().max_by(|a, b| a.1.y.total_cmp(&b.1.y)))
        .copied();
    let Some((wrist, w)) = hand else {
        // The pointing wrist lost a moment (against the light; not seen
        // lowered): the cursor stays where it was, so a button being held
        // doesn't drain (as gesture::HOLD_GRACE).
        host.cursor_lost += dt;
        let lost = host.hand.is_some_and(|h| p.faint(h).is_none());
        if !lost || host.cursor_lost > crate::gesture::HOLD_GRACE {
            host.cursor = None;
            host.hand = None;
        }
        return;
    };
    host.cursor_lost = 0.0;
    let shoulder = p.joint(if wrist == lm::LEFT_WRIST {
        lm::LEFT_SHOULDER
    } else {
        lm::RIGHT_SHOULDER
    });
    let Some(shoulder) = shoulder else {
        return;
    };
    let target = cursor_target(shoulder, p.torso_length(), w, field.size);
    let fresh = host.hand != Some(wrist) || host.cursor.is_none();
    host.hand = Some(wrist);
    host.cursor = Some(match host.cursor {
        Some(c) if !fresh => c.lerp(target, 1.0 - (-dt * 16.0).exp()),
        _ => target,
    });
}

/// Where the cursor goes for a hand: against its own shoulder (a little
/// over it), the reach REACH torso lengths spanning the screen, held at
/// the screen's edges.
pub(crate) fn cursor_target(shoulder: Vec2, torso: f32, wrist: Vec2, field: Vec2) -> Vec2 {
    let centre = shoulder + Vec2::new(0.0, 0.25 * torso);
    let n = ((wrist - centre) / (REACH * torso)).clamp(Vec2::splat(-0.5), Vec2::splat(0.5));
    n * field
}

/// The host's wrists that are up at about chest height or higher (a hand
/// resting at the side or on the tummy points at nothing).
fn pointing_wrists(p: &TrackedPlayer) -> impl Iterator<Item = (usize, Vec2)> + '_ {
    let torso = p.torso_length();
    reaching_wrists(p).filter(move |&(wrist, w)| {
        let shoulder = p.joint(if wrist == lm::LEFT_WRIST {
            lm::LEFT_SHOULDER
        } else {
            lm::RIGHT_SHOULDER
        });
        shoulder.is_some_and(|s| w.y > s.y - POINTING_BELOW_SHOULDER * torso)
    })
}

/// The take-over pose: both arms raised high in a V, and where the wrists
/// are (against the nose, in torso lengths; left, right). Each wrist well
/// above the head (nearly half a torso over the nose: the crown is about a
/// third), each elbow well above its shoulder (arms up, not out), and the
/// hands wider apart than the shoulders, one each side of the head: never
/// one arm alone, nor both hands together over the head (holding
/// something up there).
pub(crate) fn arms_up(p: &TrackedPlayer) -> Option<[Vec2; 2]> {
    let torso = p.torso_length();
    // (Joints the camera has faintly count, as for the other gestures: arms
    // up, a wrist against the ceiling light often scores low. The nose, if
    // the arms hide it, a little under the ears' middle.)
    let nose = p.faint(lm::NOSE).or_else(|| {
        p.faint(7)
            .zip(p.faint(8))
            .map(|(a, b)| (a + b) * 0.5 - Vec2::new(0.0, 0.05 * torso))
    })?;
    let (ls, rs) = (p.faint(lm::LEFT_SHOULDER)?, p.faint(lm::RIGHT_SHOULDER)?);
    let arm = |wrist: usize, elbow: usize, shoulder: Vec2| -> Option<Vec2> {
        let (w, e) = (p.faint(wrist)?, p.faint(elbow)?);
        (w.y > nose.y + 0.45 * torso && e.y > shoulder.y + 0.3 * torso)
            .then_some((w - nose) / torso)
    };
    let l = arm(lm::LEFT_WRIST, lm::LEFT_ELBOW, ls)?;
    let r = arm(lm::RIGHT_WRIST, lm::RIGHT_ELBOW, rs)?;
    let wide = (l.x - r.x).abs() * torso > ls.distance(rs);
    (l.x * r.x < 0.0 && wide).then_some([l, r])
}

/// The camera can't say whether both arms are up: a wrist, an elbow or a
/// shoulder it doesn't have at all, or the head (neither the nose nor both
/// ears).
fn arms_up_unclear(p: &TrackedPlayer) -> bool {
    let has = |i: usize| p.faint(i).is_some();
    !(has(lm::NOSE) || (has(7) && has(8)))
        || [
            lm::LEFT_WRIST,
            lm::RIGHT_WRIST,
            lm::LEFT_ELBOW,
            lm::RIGHT_ELBOW,
            lm::LEFT_SHOULDER,
            lm::RIGHT_SHOULDER,
        ]
        .iter()
        .any(|&i| !has(i))
}

#[derive(Component)]
struct Cursor;

#[derive(Component)]
struct CursorDot(usize);

/// The glow behind the host and the badge over their head.
#[derive(Component)]
struct HostGlow;

#[derive(Component)]
struct HostBadge;

/// The badge with its "IN CONTROL" tag, around the hexagon's centre: the
/// hexagon (radius 34) and the tag under it (150 x 34 at y -58).
const BADGE: crate::marks::Foot = crate::marks::Foot {
    min: Vec2::new(-75.0, -75.0),
    max: Vec2::new(75.0, 34.0),
};
/// Beside the head: this far from it sideways (plus the body's width).
const BADGE_ASIDE: f32 = 120.0;

#[derive(Component)]
struct Contention;

/// A ring on a raised hand while hands contend.
#[derive(Component)]
struct RaisedRing(usize);

fn spawn_marks(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<ArtMaterial>,
    font: Res<GameFont>,
) {
    let mat = || MeshMaterial2d(material.0.clone());
    // The cursor: a bright ring with an amber centre, and dots that fill.
    let mut ring = Shape::new();
    ring.glow(
        Vec2::ZERO,
        Vec2::splat(54.0),
        BRAND_AMBER.with_alpha(0.35),
        BRAND_AMBER.with_alpha(0.0),
    );
    ring.circle(Vec2::ZERO, 26.0, Color::WHITE);
    ring.circle(Vec2::ZERO, 20.0, Color::srgba(0.1, 0.1, 0.12, 0.9));
    ring.circle(Vec2::ZERO, 9.0, BRAND_AMBER);
    let mut dot = Shape::new();
    dot.circle(Vec2::ZERO, 5.5, mix(BRAND_AMBER, Color::WHITE, 0.3));
    let dot = meshes.add(dot.mesh());
    commands
        .spawn((
            Cursor,
            Mesh2d(meshes.add(ring.mesh())),
            mat(),
            Transform::from_xyz(0.0, 0.0, Z_CURSOR),
            Visibility::Hidden,
        ))
        .with_children(|c| {
            for i in 0..DOTS {
                let a =
                    std::f32::consts::FRAC_PI_2 - i as f32 * std::f32::consts::TAU / DOTS as f32;
                c.spawn((
                    CursorDot(i),
                    Mesh2d(dot.clone()),
                    mat(),
                    Transform::from_translation((Vec2::from_angle(a) * 38.0).extend(0.1)),
                    Visibility::Hidden,
                ));
            }
        });

    // The host's glow (behind their figure) and badge (a hexagon with a star).
    let mut glow = Shape::new();
    glow.glow(
        Vec2::ZERO,
        Vec2::new(1.0, 1.0),
        BRAND_AMBER.with_alpha(0.38),
        BRAND_AMBER.with_alpha(0.0),
    );
    commands.spawn((
        HostGlow,
        Mesh2d(meshes.add(glow.mesh())),
        mat(),
        Transform::from_xyz(0.0, 0.0, z::AVATAR - 0.5),
        Visibility::Hidden,
    ));
    let mut badge = Shape::new();
    let hex: Vec<Vec2> = (0..6)
        .map(|k| {
            Vec2::from_angle(std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::TAU / 6.0)
                * 34.0
        })
        .collect();
    badge.glow(
        Vec2::ZERO,
        Vec2::splat(64.0),
        BRAND_AMBER.with_alpha(0.4),
        BRAND_AMBER.with_alpha(0.0),
    );
    badge.outline(&hex, 4.0, Color::WHITE);
    badge.poly(&hex, BRAND_AMBER);
    crate::art::star(&mut badge, Vec2::ZERO, 18.0, Color::WHITE);
    commands
        .spawn((
            HostBadge,
            Mesh2d(meshes.add(badge.mesh())),
            mat(),
            Transform::from_xyz(0.0, 0.0, z::HUD + 3.0),
            Visibility::Hidden,
        ))
        .with_children(|b| {
            let mut tag = Shape::new();
            tag.rounded_rect(
                Vec2::new(0.0, -58.0),
                Vec2::new(150.0, 34.0),
                17.0,
                Color::srgba(0.1, 0.1, 0.12, 0.85),
                Color::srgba(0.1, 0.1, 0.12, 0.85),
            );
            b.spawn((
                Mesh2d(meshes.add(tag.mesh())),
                mat(),
                Transform::from_xyz(0.0, 0.0, -0.1),
            ));
        });
    let tag = spawn_label(
        &mut commands,
        &font,
        "IN CONTROL",
        22.0,
        Color::WHITE,
        2.5,
        Vec3::ZERO,
    );
    commands.entity(tag).insert((HostBadge, Visibility::Hidden));

    // Several hands up: a ring on each, and a line saying so.
    let mut raised = Shape::new();
    let (outer, inner) = (
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(48.0), 40),
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(40.0), 40),
    );
    for i in 0..outer.len() {
        let j = (i + 1) % outer.len();
        raised.quad(
            [outer[i], outer[j], inner[j], inner[i]],
            [Color::srgba(1.0, 1.0, 1.0, 0.9); 4],
        );
    }
    let raised = meshes.add(raised.mesh());
    for i in 0..crate::pose::MAX_PLAYERS {
        commands.spawn((
            RaisedRing(i),
            Mesh2d(raised.clone()),
            mat(),
            Transform::from_xyz(0.0, 0.0, z::HUD + 3.0),
            Visibility::Hidden,
        ));
    }
    let line = spawn_label(
        &mut commands,
        &font,
        "One hand at a time",
        48.0,
        Color::WHITE,
        5.0,
        Vec3::new(0.0, 300.0, z::HUD + 4.0),
    );
    commands
        .entity(line)
        .insert((Contention, Visibility::Hidden));

    // Taking over: a ring with the host's star over the head, filling,
    // and "Taking control" over it.
    let mut ring = Shape::new();
    let (outer, inner) = (
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(50.0), 40),
        crate::art::ellipse_points(Vec2::ZERO, Vec2::splat(41.0), 40),
    );
    ring.glow(
        Vec2::ZERO,
        Vec2::splat(80.0),
        BRAND_AMBER.with_alpha(0.35),
        BRAND_AMBER.with_alpha(0.0),
    );
    for i in 0..outer.len() {
        let j = (i + 1) % outer.len();
        ring.quad([outer[i], outer[j], inner[j], inner[i]], [Color::WHITE; 4]);
    }
    crate::art::star(&mut ring, Vec2::ZERO, 22.0, Color::WHITE);
    let ring = meshes.add(ring.mesh());
    let mut fill = Shape::new();
    fill.circle(Vec2::ZERO, 41.0, BRAND_AMBER);
    let fill = meshes.add(fill.mesh());
    for s in 0..MAX_PLAYERS {
        commands
            .spawn((
                TakeoverRing(s),
                Mesh2d(ring.clone()),
                mat(),
                Transform::from_xyz(0.0, 0.0, z::HUD + 5.0),
                Visibility::Hidden,
            ))
            .with_children(|p| {
                p.spawn((
                    TakeoverFill(s),
                    Mesh2d(fill.clone()),
                    mat(),
                    Transform::from_xyz(0.0, 0.0, -0.05).with_scale(Vec3::ZERO),
                ));
            });
        let label = spawn_label(
            &mut commands,
            &font,
            "Taking control",
            34.0,
            Color::WHITE,
            4.0,
            Vec3::new(0.0, 0.0, z::HUD + 5.0),
        );
        commands
            .entity(label)
            .insert((TakeoverLabel(s), Visibility::Hidden));
    }
}

/// Over someone holding the take-over pose (by tracked slot).
#[derive(Component)]
struct TakeoverRing(usize);

#[derive(Component)]
struct TakeoverFill(usize);

#[derive(Component)]
struct TakeoverLabel(usize);

/// The take-over ring over anyone holding the pose, filling as they hold.
#[allow(clippy::type_complexity)]
fn show_takeover(
    field: Res<PlayField>,
    host: Res<Host>,
    tracked: Res<Tracked>,
    mut rings: Query<(&TakeoverRing, &mut Transform, &mut Visibility)>,
    mut fills: Query<(&TakeoverFill, &mut Transform), Without<TakeoverRing>>,
    mut labels: Query<
        (&TakeoverLabel, &mut Transform, &mut Visibility),
        (Without<TakeoverRing>, Without<TakeoverFill>),
    >,
) {
    let hidden = crate::intro::running();
    // Over the head between the raised arms, or under the top of the
    // screen for someone tall (its words over it).
    let over = |s: usize| {
        let p = tracked.slots[s]
            .as_ref()
            .filter(|_| !hidden && host.takeover[s] >= TAKEOVER_SHOW)?;
        let nose = p.joint(lm::NOSE)?;
        Some(Vec2::new(
            nose.x,
            (nose.y + p.torso_length() * 0.75 + 40.0)
                .min(field.half().y - crate::seats::HEAD_MARK_TOP - 40.0),
        ))
    };
    for (r, mut tf, mut vis) in &mut rings {
        let at = over(r.0);
        vis.set_if_neq(if at.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some(at) = at {
            tf.translation = at.extend(z::HUD + 5.0);
        }
    }
    for (f, mut tf) in &mut fills {
        let s = ((host.takeover[f.0] - TAKEOVER_SHOW) / (TAKEOVER_SECS - TAKEOVER_SHOW))
            .clamp(0.0, 1.0);
        if tf.scale.x != s {
            tf.scale = Vec3::splat(s);
        }
    }
    for (l, mut tf, mut vis) in &mut labels {
        let at = over(l.0);
        vis.set_if_neq(if at.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if let Some(at) = at {
            tf.translation = (at + Vec2::new(0.0, 82.0)).extend(z::HUD + 5.0);
        }
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn show_marks(
    time: Res<Time>,
    host: Res<Host>,
    players: Res<Players>,
    tracked: Res<Tracked>,
    buttons: Query<&HoverButton>,
    mut cursor: Query<(&mut Transform, &mut Visibility), With<Cursor>>,
    mut dots: Query<(&CursorDot, &mut Visibility), Without<Cursor>>,
    mut glow: Query<
        (&mut Transform, &mut Visibility),
        (With<HostGlow>, Without<Cursor>, Without<CursorDot>),
    >,
    mut badge: Query<
        (&mut Transform, &mut Visibility, Option<&Text2d>),
        (
            With<HostBadge>,
            Without<Cursor>,
            Without<CursorDot>,
            Without<HostGlow>,
        ),
    >,
    mut rings: Query<
        (&RaisedRing, &mut Transform, &mut Visibility),
        (
            Without<Cursor>,
            Without<CursorDot>,
            Without<HostGlow>,
            Without<HostBadge>,
        ),
    >,
    mut contention: Query<
        &mut Visibility,
        (
            With<Contention>,
            Without<Cursor>,
            Without<CursorDot>,
            Without<HostGlow>,
            Without<HostBadge>,
            Without<RaisedRing>,
        ),
    >,
    field: Res<PlayField>,
    keep: Res<crate::marks::KeepOut>,
    mut badge_place: Local<crate::marks::Place>,
) {
    let hidden = crate::intro::running();
    let show = |v: &mut Mut<Visibility>, on: bool| {
        v.set_if_neq(if on && !hidden {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    };
    // The cursor, its dots filled by the choice it holds.
    let held = buttons
        .iter()
        .filter(|b| b.hovered)
        .map(|b| b.progress)
        .fold(0.0f32, f32::max);
    for (mut tf, mut v) in &mut cursor {
        show(&mut v, host.cursor.is_some());
        if let Some(c) = host.cursor {
            // (Never cut by the screen's edge: a hand raised above the
            // picture keeps its cursor just inside.)
            let inside = field.half() - Vec2::splat(crate::marks::EDGE + 20.0);
            tf.translation = c.clamp(-inside, inside).extend(Z_CURSOR);
            tf.scale = Vec3::splat(1.0 + 0.15 * held);
        }
    }
    let lit = (held * DOTS as f32).ceil() as usize;
    for (d, mut v) in &mut dots {
        show(&mut v, d.0 < lit);
    }

    // The host's glow and badge follow them.
    let people = host.people(&players, &tracked);
    let p = host.slot.and_then(|s| people[s].as_ref());
    let body = p.and_then(|p| {
        let torso = p.torso_length();
        let head = p.joint(lm::NOSE)?;
        let hips = p
            .joint(lm::LEFT_HIP)
            .zip(p.joint(lm::RIGHT_HIP))
            .map(|(a, b)| (a + b) * 0.5)
            .unwrap_or(head - Vec2::new(0.0, torso * 1.4));
        Some((head, hips, torso))
    });
    for (mut tf, mut v) in &mut glow {
        show(&mut v, body.is_some());
        if let Some((head, hips, torso)) = body {
            let centre = (head + hips) * 0.5;
            tf.translation = centre.extend(z::AVATAR - 0.5);
            tf.scale = Vec3::new(torso * 1.6, (head.y - hips.y).abs() + torso * 1.6, 1.0);
        }
    }
    let bob = (time.elapsed_secs() * 3.0).sin() * 6.0;
    // Over the head, kept clear of the top edge and of a game card's goal
    // line (HEAD_MARK_TOP); off the buttons and cards (marks.rs: beside
    // the head, or tucked away), gliding (no jump).
    let placed = body.map(|(head, _, torso)| {
        let over = Vec2::new(
            head.x,
            (head.y + torso * 0.95).min(field.half().y - crate::seats::HEAD_MARK_TOP),
        );
        badge_place.step(
            over,
            head,
            torso * 0.5 + BADGE_ASIDE,
            field.half(),
            BADGE,
            &keep,
            time.delta_secs(),
        )
    });
    if body.is_none() {
        badge_place.hide();
    }
    for (mut tf, mut v, text) in &mut badge {
        show(
            &mut v,
            placed.is_some_and(|(_, s)| crate::marks::Place::visible(s)),
        );
        if let Some((at, scale)) = placed {
            let at = at + Vec2::Y * bob;
            // The "IN CONTROL" tag sits under the hexagon.
            let y = if text.is_some() {
                at.y - 58.0 * scale
            } else {
                at.y
            };
            tf.translation = Vec3::new(at.x, y, z::HUD + if text.is_some() { 3.2 } else { 3.0 });
            tf.scale = Vec3::splat(scale.max(0.01));
        }
    }

    // Contention: a pulsing ring on every raised hand, and the line.
    let pulse = 1.0 + 0.12 * (time.elapsed_secs() * 7.0).sin();
    for (r, mut tf, mut v) in &mut rings {
        let hand = people[r.0]
            .as_ref()
            .filter(|p| host.contention && hand_up(p))
            .and_then(|p| {
                [lm::LEFT_WRIST, lm::RIGHT_WRIST]
                    .into_iter()
                    .filter_map(|w| p.joint(w))
                    .max_by(|a, b| a.y.total_cmp(&b.y))
            });
        show(&mut v, hand.is_some());
        if let Some(h) = hand {
            tf.translation = h.extend(z::HUD + 3.0);
            tf.scale = Vec3::splat(pulse);
        }
    }
    for mut v in &mut contention {
        show(&mut v, host.contention);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::sim::skeleton_reaching;
    use bevy::ecs::system::RunSystemOnce;

    /// The simulator's standing body at `x` reaching for these hands
    /// (against its own centre: left, right).
    fn body(x: f32, hands: [Vec2; 2]) -> TrackedPlayer {
        TrackedPlayer::posed(skeleton_reaching(
            x,
            1.0,
            false,
            [hands[0] + Vec2::new(x, 0.0), hands[1] + Vec2::new(x, 0.0)],
        ))
    }
    /// The rigs' slot 3 is a grown-up on the sofa at the back (sitting,
    /// smaller), the same hands for their size.
    const SOFA: usize = 3;
    fn sofa(hands: [Vec2; 2]) -> TrackedPlayer {
        let (x, scale) = (100.0, 0.65);
        let f = crate::pose::sim::body_frame(x, scale, true);
        let centre =
            (f[lm::LEFT_SHOULDER] + f[lm::RIGHT_SHOULDER]) * 0.5 - Vec2::new(0.0, 190.0 * scale);
        TrackedPlayer::posed(skeleton_reaching(
            x,
            scale,
            true,
            [centre + hands[0] * scale, centre + hands[1] * scale],
        ))
    }
    const DOWN: [Vec2; 2] = [Vec2::new(-95.0, -60.0), Vec2::new(95.0, -60.0)];
    const V: [Vec2; 2] = [Vec2::new(-200.0, 470.0), Vec2::new(200.0, 470.0)];
    const ONE_UP: [Vec2; 2] = [Vec2::new(-95.0, -60.0), Vec2::new(115.0, 490.0)];

    #[test]
    fn the_take_over_pose_is_both_arms_up_in_a_v() {
        assert!(arms_up(&body(0.0, V)).is_some());
        // One arm up (asking for control the usual way) isn't it.
        assert!(arms_up(&body(0.0, ONE_UP)).is_none());
        assert!(arms_up(&body(0.0, DOWN)).is_none());
        // Both hands together over the head (holding something up) isn't.
        assert!(
            arms_up(&body(
                0.0,
                [Vec2::new(-40.0, 500.0), Vec2::new(40.0, 500.0)]
            ))
            .is_none()
        );
        // Hands at head height, out to the sides (a shrug, a stretch): no.
        assert!(
            arms_up(&body(
                0.0,
                [Vec2::new(-300.0, 320.0), Vec2::new(300.0, 320.0)]
            ))
            .is_none()
        );
    }

    /// The host's system on a world of its own, at 30 frames a second:
    /// the people in view (tracked slots), and the seats' players.
    struct Rig(World);

    impl Rig {
        fn new(capacity: usize) -> Self {
            let mut world = World::new();
            world.insert_resource(Time::<()>::default());
            world.insert_resource(PlayField {
                size: Vec2::new(1920.0, 1080.0),
            });
            world.init_resource::<Tracked>();
            world.init_resource::<Players>();
            world.init_resource::<Host>();
            world.init_resource::<crate::pose::posture::Postures>();
            let mut seats = Seats::default();
            if capacity > 0 {
                seats.start(capacity, 0);
            }
            world.insert_resource(seats);
            Rig(world)
        }

        /// People in view (tracked slot: pose); seated ones by seat.
        fn run(&mut self, secs: f32, people: &[(usize, [Vec2; 2])], seated: &[(usize, usize)]) {
            for _ in 0..(secs * 30.0).round() as usize {
                self.0
                    .resource_mut::<Time>()
                    .advance_by(std::time::Duration::from_secs_f32(1.0 / 30.0));
                let mut tracked: [Option<TrackedPlayer>; MAX_PLAYERS] = Default::default();
                for &(s, hands) in people {
                    tracked[s] = Some(if s == SOFA {
                        sofa(hands)
                    } else {
                        body(-600.0 + 400.0 * s as f32, hands)
                    });
                }
                let mut players: [Option<TrackedPlayer>; MAX_PLAYERS] = Default::default();
                let home = self.0.resource::<Seats>().capacity() == 0;
                for s in 0..MAX_PLAYERS {
                    if home {
                        players[s] = tracked[s].clone();
                    }
                }
                for &(seat, s) in seated {
                    self.0.resource_mut::<Seats>().sit(seat, s);
                    players[seat] = tracked[s].clone();
                }
                self.0.resource_mut::<Tracked>().slots = tracked;
                self.0.resource_mut::<Players>().slots = players;
                self.0
                    .run_system_once(crate::pose::posture::update_postures)
                    .unwrap();
                self.0.run_system_once(update_host).unwrap();
            }
        }

        fn host(&self) -> &Host {
            self.0.resource::<Host>()
        }
    }

    #[test]
    fn a_grown_up_takes_over_from_a_child_host() {
        // Home: a child (slot 0) takes control and keeps waving.
        let mut rig = Rig::new(0);
        rig.run(1.2, &[(0, ONE_UP), (1, DOWN)], &[]);
        assert_eq!(rig.host().slot, Some(0));
        // A grown-up's raised hand alone does nothing while the child hosts...
        rig.run(3.0, &[(0, ONE_UP), (1, ONE_UP)], &[]);
        assert_eq!(rig.host().slot, Some(0));
        // ... but both arms up, held for 2 s, takes over at once.
        rig.run(1.8, &[(0, ONE_UP), (1, V)], &[]);
        assert_eq!(rig.host().slot, Some(0));
        assert!(rig.host().takeover[1] > TAKEOVER_SHOW);
        rig.run(0.4, &[(0, ONE_UP), (1, V)], &[]);
        assert_eq!(rig.host().slot, Some(1));
        // The child's waving doesn't take it back.
        rig.run(3.0, &[(0, ONE_UP), (1, ONE_UP)], &[]);
        assert_eq!(rig.host().slot, Some(1));
    }

    #[test]
    fn a_grown_up_without_a_seat_can_take_over_in_a_game() {
        // The child is seated (seat 1, slot 0) and hosts; the grown-up
        // watches (slot 2, no seat).
        let mut rig = Rig::new(2);
        rig.run(1.2, &[(0, ONE_UP), (2, DOWN)], &[(0, 0)]);
        assert_eq!(rig.host().slot, Some(0));
        rig.run(2.2, &[(0, ONE_UP), (2, V)], &[(0, 0)]);
        assert_eq!(rig.host().slot, Some(2));
        assert!(rig.host().outside);
        // They drive the cursor.
        rig.run(0.5, &[(0, ONE_UP), (2, ONE_UP)], &[(0, 0)]);
        assert!(rig.host().cursor.is_some());
        // Leaving the camera frees it.
        rig.run(0.2, &[(0, ONE_UP)], &[(0, 0)]);
        assert_eq!(rig.host().slot, None);
    }

    #[test]
    fn someone_on_the_sofa_never_takes_control() {
        // A small child (slot 0) seated and hosting in a game; a grown-up
        // on the sofa behind stretches both arms up, then waves a hand.
        assert!(arms_up(&sofa(V)).is_some(), "the pose itself is there");
        let mut rig = Rig::new(2);
        rig.run(1.2, &[(0, ONE_UP), (SOFA, DOWN)], &[(0, 0)]);
        assert_eq!(rig.host().slot, Some(0));
        rig.run(3.0, &[(0, DOWN), (SOFA, V)], &[(0, 0)]);
        assert_eq!(rig.host().slot, Some(0));
        assert_eq!(rig.host().takeover[SOFA], 0.0, "no ring over them either");
        // Nor by hand in a game nobody has sat down in.
        let mut rig = Rig::new(2);
        rig.run(3.0, &[(SOFA, ONE_UP)], &[]);
        assert_eq!(rig.host().slot, None);
        // Nor on the home screen with both arms up while someone hosts.
        let mut rig = Rig::new(0);
        rig.run(1.2, &[(0, ONE_UP)], &[]);
        rig.run(3.0, &[(0, ONE_UP), (SOFA, V)], &[]);
        assert_eq!(rig.host().slot, Some(0));
    }

    #[test]
    fn an_idle_host_lets_another_hand_take_control() {
        let mut rig = Rig::new(0);
        rig.run(1.2, &[(0, ONE_UP)], &[]);
        assert_eq!(rig.host().slot, Some(0));
        // The host keeps a hand up but chooses nothing; another hand goes
        // up early on: nothing yet.
        rig.run(3.0, &[(0, ONE_UP), (1, ONE_UP)], &[]);
        assert_eq!(rig.host().slot, Some(0));
        // Once the host has chosen nothing for IDLE_RELEASE, the other
        // raised hand takes control as if it were free.
        rig.run(
            IDLE_RELEASE - 3.0 + TAKE_SECS,
            &[(0, ONE_UP), (1, ONE_UP)],
            &[],
        );
        assert_eq!(rig.host().slot, Some(1));
    }
}
