//! Popcorn Party as a game module: catch popcorn from a hot-air popper in
//! movie-theatre buckets, all together into one family tub.
//!
//! A port of the core's native game (src/games/popcorn, src/stage.rs) to
//! the module SDK, with the same tuning, art and sounds.
//!
//! Setup is the SDK's shared Play Card (docs/SETUP.md): there is nothing to
//! choose, so the card is the title, the goal line and the ready check
//! (everyone seated raises a hand), then the core's one count-in with the
//! game's start line. Screens: Lobby (the popper idles behind the card) ->
//! Playing -> Results, then the core's end band (KEEP PLAYING: the same
//! again after the count-in; GO BACK, or nobody choosing for 45 s: home).
//! Up to four players (manifest max_players, the only game with four); the
//! core's seats decide who plays.
//!
//! It is a cooperative family game: everyone fills one shared tub, the HUD
//! shows only the team's tub filling, and the results celebrate what the
//! family caught together (no stars or grade) and give every player a
//! friendly award rather than a ranking. The popper serves
//! each player in turn, and nothing ever takes points away.

mod art;
mod rng;

use dadtainment_sdk::ui::{
    Announcer, Bob, CardEvent, PLAYER_COLORS, PlayCard, cream, gold, ink, player_name, z,
};
use dadtainment_sdk::{
    Body, Color, Ctx, Game, MeshId, Node, Shape, Tf, Vec2, export_game, landmark, mix, shade, star,
};

use art::{BUCKET_TOP_HALF, Kernel, SHELF_HALF_WIDTH, SHELF_Y};
use rng::Rng;

const MAX_PLAYERS: usize = 4;

// ---- layers (the native game's z) -----------------------------------------

const Z_POPPER: f32 = 20.0;
const Z_BUCKET: f32 = 30.0;
const Z_POPCORN: f32 = 40.0;

// ---- flow tuning (native flow.rs) -----------------------------------------

const ROUND_SECS: f32 = 60.0;
/// The results celebrate this long before the core's end band comes up
/// (so celebrating hands don't choose for anyone).
const END_BAND_AFTER_SECS: f32 = 2.5;
const HUD_Y: f32 = 392.0;
/// After the tub fills, the round ends this long after "The tub is full!".
const FULL_TUB_ENDS_AFTER_SECS: f32 = 2.5;
/// The family tub meter: one shared goal for everyone.
const METER_LEFT: f32 = -740.0;
const METER_WIDTH: f32 = 520.0;

// ---- popper tuning (native popper.rs) -------------------------------------

/// Drawn a little larger than a real popper so it reads from the sofa.
const SCALE: f32 = 1.05;
/// Chute mouth, in the popper's local (unscaled, facing right) coordinates.
const MOUTH: Vec2 = Vec2::new(134.0, 250.0);
const BUTTER_FILL_SECS: f32 = 16.0;
const BUTTER_RUSH_SECS: f32 = 4.0;

// ---- pieces tuning (native pieces.rs) -------------------------------------

const GRAVITY: f32 = 900.0;
/// Popcorn is light: it slows to a gentle fall and drifts.
const TERMINAL_FALL: f32 = 350.0;
const AIR_DRAG_X: f32 = 1.0;
const FLUTTER: f32 = 40.0;
const POPCORN_SIZE: f32 = 27.0;
/// The bucket tilts with the line between the hands, up to this much.
const MAX_TILT: f32 = 0.55;
/// Catches in a row (no gap longer than this) make a streak.
const COMBO_GAP_SECS: f32 = 3.0;
/// Popcorn heap shown on a full bucket: one puff per this many points.
const POINTS_PER_PUFF: u32 = 3;
const PILE_PUFFS: usize = 18;

fn coral() -> Color {
    Color::srgb(1.0, 0.6, 0.45)
}

/// Popup text's drop shadow.
fn shadow_color() -> Color {
    Color::srgba(0.1, 0.03, 0.06, 0.85)
}

/// The card's goal line (one line, clear of the title).
const GOAL: &str = "Catch popcorn and fill the family tub!";

/// The title's second line, in the old title's red.
fn party_red() -> Color {
    Color::srgb(1.0, 0.35, 0.35)
}

/// The Play Card: no steps (nothing to choose), so it is the title, the
/// goal line and the ready check; the core's count-in shows the start
/// line. The players see their own figures holding the buckets, so no
/// ghosts.
fn play_card() -> PlayCard {
    PlayCard::new(GOAL)
        .title(&[("POPCORN", gold()), ("PARTY!", party_red())])
        .back_label("POPCORN PARTY")
        .start_line("Get your bucket ready!", "Get your buckets ready!")
        .ghosts(false)
}

/// A full tub is a good round for that many players.
fn goal_for(players: usize) -> u32 {
    110 + 15 * (players.max(1) as u32 - 1)
}

/// The results' cheer: what the family made, never a grade.
fn headline(tub_full: bool) -> &'static str {
    if tub_full {
        "Tub full!"
    } else {
        "Movie night is ready!"
    }
}

/// The results' shared line: the popcorn caught, together (none counted:
/// no line, so it never shows a "0").
fn caught_line(caught: u32, players: usize) -> Option<String> {
    match (caught, players) {
        (0, _) => None,
        (1, p) if p >= 2 => Some(String::from("1 piece of popcorn, caught together!")),
        (1, _) => Some(String::from("You caught 1 piece of popcorn!")),
        (n, p) if p >= 2 => Some(format!("{n} pieces of popcorn, caught together!")),
        (n, _) => Some(format!("You caught {n} pieces of popcorn!")),
    }
}

/// How much more the popper serves for a bigger family.
fn crowd(players: usize) -> f32 {
    1.0 + 0.3 * (players.max(1) as f32 - 1.0)
}

/// How far from a player's bucket a piece is aimed (either side), over a
/// round: close at first, then gradually wider so players step and reach.
fn aim_spread(progress: f32) -> f32 {
    150.0 + 270.0 * progress.clamp(0.0, 1.0)
}

/// Pops per second over a round (0..1 progress): a real batch's curve.
fn batch_rate(progress: f32) -> f32 {
    let t = progress * 60.0;
    if t < 4.0 {
        0.6
    } else if t < 12.0 {
        0.6 + (t - 4.0) / 8.0 * 2.2
    } else if t < 48.0 {
        2.8 + 0.6 * (t * 0.7).sin().max(0.0)
    } else if t < 55.0 {
        2.6
    } else {
        2.6 - (t - 55.0) / 5.0 * 1.6
    }
}

/// Launch velocity for a piece to come down at `target`, under popcorn's
/// flight model (gravity capped at a gentle terminal fall, air drag on the
/// sideways speed). `lift` is the initial upward speed.
fn launch_towards(from: Vec2, target: Vec2, lift: f32) -> Vec2 {
    let need = target.y + 70.0 - from.y;
    let vy0 = if need > 0.0 {
        lift.max((2.0 * GRAVITY * need).sqrt())
    } else {
        lift
    };
    let (mut y, mut vy, mut t) = (from.y, vy0, 0.0);
    let step = 1.0 / 120.0;
    while t < 4.0 && !(vy < 0.0 && y <= target.y) {
        vy = (vy - GRAVITY * step).max(-TERMINAL_FALL);
        y += vy * step;
        t += step;
    }
    let reach = (1.0 - (-AIR_DRAG_X * t).exp()) / AIR_DRAG_X;
    Vec2::new((target.x - from.x) / reach.max(0.05), vy0)
}

/// The body's centre: its visible shoulders and hips (the nose otherwise).
fn anchor(body: &Body) -> Vec2 {
    let core: Vec<Vec2> = [
        landmark::LEFT_SHOULDER,
        landmark::RIGHT_SHOULDER,
        landmark::LEFT_HIP,
        landmark::RIGHT_HIP,
    ]
    .iter()
    .filter_map(|&i| body.joint(i))
    .collect();
    if core.is_empty() {
        body.joint_raw(landmark::NOSE).0
    } else {
        core.iter().copied().sum::<Vec2>() / core.len() as f32
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// Behind the Play Card (and the core's count-in): the popper idles.
    Lobby,
    Playing,
    Results,
}

/// What everyone put into the family tub this round.
#[derive(Default)]
struct Scores {
    points: [u32; MAX_PLAYERS],
    caught: [u32; MAX_PLAYERS],
    golden: [u32; MAX_PLAYERS],
    streak: [u32; MAX_PLAYERS],
    best_streak: [u32; MAX_PLAYERS],
}

impl Scores {
    fn add(&mut self, slot: usize, points: u32, kernel: Kernel, streak: u32) {
        self.points[slot] += points;
        self.caught[slot] += 1;
        self.streak[slot] = streak;
        self.best_streak[slot] = self.best_streak[slot].max(streak);
        if kernel == Kernel::Golden {
            self.golden[slot] += 1;
        }
    }

    fn team(&self) -> u32 {
        self.points.iter().sum()
    }
}

struct Round {
    remaining: f32,
    /// Set when the tub is full: seconds until the round ends.
    finish_in: Option<f32>,
}

impl Round {
    fn new() -> Self {
        Round {
            remaining: ROUND_SECS,
            finish_in: None,
        }
    }
    /// 0 at the start of a round, 1 at the end.
    fn progress(&self) -> f32 {
        1.0 - (self.remaining / ROUND_SECS).clamp(0.0, 1.0)
    }
    fn finishing(&self) -> bool {
        self.finish_in.is_some()
    }
}

struct Popper {
    on: bool,
    x: f32,
    target_x: f32,
    facing: f32,
    shown_facing: f32,
    next_pop: f32,
    volley: u32,
    pulse: f32,
    butter: f32,
    rush: f32,
    hop: f32,
    idle_rate: f32,
    serving: usize,
    serve_left: u32,
    served: u32,
    root: Node,
    body: Node,
    inner: Vec<(Node, Vec2, f32)>,
    butter_level: Node,
}

impl Popper {
    fn park(&mut self, x: f32, facing: f32) {
        self.target_x = x;
        self.facing = facing;
    }

    fn reset_round(&mut self) {
        self.butter = 0.0;
        self.rush = 0.0;
        self.volley = 0;
        self.next_pop = 1.2;
        self.served = 0;
    }
}

struct Bucket {
    node: Node,
    piles: Vec<(Node, u32, bool)>,
    shown: bool,
    active: bool,
    rim_center: Vec2,
    tilt: f32,
    bounce: f32,
}

struct Piece {
    node: Node,
    pos: Vec2,
    z: f32,
    vel: Vec2,
    spin: f32,
    rot: f32,
    scale: f32,
    kernel: Kernel,
    phase: f32,
}

/// Short-lived flourish: rising popup text, crumbs, sparkles.
struct Effect {
    node: Node,
    pos: Vec2,
    z: f32,
    vel: Vec2,
    rot: f32,
    life: f32,
    max_life: f32,
    spin: f32,
    gravity: f32,
    grow: f32,
    /// Text popups: their colour and drop shadow (for fading).
    text: Option<(Color, Node)>,
}

/// Nodes of the current screen, removed when it ends.
#[derive(Default)]
struct Screen {
    nodes: Vec<Node>,
    bobs: Vec<Bob>,
    timer: Option<(Node, u32, bool)>,
    fill: Option<(Node, f32)>,
    total: Option<(Node, u32)>,
    /// "The tub is full!" was cheered this round.
    full_cheered: bool,
}

struct Meshes {
    pieces: Vec<(Kernel, MeshId)>,
    crumb: MeshId,
    sparkle: MeshId,
    small_badges: [MeshId; MAX_PLAYERS],
    sign: MeshId,
    frame: MeshId,
    fill: MeshId,
    tub_icon: MeshId,
}

struct Popcorn {
    state: State,
    clock: f32,
    /// The Play Card: the title, the ready check, the core's count-in and
    /// end band.
    card: PlayCard,
    /// Who was seated last frame (a chime as someone sits down).
    seated: [bool; MAX_PLAYERS],
    screen: Screen,
    announcer: Announcer,
    scores: Scores,
    round: Round,
    goal: u32,
    participants: [bool; MAX_PLAYERS],
    team_badges: Vec<Node>,
    last_catch: [f32; MAX_PLAYERS],
    popper: Popper,
    buckets: Vec<Bucket>,
    pieces: Vec<Piece>,
    effects: Vec<Effect>,
    bulbs: Vec<(Node, Vec2, f32)>,
    meshes: Meshes,
    popper_rng: Rng,
    spawn_rng: Rng,
    catch_rng: Rng,
    hum: f32,
    faded: bool,
}

impl Game for Popcorn {
    fn new(ctx: &mut Ctx) -> Self {
        // The set.
        for (shape, z, opaque) in [
            (art::back_wall(), 0.0, true),
            (art::posters(), 0.1, true),
            (art::shelf_shadow(), 0.45, false),
            (art::shelf(), 0.5, true),
            (art::floor(), 0.4, true),
            (art::curtains(), z::STAGE_FRONT, true),
            (art::valance(), z::STAGE_FRONT + 0.1, true),
        ] {
            let m = ctx.mesh(&shape, opaque);
            ctx.spawn_mesh(m, None, Tf::at(0.0, 0.0, z));
        }
        let (baked, over_curtains, centres) = art::bulb_glows();
        let bulb = ctx.mesh(&art::bulb(), true);
        let bulbs = centres
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                (
                    ctx.spawn_mesh(bulb, None, Tf::at_v(c, z::STAGE_FRONT + 0.2)),
                    c,
                    i as f32 * 0.9,
                )
            })
            .collect();
        let baked = ctx.mesh(&baked, true);
        ctx.spawn_mesh(baked, None, Tf::at(0.0, 0.0, 0.2));
        let over = ctx.mesh(&over_curtains, false);
        ctx.spawn_mesh(over, None, Tf::at(0.0, 0.0, z::STAGE_FRONT + 0.15));

        // The popper.
        let body_mesh = ctx.mesh(&art::body_shape(), true);
        let mut shadow = Shape::new();
        shadow.glow(
            Vec2::new(-5.0, 4.0),
            Vec2::new(100.0, 14.0),
            Color::srgba(0.0, 0.0, 0.0, 0.45),
            Color::srgba(0.0, 0.0, 0.0, 0.0),
        );
        let shadow = ctx.mesh(&shadow, false);
        let hood = ctx.mesh(&art::hood_shape(), false);
        let mut butter = Shape::new();
        butter.rounded_rect(
            Vec2::new(0.0, 6.0),
            Vec2::new(64.0, 12.0),
            5.0,
            Color::srgb(1.0, 0.93, 0.45),
            gold(),
        );
        let butter = ctx.mesh(&butter, false);
        let mut rng = Rng::new(11);
        let inner_meshes: Vec<MeshId> = (0..6)
            .map(|_| ctx.mesh(&art::popcorn_shape(&mut rng, Kernel::Plain, 22.0), true))
            .collect();
        let root = ctx.spawn_empty(
            None,
            Tf::at(380.0, SHELF_Y, Z_POPPER).scaled_xy(Vec2::new(-SCALE, SCALE)),
        );
        let body = ctx.spawn_empty(Some(root), Tf::IDENTITY);
        ctx.spawn_mesh(shadow, Some(body), Tf::at(0.0, 0.0, -0.05));
        ctx.spawn_mesh(body_mesh, Some(body), Tf::IDENTITY);
        let inner = inner_meshes
            .into_iter()
            .enumerate()
            .map(|(i, m)| {
                let home = Vec2::new(
                    -50.0 + i as f32 * 24.0 + (i % 2) as f32 * 6.0,
                    236.0 + (i % 3) as f32 * 8.0,
                );
                (
                    ctx.spawn_mesh(m, Some(body), Tf::at_v(home, 0.1)),
                    home,
                    i as f32 * 1.7,
                )
            })
            .collect();
        ctx.spawn_mesh(hood, Some(body), Tf::at(0.0, 0.0, 0.2));
        let butter_level = ctx.spawn_mesh(
            butter,
            Some(body),
            Tf::at(-12.0, 324.0, 0.3).scaled_xy(Vec2::new(1.0, 0.0)),
        );
        let popper = Popper {
            on: false,
            x: 380.0,
            target_x: 380.0,
            facing: -1.0,
            shown_facing: -1.0,
            next_pop: 1.0,
            volley: 0,
            pulse: 0.0,
            butter: 0.0,
            rush: 0.0,
            hop: 0.0,
            idle_rate: 0.0,
            serving: 0,
            serve_left: 0,
            served: 0,
            root,
            body,
            inner,
            butter_level,
        };

        // Popcorn and effect art.
        let mut rng = Rng::new(5);
        let mut pieces = Vec::new();
        for kernel in [Kernel::Plain, Kernel::Golden] {
            for _ in 0..3 {
                pieces.push((
                    kernel,
                    ctx.mesh(&art::popcorn_shape(&mut rng, kernel, POPCORN_SIZE), true),
                ));
            }
        }
        let crumb = ctx.mesh(&art::popcorn_shape(&mut rng, Kernel::Plain, 10.0), true);
        let mut sparkle = Shape::new();
        star(&mut sparkle, Vec2::ZERO, 16.0, Color::srgb(1.0, 0.97, 0.7));
        star(&mut sparkle, Vec2::ZERO, 9.0, Color::WHITE);
        let sparkle = ctx.mesh(&sparkle, true);

        // One bucket per slot, hidden until that player shows up.
        let pile_meshes: Vec<MeshId> = (0..4)
            .map(|_| ctx.mesh(&art::popcorn_shape(&mut rng, Kernel::Plain, 24.0), true))
            .collect();
        let mut buckets = Vec::new();
        for (slot, color) in PLAYER_COLORS.iter().enumerate() {
            let shape = ctx.mesh(&art::bucket_shape(*color), true);
            let node = ctx.spawn_empty(None, Tf::at(0.0, 0.0, Z_BUCKET + slot as f32 * 0.5));
            ctx.set_visible(node, false);
            ctx.spawn_mesh(shape, Some(node), Tf::IDENTITY);
            let mut piles = Vec::new();
            for i in 0..PILE_PUFFS {
                let row = if i < 7 {
                    0
                } else if i < 12 {
                    1
                } else if i < 16 {
                    2
                } else {
                    3
                };
                let (start, count) = [(0, 7), (7, 5), (12, 4), (16, 2)][row];
                let k = (i - start) as f32 - (count - 1) as f32 * 0.5;
                let pos = Vec2::new(k * 27.0, 6.0 + row as f32 * 20.0);
                let n = ctx.spawn_mesh(
                    pile_meshes[i % pile_meshes.len()],
                    Some(node),
                    Tf::at_v(pos, -0.05).rotated(i as f32 * 1.3),
                );
                ctx.set_visible(n, false);
                piles.push((n, (i as u32 + 1) * POINTS_PER_PUFF, false));
            }
            buckets.push(Bucket {
                node,
                piles,
                shown: false,
                active: false,
                rim_center: Vec2::ZERO,
                tilt: 0.0,
                bounce: 0.0,
            });
        }

        // HUD and title art reused across rounds.
        let small_badges = core::array::from_fn(|slot| {
            let color = PLAYER_COLORS[slot];
            let mut badge = Shape::new();
            badge.circle(Vec2::ZERO, 42.0, ink());
            badge.ball(
                Vec2::ZERO,
                37.0,
                mix(color, Color::WHITE, 0.35),
                shade(color, 0.75),
            );
            star(
                &mut badge,
                Vec2::ZERO,
                24.0,
                Color::srgba(1.0, 1.0, 1.0, 0.9),
            );
            ctx.mesh(&badge, false)
        });
        let mut sign = Shape::new();
        sign.line(
            Vec2::new(-60.0, 70.0),
            Vec2::new(-60.0, 40.0),
            4.0,
            shade(gold(), 0.7),
        );
        sign.line(
            Vec2::new(60.0, 70.0),
            Vec2::new(60.0, 40.0),
            4.0,
            shade(gold(), 0.7),
        );
        sign.rounded_rect(Vec2::ZERO, Vec2::new(190.0, 104.0), 22.0, ink(), ink());
        sign.rounded_rect(
            Vec2::ZERO,
            Vec2::new(180.0, 94.0),
            18.0,
            Color::srgb(1.0, 0.9, 0.45),
            shade(gold(), 0.75),
        );
        sign.rounded_rect(
            Vec2::ZERO,
            Vec2::new(164.0, 78.0),
            14.0,
            Color::srgb(0.25, 0.08, 0.14),
            Color::srgb(0.15, 0.04, 0.08),
        );
        let sign = ctx.mesh(&sign, false);
        let y = HUD_Y;
        let mut frame = Shape::new();
        frame.rounded_rect(
            Vec2::new(METER_LEFT + METER_WIDTH * 0.5, y),
            Vec2::new(METER_WIDTH + 16.0, 56.0),
            28.0,
            ink(),
            ink(),
        );
        frame.rounded_rect(
            Vec2::new(METER_LEFT + METER_WIDTH * 0.5, y),
            Vec2::new(METER_WIDTH + 6.0, 46.0),
            23.0,
            Color::srgb(0.3, 0.12, 0.18),
            Color::srgb(0.2, 0.07, 0.12),
        );
        let frame = ctx.mesh(&frame, false);
        let mut fill = Shape::new();
        fill.rounded_rect(
            Vec2::new(0.5, 0.0),
            Vec2::new(1.0, 38.0),
            0.0,
            Color::srgb(1.0, 0.97, 0.8),
            Color::srgb(1.0, 0.8, 0.3),
        );
        let fill = ctx.mesh(&fill, false);
        let mut tub = Shape::new();
        art::podium_bucket(&mut tub, gold(), 30);
        let tub_icon = ctx.mesh(&tub, false);

        let mut game = Popcorn {
            state: State::Lobby,
            clock: 0.0,
            card: play_card(),
            seated: [false; MAX_PLAYERS],
            screen: Screen::default(),
            announcer: Announcer::default(),
            scores: Scores::default(),
            round: Round::new(),
            goal: goal_for(1),
            participants: [false; MAX_PLAYERS],
            team_badges: Vec::new(),
            last_catch: [0.0; MAX_PLAYERS],
            popper,
            buckets,
            pieces: Vec::new(),
            effects: Vec::new(),
            bulbs,
            meshes: Meshes {
                pieces,
                crumb,
                sparkle,
                small_badges,
                sign,
                frame,
                fill,
                tub_icon,
            },
            popper_rng: Rng::new(42),
            spawn_rng: Rng::new(99),
            catch_rng: Rng::new(7),
            hum: -1.0,
            faded: false,
        };
        game.enter(ctx, State::Lobby);
        game.card.open(ctx);
        game
    }

    fn update(&mut self, ctx: &mut Ctx) {
        // The Play Card: the start (after the core's count-in), KEEP
        // PLAYING (the results go while the core counts in again), and back
        // to the card (the back choice, the end band's time-out).
        match self.card.update(ctx) {
            Some(CardEvent::Start) => self.begin_round(ctx),
            Some(CardEvent::Replaying | CardEvent::ToCard) => {
                if self.state != State::Lobby {
                    self.go(ctx, State::Lobby);
                }
            }
            _ => {}
        }
        self.announcer.update(ctx);
        match self.state {
            State::Lobby => self.lobby(ctx),
            State::Playing => self.playing(ctx),
            State::Results => self.results(ctx),
        }
        self.run_popper(ctx);
        self.animate_popper(ctx);
        self.update_buckets(ctx);
        self.move_popcorn(ctx);
        self.catch_popcorn(ctx);
        self.update_piles(ctx);
        self.animate_effects(ctx);
        self.twinkle(ctx);
    }
}

impl Popcorn {
    // ---- screens ----------------------------------------------------------

    fn go(&mut self, ctx: &mut Ctx, next: State) {
        self.exit(ctx);
        self.state = next;
        self.enter(ctx, next);
    }

    fn exit(&mut self, ctx: &mut Ctx) {
        let screen = core::mem::take(&mut self.screen);
        for n in screen.nodes {
            ctx.despawn(n);
        }
        match self.state {
            State::Playing => {
                // Announcements and team badges belong to the round.
                self.announcer.clear(ctx);
                for n in self.team_badges.drain(..) {
                    ctx.despawn(n);
                }
            }
            State::Results => {
                self.faded = false;
                ctx.avatar_fade(false);
                // (The card puts the core's end band away.)
            }
            _ => {}
        }
    }

    fn label(
        &mut self,
        ctx: &mut Ctx,
        text: &str,
        size: f32,
        color: Color,
        outline: f32,
        pos: Vec2,
        z: f32,
    ) -> Node {
        let n = ctx.spawn_text(text, size, color, outline, None, Tf::at_v(pos, z));
        self.screen.nodes.push(n);
        n
    }

    fn mesh_node(&mut self, ctx: &mut Ctx, mesh: MeshId, tf: Tf) -> Node {
        let n = ctx.spawn_mesh(mesh, None, tf);
        self.screen.nodes.push(n);
        n
    }

    fn bob(
        &mut self,
        ctx: &mut Ctx,
        text: &str,
        size: f32,
        color: Color,
        outline: f32,
        pos: Vec2,
        z: f32,
        phase: f32,
    ) {
        let n = self.label(ctx, text, size, color, outline, pos, z);
        self.screen.bobs.push(Bob {
            node: n,
            base: pos,
            z,
            phase,
        });
    }

    fn enter(&mut self, ctx: &mut Ctx, state: State) {
        match state {
            State::Lobby => self.spawn_lobby(ctx),
            State::Playing => self.spawn_hud(ctx),
            State::Results => self.spawn_results(ctx),
        }
    }

    // ---- behind the card --------------------------------------------------

    /// Behind the Play Card (the title, the goal line and the ready check
    /// are the card's; the seats and the count-in the core's): the popper
    /// idles on the shelf, and anyone can try a bucket.
    fn spawn_lobby(&mut self, ctx: &mut Ctx) {
        // Between rounds, look for every possible player so anyone can join.
        ctx.wanted_poses(MAX_PLAYERS);
        self.scores = Scores::default();
        self.popper.on = false;
        self.popper.park(400.0, -1.0);
        self.popper.idle_rate = 0.5;
        ctx.ambient(0.3);
    }

    fn lobby(&mut self, ctx: &mut Ctx) {
        // A chime as each player sits down.
        for slot in 0..MAX_PLAYERS {
            let now = ctx.player(slot).is_some();
            if now && !self.seated[slot] {
                ctx.sound("core:join", 0.5);
            }
            self.seated[slot] = now;
        }
    }

    /// Everyone was ready and the core's count-in ran: the round begins.
    /// (The card has put the seats in the round.)
    fn begin_round(&mut self, ctx: &mut Ctx) {
        self.go(ctx, State::Playing);
        self.clock = 0.0;
        self.scores = Scores::default();
        self.round = Round::new();
        self.goal = goal_for(1);
        self.participants = [false; MAX_PLAYERS];
        self.popper.on = true;
        self.popper.reset_round();
        let facing = if self.popper.x > 0.0 { -1.0 } else { 1.0 };
        self.popper.park(0.0, facing);
        self.popper.idle_rate = 0.0;
        ctx.ambient(0.2);
        self.clear_popcorn(ctx);
        ctx.sound("core:go", 0.6);
        self.announcer.say(ctx, "POP!", gold(), 280.0, -60.0, 0.9);
    }

    // ---- round ------------------------------------------------------------

    fn spawn_hud(&mut self, ctx: &mut Ctx) {
        self.mesh_node(ctx, self.meshes.sign, Tf::at(0.0, HUD_Y, z::HUD));
        let timer = self.label(
            ctx,
            "60",
            76.0,
            cream(),
            4.0,
            Vec2::new(0.0, HUD_Y - 2.0),
            z::HUD + 0.5,
        );
        self.screen.timer = Some((timer, 60, false));

        let y = HUD_Y;
        self.mesh_node(ctx, self.meshes.frame, Tf::at(0.0, 0.0, z::HUD));
        let fill = self.mesh_node(
            ctx,
            self.meshes.fill,
            Tf::at(METER_LEFT, y, z::HUD + 0.1).scaled_xy(Vec2::new(0.0, 1.0)),
        );
        self.screen.fill = Some((fill, 0.0));
        self.mesh_node(
            ctx,
            self.meshes.tub_icon,
            Tf::at(METER_LEFT - 30.0, y + 36.0, z::HUD + 0.3).scaled(0.42),
        );
        let total = self.label(
            ctx,
            "0",
            46.0,
            Color::WHITE,
            4.0,
            Vec2::new(METER_LEFT - 30.0, y - 6.0),
            z::HUD + 0.6,
        );
        self.screen.total = Some((total, 0));
        self.label(
            ctx,
            "Fill the family tub!",
            34.0,
            cream(),
            3.0,
            Vec2::new(METER_LEFT + METER_WIDTH * 0.5, y - 52.0),
            z::HUD,
        );
    }

    fn playing(&mut self, ctx: &mut Ctx) {
        // Who is playing: their badge joins the team row, and the tub's
        // goal grows with the team.
        let slots: Vec<usize> = ctx.players().map(|b| b.slot).collect();
        for slot in slots {
            if self.participants[slot] {
                continue;
            }
            self.participants[slot] = true;
            let count = self.participants.iter().filter(|p| **p).count();
            self.goal = self.goal.max(goal_for(count));
            // Start option "goal=<points>": a fixed tub size (tuning).
            if let Some(g) = ctx.arg("goal").and_then(|g| g.parse().ok()) {
                self.goal = g;
            }
            let n = ctx.spawn_mesh(
                self.meshes.small_badges[slot],
                None,
                Tf::at(330.0 + slot as f32 * 105.0, HUD_Y, z::HUD),
            );
            self.team_badges.push(n);
        }

        // The round: ends when time is up, or shortly after the tub fills.
        let dt = ctx.dt();
        if self.round.finish_in.is_none() && self.scores.team() >= self.goal {
            self.round.finish_in = Some(FULL_TUB_ENDS_AFTER_SECS);
        }
        if let Some(left) = self.round.finish_in.as_mut() {
            *left -= dt;
        } else {
            let before = self.round.remaining.ceil() as i32;
            self.round.remaining = (self.round.remaining - dt).max(0.0);
            let after = self.round.remaining.ceil() as i32;
            if after != before && (1..=10).contains(&after) {
                ctx.sound("core:tick", if after <= 5 { 0.6 } else { 0.4 });
                if after == 10 {
                    self.announcer
                        .say(ctx, "10 seconds to go!", coral(), 110.0, 40.0, 1.6);
                }
            }
        }
        let tub_full = self.round.finish_in.is_some_and(|left| left <= 0.0);
        if tub_full || self.round.remaining <= 0.0 {
            if !tub_full {
                ctx.sound("core:whistle", 0.6);
            }
            let players = self.participants.iter().filter(|p| **p).count();
            let line = format!(
                "round over: {players} players, {} s, served {}, caught {}, points {}/{}{}",
                (ROUND_SECS - self.round.remaining).round(),
                self.popper.served,
                self.scores.caught.iter().sum::<u32>(),
                self.scores.team(),
                self.goal,
                if tub_full { ", tub full" } else { "" }
            );
            ctx.log(&line);
            self.go(ctx, State::Results);
            return;
        }
        self.update_hud(ctx);
    }

    fn update_hud(&mut self, ctx: &mut Ctx) {
        let dt = ctx.dt();
        if let Some((timer, shown, urgent)) = self.screen.timer.as_mut() {
            let secs = self.round.remaining.ceil() as u32;
            if secs != *shown {
                *shown = secs;
                ctx.set_text(*timer, &secs.to_string());
            }
            let now_urgent = secs <= 10;
            if now_urgent != *urgent {
                *urgent = now_urgent;
                ctx.set_text_color(*timer, if now_urgent { coral() } else { cream() });
            }
            if now_urgent {
                let beat = 1.0 + 0.12 * (1.0 - self.round.remaining.fract()).powi(3);
                ctx.set_transform(*timer, Tf::at(0.0, HUD_Y - 2.0, z::HUD + 0.5).scaled(beat));
            }
        }
        let team = self.scores.team();
        let share = (team as f32 / self.goal as f32).min(1.0);
        if let Some((fill, scale)) = self.screen.fill.as_mut() {
            // Ease towards the new level so each catch visibly pours in.
            let want = share * METER_WIDTH;
            let next = *scale + (want - *scale) * (dt * 8.0).min(1.0);
            if (next - *scale).abs() > 0.01 {
                *scale = next;
                ctx.set_transform(
                    *fill,
                    Tf::at(METER_LEFT, HUD_Y, z::HUD + 0.1).scaled_xy(Vec2::new(next, 1.0)),
                );
            }
        }
        if let Some((total, shown)) = self.screen.total.as_mut() {
            if *shown != team {
                *shown = team;
                ctx.set_text(*total, &team.to_string());
            }
        }
        // The shared goal reached: one cheer (no stars or milestones on the
        // way, so nothing is ever shown unearned).
        if !self.screen.full_cheered && team >= self.goal {
            self.screen.full_cheered = true;
            ctx.sound("core:combo", 0.6);
            self.announcer
                .say(ctx, "The tub is full!", gold(), 120.0, 40.0, 1.6);
        }
    }

    // ---- results ----------------------------------------------------------

    /// A friendly award for each player: everyone gets one, each from what
    /// they did themselves, never from who did most ("most golden" and
    /// "most caught" would rank the players). Each
    /// award goes to one player, in seat order.
    fn awards(&self, players: &[usize]) -> Vec<(usize, &'static str)> {
        let s = &self.scores;
        if let [only] = players {
            return vec![(*only, "Popcorn Star")];
        }
        let earned = |p: usize| -> [Option<&'static str>; 3] {
            [
                (s.golden[p] > 0).then_some("Golden Grabber"),
                (s.best_streak[p] >= 5).then_some("Steady Hands"),
                (s.caught[p] > 0).then_some("Busy Bucket"),
            ]
        };
        let extras = [
            "Super Stretcher",
            "Popcorn Pal",
            "Happy Helper",
            "Snack Hero",
        ];
        let mut out: Vec<(usize, &'static str)> = Vec::new();
        for &p in players {
            let taken = |name: &str, out: &Vec<(usize, &str)>| out.iter().any(|(_, n)| *n == name);
            let name = earned(p)
                .into_iter()
                .flatten()
                .find(|n| !taken(n, &out))
                .or_else(|| extras.into_iter().find(|n| !taken(n, &out)))
                .unwrap_or("Popcorn Pal");
            out.push((p, name));
        }
        out
    }

    fn spawn_results(&mut self, ctx: &mut Ctx) {
        self.clock = 0.0;
        self.popper.on = false;
        // Out of the way, on the left end of the shelf.
        self.popper.park(-560.0, 1.0);
        self.popper.idle_rate = 0.0;
        ctx.ambient(0.3);
        ctx.sound("core:cheer", 0.45);
        ctx.sound("core:fanfare", 0.5);
        self.faded = true;
        ctx.avatar_fade(true);
        self.clear_popcorn(ctx);

        // The cheer, the family tub heaped with everything the team caught,
        // and what they caught together. No stars or grade.
        let team = self.scores.team();
        self.bob(
            ctx,
            headline(team >= self.goal),
            112.0,
            gold(),
            8.0,
            Vec2::new(0.0, 372.0),
            z::OVERLAY,
            0.0,
        );
        let mut glow = Shape::new();
        glow.glow(
            Vec2::ZERO,
            Vec2::splat(230.0),
            Color::srgba(1.0, 0.85, 0.3, 0.35),
            Color::srgba(1.0, 0.7, 0.2, 0.0),
        );
        let glow = ctx.mesh(&glow, false);
        self.mesh_node(ctx, glow, Tf::at(0.0, 110.0, z::HUD));
        let mut tub = Shape::new();
        art::podium_bucket(&mut tub, gold(), (team * 48 / self.goal.max(1)) as i32);
        let tub = ctx.mesh(&tub, false);
        self.mesh_node(ctx, tub, Tf::at(0.0, 70.0, z::HUD + 0.2).scaled(1.25));
        let players: Vec<usize> = (0..MAX_PLAYERS).filter(|&s| self.participants[s]).collect();
        let caught: u32 = self.scores.caught.iter().sum();
        if let Some(line) = caught_line(caught, players.len()) {
            self.label(
                ctx,
                &line,
                54.0,
                Color::WHITE,
                5.0,
                Vec2::new(0.0, -170.0),
                z::HUD + 0.5,
            );
        }

        // Everyone's award card, in player order.
        let list = self.awards(&players);
        let n = list.len().max(1) as f32;
        for (i, (slot, award)) in list.iter().enumerate() {
            let x = (i as f32 - (n - 1.0) * 0.5) * 390.0;
            let y = -330.0;
            let color = PLAYER_COLORS[*slot];
            let mut card = Shape::new();
            card.rounded_rect(Vec2::new(x, y), Vec2::new(360.0, 130.0), 30.0, ink(), ink());
            card.rounded_rect(
                Vec2::new(x, y),
                Vec2::new(350.0, 120.0),
                26.0,
                mix(color, Color::WHITE, 0.3),
                shade(color, 0.7),
            );
            card.circle(
                Vec2::new(x - 120.0, y),
                42.0,
                Color::srgba(1.0, 1.0, 1.0, 0.92),
            );
            star(&mut card, Vec2::new(x - 120.0, y), 34.0, color);
            let card = ctx.mesh(&card, false);
            self.mesh_node(ctx, card, Tf::at(0.0, 0.0, z::HUD));
            self.label(
                ctx,
                award,
                34.0,
                Color::WHITE,
                4.0,
                Vec2::new(x + 42.0, y + 18.0),
                z::HUD + 0.5,
            );
            // (Who it is, not how many: the counts read as a comparison.)
            let detail = player_name(*slot).to_string();
            self.label(
                ctx,
                &detail,
                30.0,
                cream(),
                3.0,
                Vec2::new(x + 45.0, y - 26.0),
                z::HUD + 0.5,
            );
        }
        // (No end buttons or time-out of its own: the card's end band.)
    }

    fn results(&mut self, ctx: &mut Ctx) {
        let before = self.clock;
        self.clock += ctx.dt();
        if before < END_BAND_AFTER_SECS && self.clock >= END_BAND_AFTER_SECS {
            // The core's KEEP PLAYING / GO BACK, once the celebration has
            // had its moment.
            self.card.round_over(ctx);
        }
        for b in &self.screen.bobs {
            b.update(ctx);
        }
    }

    // ---- the popper -------------------------------------------------------

    fn run_popper(&mut self, ctx: &mut Ctx) {
        let dt = ctx.dt();
        let playing = self.state == State::Playing;
        let hum = if self.popper.on { 0.22 } else { 0.0 };
        if self.hum != hum {
            self.hum = hum;
            ctx.hum(hum);
        }
        let rng = &mut self.popper_rng;
        let p = &mut self.popper;
        p.pulse = (p.pulse - dt * 5.0).max(0.0);

        // Scoot along the shelf towards the target, with little hops.
        let dx = p.target_x - p.x;
        let speed = if p.on { 230.0 } else { 400.0 };
        p.x += dx.clamp(-speed * dt, speed * dt);
        p.hop = if dx.abs() > 2.0 {
            p.hop + dt * 9.0
        } else {
            0.0
        };
        if playing && dx.abs() < 4.0 && rng.f32() < dt * 0.3 {
            p.target_x = rng.range(-SHELF_HALF_WIDTH * 0.35, SHELF_HALF_WIDTH * 0.35);
        }

        let rate = if playing && self.round.finishing() {
            0.0
        } else if playing {
            batch_rate(self.round.progress()) * crowd(ctx.player_count())
        } else {
            p.idle_rate
        };
        if playing {
            p.butter += dt / BUTTER_FILL_SECS;
            if p.butter >= 1.0 && self.round.remaining > BUTTER_RUSH_SECS + 1.0 {
                p.butter = 0.0;
                p.rush = BUTTER_RUSH_SECS;
                ctx.sound("core:combo", 0.55);
                self.announcer
                    .say(ctx, "BUTTER RUSH!", gold(), 130.0, 40.0, 1.8);
            }
            p.rush = (p.rush - dt).max(0.0);
        }
        if rate <= 0.0 {
            return;
        }
        p.next_pop -= dt;
        if p.next_pop > 0.0 {
            return;
        }

        // Take turns: serve each player a few pieces, near their bucket.
        let active: Vec<(usize, Vec2)> = self
            .buckets
            .iter()
            .enumerate()
            .filter(|(_, b)| b.active)
            .map(|(s, b)| (s, b.rim_center))
            .collect();
        let target = if active.is_empty() {
            None
        } else {
            if p.serve_left == 0 || !active.iter().any(|(s, _)| *s == p.serving) {
                let next = active
                    .iter()
                    .find(|(s, _)| *s > p.serving)
                    .or(active.first())
                    .map(|(s, _)| *s)
                    .unwrap();
                p.serving = next;
                p.serve_left = 2 + rng.below(3);
            }
            p.serve_left -= 1;
            active
                .iter()
                .find(|(s, _)| *s == p.serving)
                .map(|(_, v)| *v)
        };
        let spread = if playing {
            aim_spread(self.round.progress())
        } else {
            190.0
        };
        let reach = ctx.field().x * 0.5 - BUCKET_TOP_HALF * 0.6;
        let aim =
            target.map(|t| Vec2::new((t.x + rng.range(-spread, spread)).clamp(-reach, reach), t.y));
        if let Some(aim) = aim {
            let side = if aim.x >= p.x { 1.0 } else { -1.0 };
            if side != p.facing {
                p.facing = side;
                p.next_pop = 0.3;
                return;
            }
        }
        if p.volley > 0 {
            p.volley -= 1;
            p.next_pop = 0.12;
        } else {
            p.next_pop = rng.range(0.6, 1.4) / rate;
            if playing && rng.f32() < 0.1 {
                p.volley = 2 + rng.below(2);
            }
        }

        let kernel = if p.rush > 0.0 {
            if rng.f32() < 0.65 {
                Kernel::Golden
            } else {
                Kernel::Plain
            }
        } else if rng.f32() < 0.08 {
            Kernel::Golden
        } else {
            Kernel::Plain
        };
        let facing = p.facing;
        let mouth = Vec2::new(p.x, SHELF_Y) + Vec2::new(MOUTH.x * facing, MOUTH.y) * SCALE;
        let lob = if playing {
            260.0 + 140.0 * self.round.progress()
        } else {
            260.0
        };
        let vel = match aim {
            Some(aim) => launch_towards(mouth, aim, rng.range(60.0, lob)),
            None => Vec2::new(facing * rng.range(160.0, 640.0), rng.range(-40.0, 330.0)),
        };
        if playing {
            p.served += 1;
        }
        p.pulse = 1.0;
        let pop = ["core:pop", "core:pop2", "core:pop3"][(rng.f32() * 3.0) as usize % 3];
        ctx.sound(pop, if playing { 0.5 } else { 0.25 });
        self.spawn_popped(ctx, mouth, vel, kernel);
    }

    fn animate_popper(&mut self, ctx: &mut Ctx) {
        let dt = ctx.dt();
        let t = ctx.time();
        let p = &mut self.popper;
        p.shown_facing += (p.facing - p.shown_facing).clamp(-dt * 8.0, dt * 8.0);
        let buzz = if p.on {
            Vec2::new((t * 61.0).sin(), (t * 47.0).cos()) * 1.6
        } else {
            Vec2::ZERO
        };
        let hop = p.hop.sin().abs() * 7.0;
        ctx.set_transform(
            p.root,
            Tf::at(p.x + buzz.x, SHELF_Y + buzz.y + hop, Z_POPPER)
                .scaled_xy(Vec2::new(SCALE * p.shown_facing, SCALE)),
        );
        let pulse = p.pulse;
        if pulse > 0.0 || p.on {
            ctx.set_transform(
                p.body,
                Tf::IDENTITY.scaled_xy(Vec2::new(1.0 + 0.03 * pulse, 1.0 + 0.05 * pulse)),
            );
        }
        for &(node, home, phase) in &p.inner {
            let (jiggle, rot) = if p.on {
                (
                    (t * 14.0 + phase).sin() * 4.0 + pulse * 9.0,
                    (t * 9.0 + phase).sin() * 0.3,
                )
            } else {
                (0.0, 0.0)
            };
            ctx.set_transform(
                node,
                Tf::at(home.x, home.y + jiggle.max(-2.0), 0.1).rotated(rot),
            );
        }
        let fill = if p.rush > 0.0 {
            p.rush / BUTTER_RUSH_SECS
        } else {
            p.butter
        };
        ctx.set_transform(
            p.butter_level,
            Tf::at(-12.0, 324.0, 0.3).scaled_xy(Vec2::new(1.0, fill.clamp(0.0, 1.0))),
        );
    }

    // ---- popcorn and buckets ----------------------------------------------

    fn spawn_popped(&mut self, ctx: &mut Ctx, pos: Vec2, vel: Vec2, kernel: Kernel) {
        let rng = &mut self.spawn_rng;
        let choices: Vec<MeshId> = self
            .meshes
            .pieces
            .iter()
            .filter(|(k, _)| *k == kernel)
            .map(|(_, m)| *m)
            .collect();
        let mesh = choices[rng.below(choices.len() as u32) as usize];
        let spin = rng.range(-4.0, 4.0);
        let phase = rng.range(0.0, 6.0);
        let z = Z_POPCORN + rng.range(0.0, 1.0);
        let node = ctx.spawn_mesh(mesh, None, Tf::at_v(pos, z).scaled(0.4));
        // Bots (desktop simulator) chase popcorn.
        ctx.bot_target(node);
        self.pieces.push(Piece {
            node,
            pos,
            z,
            vel,
            spin,
            rot: 0.0,
            scale: 0.4,
            kernel,
            phase,
        });
    }

    fn clear_popcorn(&mut self, ctx: &mut Ctx) {
        for p in self.pieces.drain(..) {
            ctx.despawn(p.node);
        }
        for e in self.effects.drain(..) {
            ctx.despawn(e.node);
        }
    }

    fn update_buckets(&mut self, ctx: &mut Ctx) {
        let dt = ctx.dt();
        let half = ctx.field() * 0.5;
        // Results show the podium bucket instead.
        let shown = self.state != State::Results;
        for (slot, bucket) in self.buckets.iter_mut().enumerate() {
            bucket.bounce = (bucket.bounce - dt * 5.0).max(0.0);
            let hands = ctx.player(slot).filter(|_| shown).map(|b| {
                (
                    b.joint(landmark::LEFT_WRIST),
                    b.joint(landmark::RIGHT_WRIST),
                    anchor(&b),
                )
            });
            let Some((left, right, anchor)) = hands else {
                bucket.active = false;
                if bucket.shown {
                    bucket.shown = false;
                    ctx.set_visible(bucket.node, false);
                }
                continue;
            };
            let (center, tilt) = match (left, right) {
                (Some(a), Some(b)) => {
                    let (l, r) = if a.x <= b.x { (a, b) } else { (b, a) };
                    let d = r - l;
                    ((l + r) * 0.5, d.y.atan2(d.x).clamp(-MAX_TILT, MAX_TILT))
                }
                (Some(hand), None) | (None, Some(hand)) => (hand, 0.0),
                (None, None) => (anchor, 0.0),
            };
            let center = center + Vec2::from_angle(tilt).perp() * 18.0;
            let margin = Vec2::new(BUCKET_TOP_HALF * 0.6, 40.0);
            let center = center.clamp(-half + margin, half - margin);
            bucket.active = left.is_some() || right.is_some();
            bucket.rim_center = center;
            bucket.tilt = tilt;
            let b = bucket.bounce;
            let spring = (b * core::f32::consts::PI * 2.0).sin() * b;
            let tf = Tf::at_v(center, Z_BUCKET + slot as f32 * 0.5)
                .rotated(tilt)
                .scaled_xy(Vec2::new(1.0 + 0.08 * spring, 1.0 - 0.1 * spring));
            ctx.set_transform(bucket.node, tf);
            if !bucket.shown {
                bucket.shown = true;
                ctx.set_visible(bucket.node, true);
            }
        }
    }

    fn move_popcorn(&mut self, ctx: &mut Ctx) {
        let dt = ctx.dt();
        let t = ctx.time();
        self.pieces.retain_mut(|piece| {
            piece.vel.y = (piece.vel.y - GRAVITY * dt).max(-TERMINAL_FALL);
            piece.vel.x *= 1.0 - AIR_DRAG_X * dt;
            let flutter = (t * 3.0 + piece.phase).sin() * FLUTTER;
            piece.pos.x += (piece.vel.x + flutter) * dt;
            piece.pos.y += piece.vel.y * dt;
            piece.rot += piece.spin * dt;
            // Pop out of the chute small, then full size.
            piece.scale = (piece.scale + dt * 5.0).min(1.0);
            if piece.pos.y < -640.0 {
                ctx.despawn(piece.node);
                return false;
            }
            ctx.set_transform(
                piece.node,
                Tf::at_v(piece.pos, piece.z)
                    .rotated(piece.rot)
                    .scaled(piece.scale),
            );
            true
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_effect(
        &mut self,
        ctx: &mut Ctx,
        mesh: MeshId,
        at: Vec2,
        vel: Vec2,
        life: f32,
        gravity: f32,
        grow: f32,
    ) {
        let node = ctx.spawn_mesh(mesh, None, Tf::at_v(at, z::EFFECT));
        self.effects.push(Effect {
            node,
            pos: at,
            z: z::EFFECT,
            vel,
            rot: 0.0,
            life,
            max_life: life,
            spin: vel.x * 0.02,
            gravity,
            grow,
            text: None,
        });
    }

    /// Rising popup text.
    fn spawn_popup(&mut self, ctx: &mut Ctx, text: &str, color: Color, at: Vec2, size: f32) {
        let z = z::EFFECT + 1.0;
        // Plain text with a dark drop shadow (a child), both fading out.
        let node = ctx.spawn_text(text, size, color, 0.0, None, Tf::at_v(at, z));
        let shadow = ctx.spawn_text(
            text,
            size,
            shadow_color(),
            0.0,
            Some(node),
            Tf::at(3.0, -4.0, -0.01),
        );
        self.effects.push(Effect {
            node,
            pos: at,
            z,
            vel: Vec2::new(0.0, 110.0),
            rot: 0.0,
            life: 0.9,
            max_life: 0.9,
            spin: 0.0,
            gravity: 0.0,
            grow: 0.0,
            text: Some((color, shadow)),
        });
    }

    fn catch_popcorn(&mut self, ctx: &mut Ctx) {
        let now = ctx.time();
        let scoring = self.state == State::Playing;
        let mut caught = Vec::new();
        self.pieces.retain(|piece| {
            if piece.vel.y > 0.0 {
                return true; // still rising out of the chute
            }
            for (slot, bucket) in self.buckets.iter_mut().enumerate() {
                if !bucket.active {
                    continue;
                }
                let local = Vec2::from_angle(-bucket.tilt).rotate(piece.pos - bucket.rim_center);
                if !(local.x.abs() < BUCKET_TOP_HALF - 6.0 && local.y < 14.0 && local.y > -34.0) {
                    continue;
                }
                bucket.bounce = 1.0;
                caught.push((piece.node, slot, bucket.rim_center, piece.kernel));
                return false;
            }
            true
        });
        for (node, slot, rim, kernel) in caught {
            ctx.despawn(node);
            let gap = now - self.last_catch[slot];
            self.last_catch[slot] = now;
            let combo = if scoring && gap < COMBO_GAP_SECS {
                self.scores.streak[slot] + 1
            } else {
                1
            };
            let points = if kernel == Kernel::Golden { 3 } else { 1 };
            if scoring {
                self.scores.add(slot, points, kernel, combo);
            }
            ctx.sound("core:catch", 0.55);
            if kernel == Kernel::Golden {
                ctx.sound("core:golden", 0.5);
                for _ in 0..6 {
                    let v = Vec2::from_angle(self.catch_rng.range(0.3, 2.8))
                        * self.catch_rng.range(150.0, 320.0);
                    self.spawn_effect(
                        ctx,
                        self.meshes.sparkle,
                        rim + Vec2::Y * 20.0,
                        v,
                        0.6,
                        300.0,
                        -0.8,
                    );
                }
            }
            for _ in 0..3 {
                let v = Vec2::new(
                    self.catch_rng.range(-140.0, 140.0),
                    self.catch_rng.range(160.0, 300.0),
                );
                self.spawn_effect(
                    ctx,
                    self.meshes.crumb,
                    rim + Vec2::Y * 10.0,
                    v,
                    0.55,
                    900.0,
                    0.0,
                );
            }
            if scoring {
                let color = if kernel == Kernel::Golden {
                    gold()
                } else {
                    Color::WHITE
                };
                self.spawn_popup(
                    ctx,
                    &format!("+{points}"),
                    color,
                    rim + Vec2::new(0.0, 70.0),
                    54.0,
                );
                if combo % 5 == 0 {
                    ctx.sound("core:combo", 0.5);
                    self.spawn_popup(
                        ctx,
                        &format!("{combo} in a row!"),
                        gold(),
                        rim + Vec2::new(0.0, 130.0),
                        46.0,
                    );
                }
            }
        }
        if scoring {
            // A streak ends after a gap without catches.
            for slot in 0..MAX_PLAYERS {
                if now - self.last_catch[slot] > COMBO_GAP_SECS && self.scores.streak[slot] != 0 {
                    self.scores.streak[slot] = 0;
                }
            }
        }
    }

    fn update_piles(&mut self, ctx: &mut Ctx) {
        for (slot, bucket) in self.buckets.iter_mut().enumerate() {
            let points = self.scores.points[slot];
            for (node, threshold, shown) in bucket.piles.iter_mut() {
                let want = points >= *threshold;
                if want != *shown {
                    *shown = want;
                    ctx.set_visible(*node, want);
                }
            }
        }
    }

    fn animate_effects(&mut self, ctx: &mut Ctx) {
        let dt = ctx.dt();
        self.effects.retain_mut(|e| {
            e.life -= dt;
            if e.life <= 0.0 {
                ctx.despawn(e.node);
                return false;
            }
            e.vel.y -= e.gravity * dt;
            e.pos += e.vel * dt;
            e.rot += e.spin * dt;
            let k = e.life / e.max_life;
            let age = 1.0 - k;
            let s = if let Some((color, shadow)) = e.text {
                // Text: pop in large, settle, fade out over the last third.
                let alpha = (k * 3.0).min(1.0);
                if alpha < 1.0 {
                    ctx.set_text_color(e.node, color.with_alpha(color.alpha() * alpha));
                    ctx.set_text_color(shadow, shadow_color().with_alpha(0.85 * alpha));
                }
                if age < 0.15 {
                    1.0 + (0.15 - age) * 3.0
                } else {
                    1.0
                }
            } else {
                (1.0 + e.grow * age).max(0.05) * k.sqrt()
            };
            ctx.set_transform(e.node, Tf::at_v(e.pos, e.z).rotated(e.rot).scaled(s));
            true
        });
    }

    fn twinkle(&mut self, ctx: &mut Ctx) {
        let t = ctx.time();
        for &(node, pos, phase) in &self.bulbs {
            // A chase pattern: a bright wave travels along the marquee.
            let k = 0.78 + 0.3 * ((t * 3.0 - phase).sin() * 0.5 + 0.5);
            ctx.set_transform(node, Tf::at_v(pos, z::STAGE_FRONT + 0.2).scaled(k));
        }
    }
}

export_game!(Popcorn);

#[cfg(test)]
mod card_tests {
    use super::*;
    use dadtainment_sdk::playcard::{Phase, Rail};
    use dadtainment_sdk::protocol::READY_HANDS;

    #[test]
    fn the_play_card_has_no_steps_just_the_ready_check() {
        let mut card = play_card();
        let rail = card.rail();
        // Nothing to choose: no steps, so no carousel, no difficulty, no
        // grown-ups' chip; everyone's raised hand starts the round.
        assert!(rail.steps.is_empty());
        assert!(rail.live_steps().is_empty());
        assert_eq!(rail.phase(), Phase::Ready);
        assert_eq!(rail.ready_mode(), READY_HANDS);
        assert!(rail.chips().is_empty());
        assert_eq!(card.setting_value("lights"), None);
        // A second visit (express) is the same ready check.
        let mut rail = Rail::new(Vec::new());
        rail.begin(true);
        assert_eq!(rail.phase(), Phase::Ready);
        assert_eq!(rail.ready_mode(), READY_HANDS);
        // Suggesting an answer to a step it doesn't have changes nothing.
        card.suggest("level", "wild");
        assert_eq!(card.answer("level"), None);
    }

    #[test]
    fn the_ready_check_is_the_same_for_one_to_four_players() {
        // Popcorn Party is the one game for up to four: with no steps
        // there is nothing per player, so every seat count is just ready.
        for n in 1..=MAX_PLAYERS {
            let mut rail = Rail::new(Vec::new());
            rail.seated = core::array::from_fn(|s| s < n);
            rail.held = Some(n);
            rail.begin(false);
            rail.settle();
            assert_eq!(rail.phase(), Phase::Ready, "{n} players");
            assert_eq!(rail.ready_mode(), READY_HANDS, "{n} players");
        }
    }

    #[test]
    fn the_goal_line_is_short_enough_to_clear_the_title() {
        assert!(GOAL.chars().count() <= 40);
    }

    #[test]
    fn the_results_celebrate_the_shared_tub_with_no_grade() {
        // The cheer is about what was made, never a rating.
        assert_eq!(headline(true), "Tub full!");
        assert_eq!(headline(false), "Movie night is ready!");
        // The shared catch: "together" only with two or more; never a "0".
        assert_eq!(
            caught_line(42, 3).as_deref(),
            Some("42 pieces of popcorn, caught together!")
        );
        assert_eq!(
            caught_line(42, 1).as_deref(),
            Some("You caught 42 pieces of popcorn!")
        );
        assert_eq!(
            caught_line(1, 1).as_deref(),
            Some("You caught 1 piece of popcorn!")
        );
        assert_eq!(caught_line(0, 2), None);
    }
}
