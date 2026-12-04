//! The Play Card as drawn: the same layout in every game.
//!
//! ```text
//! TITLE (top left)        [earlier answers as chips]           [GAMES]
//! [GROWN-UPS]              One goal line
//!                          (the question, on a rail of 2+ steps)
//!          ‹ [side]   [ MIDDLE = THE PICK ]   [side] ›     <- the band
//!                     one "how" line
//!     (the players; on a per-player step, each one's cards in a row at
//!      their chest, in their own half, and a ghost of them to reach with)
//!                  core: spots, "Raise a hand", "Starting in 3"
//! ```
//!
//! Express (a game played before this session, with two steps or more):
//! the band holds the answers as chips; one raised hand plays the same
//! again, holding a chip reopens its step. A single step is its own
//! express: its live carousel opens on the remembered answer. No speech
//! anywhere on the card.

use super::Opt;
use super::rail::{Moved, Phase, Rail, Step, StepKind};
use crate::carousel::{Carousel, CarouselEvent, CarouselStyle};
use crate::protocol::{MAX_PLAYERS, op};
use crate::ui::{Bob, PLAYER_COLORS, cream, gold, hold, ink, player_light, z};
use crate::{Color, Ctx, Node, Shape, Tf, Vec2, ellipse_points, landmark as lm, mix, shade};

/// The "how" line's area for the core's marks to keep off (32 px text, a
/// generous width per letter; nothing when empty).
fn how_size(text: &str) -> Vec2 {
    let n = text.chars().count() as f32;
    if n == 0.0 {
        Vec2::ZERO
    } else {
        Vec2::new(n * 17.0 + 40.0, 50.0)
    }
}

/// A title line `k` (top left): its centre, text size and width. 124 px,
/// smaller only so a long word stays within TITLE_WIDTH; its left edge
/// TITLE_LEFT in from the screen's (each line a little further in).
fn title_line(half: Vec2, k: usize, text: &str) -> (Vec2, f32, f32) {
    // (The display font: about 0.66 em a letter, generously.)
    let n = text.chars().count().max(1) as f32;
    let size = 124.0f32.min(TITLE_WIDTH / (0.66 * n));
    let width = 0.66 * n * size;
    (
        Vec2::new(
            -half.x + TITLE_LEFT + 40.0 * k as f32 + width * 0.5,
            445.0 - 110.0 * k as f32,
        ),
        size,
        width,
    )
}

/// A ring between two radii, open in the middle.
fn ring(s: &mut Shape, outer: f32, inner: f32, color: Color) {
    let (o, i) = (
        ellipse_points(Vec2::ZERO, Vec2::splat(outer), 36),
        ellipse_points(Vec2::ZERO, Vec2::splat(inner), 36),
    );
    for k in 0..o.len() {
        let j = (k + 1) % o.len();
        s.quad([o[k], o[j], i[j], i[k]], [color; 4]);
    }
}

/// Where things sit (world units, 1080 high, origin at the centre).
const BAND_Y: f32 = 235.0;
const QUESTION_Y: f32 = 382.0;
const GOAL_Y: f32 = 432.0;
const CRUMB_Y: f32 = 492.0;
const HOW_Y: f32 = 52.0;
const CRUMB: Vec2 = Vec2::new(250.0, 64.0);
/// The grown-ups' chip: under the title, top left, out of a child's
/// hanging hand's way, and a longer hold than anything else.
const GROWN_CHIP: Vec2 = Vec2::new(230.0, 62.0);
const GROWN_Y: f32 = 205.0;
const GROWN_HOLD: f32 = 2.0;
/// The grown-ups' panel closes by itself after this long untouched (the
/// ready check is off while it's open: never left that way).
const PANEL_IDLE: f32 = 20.0;
/// Per-player cards: a row at the chest, never higher than this (clear of
/// the chips row, the goal line, the title and the GAMES chip).
const PICK_TOP: f32 = 300.0;
const PICK_LOW: f32 = -120.0;
/// The title's lines, top left: no wider than this, and this far in from
/// the screen's left edge.
const TITLE_WIDTH: f32 = 430.0;
const TITLE_LEFT: f32 = 46.0;
/// A row's clearance under the title and the grown-ups' chip.
const PICK_CLEAR: f32 = 30.0;
/// A row's outer cards stay this far inside the screen's edges (a TV's
/// overscan); between two players' rows, PICK_GAP.
const PICK_EDGE: f32 = 90.0;
const PICK_GAP: f32 = 30.0;
/// A per-player card at most this wide (alone, with the whole screen).
const PICK_MAX: f32 = 330.0;
/// A hand ring on its card sits this far up from the card's bottom (a
/// share of its height): the lower third, under the words.
const HAND_LOW: f32 = 0.2;
/// Alone on a per-player step this long (s) after the other player left,
/// a row glides once to the middle (solo gets the whole screen), over
/// ROW_GLIDE s.
const ALONE_CENTRE: f32 = 5.0;
/// A seat counts as held this long (s) after its player left view: the
/// core's own leave grace (seats.rs frees a seat after 5 s out of view).
const SEAT_GRACE: f32 = 5.0;
const ROW_GLIDE: f32 = 0.8;
/// The per-player step's one line, under each player's row.
const PICK_HOW: &str = "Hold your card to choose";
/// Autoplay (desktop renders, soak tests): a first visit turns each
/// earlier step's carousel once, then moves on. The last step isn't
/// turned: the core counts autoplay's bots as ready at once, so a turn
/// there would land mid count-in (the answer changing under "Starting
/// in 1", which no real player can do).
const AUTO_TURN: f32 = 1.0;
const AUTO_CHOOSE: f32 = 2.2;
const AUTO_PICK: f32 = 1.6;

/// The joints a ghost draws, and its bones between them.
const GHOST_JOINTS: [usize; 13] = [
    lm::NOSE,
    lm::LEFT_SHOULDER,
    lm::RIGHT_SHOULDER,
    lm::LEFT_ELBOW,
    lm::RIGHT_ELBOW,
    lm::LEFT_WRIST,
    lm::RIGHT_WRIST,
    lm::LEFT_HIP,
    lm::RIGHT_HIP,
    lm::LEFT_KNEE,
    lm::RIGHT_KNEE,
    lm::LEFT_ANKLE,
    lm::RIGHT_ANKLE,
];
/// Bones as indices into GHOST_JOINTS.
const GHOST_BONES: [(usize, usize); 12] = [
    (1, 2),
    (1, 3),
    (3, 5),
    (2, 4),
    (4, 6),
    (1, 7),
    (2, 8),
    (7, 8),
    (7, 9),
    (9, 11),
    (8, 10),
    (10, 12),
];

/// A grown-ups' setting: not a child's choice (the lights, a look), on a
/// small chip on the card, remembered for the session.
#[derive(Clone, Debug)]
pub struct Setting {
    pub key: String,
    pub label: String,
    pub options: Vec<Opt>,
    pub default: usize,
}

impl Setting {
    pub fn new(key: &str, label: &str) -> Setting {
        Setting {
            key: key.into(),
            label: label.into(),
            options: Vec::new(),
            default: 0,
        }
    }
    pub fn option(mut self, opt: Opt) -> Setting {
        self.options.push(opt);
        self
    }
    pub fn default(mut self, index: usize) -> Setting {
        self.default = index;
        self
    }
}

/// What the card says this frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardEvent {
    /// Play: everyone was ready and the core's count-in (with the start
    /// line) has run. The card is gone and the seats are in the round;
    /// read the answers ([`PlayCard::answer`], [`PlayCard::seat_answer`]).
    /// Also after KEEP PLAYING (the same setup again).
    Start,
    /// KEEP PLAYING was chosen: the core's count-in runs, then
    /// [`CardEvent::Start`]. Put the results away now.
    Replaying,
    /// An answer changed (the step's key): show it live behind the card.
    Changed(String),
    /// Back on the card: from play (the back choice). Reset the round; the
    /// card is showing.
    ToCard,
    /// A custom step is now the one being answered (its key): draw its
    /// content, then [`PlayCard::custom_answer`].
    Custom(String),
    /// A grown-ups' setting changed (its key).
    Setting(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// The card is up (the rail, or the summary).
    Card,
    Playing,
    /// The core's end band is up.
    Ended,
    /// KEEP PLAYING: the count-in again, then the same setup.
    Replay,
}

/// A card-shaped thing to hold: an option, a chip, a button.
struct Tile {
    node: Node,
    ring: Node,
    bar: Node,
    w: f32,
    h: f32,
    lit: bool,
    progress: f32,
}

impl Tile {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        ctx: &mut Ctx,
        parent: Option<Node>,
        pos: Vec2,
        size: Vec2,
        opt: &Opt,
        rim: Color,
        accent: Color,
        zz: f32,
    ) -> Tile {
        let r = (size.y * 0.16).clamp(12.0, 30.0);
        let mut frame = Shape::new();
        frame.glow(
            Vec2::new(0.0, -size.y * 0.08),
            size * 0.66,
            Color::srgba(0.0, 0.0, 0.0, 0.45),
            Color::srgba(0.0, 0.0, 0.0, 0.0),
        );
        frame.rounded_rect(Vec2::ZERO, size + Vec2::splat(14.0), r + 7.0, ink(), ink());
        frame.rounded_rect(
            Vec2::ZERO,
            size + Vec2::splat(8.0),
            r + 4.0,
            mix(rim, Color::WHITE, 0.25),
            shade(rim, 0.75),
        );
        frame.poly_vgrad(
            &Shape::rounded_rect_points(Vec2::ZERO, size, r),
            Color::srgb(0.14, 0.13, 0.18),
            Color::srgb(0.06, 0.05, 0.08),
        );
        let mut ring = Shape::new();
        ring.glow(
            Vec2::ZERO,
            size * 0.85,
            accent.with_alpha(0.32),
            accent.with_alpha(0.0),
        );
        let outer = Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(30.0), r + 15.0);
        let inner = Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(18.0), r + 9.0);
        let lit = mix(accent, Color::WHITE, 0.3);
        for i in 0..outer.len() {
            let j = (i + 1) % outer.len();
            ring.quad(
                [outer[i], outer[j], inner[j], inner[i]],
                [lit, lit, accent, accent],
            );
        }
        let mut bar = Shape::new();
        bar.rounded_rect(
            Vec2::new(0.5, 0.0),
            Vec2::new(1.0, 9.0),
            0.0,
            mix(accent, Color::WHITE, 0.4),
            accent,
        );
        let (frame, ring, bar) = (
            ctx.mesh(&frame, false),
            ctx.mesh(&ring, false),
            ctx.mesh(&bar, false),
        );
        let node = ctx.spawn_mesh(frame, parent, Tf::at_v(pos, zz));
        let ring = ctx.spawn_mesh(ring, Some(node), Tf::at(0.0, 0.0, -0.3));
        ctx.set_visible(ring, false);
        let has_image = opt.image.is_some();
        // (A picture fills the card nearly to its rim: a picture card reads
        // the same size as a card of words beside it.)
        let inner = size - Vec2::splat(if has_image { 6.0 } else { 16.0 });
        if let Some(img) = &opt.image {
            ctx.spawn_image(
                img,
                inner,
                (r - 6.0).max(4.0),
                Some(node),
                Tf::at(0.0, 0.0, 0.15),
            );
            let mut shade_top = Shape::new();
            shade_top.rounded_rect(
                Vec2::new(0.0, inner.y * 0.25),
                Vec2::new(inner.x, inner.y * 0.5),
                (r - 6.0).max(4.0),
                Color::srgba(0.0, 0.0, 0.0, 0.62),
                Color::srgba(0.0, 0.0, 0.0, 0.0),
            );
            let m = ctx.mesh(&shade_top, false);
            ctx.spawn_mesh(m, Some(node), Tf::at(0.0, 0.0, 0.2));
        }
        // Words fit the card (the display font: ~0.5 em a character).
        let fit = |text: &str, size: f32| {
            size.min((inner.x - 24.0) / (0.52 * text.chars().count().max(1) as f32))
        };
        let label_size = fit(&opt.label, (size.y * 0.24).clamp(26.0, 46.0));
        let blurb_size = fit(&opt.blurb, (size.y * 0.16).clamp(20.0, 32.0));
        let (ly, by) = if has_image {
            (
                inner.y * 0.5 - label_size * 0.75,
                inner.y * 0.5 - label_size * 1.5 - blurb_size * 0.6,
            )
        } else if opt.blurb.is_empty() {
            (0.0, 0.0)
        } else {
            (label_size * 0.4, -label_size * 0.55)
        };
        ctx.spawn_text(
            &opt.label,
            label_size,
            Color::WHITE,
            (label_size * 0.13).max(3.0),
            Some(node),
            Tf::at(0.0, ly, 0.3),
        );
        if !opt.blurb.is_empty() {
            ctx.spawn_text(
                &opt.blurb,
                blurb_size,
                cream(),
                3.0,
                Some(node),
                Tf::at(0.0, by, 0.3),
            );
        }
        let bar = ctx.spawn_mesh(
            bar,
            Some(node),
            Tf::at(-(size.x - 50.0) * 0.5, -size.y * 0.5 + 12.0, 0.9)
                .scaled_xy(Vec2::new(0.0, 1.0)),
        );
        Tile {
            node,
            ring,
            bar,
            w: size.x,
            h: size.y,
            lit: false,
            progress: 0.0,
        }
    }

    fn set_lit(&mut self, ctx: &mut Ctx, lit: bool) {
        if self.lit != lit {
            self.lit = lit;
            ctx.set_visible(self.ring, lit);
        }
    }

    fn set_progress(&mut self, ctx: &mut Ctx, p: f32) {
        let p = p.clamp(0.0, 1.0);
        if (p - self.progress).abs() > 1e-3 {
            self.progress = p;
            let w = self.w - 50.0;
            ctx.set_transform(
                self.bar,
                Tf::at(-w * 0.5, -self.h * 0.5 + 12.0, 0.9).scaled_xy(Vec2::new(w * p, 1.0)),
            );
        }
    }

    /// A core button's hold progress shown on the bar.
    fn follow_button(&mut self, ctx: &mut Ctx) {
        let (p, _) = ctx.button_state(self.node);
        self.set_progress(ctx, p);
    }

    fn contains(&self, at: Vec2, centre: Vec2, slack: f32) -> bool {
        (at.x - centre.x).abs() <= self.w * 0.5 * slack
            && (at.y - centre.y).abs() <= self.h * 0.5 * slack
    }
}

/// One player's own cards on a per-player step: a row at their chest in
/// their own half, placed once (when the step opens or the seats change),
/// never following the body.
struct SeatPick {
    seat: usize,
    tiles: Vec<Tile>,
    at: Vec<Vec2>,
    held: Vec<f32>,
    /// The row (its cards and line), where it was placed (its centre's x),
    /// how far it has slid since, and a slide under way (from, to, 0..1).
    row: Node,
    cx: f32,
    shift: f32,
    glide: Option<(f32, f32, f32)>,
}

/// A player drawn as a soft ghost while they reach for their own cards
/// (the game may show a stand-in, a frog, instead of them).
struct Ghost {
    seat: usize,
    bones: Vec<(Node, bool)>,
    head: (Node, bool),
    hands: [(Node, bool); 2],
    joints: [Option<Vec2>; GHOST_JOINTS.len()],
    /// Each hand ring's drop (eased) into its card's lower third, under the
    /// card's words, while the hand is on one of its own cards.
    hand_dy: [f32; 2],
}

/// What the band holds now.
enum Band {
    None,
    Carousel(Carousel),
    /// Two side by side (the option index of each).
    Pair(Vec<Tile>),
    /// The summary's chips (and the step each reopens).
    Chips(Vec<(Tile, usize)>),
}

/// What a grown-ups' panel tile does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PanelHit {
    /// Setting k's option j.
    Opt(usize, usize),
    Done,
}

pub struct PlayCard {
    title: Vec<(String, Color)>,
    goal: String,
    lines: (String, String),
    back_label: String,
    card: Vec2,
    ghosts_on: bool,
    rail: Rail,
    settings: Vec<Setting>,
    setting_at: Vec<usize>,
    mode: Mode,
    restored: bool,
    /// Time on this screen (autoplay's pacing).
    clock: f32,
    seated: [bool; MAX_PLAYERS],
    // Drawn.
    root: Option<Node>,
    band_root: Option<Node>,
    bobs: Vec<Bob>,
    band: Band,
    crumbs: Vec<(Tile, usize)>,
    how: Option<(Node, String)>,
    picks: Vec<SeatPick>,
    ghosts: Vec<Ghost>,
    grown: Option<Tile>,
    /// The grown-ups' panel (its tiles), and how long it's been untouched.
    panel: Option<Vec<(Tile, PanelHit)>>,
    panel_idle: f32,
    /// What the drawing shows: the phase, which step was last then (a step
    /// asked or skipped later on changes whether it's held), and which
    /// steps were asked (`shown`).
    built: Option<(Phase, Option<usize>, u64)>,
    ready_sent: Option<u8>,
    marked: [bool; MAX_PLAYERS],
    auto_turned: bool,
    line_sent: String,
    /// Alone on a per-player step since the other player left: how long
    /// (None: not left alone).
    alone_for: Option<f32>,
    /// Steps that just came back (by bit), and their chips growing in
    /// (node, place, 0..1).
    appearing: u64,
    crumb_grow: Vec<(Node, Vec2, f32)>,
    /// How long each seat has been empty (s; never seated: infinite).
    away: [f32; MAX_PLAYERS],
}

impl PlayCard {
    /// A card with the game's one goal line ("Hop home to the frog
    /// family!").
    pub fn new(goal: &str) -> PlayCard {
        PlayCard {
            title: Vec::new(),
            goal: goal.into(),
            lines: (String::new(), String::new()),
            back_label: String::new(),
            card: Vec2::new(380.0, 200.0),
            ghosts_on: true,
            rail: Rail::new(Vec::new()),
            settings: Vec::new(),
            setting_at: Vec::new(),
            mode: Mode::Card,
            restored: false,
            clock: 0.0,
            seated: [false; MAX_PLAYERS],
            root: None,
            band_root: None,
            bobs: Vec::new(),
            band: Band::None,
            crumbs: Vec::new(),
            how: None,
            picks: Vec::new(),
            ghosts: Vec::new(),
            grown: None,
            panel: None,
            panel_idle: 0.0,
            built: None,
            ready_sent: None,
            marked: [false; MAX_PLAYERS],
            auto_turned: false,
            line_sent: String::from("\u{0}"),
            alone_for: None,
            appearing: 0,
            crumb_grow: Vec::new(),
            away: [f32::INFINITY; MAX_PLAYERS],
        }
    }

    /// The title, top left, a line each (its words and colour). It is
    /// also the back choice's label from play ("BACK TO LILY HOP").
    pub fn title(mut self, lines: &[(&str, Color)]) -> PlayCard {
        self.title = lines.iter().map(|(t, c)| (t.to_string(), *c)).collect();
        if self.back_label.is_empty() {
            self.back_label = lines.iter().map(|l| l.0).collect::<Vec<_>>().join(" ");
        }
        self
    }

    /// The core's count-in shows this line: alone, and for two or more.
    pub fn start_line(mut self, solo: &str, together: &str) -> PlayCard {
        self.lines = (solo.into(), together.into());
        self
    }

    /// Where the back choice from play goes ("BACK TO <label>"; default:
    /// the title).
    pub fn back_label(mut self, label: &str) -> PlayCard {
        self.back_label = label.into();
        self
    }

    /// The carousel's card size (the option art's), default 380 x 200.
    pub fn card_size(mut self, size: Vec2) -> PlayCard {
        self.card = size;
        self
    }

    /// On a per-player step the card draws each player as a soft ghost, so
    /// they see their own hands reaching for their cards (on by default).
    /// A game that shows the players' own avatars there turns the body off;
    /// the bright hand rings stay (where the card reads their hands).
    pub fn ghosts(mut self, on: bool) -> PlayCard {
        self.ghosts_on = on;
        self
    }

    /// The next step on the rail (any number: a rail asks one question at
    /// a time, in this order).
    pub fn step(mut self, step: Step) -> PlayCard {
        let mut steps = std::mem::take(&mut self.rail.steps);
        steps.push(step);
        self.rail = Rail::new(steps);
        self
    }

    /// A grown-ups' setting (on the small chip).
    pub fn setting(mut self, setting: Setting) -> PlayCard {
        self.setting_at
            .push(setting.default.min(setting.options.len().saturating_sub(1)));
        self.settings.push(setting);
        self
    }

    /// Moves a group step's answer to option `id` (if it has that option),
    /// e.g. the next level not yet played after a round. The card shows it
    /// from now on (redrawn if it's up).
    pub fn suggest(&mut self, key: &str, id: &str) {
        let known = self
            .rail
            .steps
            .iter()
            .any(|s| s.key == key && s.options.iter().any(|o| o.id == id));
        if known && self.rail.answers.get(key) != Some(id) {
            self.rail.answers.set(key, id);
            self.built = None;
        }
    }

    // ---- reading ------------------------------------------------------

    /// A group (or custom) step's answer: its option id.
    pub fn answer(&self, key: &str) -> Option<&str> {
        self.rail.answers.get(key)
    }

    /// A per-player step's answer for the seat (its default if they
    /// haven't chosen).
    pub fn seat_answer(&self, key: &str, seat: usize) -> Option<&str> {
        let i = self
            .rail
            .steps
            .iter()
            .position(|s| s.key == key && s.kind == StepKind::PerPlayer)?;
        let k = self.rail.seat_index(i, seat);
        self.rail.steps[i].options.get(k).map(|o| o.id.as_str())
    }

    /// A grown-ups' setting: its option id.
    pub fn setting_value(&self, key: &str) -> Option<&str> {
        let i = self.settings.iter().position(|s| s.key == key)?;
        self.settings[i]
            .options
            .get(self.setting_at[i])
            .map(|o| o.id.as_str())
    }

    /// The card is up (the rail or the summary).
    pub fn showing(&self) -> bool {
        self.mode == Mode::Card
    }

    /// The custom step being answered now, if any (its key).
    pub fn custom_step(&self) -> Option<&str> {
        let i = self.rail.current()?;
        (self.mode == Mode::Card && self.rail.steps[i].kind == StepKind::Custom)
            .then(|| self.rail.steps[i].key.as_str())
    }

    pub fn rail(&self) -> &Rail {
        &self.rail
    }

    // ---- driving ------------------------------------------------------

    /// Shows the card: the first time, the answers kept for the session
    /// (or the defaults); a game played this session opens on its express
    /// (the summary, or a single step's live carousel on the last answer).
    pub fn open(&mut self, ctx: &mut Ctx) {
        if !self.restored {
            self.restored = true;
            self.rail.restore(|k| ctx.memo(k).map(str::to_string));
            for (i, s) in self.settings.iter().enumerate() {
                if let Some(k) = ctx
                    .memo(&format!("set.{}", s.key))
                    .and_then(|id| s.options.iter().position(|o| o.id == id))
                {
                    self.setting_at[i] = k;
                }
            }
        }
        self.seated = std::array::from_fn(|s| ctx.player(s).is_some());
        self.rail.seated = self.seated;
        self.update_asks(ctx);
        let express = ctx.memo("card.played") == Some("1");
        self.rail.begin(express);
        self.rail.tidy();
        self.mode = Mode::Card;
        self.clock = 0.0;
        self.auto_turned = express;
        self.ready_sent = None;
        self.marked = [false; MAX_PLAYERS];
        self.panel = None;
        ctx.game_over_clear();
        ctx.seats(op::SEATS_OPEN);
        ctx.back_to(None);
        self.send_line(ctx);
        self.build(ctx);
    }

    /// The round is over and its celebration has had its moment: the
    /// core's end band (KEEP PLAYING: the same setup again; GO BACK and,
    /// nobody choosing for 45 s, home).
    pub fn round_over(&mut self, ctx: &mut Ctx) {
        if self.mode != Mode::Playing {
            return;
        }
        self.mode = Mode::Ended;
        ctx.seats(op::SEATS_OPEN);
        ctx.game_over_quiet();
        if !ctx.has_card() {
            // (An older core: KEEP PLAYING passes this check at once.)
            ctx.ready_check(true);
        }
    }

    /// A custom step's answer (the game's id, and the words on its chip).
    pub fn custom_answer(&mut self, ctx: &mut Ctx, id: &str, label: &str) {
        let before = self.rail.phase();
        self.rail.custom_answer(id, label);
        if self.rail.phase() != before {
            self.build(ctx);
        }
    }

    /// Call every frame, in every state of the game.
    pub fn update(&mut self, ctx: &mut Ctx) -> Option<CardEvent> {
        self.clock += ctx.dt();
        for b in &self.bobs {
            b.update(ctx);
        }
        if ctx.entered() {
            ctx.back_to(if self.mode == Mode::Card {
                None
            } else {
                Some(&self.back_label)
            });
        }
        match self.mode {
            Mode::Card => self.card_frame(ctx),
            Mode::Playing => {
                if ctx.back() {
                    self.open(ctx);
                    return Some(CardEvent::ToCard);
                }
                None
            }
            Mode::Ended => {
                if ctx.keep_playing() {
                    if ctx.has_card() {
                        // The same setup again, after the core's count-in.
                        self.mode = Mode::Replay;
                        ctx.ready_check_mode(crate::protocol::READY_HANDS);
                        for s in 0..MAX_PLAYERS {
                            if ctx.player(s).is_some() {
                                ctx.ready_mark(s, true);
                            }
                        }
                        self.send_line(ctx);
                        return Some(CardEvent::Replaying);
                    }
                    return Some(self.start(ctx));
                }
                if ctx.end_timed_out() || ctx.back() {
                    self.open(ctx);
                    return Some(CardEvent::ToCard);
                }
                None
            }
            Mode::Replay => {
                if ctx.players_changed() {
                    self.send_line(ctx);
                }
                if ctx.all_ready() || ctx.key_enter() {
                    return Some(self.start(ctx));
                }
                if ctx.back() {
                    self.open(ctx);
                    return Some(CardEvent::ToCard);
                }
                None
            }
        }
    }

    fn start(&mut self, ctx: &mut Ctx) -> CardEvent {
        for (k, v) in self.rail.memo_entries() {
            ctx.memo_set(&k, &v);
        }
        ctx.memo_set("card.played", "1");
        self.clear(ctx);
        self.mode = Mode::Playing;
        ctx.ready_check(false);
        ctx.game_over_clear();
        ctx.seats(op::SEATS_ROUND);
        ctx.back_to(Some(&self.back_label));
        CardEvent::Start
    }

    fn send_line(&mut self, ctx: &mut Ctx) {
        // (An answered option's own start line wins, the latest step's
        // first: "Let's bowl!" once bowling is chosen.)
        let own = (0..self.rail.steps.len())
            .rev()
            .filter(|&i| self.rail.live(i) && self.rail.steps[i].kind == StepKind::Group)
            .find_map(|i| {
                self.rail.steps[i]
                    .options
                    .get(self.rail.index(i))
                    .and_then(|o| o.start.clone())
            });
        let lines = own.unwrap_or_else(|| self.lines.clone());
        let line = if ctx.player_count() > 1 {
            lines.1
        } else {
            lines.0
        };
        if line != self.line_sent {
            ctx.count_in_line(&line);
            self.line_sent = line;
        }
    }

    /// Per-player steps that ask only some seats ("who's playing").
    fn update_asks(&mut self, ctx: &Ctx) {
        for s in self.rail.steps.iter_mut().filter(|s| s.who) {
            s.asks = std::array::from_fn(|k| {
                ctx.has_profiles() && ctx.player(k).is_some() && {
                    let id = ctx.identity(k);
                    id.guess.is_some() && id.confirmed == crate::Who::Unknown
                }
            });
        }
    }

    fn card_frame(&mut self, ctx: &mut Ctx) -> Option<CardEvent> {
        let mut event = None;
        // Seats: re-laid out at once (solo full screen; two, a half each),
        // only the parts that depend on who's here (no flash).
        let seated: [bool; MAX_PLAYERS] = std::array::from_fn(|s| ctx.player(s).is_some());
        self.update_asks(ctx);
        // Chips of steps just back grow in.
        let dt = ctx.dt();
        for (node, at, t) in self.crumb_grow.iter_mut() {
            *t = (*t + dt / 0.4).min(1.0);
            let e = *t * *t * (3.0 - 2.0 * *t);
            ctx.set_transform(
                *node,
                Tf::at_v(*at, z::HUD).scaled_xy(Vec2::splat(e.max(0.01))),
            );
        }
        self.crumb_grow.retain(|g| g.2 < 1.0);
        // Seats held, for a step on the seat count: a seat counts until it
        // has been empty for the core's leave grace (a moment out of view
        // doesn't flick the step away and back).
        for s in 0..MAX_PLAYERS {
            self.away[s] = if seated[s] { 0.0 } else { self.away[s] + dt };
        }
        self.rail.held = Some(self.away.iter().filter(|&&a| a < SEAT_GRACE).count());
        if seated != self.seated || ctx.players_changed() {
            for s in 0..MAX_PLAYERS {
                if self.seated[s] && !seated[s] {
                    self.rail.unpick(s);
                    self.marked[s] = false;
                }
            }
            // Left alone by the other player: counted, for the row's slide
            // to the middle (per_player_frame); someone joining stops it.
            let (was, now) = (
                self.seated.iter().filter(|&&s| s).count(),
                seated.iter().filter(|&&s| s).count(),
            );
            self.alone_for = if now == 1 && was >= 2 {
                Some(0.0)
            } else if now == 1 {
                self.alone_for
            } else {
                None
            };
            self.seated = seated;
            self.rail.seated = seated;
            self.send_line(ctx);
            self.rail.settle();
            if self.built != Some(self.shown()) {
                self.build(ctx);
            } else if self.panel.is_none()
                && (matches!(self.rail.phase(), Phase::Summary) || self.per_player_now())
            {
                self.build_band(ctx);
            }
        } else {
            self.rail.settle();
            if self.built != Some(self.shown()) {
                self.build(ctx);
            }
        }
        // The count-in's start line follows the answers (an option's own).
        self.send_line(ctx);
        // The ready check this phase wants (none while the grown-ups'
        // panel is open).
        let want = if self.panel.is_some() {
            0
        } else {
            self.rail.ready_mode()
        };
        if self.ready_sent != Some(want) {
            self.ready_sent = Some(want);
            self.marked = [false; MAX_PLAYERS];
            ctx.ready_check_mode(want);
        }
        self.ghosts_frame(ctx);

        // The grown-ups' panel has the hands while it's open.
        if self.panel.is_some() {
            return self.panel_frame(ctx);
        }
        if let Some(g) = self.grown.as_mut() {
            g.follow_button(ctx);
            if ctx.pressed(g.node) {
                self.panel = Some(Vec::new());
                self.panel_idle = 0.0;
                self.build(ctx);
                return None;
            }
        }
        // A chip held: back to its step.
        let mut reopen = None;
        for (t, step) in self.crumbs.iter_mut() {
            t.follow_button(ctx);
            if ctx.pressed(t.node) {
                reopen = Some(*step);
            }
        }
        if let Band::Chips(chips) = &mut self.band {
            for (t, step) in chips.iter_mut() {
                t.follow_button(ctx);
                if ctx.pressed(t.node) {
                    reopen = Some(*step);
                }
            }
        }
        if let Some(step) = reopen {
            if self.rail.reopen(step) {
                ctx.sound("core:tick", 0.4);
                self.build(ctx);
                if self.rail.steps[step].kind == StepKind::Custom {
                    return Some(CardEvent::Custom(self.rail.steps[step].key.clone()));
                }
                return None;
            }
        }

        let phase = self.rail.phase();
        let last = self.rail.current().is_some_and(|i| self.rail.is_last(i));
        // Nothing left to hold: Enter (desktop) starts, as the ready check.
        let closing = matches!(phase, Phase::Summary | Phase::Ready) || last;
        if let Phase::Step(i) = phase {
            match self.rail.steps[i].kind {
                StepKind::Group => event = self.group_frame(ctx, i, last),
                StepKind::PerPlayer => event = self.per_player_frame(ctx, i, last),
                StepKind::Custom => {}
            }
        }
        if self.rail.phase() != phase {
            self.auto_turned = false;
            self.build(ctx);
            if let Some(i) = self
                .rail
                .current()
                .filter(|&i| self.rail.steps[i].kind == StepKind::Custom)
            {
                return Some(CardEvent::Custom(self.rail.steps[i].key.clone()));
            }
            return event;
        }

        // The start: the ready check passed (or Enter on the desktop).
        if ctx.all_ready() || (ctx.key_enter() && closing) {
            if !closing {
                // (A check that passed as the rail moved back: not yet.)
                return event;
            }
            return Some(self.start(ctx));
        }
        event
    }

    /// What the drawing should show now: the phase, the last step, and
    /// which steps are asked now (a step on the seat count appears or goes
    /// as players join or leave: the earlier answers' chips follow).
    fn shown(&self) -> (Phase, Option<usize>, u64) {
        let live = self
            .rail
            .live_steps()
            .iter()
            .filter(|&&i| i < 64)
            .fold(0u64, |m, &i| m | 1 << i);
        (self.rail.phase(), self.rail.last_live(), live)
    }

    fn per_player_now(&self) -> bool {
        self.rail
            .current()
            .is_some_and(|i| self.rail.steps[i].kind == StepKind::PerPlayer)
    }

    fn group_frame(&mut self, ctx: &mut Ctx, i: usize, last: bool) -> Option<CardEvent> {
        let key = self.rail.steps[i].key.clone();
        let mut changed = false;
        let auto = ctx.autoplay();
        match &mut self.band {
            Band::Carousel(c) => {
                if auto && !last && !self.auto_turned && self.clock > AUTO_TURN {
                    self.auto_turned = true;
                    c.turn(ctx, 1);
                }
                let mut ev = c.update(ctx);
                if auto && !last && self.clock > AUTO_CHOOSE && ev.is_none() {
                    ev = Some(CarouselEvent::Chosen(c.centre()));
                }
                match ev {
                    Some(CarouselEvent::Settled(k)) => {
                        changed = self.rail.turn(k) == Moved::Changed
                    }
                    Some(CarouselEvent::Chosen(k)) => {
                        let moved = self.rail.choose(k);
                        changed = moved != Moved::Same;
                        ctx.sound("core:join", 0.45);
                    }
                    None => {}
                }
            }
            Band::Pair(tiles) => {
                let current = self.rail.index(i);
                let other = 1 - current.min(1);
                let mut held = None;
                for (k, t) in tiles.iter_mut().enumerate() {
                    t.follow_button(ctx);
                    if ctx.pressed(t.node) {
                        held = Some(k);
                    }
                }
                if auto && !last && !self.auto_turned && self.clock > AUTO_TURN {
                    self.auto_turned = true;
                    changed |= self.rail.turn(other) == Moved::Changed;
                }
                if (auto && !last && self.clock > AUTO_CHOOSE) || (ctx.key_enter() && !last) {
                    held = held.or(Some(self.rail.index(i)));
                }
                if let Some(k) = held {
                    let moved = if last {
                        self.rail.turn(k)
                    } else {
                        self.rail.choose(k)
                    };
                    changed |= moved != Moved::Same;
                    ctx.sound(if last { "core:tick" } else { "core:join" }, 0.45);
                }
                if ctx.key_left() || ctx.key_right() {
                    changed |= self.rail.turn(other) == Moved::Changed;
                }
                let now = self.rail.index(i);
                for (k, t) in tiles.iter_mut().enumerate() {
                    t.set_lit(ctx, k == now);
                }
            }
            _ => {}
        }
        if changed {
            self.refresh_how(ctx);
            // The count-in's line follows in the same frame (a count-in
            // starting now names the new answer, not the old one).
            self.send_line(ctx);
            return Some(CardEvent::Changed(key));
        }
        None
    }

    fn per_player_frame(&mut self, ctx: &mut Ctx, i: usize, last: bool) -> Option<CardEvent> {
        let dt = ctx.dt();
        let auto = ctx.autoplay();
        let key = self.rail.steps[i].key.clone();
        // Left alone by the other player: still at first (no jump as they
        // go), then, after ALONE_CENTRE s, the row glides once to the
        // middle (solo gets the whole screen).
        if let (Some(t), [p]) = (self.alone_for.as_mut(), self.picks.as_mut_slice()) {
            *t += dt;
            if *t >= ALONE_CENTRE && p.glide.is_none() && p.shift == 0.0 && p.cx.abs() > 1.0 {
                p.glide = Some((0.0, -p.cx, 0.0));
            }
        }
        for p in self.picks.iter_mut() {
            let Some((from, to, t)) = p.glide.as_mut() else {
                continue;
            };
            *t = (*t + dt / ROW_GLIDE).min(1.0);
            let e = *t * *t * (3.0 - 2.0 * *t);
            let s = *from + (*to - *from) * e;
            let d = s - p.shift;
            p.at.iter_mut().for_each(|a| a.x += d);
            p.shift = s;
            ctx.set_transform(p.row, Tf::at(s, 0.0, 0.0));
            if *t >= 1.0 {
                p.glide = None;
            }
        }
        let mut chosen: Vec<(usize, usize)> = Vec::new();
        for p in self.picks.iter_mut() {
            let Some(b) = ctx.player(p.seat) else {
                continue;
            };
            // A hand held on one of their own cards (fixed in place)
            // chooses it.
            let wrists: Vec<Vec2> = [lm::LEFT_WRIST, lm::RIGHT_WRIST]
                .iter()
                .filter_map(|&j| b.joint(j))
                .collect();
            for k in 0..p.tiles.len() {
                let on = wrists.iter().any(|&w| p.tiles[k].contains(w, p.at[k], 1.1));
                p.held[k] = if on {
                    p.held[k] + dt
                } else {
                    (p.held[k] - dt * 2.0).max(0.0)
                };
                if p.held[k] >= hold::CHOOSE {
                    chosen.push((p.seat, k));
                    p.held.iter_mut().for_each(|h| *h = 0.0);
                    break;
                }
            }
            // Autoplay: the simulator's bot reaches for a card with its own
            // hand (each its own: Red the second, Blue the third...) and the
            // hold above chooses it, as a person's would; picked outright
            // only if the reach never lands (a body out of view).
            let auto_at = AUTO_PICK + p.seat as f32 * 0.6;
            if auto && self.clock > auto_at && !self.rail.picked(p.seat) {
                let k = (p.seat + 1) % p.tiles.len().max(1);
                let body = b
                    .joint(lm::LEFT_HIP)
                    .zip(b.joint(lm::RIGHT_HIP))
                    .map_or(p.at[k].x, |(l, r)| (l.x + r.x) * 0.5);
                ctx.bot_reach(p.tiles[k].node, p.at[k].x >= body, ctx.time() + 0.2);
                if self.clock > auto_at + 4.0 {
                    chosen.push((p.seat, k));
                }
            }
        }
        let mut changed = false;
        for (seat, k) in chosen {
            let before = self.rail.seat_index(i, seat);
            if self.rail.steps[i].who {
                self.confirm_who(ctx, seat, k);
            }
            self.rail.seat_choose(seat, k);
            changed |= before != k;
            ctx.sound("core:join", 0.45);
            if last && !self.marked[seat] {
                self.marked[seat] = true;
                ctx.ready_mark(seat, true);
            }
        }
        // Each player's choice lit, the hold filling.
        for p in self.picks.iter_mut() {
            let now = self.rail.seat_index(i, p.seat);
            for (k, t) in p.tiles.iter_mut().enumerate() {
                t.set_lit(ctx, k == now);
                t.set_progress(ctx, p.held[k] / hold::CHOOSE);
            }
        }
        changed.then_some(CardEvent::Changed(key))
    }

    /// The ghosts follow the players (lightly smoothed: calm, not lagging).
    fn ghosts_frame(&mut self, ctx: &mut Ctx) {
        let k = 1.0 - (-ctx.dt() / 0.08).exp();
        // (Ghosts off: the hand rings alone.)
        let body_on = self.ghosts_on;
        for g in self.ghosts.iter_mut() {
            let Some(b) = ctx.player(g.seat) else {
                continue;
            };
            for (n, &j) in GHOST_JOINTS.iter().enumerate() {
                g.joints[n] = match (b.joint(j), g.joints[n]) {
                    (Some(p), Some(was)) => Some(was + (p - was) * k),
                    (p, _) => p,
                };
            }
            let show = |ctx: &mut Ctx, node: &mut (Node, bool), on: bool| {
                if node.1 != on {
                    node.1 = on;
                    ctx.set_visible(node.0, on);
                }
            };
            for (n, &(a, c)) in GHOST_BONES.iter().enumerate() {
                match (g.joints[a], g.joints[c]) {
                    (Some(pa), Some(pc)) => {
                        let d = pc - pa;
                        ctx.set_transform(
                            g.bones[n].0,
                            Tf::at_v(pa, z::HUD + 1.5)
                                .rotated(d.y.atan2(d.x))
                                .scaled_xy(Vec2::new(d.length().max(1.0), 1.0)),
                        );
                        show(ctx, &mut g.bones[n], body_on);
                    }
                    _ => show(ctx, &mut g.bones[n], false),
                }
            }
            match g.joints[0] {
                Some(p) => {
                    ctx.set_transform(g.head.0, Tf::at_v(p, z::HUD + 1.5));
                    show(ctx, &mut g.head, body_on);
                }
                None => show(ctx, &mut g.head, false),
            }
            for (h, idx) in [5usize, 6].into_iter().enumerate() {
                match g.joints[idx] {
                    Some(p) => {
                        // On one of their own cards: the ring sits in the
                        // card's lower third, under its words (they stay
                        // readable while held), gliding there.
                        let card = self
                            .picks
                            .iter()
                            .filter(|s| s.seat == g.seat)
                            .flat_map(|s| s.tiles.iter().zip(&s.at))
                            .find(|(t, at)| t.contains(p, **at, 1.1));
                        let want =
                            card.map_or(0.0, |(t, at)| at.y - t.h * 0.5 + t.h * HAND_LOW - p.y);
                        g.hand_dy[h] += (want - g.hand_dy[h]) * k;
                        ctx.set_transform(
                            g.hands[h].0,
                            Tf::at_v(p + Vec2::Y * g.hand_dy[h], z::HUD + 2.8),
                        );
                        show(ctx, &mut g.hands[h], true);
                    }
                    None => show(ctx, &mut g.hands[h], false),
                }
            }
        }
    }

    /// "Who's playing": "That's me!" confirms the core's guess, "Someone
    /// else" plays as a guest.
    fn confirm_who(&self, ctx: &mut Ctx, seat: usize, k: usize) {
        if !ctx.has_profiles() {
            return;
        }
        let who = match (k, ctx.identity(seat).guess) {
            (0, Some(id)) => crate::Who::Profile(id),
            _ => crate::Who::Guest,
        };
        ctx.confirm_identity(seat, who);
    }

    fn panel_frame(&mut self, ctx: &mut Ctx) -> Option<CardEvent> {
        let mut event = None;
        let mut done = false;
        let mut touched = false;
        if let Some(tiles) = self.panel.as_mut() {
            for (t, hit) in tiles.iter_mut() {
                t.follow_button(ctx);
                touched |= t.progress > 0.0;
                if !ctx.pressed(t.node) {
                    continue;
                }
                touched = true;
                match *hit {
                    PanelHit::Done => done = true,
                    PanelHit::Opt(k, j) => {
                        if self.setting_at[k] != j {
                            self.setting_at[k] = j;
                            let s = &self.settings[k];
                            ctx.memo_set(&format!("set.{}", s.key), &s.options[j].id);
                            ctx.sound("core:tick", 0.45);
                            event = Some(CardEvent::Setting(s.key.clone()));
                        }
                    }
                }
            }
        }
        // Nobody touching it a while (a child who wandered in): it closes,
        // and the ready check comes back.
        self.panel_idle = if touched {
            0.0
        } else {
            self.panel_idle + ctx.dt()
        };
        let close = done || ctx.back() || self.panel_idle >= PANEL_IDLE || ctx.key_enter();
        if close {
            self.panel = None;
            self.ready_sent = None;
        }
        if close || event.is_some() {
            self.build(ctx);
        }
        event
    }

    // ---- drawing ------------------------------------------------------

    fn clear_band(&mut self, ctx: &mut Ctx) {
        if let Some(r) = self.band_root.take() {
            ctx.despawn(r);
        }
        if let Band::Carousel(c) = std::mem::replace(&mut self.band, Band::None) {
            c.despawn(ctx);
        }
        self.how = None;
        self.picks.clear();
        self.ghosts.clear();
    }

    fn clear(&mut self, ctx: &mut Ctx) {
        self.clear_band(ctx);
        if let Some(r) = self.root.take() {
            ctx.despawn(r);
        }
        self.bobs.clear();
        self.crumbs.clear();
        self.grown = None;
        self.built = None;
    }

    /// The whole card (a new phase, the panel opening or closing).
    fn build(&mut self, ctx: &mut Ctx) {
        let before = self.built.map(|b| b.2);
        self.clear(ctx);
        self.clock = 0.0;
        let phase = self.rail.phase();
        self.built = Some(self.shown());
        // (Steps just back since the last drawing: their chips grow in.)
        self.appearing = before.map_or(0, |b| self.shown().2 & !b);
        self.crumb_grow.clear();
        let half = ctx.field() * 0.5;
        let root = ctx.spawn_empty(None, Tf::IDENTITY);
        self.root = Some(root);
        // The title, top left: big, smaller only for a long word, never
        // past the screen's left edge.
        for (k, (text, color)) in self.title.iter().enumerate() {
            let (base, size, _) = title_line(half, k, text);
            let node = ctx.spawn_text(
                text,
                size,
                *color,
                (size * 0.08).max(6.0),
                Some(root),
                Tf::at_v(base, z::HUD),
            );
            self.bobs.push(Bob {
                node,
                base,
                z: z::HUD,
                phase: 0.8 * k as f32,
            });
        }
        if self.panel.is_some() {
            self.panel_tiles(ctx, root);
            return;
        }
        let per_player = self.per_player_now();
        // The goal: one line (not over a per-player step: the players'
        // cards and their ghosts need the room).
        if !self.goal.is_empty() && !per_player {
            ctx.spawn_text(
                &self.goal,
                42.0,
                cream(),
                5.0,
                Some(root),
                Tf::at(0.0, GOAL_Y, z::HUD),
            );
        }
        if let Phase::Step(i) = phase {
            // Earlier answers, small, along the top.
            self.crumbs_row(ctx, root, i);
            let several = self.rail.live_steps().len() > 1
                || self
                    .rail
                    .live_steps()
                    .iter()
                    .any(|&j| self.rail.steps[j].kind != StepKind::Group);
            let (kind, question) = (self.rail.steps[i].kind, self.rail.steps[i].question.clone());
            if several && !question.is_empty() {
                let y = if kind == StepKind::Group {
                    QUESTION_Y
                } else {
                    GOAL_Y
                };
                ctx.spawn_text(
                    &question,
                    if kind == StepKind::Group { 44.0 } else { 52.0 },
                    gold(),
                    5.0,
                    Some(root),
                    Tf::at(0.0, y, z::HUD),
                );
            }
        }
        // The grown-ups' chip, under the title (only with settings).
        if !self.settings.is_empty() {
            let at = Vec2::new(-half.x + GROWN_CHIP.x * 0.5 + 60.0, GROWN_Y);
            let t = Tile::spawn(
                ctx,
                Some(root),
                at,
                GROWN_CHIP,
                &Opt::new("", "GROWN-UPS"),
                Color::srgb(0.55, 0.55, 0.6),
                gold(),
                z::HUD,
            );
            ctx.button(t.node, GROWN_CHIP, GROWN_HOLD);
            self.grown = Some(t);
        }
        self.build_band(ctx);
    }

    /// The band alone (who's seated changed: the summary's per-player
    /// chips, the players' own cards and ghosts), leaving the rest still.
    fn build_band(&mut self, ctx: &mut Ctx) {
        self.clear_band(ctx);
        let band_root = ctx.spawn_empty(None, Tf::IDENTITY);
        self.band_root = Some(band_root);
        match self.rail.phase() {
            Phase::Ready => {}
            Phase::Summary => {
                self.chips_band(ctx, band_root);
                self.set_how(ctx, band_root, "Hold a card to change it");
            }
            Phase::Step(i) => match self.rail.steps[i].kind {
                StepKind::Group => self.group_band(ctx, band_root, i),
                StepKind::PerPlayer => {
                    self.picks_for(ctx, band_root, i);
                    // (Ghosts off: still the hand rings, never the body.)
                    self.ghosts_for(ctx, band_root);
                }
                StepKind::Custom => {}
            },
        }
    }

    fn set_how(&mut self, ctx: &mut Ctx, root: Node, text: &str) {
        let n = ctx.spawn_text(
            text,
            32.0,
            Color::srgb(0.92, 0.96, 1.0),
            4.0,
            Some(root),
            Tf::at(0.0, HOW_Y, z::HUD),
        );
        if !text.is_empty() {
            ctx.keep_clear(n, how_size(text));
        }
        self.how = Some((n, text.into()));
    }

    /// The line under the middle card: on an earlier step, how to move
    /// on; on the last, the pick's own "how" (if it has one).
    fn refresh_how(&mut self, ctx: &mut Ctx) {
        let Some(i) = self.rail.current() else { return };
        let text = if self.rail.is_last(i) {
            self.rail.steps[i]
                .options
                .get(self.rail.index(i))
                .map(|o| o.how.clone())
                .unwrap_or_default()
        } else {
            if self.rail.steps[i].options.len() == 2 {
                "Hold a card to choose it".to_string()
            } else {
                "Hold the middle card to choose it".to_string()
            }
        };
        if let Some((n, shown)) = self.how.as_mut() {
            if *shown != text {
                ctx.set_text(*n, &text);
                ctx.keep_clear(*n, how_size(&text));
                *shown = text;
            }
        }
    }

    fn group_band(&mut self, ctx: &mut Ctx, root: Node, i: usize) {
        let last = self.rail.is_last(i);
        let options = self.rail.steps[i].options.clone();
        let ordered = self.rail.steps[i].ordered;
        let n = options.len();
        let current = self.rail.index(i);
        if n == 2 {
            // Two side by side: the one lit is the choice.
            let gap = self.card.x * 0.5 + 40.0;
            let mut tiles = Vec::new();
            for (k, o) in options.iter().enumerate() {
                let x = if k == 0 { -gap } else { gap };
                let mut t = Tile::spawn(
                    ctx,
                    Some(root),
                    Vec2::new(x, BAND_Y),
                    self.card,
                    o,
                    Color::srgb(1.0, 0.85, 0.4),
                    gold(),
                    z::HUD,
                );
                ctx.button(
                    t.node,
                    self.card,
                    if last { hold::TURN } else { hold::CHOOSE },
                );
                t.set_lit(ctx, k == current);
                tiles.push(t);
            }
            self.band = Band::Pair(tiles);
        } else {
            let style = CarouselStyle {
                choose_hold: if last { None } else { Some(hold::CHOOSE) },
                wrap: !ordered,
                ..CarouselStyle::new(Vec2::new(0.0, BAND_Y), self.card)
            };
            let mut c = Carousel::spawn(ctx, style, n, current);
            let inner = self.card - Vec2::splat(24.0);
            let mut shade_top = Shape::new();
            shade_top.rounded_rect(
                Vec2::new(0.0, inner.y * 0.5 - 50.0),
                Vec2::new(inner.x, 100.0),
                20.0,
                Color::srgba(0.0, 0.0, 0.0, 0.6),
                Color::srgba(0.0, 0.0, 0.0, 0.0),
            );
            let shade_top = ctx.mesh(&shade_top, false);
            for (k, o) in options.iter().enumerate() {
                let card = c.card(k);
                let has_image = o.image.is_some();
                if let Some(img) = &o.image {
                    ctx.spawn_image(img, inner, 20.0, Some(card), Tf::at(0.0, 0.0, 0.15));
                    ctx.spawn_mesh(shade_top, Some(card), Tf::at(0.0, 0.0, 0.2));
                }
                let fit = |t: &str, s: f32| {
                    s.min((inner.x - 24.0) / (0.52 * t.chars().count().max(1) as f32))
                };
                let (ly, by) = if has_image {
                    (inner.y * 0.5 - 36.0, inner.y * 0.5 - 72.0)
                } else {
                    (18.0, -30.0)
                };
                ctx.spawn_text(
                    &o.label,
                    fit(&o.label, 44.0),
                    Color::WHITE,
                    6.0,
                    Some(card),
                    Tf::at(0.0, ly, 0.3),
                );
                if !o.blurb.is_empty() {
                    ctx.spawn_text(
                        &o.blurb,
                        fit(&o.blurb, 22.0),
                        cream(),
                        4.0,
                        Some(card),
                        Tf::at(0.0, by, 0.3),
                    );
                }
            }
            c.set_centre(ctx, current);
            self.band = Band::Carousel(c);
        }
        let how = if last {
            options
                .get(current)
                .map(|o| o.how.clone())
                .unwrap_or_default()
        } else {
            if options.len() == 2 {
                "Hold a card to choose it".into()
            } else {
                "Hold the middle card to choose it".into()
            }
        };
        self.set_how(ctx, root, &how);
    }

    /// The earlier answers over a later step: small chips along the top.
    fn crumbs_row(&mut self, ctx: &mut Ctx, root: Node, upto: usize) {
        let chips: Vec<_> = self
            .rail
            .chips()
            .into_iter()
            .filter(|c| c.step < upto)
            .collect();
        let n = chips.len() as f32;
        for (k, c) in chips.into_iter().enumerate() {
            let x = (k as f32 - (n - 1.0) * 0.5) * (CRUMB.x + 24.0);
            let rim = c
                .seat
                .map_or(Color::srgb(1.0, 0.85, 0.4), |s| PLAYER_COLORS[s % 4]);
            let t = Tile::spawn(
                ctx,
                Some(root),
                Vec2::new(x, CRUMB_Y),
                CRUMB,
                &Opt::new("", &c.label),
                rim,
                gold(),
                z::HUD,
            );
            ctx.button(t.node, CRUMB + Vec2::new(10.0, 16.0), hold::CHOOSE);
            // A step just back (a seat-count step, someone joined): its
            // chip grows in rather than popping up.
            if c.step < 64 && self.appearing & (1 << c.step) != 0 {
                ctx.set_transform(
                    t.node,
                    Tf::at(x, CRUMB_Y, z::HUD).scaled_xy(Vec2::splat(0.01)),
                );
                self.crumb_grow.push((t.node, Vec2::new(x, CRUMB_Y), 0.0));
            }
            self.crumbs.push((t, c.step));
        }
    }

    /// Express (two steps or more): every answer as a card in the band.
    fn chips_band(&mut self, ctx: &mut Ctx, root: Node) {
        let chips = self.rail.chips();
        let n = chips.len().max(1) as f32;
        // As wide as 1500, but a centred row reaching up beside the title
        // (and the grown-ups' chip) stays PICK_CLEAR right of it.
        let half = ctx.field() * 0.5;
        let top = BAND_Y + self.card.y * 0.86 * 0.5;
        let room = self
            .top_left_blocks(half)
            .iter()
            .filter(|&&(_, bottom)| top > bottom - PICK_CLEAR)
            .map(|&(right, _)| 2.0 * -(right + PICK_CLEAR))
            .fold(1500.0f32, f32::min)
            .max(600.0);
        let scale = (1.0f32).min(room / (n * (self.card.x * 0.86 + 30.0)));
        let size = self.card * 0.86 * scale;
        let mut out = Vec::new();
        for (k, c) in chips.into_iter().enumerate() {
            let x = (k as f32 - (n - 1.0) * 0.5) * (size.x + 34.0);
            let (rim, accent) = match c.seat {
                Some(s) => (PLAYER_COLORS[s % 4], player_light(s)),
                None => (Color::srgb(1.0, 0.85, 0.4), gold()),
            };
            let mut opt = Opt::new("", &c.label);
            opt.image = c.image.clone();
            let t = Tile::spawn(
                ctx,
                Some(root),
                Vec2::new(x, BAND_Y),
                size,
                &opt,
                rim,
                accent,
                z::HUD,
            );
            ctx.button(t.node, size, hold::CHOOSE);
            out.push((t, c.step));
        }
        self.band = Band::Chips(out);
    }

    /// A per-player step: each seated player asked gets their own row of
    /// cards at their chest, in their own half, placed and sized once
    /// from where they stand now (not following them about).
    fn picks_for(&mut self, ctx: &mut Ctx, root: Node, i: usize) {
        let half = ctx.field() * 0.5;
        let step = &self.rail.steps[i];
        let options = step.options.clone();
        let who = step.who;
        // Where each player asked stands now: hips' x, shoulders' y, torso.
        let mut bodies: Vec<(usize, f32, f32, f32)> = (0..MAX_PLAYERS)
            .filter(|&s| self.seated[s] && step.asks[s])
            .map(|s| {
                let fallback = (s, (s as f32 - 0.5) * half.x * 0.6, 120.0, 200.0);
                let Some(b) = ctx.player(s) else {
                    return fallback;
                };
                let mean = |js: [usize; 2]| {
                    let v: Vec<Vec2> = js.iter().filter_map(|&j| b.joint(j)).collect();
                    (!v.is_empty()).then(|| v.iter().copied().sum::<Vec2>() / v.len() as f32)
                };
                match (
                    mean([lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER]),
                    mean([lm::LEFT_HIP, lm::RIGHT_HIP]),
                ) {
                    (Some(sh), Some(hp)) => (s, hp.x, sh.y, (sh - hp).length().clamp(90.0, 320.0)),
                    (Some(sh), None) => (s, sh.x, sh.y, 200.0),
                    _ => fallback,
                }
            })
            .collect();
        bodies.sort_by(|a, b| a.1.total_cmp(&b.1));
        // Up to three cards a row; four to six go in two rows (big enough
        // to read and to hold, never squeezed into one).
        let rows = if options.len() > 3 { 2 } else { 1 };
        let per = options.len().div_ceil(rows).max(1);
        let n = per as f32;
        for (k, &(seat, x, shoulder_y, torso)) in bodies.iter().enumerate() {
            // Their own side: alone, the whole screen; two, a half each.
            // (Equal shares of the screen, left to right in the order they
            // stand: two players each get exactly their own half, wherever
            // they happen to stand in it.)
            let share = 2.0 * half.x / bodies.len() as f32;
            let lo = -half.x + k as f32 * share;
            let hi = lo + share;
            let gap = 22.0;
            // (Well inside the screen's edges, a TV's overscan; less between
            // two rows.)
            let (ml, mr) = (
                if k == 0 { PICK_EDGE } else { PICK_GAP },
                if k + 1 == bodies.len() {
                    PICK_EDGE
                } else {
                    PICK_GAP
                },
            );
            let room = hi - lo - ml - mr;
            let row = |w: f32| n * w + (n - 1.0) * gap;
            // As big as the player's own space allows (readable from the
            // sofa), up to PICK_MAX wide; smaller only when it must fit.
            let w = ((room - (n - 1.0) * gap) / n).clamp(110.0, PICK_MAX);
            let _ = torso;
            let size = Vec2::new(w, w * 0.56);
            let width = row(w);
            let cx = x.clamp(
                lo + width * 0.5 + ml,
                (hi - width * 0.5 - mr).max(lo + width * 0.5 + ml),
            );
            // At the chest, a little under the shoulders (never over the
            // head; clear of the top rows).
            // (And the row's top under the question.)
            let mut top = ((shoulder_y - torso * 0.2).clamp(PICK_LOW, PICK_TOP) + size.y * 0.5)
                .min(QUESTION_Y - 40.0);
            // Clear of what sits top left (the title, the grown-ups' chip)
            // when the row reaches under it: Red's row in 2P.
            let left = cx - width * 0.5;
            for (right, bottom) in self.top_left_blocks(half) {
                if left < right + PICK_CLEAR && top > bottom - PICK_CLEAR {
                    top = bottom - PICK_CLEAR;
                }
            }
            let cy = (top - size.y * 0.5).max(PICK_LOW);
            let r = ctx.spawn_empty(Some(root), Tf::IDENTITY);
            let mut tiles = Vec::new();
            let mut at = Vec::new();
            let row_step = size.y + gap * 1.6;
            for (j, o) in options.iter().enumerate() {
                // (A shorter second row sits centred under the first.)
                let (rw, col) = (j / per, j % per);
                let in_row = (options.len() - rw * per).min(per) as f32;
                let left = cx - (in_row * w + (in_row - 1.0) * gap) * 0.5;
                let p = Vec2::new(
                    left + w * 0.5 + col as f32 * (w + gap),
                    cy - rw as f32 * row_step,
                );
                tiles.push(Tile::spawn(
                    ctx,
                    Some(r),
                    p,
                    size,
                    o,
                    PLAYER_COLORS[seat % 4],
                    player_light(seat),
                    z::HUD + 2.0,
                ));
                at.push(p);
            }
            if who {
                let name = ctx
                    .identity(seat)
                    .guess
                    .and_then(|id| ctx.family_profile(id))
                    .map(|p| p.name.clone())
                    .unwrap_or_default();
                let text = if name.is_empty() {
                    "Is this you?".to_string()
                } else {
                    format!("Hi {name}?")
                };
                ctx.spawn_text(
                    &text,
                    44.0,
                    player_light(seat),
                    5.0,
                    Some(r),
                    Tf::at(cx, cy + size.y * 0.5 + 44.0, z::HUD + 2.5),
                );
            }
            // The one "how" line, under each player's own row (it goes with
            // the row: never left in an empty half after someone leaves).
            // The core says nothing more on a per-player step.
            let bottom = cy - (rows - 1) as f32 * row_step - size.y * 0.5;
            // (Drawn over the ghost's arms and hand rings.)
            ctx.spawn_text(
                PICK_HOW,
                32.0,
                Color::srgb(0.92, 0.96, 1.0),
                5.0,
                Some(r),
                Tf::at(cx, bottom - 34.0, z::HUD + 3.2),
            );
            let held = vec![0.0; tiles.len()];
            self.picks.push(SeatPick {
                seat,
                tiles,
                at,
                held,
                row: r,
                cx,
                shift: 0.0,
                glide: None,
            });
        }
    }

    /// What sits top left, as (right edge, bottom edge): the title and the
    /// grown-ups' chip under it.
    fn top_left_blocks(&self, half: Vec2) -> Vec<(f32, f32)> {
        let mut out = Vec::new();
        if let Some(last) = self.title.len().checked_sub(1) {
            // (The widest line's right edge; the last line's bottom.)
            let right = self
                .title
                .iter()
                .enumerate()
                .map(|(k, (t, _))| title_line(half, k, t))
                .map(|(c, _, w)| c.x + w * 0.5)
                .fold(-half.x, f32::max);
            let (c, size, _) = title_line(half, last, &self.title[last].0);
            out.push((right, c.y - size * 0.5));
        }
        if !self.settings.is_empty() {
            out.push((-half.x + 60.0 + GROWN_CHIP.x, GROWN_Y - GROWN_CHIP.y * 0.5));
        }
        out
    }

    /// Each seated player as a soft ghost: bones, a head, bright hands.
    fn ghosts_for(&mut self, ctx: &mut Ctx, root: Node) {
        for seat in (0..MAX_PLAYERS).filter(|&s| self.seated[s]) {
            let c = PLAYER_COLORS[seat % 4];
            let mut bone = Shape::new();
            bone.rounded_rect(
                Vec2::new(0.5, 0.0),
                Vec2::new(1.0, 16.0),
                0.0,
                mix(c, Color::WHITE, 0.3).with_alpha(0.5),
                c.with_alpha(0.5),
            );
            let mut head = Shape::new();
            head.circle(Vec2::ZERO, 34.0, mix(c, Color::WHITE, 0.3).with_alpha(0.45));
            // A bright ring, open in the middle: the card's words under a
            // hand still read through it.
            let mut hand = Shape::new();
            ring(&mut hand, 24.0, 15.0, ink());
            ring(&mut hand, 21.5, 17.5, mix(c, Color::WHITE, 0.55));
            let (bone, head, hand) = (
                ctx.mesh(&bone, false),
                ctx.mesh(&head, false),
                ctx.mesh(&hand, false),
            );
            let hidden = Tf::at(0.0, -3000.0, z::HUD + 1.5);
            let bones = GHOST_BONES
                .iter()
                .map(|_| (ctx.spawn_mesh(bone, Some(root), hidden), true))
                .collect();
            let head = (ctx.spawn_mesh(head, Some(root), hidden), true);
            let hands = [
                (ctx.spawn_mesh(hand, Some(root), hidden), true),
                (ctx.spawn_mesh(hand, Some(root), hidden), true),
            ];
            self.ghosts.push(Ghost {
                seat,
                bones,
                head,
                hands,
                joints: [None; GHOST_JOINTS.len()],
                hand_dy: [0.0; 2],
            });
        }
    }

    /// The grown-ups' panel: a row per setting, its options side by side
    /// (the one in use lit), then DONE.
    fn panel_tiles(&mut self, ctx: &mut Ctx, root: Node) {
        let half = ctx.field() * 0.5;
        let n = self.settings.len();
        let size = Vec2::new(1180.0, 230.0 + 150.0 * n as f32);
        let mut back = Shape::new();
        back.quad(
            [
                Vec2::new(-half.x, half.y),
                Vec2::new(half.x, half.y),
                Vec2::new(half.x, -half.y),
                Vec2::new(-half.x, -half.y),
            ],
            [Color::srgba(0.0, 0.0, 0.0, 0.55); 4],
        );
        back.rounded_rect(
            Vec2::ZERO,
            size + Vec2::splat(10.0),
            40.0,
            mix(gold(), Color::WHITE, 0.2),
            shade(gold(), 0.7),
        );
        back.rounded_rect(
            Vec2::ZERO,
            size,
            36.0,
            Color::srgb(0.15, 0.14, 0.18),
            Color::srgb(0.07, 0.06, 0.09),
        );
        let m = ctx.mesh(&back, false);
        let p = ctx.spawn_mesh(m, Some(root), Tf::at(0.0, 0.0, z::OVERLAY));
        // The whole screen is the panel's: the core's marks over heads and
        // its join line stay out of it while it's open.
        ctx.keep_clear(p, half * 2.0);
        ctx.spawn_text(
            "For grown-ups",
            52.0,
            gold(),
            5.0,
            Some(p),
            Tf::at(0.0, size.y * 0.5 - 56.0, 0.5),
        );
        let mut tiles = Vec::new();
        let opt_size = Vec2::new(300.0, 100.0);
        for (k, s) in self.settings.iter().enumerate() {
            let y = size.y * 0.5 - 170.0 - 150.0 * k as f32;
            ctx.spawn_text(
                &s.label,
                40.0,
                cream(),
                4.0,
                Some(p),
                Tf::at(-size.x * 0.5 + 150.0, y, 0.5),
            );
            let m = s.options.len() as f32;
            for (j, o) in s.options.iter().enumerate() {
                let x = 80.0 + (j as f32 - (m - 1.0) * 0.5) * (opt_size.x + 30.0);
                let mut t = Tile::spawn(
                    ctx,
                    Some(p),
                    Vec2::new(x, y),
                    opt_size,
                    &Opt::new("", &o.label),
                    gold(),
                    gold(),
                    1.0,
                );
                ctx.button(t.node, opt_size, hold::CHOOSE);
                t.set_lit(ctx, self.setting_at[k] == j);
                tiles.push((t, PanelHit::Opt(k, j)));
            }
        }
        let t = Tile::spawn(
            ctx,
            Some(p),
            Vec2::new(0.0, -size.y * 0.5 + 70.0),
            Vec2::new(300.0, 90.0),
            &Opt::new("", "DONE"),
            gold(),
            gold(),
            1.0,
        );
        ctx.button(t.node, Vec2::new(300.0, 90.0), hold::CHOOSE);
        tiles.push((t, PanelHit::Done));
        self.panel = Some(tiles);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{self, Input, LANDMARKS, Reader};

    /// The commands a frame wrote: each op with its first byte argument
    /// (or 0) and its first string (or ""), for the ops a card sends.
    fn cmds(ctx: &Ctx) -> Vec<(u8, u8, String)> {
        let mut r = Reader::new(ctx.commands());
        let mut out = Vec::new();
        let tf = |r: &mut Reader| (0..6).for_each(|_| _ = r.f32());
        while !r.done() {
            let o = r.u8();
            let (mut a, mut s) = (0u8, String::new());
            match o {
                op::MESH => {
                    r.u32();
                    r.u8();
                    let (nv, ni) = (r.u32() as usize, r.u32() as usize);
                    (0..nv * 6 + ni).for_each(|_| _ = r.u32());
                }
                op::SPAWN => {
                    r.u32();
                    r.u32();
                    match r.u8() {
                        op::KIND_MESH => _ = r.u32(),
                        op::KIND_TEXT => {
                            (0..6).for_each(|_| _ = r.f32());
                            s = r.str().to_string();
                        }
                        op::KIND_IMAGE => {
                            s = r.str().to_string();
                            (0..7).for_each(|_| _ = r.f32());
                        }
                        _ => {}
                    }
                    tf(&mut r);
                    r.u8();
                }
                op::TRANSFORM => {
                    r.u32();
                    tf(&mut r);
                }
                op::VISIBLE | op::BUTTON_ENABLED => {
                    r.u32();
                    a = r.u8();
                }
                op::TEXT => {
                    r.u32();
                    s = r.str().to_string();
                }
                op::DESPAWN => _ = r.u32(),
                op::BUTTON => (0..4).for_each(|_| _ = r.u32()),
                op::KEEP_CLEAR => (0..3).for_each(|_| _ = r.u32()),
                op::SOUND => {
                    s = r.str().to_string();
                    r.f32();
                }
                op::SEATS | op::READY_CHECK | op::END_CHOICE => a = r.u8(),
                op::BACK_TO | op::COUNT_IN_LINE | op::LOG => s = r.str().to_string(),
                op::READY_MARK => {
                    a = r.u8();
                    r.u8();
                }
                op::MEMO_SET => {
                    s = r.str().to_string();
                    r.str();
                }
                op::IDENTIFY => {
                    a = r.u8();
                    r.u32();
                }
                other => panic!("unexpected op {other}"),
            }
            out.push((o, a, s));
        }
        out
    }

    fn sent(ctx: &Ctx, o: u8, a: u8) -> bool {
        cmds(ctx).iter().any(|c| c.0 == o && c.1 == a)
    }

    fn input(flags: u32, seated: &[usize]) -> Input {
        let mut i = Input {
            dt: 1.0 / 30.0,
            flags: flags | protocol::FLAG_CARD | protocol::FLAG_END_CHOICE,
            field: [1920.0, 1080.0],
            ..Default::default()
        };
        for &s in seated {
            i.players[s] = Some(standing(if s == 0 { -400.0 } else { 400.0 }));
        }
        i
    }

    /// A grown-up standing at `x`: shoulders at y 120, hips at -120.
    fn standing(x: f32) -> [[f32; 3]; LANDMARKS] {
        let mut j = [[x, 0.0, 0.9]; LANDMARKS];
        let mut set = |k: usize, dx: f32, y: f32| j[k] = [x + dx, y, 0.9];
        set(lm::NOSE, 0.0, 260.0);
        set(lm::LEFT_SHOULDER, -90.0, 120.0);
        set(lm::RIGHT_SHOULDER, 90.0, 120.0);
        set(lm::LEFT_ELBOW, -110.0, -10.0);
        set(lm::RIGHT_ELBOW, 110.0, -10.0);
        set(lm::LEFT_WRIST, -115.0, -130.0);
        set(lm::RIGHT_WRIST, 115.0, -130.0);
        set(lm::LEFT_HIP, -60.0, -120.0);
        set(lm::RIGHT_HIP, 60.0, -120.0);
        set(lm::LEFT_KNEE, -60.0, -300.0);
        set(lm::RIGHT_KNEE, 60.0, -300.0);
        set(lm::LEFT_ANKLE, -60.0, -460.0);
        set(lm::RIGHT_ANKLE, 60.0, -460.0);
        j
    }

    fn ponds() -> Step {
        Step::group("pond", "Which pond?")
            .option(Opt::new("sunny", "SUNNY"))
            .option(Opt::new("creek", "CREEK"))
            .option(Opt::new("night", "NIGHT"))
    }

    fn levels() -> Step {
        Step::per_player("level", "How lively?")
            .option(Opt::new("gentle", "GENTLE"))
            .option(Opt::new("lively", "LIVELY"))
            .option(Opt::new("wild", "WILD"))
    }

    #[test]
    fn a_card_with_no_steps_starts_on_the_ready_check() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Go!").start_line("Go, go!", "Go together!");
        card.open(&mut ctx);
        assert!(card.update(&mut ctx).is_none());
        // The plain ready check: a raised hand (taking a seat counts).
        assert!(sent(&ctx, op::READY_CHECK, protocol::READY_HANDS));
        ctx.next_frame(input(protocol::FLAG_ALL_READY, &[0]));
        assert_eq!(card.update(&mut ctx), Some(CardEvent::Start));
        assert!(sent(&ctx, op::SEATS, op::SEATS_ROUND));
        assert_eq!(ctx.memo("card.played"), Some("1"));
    }

    #[test]
    fn autoplay_turns_an_earlier_step_but_never_the_last_one() {
        // The last step: autoplay's bots are ready at once (the core's
        // count-in is running), so the answer must not change under it.
        let mut ctx = Ctx::with_input(input(
            protocol::FLAG_ENTERED | protocol::FLAG_AUTOPLAY,
            &[0, 1],
        ));
        let mut card = PlayCard::new("Hop!").step(ponds());
        card.open(&mut ctx);
        for _ in 0..90 {
            assert!(!matches!(
                card.update(&mut ctx),
                Some(CardEvent::Changed(_))
            ));
            ctx.next_frame(input(protocol::FLAG_AUTOPLAY, &[0, 1]));
        }
        assert_eq!(card.rail().index(0), 0);
        // An earlier step (two pairs: the first isn't last): turned once.
        let mut ctx = Ctx::with_input(input(
            protocol::FLAG_ENTERED | protocol::FLAG_AUTOPLAY,
            &[0],
        ));
        let game = Step::group("game", "Which game?")
            .option(Opt::new("bowl", "BOWLING"))
            .option(Opt::new("tt", "TABLE TENNIS"));
        let mut card = PlayCard::new("Bowl!").step(game).step(ponds());
        card.open(&mut ctx);
        let mut turned = false;
        for _ in 0..45 {
            turned |=
                matches!(card.update(&mut ctx), Some(CardEvent::Changed(ref k)) if k == "game");
            ctx.next_frame(input(protocol::FLAG_AUTOPLAY, &[0]));
        }
        assert!(turned);
    }

    #[test]
    fn keep_playing_replays_after_the_count_in() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Hop!").step(ponds());
        card.open(&mut ctx);
        card.update(&mut ctx);
        ctx.next_frame(input(protocol::FLAG_ALL_READY, &[0]));
        assert_eq!(card.update(&mut ctx), Some(CardEvent::Start));
        card.round_over(&mut ctx);
        assert!(sent(&ctx, op::END_CHOICE, 2));
        // KEEP PLAYING: the results go away, the count-in runs again, then
        // the same setup.
        ctx.next_frame(input(protocol::FLAG_KEEP_PLAYING, &[0]));
        assert_eq!(card.update(&mut ctx), Some(CardEvent::Replaying));
        assert!(sent(&ctx, op::READY_CHECK, protocol::READY_HANDS));
        assert!(cmds(&ctx).iter().any(|c| c.0 == op::READY_MARK && c.1 == 0));
        ctx.next_frame(input(protocol::FLAG_ALL_READY, &[0]));
        assert_eq!(card.update(&mut ctx), Some(CardEvent::Start));
        // Back from play: the card, on the remembered pond's live carousel.
        ctx.next_frame(input(protocol::FLAG_BACK, &[0]));
        assert_eq!(card.update(&mut ctx), Some(CardEvent::ToCard));
        assert!(card.showing());
        assert_eq!(card.rail().phase(), Phase::Step(0));
    }

    #[test]
    fn answers_are_remembered_for_the_session_and_a_fresh_start_has_the_defaults() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Hop!").step(ponds());
        card.open(&mut ctx);
        // Turn to the creek with the arrow key, let it settle, start.
        let mut i = input(protocol::FLAG_KEY_RIGHT, &[0]);
        ctx.next_frame(i.clone());
        card.update(&mut ctx);
        i.flags &= !protocol::FLAG_KEY_RIGHT;
        let mut changed = false;
        for _ in 0..60 {
            ctx.next_frame(i.clone());
            changed |= card.update(&mut ctx) == Some(CardEvent::Changed("pond".into()));
        }
        assert!(changed);
        assert_eq!(card.answer("pond"), Some("creek"));
        ctx.next_frame(input(protocol::FLAG_ALL_READY, &[0]));
        assert_eq!(card.update(&mut ctx), Some(CardEvent::Start));
        assert!(
            cmds(&ctx)
                .iter()
                .any(|c| c.0 == op::MEMO_SET && c.2 == "card.pond")
        );
        // The core hands the session's memo back when the game opens again:
        // one step is its own express (the live carousel on the creek).
        let again = Input {
            memo: ctx.memo.clone(),
            ..input(protocol::FLAG_ENTERED, &[0])
        };
        let mut ctx2 = Ctx::with_input(again);
        let mut card2 = PlayCard::new("Hop!").step(ponds());
        card2.open(&mut ctx2);
        assert_eq!(card2.answer("pond"), Some("creek"));
        assert_eq!(card2.rail().phase(), Phase::Step(0));
        assert!(matches!(card2.band, Band::Carousel(_)));
        // Two steps or more: the summary's chips.
        let mut ctx3 = Ctx::with_input(Input {
            memo: ctx.memo.clone(),
            ..input(protocol::FLAG_ENTERED, &[0])
        });
        let mut card3 = PlayCard::new("Hop!").step(ponds()).step(levels());
        card3.open(&mut ctx3);
        assert_eq!(card3.rail().phase(), Phase::Summary);
        // A fresh app start: no memo, the defaults, the first step.
        let mut ctx4 = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card4 = PlayCard::new("Hop!").step(ponds());
        card4.open(&mut ctx4);
        assert_eq!(card4.answer("pond"), Some("sunny"));
    }

    #[test]
    fn an_older_core_gets_the_plain_check_and_no_new_ops() {
        let mut i = input(protocol::FLAG_ENTERED, &[0]);
        i.flags &= !protocol::FLAG_CARD;
        let mut ctx = Ctx::with_input(i);
        let mut card = PlayCard::new("Hop!")
            .step(ponds())
            .start_line("Hop!", "Hop!");
        card.open(&mut ctx);
        card.update(&mut ctx);
        assert!(sent(&ctx, op::READY_CHECK, protocol::READY_HANDS));
        assert!(!sent(&ctx, op::READY_CHECK, protocol::READY_CHOOSING));
        ctx.next_frame({
            let mut i = input(protocol::FLAG_ALL_READY, &[0]);
            i.flags &= !protocol::FLAG_CARD;
            i
        });
        assert_eq!(card.update(&mut ctx), Some(CardEvent::Start));
        assert!(cmds(&ctx).iter().all(|c| !matches!(
            c.0,
            op::MEMO_SET | op::COUNT_IN_LINE | op::READY_MARK | op::KEEP_CLEAR
        )));
    }

    #[test]
    fn the_last_steps_middle_card_is_kept_clear_of_head_marks() {
        // Opened before the first input (no FLAG_CARD yet): nothing sent...
        let mut ctx = Ctx::with_input(Input::default());
        let mut card = PlayCard::new("Hop!").step(ponds());
        card.open(&mut ctx);
        assert!(cmds(&ctx).iter().all(|c| c.0 != op::KEEP_CLEAR));
        // ... then, once the core says it has the card, the middle card
        // (the choice, but no button on the last step) and the two side
        // cards are marked, once each (and the how line, if it has words:
        // these ponds' have none).
        let mut kept = 0;
        for _ in 0..3 {
            ctx.next_frame(input(0, &[0]));
            card.update(&mut ctx);
            kept += cmds(&ctx).iter().filter(|c| c.0 == op::KEEP_CLEAR).count();
        }
        assert_eq!(kept, 3);
    }

    #[test]
    fn a_two_way_step_sits_side_by_side_and_the_last_step_waits_for_the_ready_check() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Bowl!").step(
            Step::group("game", "Which game?")
                .option(Opt::new("bowl", "BOWLING"))
                .option(Opt::new("tt", "TABLE TENNIS")),
        );
        card.open(&mut ctx);
        card.update(&mut ctx);
        assert!(sent(&ctx, op::READY_CHECK, protocol::READY_CHOOSING));
        let pair = match &card.band {
            Band::Pair(t) => t.iter().map(|t| t.node).collect::<Vec<_>>(),
            _ => panic!("two options sit side by side"),
        };
        let mut i = input(0, &[0]);
        i.pressed = vec![pair[1].0];
        ctx.next_frame(i);
        assert_eq!(
            card.update(&mut ctx),
            Some(CardEvent::Changed("game".into()))
        );
        assert_eq!(card.answer("game"), Some("tt"));
        assert!(card.showing());
    }

    #[test]
    fn per_player_cards_sit_in_a_row_at_the_chest_in_each_players_half_and_stay_put() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0, 1]));
        let mut card = PlayCard::new("Dance!").step(levels());
        card.open(&mut ctx);
        card.update(&mut ctx);
        assert!(sent(&ctx, op::READY_CHECK, protocol::READY_MARKED));
        assert_eq!(card.picks.len(), 2);
        for p in &card.picks {
            // Three in a row, at one height: the chest (shoulders at 120),
            // under the chips row and the goal line.
            assert_eq!(p.at.len(), 3);
            assert!(p.at.iter().all(|a| (a.y - p.at[0].y).abs() < 1e-3));
            assert!(p.at[0].y < 120.0); // (so also under PICK_TOP)
            assert!(p.at.windows(2).all(|w| w[1].x > w[0].x));
            // In their own half.
            let left = p.seat == 0;
            assert!(
                p.at.iter().all(|a| if left {
                    a.x + p.tiles[0].w * 0.5 <= 0.0
                } else {
                    a.x - p.tiles[0].w * 0.5 >= 0.0
                }),
                "{:?}",
                p.at
            );
        }
        // The goal line is hidden on a per-player step.
        assert!(
            !cmds(&ctx)
                .iter()
                .any(|c| c.0 == op::SPAWN && c.2 == "Dance!")
        );
        // Red sways about: the cards don't move.
        let before: Vec<Vec2> = card.picks[0].at.clone();
        let mut i = input(0, &[0, 1]);
        i.players[0] = Some(standing(-250.0));
        ctx.next_frame(i);
        card.update(&mut ctx);
        assert_eq!(card.picks[0].at, before);
        // A ghost each, to see their own hands.
        assert_eq!(card.ghosts.len(), 2);
    }

    #[test]
    fn a_long_title_word_stays_on_screen_and_a_short_one_keeps_its_size() {
        let half = Vec2::new(960.0, 540.0);
        for word in ["FRANCCI", "SHOWDOWN", "LILY", "HOP"] {
            let (c, size, w) = title_line(half, 0, word);
            assert!(
                c.x - w * 0.5 >= -half.x + 40.0 && w <= TITLE_WIDTH + 0.01,
                "{word}"
            );
            if word.len() <= 4 {
                assert_eq!(size, 124.0);
            }
        }
    }

    #[test]
    fn an_answered_options_own_start_line_is_the_count_ins() {
        let game = Step::group("game", "Which game?")
            .option(Opt::new("bowl", "BOWLING").start_line("Let's bowl!", "Let's bowl together!"))
            .option(Opt::new("tt", "TABLE TENNIS"));
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Play!")
            .start_line("Let's play!", "Let's play together!")
            .step(game);
        card.open(&mut ctx);
        card.update(&mut ctx);
        assert_eq!(card.line_sent, "Let's bowl!");
        // Table tennis has none of its own: the card's.
        card.rail.choose(1);
        ctx.next_frame(input(0, &[0]));
        card.update(&mut ctx);
        assert_eq!(card.line_sent, "Let's play!");
    }

    #[test]
    fn a_turned_answers_start_line_is_sent_in_the_same_frame() {
        let game = Step::group("game", "Which game?")
            .option(Opt::new("bowl", "BOWLING").start_line("Let's bowl!", "Let's bowl together!"))
            .option(
                Opt::new("tt", "TABLE TENNIS")
                    .start_line("Table tennis!", "Table tennis together!"),
            );
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Play!").step(game);
        card.open(&mut ctx);
        card.update(&mut ctx);
        assert_eq!(card.line_sent, "Let's bowl!");
        // The last step, two side by side: a key turns it.
        ctx.next_frame(input(protocol::FLAG_KEY_RIGHT, &[0]));
        assert_eq!(
            card.update(&mut ctx),
            Some(CardEvent::Changed("game".into()))
        );
        assert_eq!(card.line_sent, "Table tennis!");
        assert!(cmds(&ctx).iter().any(|c| c.0 == op::COUNT_IN_LINE));
    }

    #[test]
    fn two_players_each_get_their_own_half_wherever_they_stand() {
        // Both standing left of the middle.
        let mut i = input(protocol::FLAG_ENTERED, &[0, 1]);
        i.players[0] = Some(standing(-700.0));
        i.players[1] = Some(standing(-250.0));
        let mut ctx = Ctx::with_input(i);
        let mut card = PlayCard::new("Play!").step(levels());
        card.open(&mut ctx);
        card.update(&mut ctx);
        let span = |s: usize| {
            let p = card.picks.iter().find(|p| p.seat == s).unwrap();
            let l =
                p.at.iter()
                    .zip(&p.tiles)
                    .map(|(a, t)| a.x - t.w * 0.5)
                    .fold(f32::MAX, f32::min);
            let r =
                p.at.iter()
                    .zip(&p.tiles)
                    .map(|(a, t)| a.x + t.w * 0.5)
                    .fold(f32::MIN, f32::max);
            (l, r, p.tiles[0].w)
        };
        let (red, blue) = (span(0), span(1));
        assert!(red.1 <= 0.01 && blue.0 >= -0.01, "{red:?} {blue:?}");
        // The same size each.
        assert!((red.2 - blue.2).abs() < 0.5, "{red:?} {blue:?}");
    }

    #[test]
    fn pace_cards_fill_the_players_space_readable_from_the_sofa() {
        for (seated, min_w) in [(&[0usize][..], 300.0f32), (&[0, 1][..], 230.0)] {
            let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, seated));
            let mut card = PlayCard::new("Play!").step(levels());
            card.open(&mut ctx);
            card.update(&mut ctx);
            for p in &card.picks {
                assert!(
                    p.tiles.iter().all(|t| t.w >= min_w && t.w <= PICK_MAX),
                    "{seated:?}: {:?}",
                    p.tiles.iter().map(|t| t.w).collect::<Vec<_>>()
                );
                // Under the question, never into it.
                assert!(
                    p.at.iter()
                        .zip(&p.tiles)
                        .all(|(a, t)| a.y + t.h * 0.5 <= QUESTION_Y - 40.0 + 0.01)
                );
            }
        }
    }

    #[test]
    fn six_choices_each_go_in_two_rows_of_three_big_enough_to_read() {
        let six = Step::per_player("voice", "Your instrument?")
            .option(Opt::new("a", "DRUMS"))
            .option(Opt::new("b", "BASS"))
            .option(Opt::new("c", "KEYS"))
            .option(Opt::new("d", "HORN"))
            .option(Opt::new("e", "BELLS"))
            .option(Opt::new("f", "LASER"));
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0, 1]));
        let mut card = PlayCard::new("Play!").step(six);
        card.open(&mut ctx);
        card.update(&mut ctx);
        for p in &card.picks {
            let ys: std::collections::BTreeSet<i32> =
                p.at.iter().map(|a| a.y.round() as i32).collect();
            assert_eq!(ys.len(), 2, "two rows");
            assert!(
                p.tiles.iter().all(|t| t.w >= 190.0),
                "{:?}",
                p.tiles.iter().map(|t| t.w).collect::<Vec<_>>()
            );
        }
        // Red's and Blue's cards never meet (60 apart at least).
        let edge = |s: usize, right: bool| {
            let p = card.picks.iter().find(|p| p.seat == s).unwrap();
            p.at.iter()
                .zip(&p.tiles)
                .map(|(a, t)| {
                    if right {
                        a.x + t.w * 0.5
                    } else {
                        a.x - t.w * 0.5
                    }
                })
                .fold(if right { f32::MIN } else { f32::MAX }, |m, v| {
                    if right { m.max(v) } else { m.min(v) }
                })
        };
        assert!(edge(1, false) - edge(0, true) >= 60.0 - 0.01);
    }

    /// The rows' outer cards, every one, as (left, right) edges.
    fn row_edges(card: &PlayCard) -> Vec<(f32, f32)> {
        card.picks
            .iter()
            .flat_map(|p| {
                p.at.iter()
                    .zip(&p.tiles)
                    .map(|(a, t)| (a.x - t.w * 0.5, a.x + t.w * 0.5))
            })
            .collect()
    }

    #[test]
    fn rows_stay_inside_the_screen_edges_and_a_lone_row_glides_to_the_middle() {
        // Two players standing near the edges.
        let mut i = input(protocol::FLAG_ENTERED, &[0, 1]);
        i.players[0] = Some(standing(-860.0));
        i.players[1] = Some(standing(860.0));
        let mut ctx = Ctx::with_input(i);
        let mut card = PlayCard::new("Hop!").step(levels());
        card.open(&mut ctx);
        card.update(&mut ctx);
        for (l, r) in row_edges(&card) {
            assert!(
                l >= -960.0 + PICK_EDGE - 0.01 && r <= 960.0 - PICK_EDGE + 0.01,
                "{l} {r}"
            );
        }
        // Blue leaves: Red's row stays put at first...
        let mut red_only = input(0, &[0]);
        red_only.players[0] = Some(standing(-860.0));
        ctx.next_frame(red_only.clone());
        card.update(&mut ctx);
        let x0 = card.picks[0].at[1].x;
        for _ in 0..(30.0 * (ALONE_CENTRE - 0.5)) as usize {
            ctx.next_frame(red_only.clone());
            card.update(&mut ctx);
        }
        assert_eq!(card.picks[0].at[1].x, x0);
        // ... then glides once to the middle, smoothly, and stays there.
        let mut last = x0;
        for _ in 0..(30.0 * (ROW_GLIDE + 1.0)) as usize {
            ctx.next_frame(red_only.clone());
            card.update(&mut ctx);
            let x = card.picks[0].at[1].x;
            assert!((x - last).abs() < 60.0, "a jump: {last} -> {x}");
            last = x;
        }
        assert!(last.abs() < 1.0, "{last}");
    }

    #[test]
    fn a_seat_count_step_rides_out_a_moment_out_of_view_and_its_chip_grows_in() {
        let duo = || {
            Step::group("mode", "How to play?")
                .option(Opt::new("versus", "VERSUS"))
                .option(Opt::new("team", "TEAM UP"))
                .when_seated(|n| n >= 2)
        };
        // Alone on the pond step.
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Hop!").step(duo()).step(ponds());
        card.open(&mut ctx);
        card.update(&mut ctx);
        assert!(!card.rail().live(0));
        // Blue sits down: the mode step is back, its chip growing in.
        ctx.next_frame(input(0, &[0, 1]));
        card.update(&mut ctx);
        assert!(card.rail().live(0));
        assert!(!card.crumb_grow.is_empty());
        // Blue out of view for 2 s: the step stays...
        for _ in 0..60 {
            ctx.next_frame(input(0, &[0]));
            card.update(&mut ctx);
        }
        assert!(card.rail().live(0));
        // ... gone only once the seat would be free (5 s), answer kept.
        for _ in 0..100 {
            ctx.next_frame(input(0, &[0]));
            card.update(&mut ctx);
        }
        assert!(!card.rail().live(0));
        assert!(card.answer("mode").is_some());
    }

    #[test]
    fn each_row_has_its_own_how_line_and_red_keeps_clear_of_the_title() {
        // Two tall players (shoulders high up) and a two-line title.
        let tall = |x: f32| {
            let mut j = standing(x);
            j.iter_mut().for_each(|p| p[1] += 240.0);
            j
        };
        let mut i = input(protocol::FLAG_ENTERED, &[0, 1]);
        i.players[0] = Some(tall(-480.0));
        i.players[1] = Some(tall(480.0));
        let mut ctx = Ctx::with_input(i);
        let mut card = PlayCard::new("Hop!")
            .title(&[("LILY", Color::WHITE), ("HOP", Color::WHITE)])
            .step(levels());
        card.open(&mut ctx);
        card.update(&mut ctx);
        // One line per row, under it; nothing in the middle.
        let hows: Vec<_> = cmds(&ctx)
            .into_iter()
            .filter(|c| c.0 == op::SPAWN && c.2 == PICK_HOW)
            .collect();
        assert_eq!(hows.len(), 2);
        // Red's row (under the title) stays 30 below its last line.
        let red = card.picks.iter().find(|p| p.seat == 0).unwrap();
        let top = red
            .at
            .iter()
            .zip(&red.tiles)
            .map(|(a, t)| a.y + t.h * 0.5)
            .fold(f32::MIN, f32::max);
        let (_, title_bottom) = card.top_left_blocks(Vec2::new(960.0, 540.0))[0];
        assert!(
            top <= title_bottom - PICK_CLEAR + 0.01,
            "{top} vs {title_bottom}"
        );
        // Blue's (clear of it) may sit higher.
        let blue = card.picks.iter().find(|p| p.seat == 1).unwrap();
        assert!(blue.at[0].y >= red.at[0].y);
    }

    #[test]
    fn a_per_player_step_is_each_players_hold_and_marks_them_ready() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0, 1]));
        let mut card = PlayCard::new("Dance!").step(levels());
        card.open(&mut ctx);
        card.update(&mut ctx);
        let at = card
            .picks
            .iter()
            .find(|p| p.seat == 0)
            .map(|p| p.at[1])
            .unwrap();
        let mut marked = false;
        for _ in 0..45 {
            let mut i = input(0, &[0, 1]);
            if let Some(j) = i.players[0].as_mut() {
                j[lm::RIGHT_WRIST] = [at.x, at.y, 0.9];
            }
            ctx.next_frame(i);
            card.update(&mut ctx);
            marked |= cmds(&ctx).iter().any(|c| c.0 == op::READY_MARK && c.1 == 0);
        }
        assert!(marked);
        assert_eq!(card.seat_answer("level", 0), Some("lively"));
        assert_eq!(card.seat_answer("level", 1), Some("gentle"));
        assert!(!card.rail().picked(1));
    }

    #[test]
    fn the_grown_ups_panel_never_leaves_the_ready_check_off() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Hop!").step(ponds()).setting(
            Setting::new("lights", "LIGHTS")
                .option(Opt::new("day", "DAY"))
                .option(Opt::new("glow", "GLOW NIGHT")),
        );
        card.open(&mut ctx);
        card.update(&mut ctx);
        let chip = card.grown.as_ref().unwrap().node;
        let mut i = input(0, &[0]);
        i.pressed = vec![chip.0];
        ctx.next_frame(i);
        card.update(&mut ctx);
        ctx.next_frame(input(0, &[0]));
        card.update(&mut ctx);
        assert!(card.panel.is_some());
        assert!(sent(&ctx, op::READY_CHECK, 0));
        // The options side by side: holding GLOW NIGHT picks it.
        let glow = card
            .panel
            .as_ref()
            .unwrap()
            .iter()
            .find(|t| t.1 == PanelHit::Opt(0, 1))
            .unwrap()
            .0
            .node;
        let mut i = input(0, &[0]);
        i.pressed = vec![glow.0];
        ctx.next_frame(i);
        assert_eq!(
            card.update(&mut ctx),
            Some(CardEvent::Setting("lights".into()))
        );
        assert_eq!(card.setting_value("lights"), Some("glow"));
        // Left alone, it closes by itself and the ready check is back.
        for _ in 0..(PANEL_IDLE * 30.0) as usize + 5 {
            ctx.next_frame(input(0, &[0]));
            card.update(&mut ctx);
        }
        assert!(card.panel.is_none());
        ctx.next_frame(input(0, &[0]));
        card.update(&mut ctx);
        assert_eq!(card.ready_sent, Some(protocol::READY_CHOOSING));
    }

    #[test]
    fn a_seat_change_redraws_only_the_band() {
        let mut ctx = Ctx::with_input(input(protocol::FLAG_ENTERED, &[0]));
        let mut card = PlayCard::new("Dance!")
            .title(&[("DANCE", Color::WHITE)])
            .step(levels());
        card.open(&mut ctx);
        card.update(&mut ctx);
        let root = card.root;
        ctx.next_frame(input(protocol::FLAG_PLAYERS_CHANGED, &[0, 1]));
        card.update(&mut ctx);
        assert_eq!(card.root, root);
        assert_eq!(card.picks.len(), 2);
        // (The title wasn't drawn again.)
        assert!(
            !cmds(&ctx)
                .iter()
                .any(|c| c.0 == op::SPAWN && c.2 == "DANCE")
        );
    }
}
