//! The rail: a game's setup as a fixed list of one-question steps, and
//! where the players are on it. Pure logic (no `Ctx`): the card
//! (`card.rs`) draws it and feeds it the players' holds.
//!
//! - A step **skips itself** when it has a single option, or its condition
//!   ([`Step::when`]) is false for the answers so far. Two conditional
//!   steps may share a key: "the length" is frames after BOWLING and
//!   rallies after TABLE TENNIS, each step with its own options.
//! - Every step **starts answered**: the remembered answer, else the
//!   game's default (the gentlest, most typical option).
//! - **Earlier steps** move on when the middle card is held
//!   ([`Rail::choose`]); the **last step** is never held: its middle card is
//!   simply the choice and the ready check starts the round.
//! - A **per-player step** is answered by each seated player with their
//!   own body ([`Rail::seat_choose`]); on the last step, holding your
//!   choice is your ready.
//! - **Express** (a game played before in this session): a summary of the
//!   answers as chips, the ready check armed; holding a chip reopens that
//!   step ([`Rail::reopen`]) and the rail runs on from there.

use crate::protocol::{MAX_PLAYERS, READY_CHOOSING, READY_HANDS, READY_MARKED};

/// The seat colours' names in memory keys (`card.level.red`).
pub const SEAT_KEYS: [&str; MAX_PLAYERS] = ["red", "blue", "green", "purple"];

/// One option of a step: a card on the carousel, one of two side by side,
/// or one of a player's own cards.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Opt {
    /// Stable id (kept in memory: change the label freely, not the id).
    pub id: String,
    /// On the card, big ("CREEK").
    pub label: String,
    /// On the card, small, under the label ("Fireflies at dusk").
    pub blurb: String,
    /// A picture from the package for the card (`cards/creek.jpg`).
    pub image: Option<String>,
    /// One line under the middle card while it's the pick ("Hop over the
    /// stepping stones!"). Empty: none.
    pub how: String,
    /// This option's own start line for the count-in (alone, together),
    /// in place of the card's while it's the answer ("Let's bowl!").
    pub start: Option<(String, String)>,
}

impl Opt {
    /// This option's own count-in start line (alone, together).
    pub fn start_line(mut self, solo: &str, together: &str) -> Opt {
        self.start = Some((solo.into(), together.into()));
        self
    }

    pub fn new(id: &str, label: &str) -> Opt {
        Opt {
            id: id.into(),
            label: label.into(),
            ..Opt::default()
        }
    }
    pub fn blurb(mut self, blurb: &str) -> Opt {
        self.blurb = blurb.into();
        self
    }
    pub fn image(mut self, asset: &str) -> Opt {
        self.image = Some(asset.into());
        self
    }
    pub fn how(mut self, how: &str) -> Opt {
        self.how = how.into();
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepKind {
    /// One answer for everyone, chosen with the host's cursor.
    Group,
    /// One answer per player, each chosen with their own body in their own
    /// half (holding your choice is your ready on the last step).
    PerPlayer,
    /// The game draws the step's content; the card keeps the shell
    /// (question, chips, memory, ready). Answered with
    /// `PlayCard::custom_answer`.
    Custom,
}

/// A condition on the answers so far.
pub type Cond = Box<dyn Fn(&Answers) -> bool>;

/// A condition on how many players are seated now.
pub type SeatCond = Box<dyn Fn(usize) -> bool>;

/// One question on the rail.
pub struct Step {
    /// The answer's key (memory, [`Answers::get`]): plain letters, digits,
    /// `_`, `-`.
    pub key: String,
    /// The question, shown over the band when the rail has more than one
    /// step ("Which pond?").
    pub question: String,
    pub kind: StepKind,
    pub options: Vec<Opt>,
    /// The option a first visit starts on.
    pub default: usize,
    when: Option<Cond>,
    when_seated: Option<SeatCond>,
    /// Kept for the session (on by default; "who's playing" isn't).
    pub remember: bool,
    /// An ordered list (levels): the carousel doesn't wrap round.
    pub ordered: bool,
    /// The shared "who's playing" step ([`Step::who`]).
    pub who: bool,
    /// Per-player: which seats this step asks now (the card sets it each
    /// frame; "who's playing" asks only someone recognised and unconfirmed).
    pub asks: [bool; MAX_PLAYERS],
}

impl Step {
    fn new(key: &str, question: &str, kind: StepKind) -> Step {
        Step {
            key: key.into(),
            question: question.into(),
            kind,
            options: Vec::new(),
            default: 0,
            when: None,
            when_seated: None,
            remember: true,
            ordered: false,
            who: false,
            asks: [true; MAX_PLAYERS],
        }
    }

    /// A step everyone answers together (a place, a song, a mode).
    pub fn group(key: &str, question: &str) -> Step {
        Step::new(key, question, StepKind::Group)
    }

    /// A step each player answers for themselves, with their own body.
    pub fn per_player(key: &str, question: &str) -> Step {
        Step::new(key, question, StepKind::PerPlayer)
    }

    /// A step whose content the game draws (the custom step hook).
    pub fn custom(key: &str, question: &str) -> Step {
        Step::new(key, question, StepKind::Custom)
    }

    /// The shared "who's playing" step: each player the core recognised
    /// but who hasn't said so is asked "Hi Maya?", "That's me!" or
    /// "Someone else" (a guest). Skipped for everyone else, and without
    /// profiles. Never remembered (the core keeps who's who).
    pub fn who() -> Step {
        let mut s = Step::new("who", "Who's playing?", StepKind::PerPlayer)
            .option(Opt::new("me", "That's me!"))
            .option(Opt::new("else", "Someone else"));
        s.remember = false;
        s.who = true;
        s
    }

    pub fn option(mut self, opt: Opt) -> Step {
        self.options.push(opt);
        self
    }

    /// The option a first visit starts on (by index).
    pub fn default(mut self, index: usize) -> Step {
        self.default = index;
        self
    }

    /// The option a first visit starts on (by id; unknown ids are ignored).
    pub fn default_id(mut self, id: &str) -> Step {
        if let Some(i) = self.options.iter().position(|o| o.id == id) {
            self.default = i;
        }
        self
    }

    /// Asked only while `cond` holds for the answers so far.
    pub fn when(mut self, cond: impl Fn(&Answers) -> bool + 'static) -> Step {
        self.when = Some(Box::new(cond));
        self
    }

    /// Asked only while `cond` holds for the number of players seated now
    /// (`|n| n >= 2`: only with two). Checked again whenever someone joins
    /// or leaves during the card: the step appears or goes without a jump
    /// (asked in its place on the rail, or, if the rail is already past
    /// it, shown with the earlier answers, where holding it reopens it),
    /// and a hidden step keeps its answer for when it comes back.
    pub fn when_seated(mut self, cond: impl Fn(usize) -> bool + 'static) -> Step {
        self.when_seated = Some(Box::new(cond));
        self
    }

    /// Ordered options (levels): no wrapping round.
    pub fn ordered(mut self) -> Step {
        self.ordered = true;
        self
    }

    /// Not kept for the session.
    pub fn forget(mut self) -> Step {
        self.remember = false;
        self
    }

    fn applies(&self, a: &Answers) -> bool {
        self.when.as_ref().is_none_or(|c| c(a))
    }

    fn index_of(&self, id: &str) -> Option<usize> {
        self.options.iter().position(|o| o.id == id)
    }

    fn default_id_str(&self) -> String {
        self.options
            .get(self.default.min(self.options.len().saturating_sub(1)))
            .map(|o| o.id.clone())
            .unwrap_or_default()
    }
}

/// The answers so far, by step key (option ids). Per-player answers are
/// kept per seat colour.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Answers {
    group: Vec<(String, String)>,
    seats: Vec<(String, [Option<String>; MAX_PLAYERS])>,
    /// Custom steps' chip labels.
    labels: Vec<(String, String)>,
}

impl Answers {
    /// A group (or custom) step's answer: its option id.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.group
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// The answer is `id`.
    pub fn is(&self, key: &str, id: &str) -> bool {
        self.get(key) == Some(id)
    }

    /// A per-player step's answer for the seat (by colour: 0 Red ...).
    pub fn seat(&self, key: &str, seat: usize) -> Option<&str> {
        self.seats
            .iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, s)| s.get(seat)?.as_deref())
    }

    pub fn set(&mut self, key: &str, id: &str) {
        match self.group.iter_mut().find(|(k, _)| k == key) {
            Some((_, v)) => *v = id.into(),
            None => self.group.push((key.into(), id.into())),
        }
    }

    pub fn set_seat(&mut self, key: &str, seat: usize, id: &str) {
        if seat >= MAX_PLAYERS {
            return;
        }
        match self.seats.iter_mut().find(|(k, _)| k == key) {
            Some((_, s)) => s[seat] = Some(id.into()),
            None => {
                let mut s: [Option<String>; MAX_PLAYERS] = Default::default();
                s[seat] = Some(id.into());
                self.seats.push((key.into(), s));
            }
        }
    }

    fn label(&self, key: &str) -> Option<&str> {
        self.labels
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn set_label(&mut self, key: &str, label: &str) {
        match self.labels.iter_mut().find(|(k, _)| k == key) {
            Some((_, v)) => *v = label.into(),
            None => self.labels.push((key.into(), label.into())),
        }
    }
}

/// Where the players are on the rail.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// Nothing to ask: the ready check alone.
    Ready,
    /// Express: the answers as chips, the ready check armed.
    Summary,
    /// Answering this step (an index into the steps).
    Step(usize),
}

/// A chip: an answer shown small (on the summary, or earlier steps over a
/// later one). Holding it reopens its step.
#[derive(Clone, Debug, PartialEq)]
pub struct Chip {
    pub step: usize,
    /// Per-player: whose answer it is.
    pub seat: Option<usize>,
    pub label: String,
    pub image: Option<String>,
}

/// What a choice did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Moved {
    /// The answer changed; still on the same step.
    Changed,
    /// On to the next step (or the summary's chips were left).
    Advanced,
    /// Nothing changed.
    Same,
}

pub struct Rail {
    pub steps: Vec<Step>,
    pub answers: Answers,
    phase: Phase,
    /// Per-player step: who has chosen on it this time.
    picked: [bool; MAX_PLAYERS],
    /// Who is seated (the card keeps it up to date).
    pub seated: [bool; MAX_PLAYERS],
    /// How many seats are held, for [`Step::when_seated`] (the card counts
    /// a seat until it has been empty for the core's leave grace, so a
    /// moment out of view doesn't flick a step). None: those seated now.
    pub held: Option<usize>,
}

impl Rail {
    pub fn new(steps: Vec<Step>) -> Rail {
        let mut r = Rail {
            steps,
            answers: Answers::default(),
            phase: Phase::Ready,
            picked: [false; MAX_PLAYERS],
            seated: [false; MAX_PLAYERS],
            held: None,
        };
        for s in &r.steps {
            if s.kind != StepKind::PerPlayer
                && !s.options.is_empty()
                && r.answers.get(&s.key).is_none()
            {
                let id = s.default_id_str();
                r.answers.set(&s.key, &id);
            }
        }
        r
    }

    /// Step `i` is asked now: its condition holds, it has a choice to make
    /// (two options or more; a custom step always), and, per player,
    /// someone seated is asked (or nobody is seated yet).
    pub fn live(&self, i: usize) -> bool {
        let Some(s) = self.steps.get(i) else {
            return false;
        };
        let held = self
            .held
            .unwrap_or_else(|| self.seated.iter().filter(|&&x| x).count());
        if !s.applies(&self.answers) || !s.when_seated.as_ref().is_none_or(|c| c(held)) {
            return false;
        }
        match s.kind {
            StepKind::Custom => true,
            StepKind::Group => s.options.len() >= 2,
            StepKind::PerPlayer => {
                let anyone = self.seated.iter().any(|&x| x);
                s.options.len() >= 2
                    && (!anyone || (0..MAX_PLAYERS).any(|k| self.seated[k] && s.asks[k]))
            }
        }
    }

    pub fn live_steps(&self) -> Vec<usize> {
        (0..self.steps.len()).filter(|&i| self.live(i)).collect()
    }

    /// The last step asked now (the one the ready check closes).
    pub fn last_live(&self) -> Option<usize> {
        (0..self.steps.len()).rev().find(|&i| self.live(i))
    }

    pub fn is_last(&self, i: usize) -> bool {
        self.last_live() == Some(i)
    }

    fn next_live_after(&self, i: usize) -> Option<usize> {
        (i + 1..self.steps.len()).find(|&j| self.live(j))
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Starts the rail: `express` (played before this session) opens on
    /// the summary when there are two steps or more; a single step is its
    /// own express (its live carousel, opened on the remembered answer: one
    /// raise plays it, a 0.8 s turn changes it; 2026-11-27).
    /// Else on the first step asked. Nothing to ask: the ready check alone.
    pub fn begin(&mut self, express: bool) {
        self.picked = [false; MAX_PLAYERS];
        let live = self.live_steps();
        self.phase = match live.first() {
            None => Phase::Ready,
            Some(_) if express && live.len() >= 2 => Phase::Summary,
            Some(&i) => Phase::Step(i),
        };
    }

    /// Keeps the phase sound after the seats or the answers changed: a
    /// step no longer asked moves on (or back to the last one asked).
    pub fn settle(&mut self) {
        match self.phase {
            Phase::Step(i) if !self.live(i) => {
                self.phase = match self.next_live_after(i).or_else(|| self.last_live()) {
                    Some(j) => Phase::Step(j),
                    None => Phase::Ready,
                };
                self.picked = [false; MAX_PLAYERS];
            }
            Phase::Summary if self.last_live().is_none() => self.phase = Phase::Ready,
            Phase::Ready => {
                if let Some(&i) = self.live_steps().first() {
                    // (Someone sat down and a per-player step now asks.)
                    self.phase = Phase::Step(i);
                }
            }
            _ => {}
        }
    }

    /// The step being answered, if any.
    pub fn current(&self) -> Option<usize> {
        match self.phase {
            Phase::Step(i) => Some(i),
            _ => None,
        }
    }

    /// The ready check this phase wants (protocol::READY_*), or 0: none
    /// (an earlier step: a raised hand is reserved for the ready).
    pub fn ready_mode(&self) -> u8 {
        match self.phase {
            Phase::Ready => READY_HANDS,
            Phase::Summary => READY_CHOOSING,
            Phase::Step(i) if !self.is_last(i) => 0,
            Phase::Step(i) => match self.steps[i].kind {
                StepKind::PerPlayer => READY_MARKED,
                _ => READY_CHOOSING,
            },
        }
    }

    /// The index of a step's answer (its default when unanswered).
    pub fn index(&self, step: usize) -> usize {
        let s = &self.steps[step];
        self.answers
            .get(&s.key)
            .and_then(|id| s.index_of(id))
            .unwrap_or(s.default.min(s.options.len().saturating_sub(1)))
    }

    /// A per-player step's index for a seat (its default when unanswered).
    pub fn seat_index(&self, step: usize, seat: usize) -> usize {
        let s = &self.steps[step];
        self.answers
            .seat(&s.key, seat)
            .and_then(|id| s.index_of(id))
            .unwrap_or(s.default.min(s.options.len().saturating_sub(1)))
    }

    /// The carousel came to rest on option `index` of the current group
    /// step (or one of two was picked on the last step): the answer.
    pub fn turn(&mut self, index: usize) -> Moved {
        let Some(i) = self.current() else {
            return Moved::Same;
        };
        let s = &self.steps[i];
        let Some(id) = s.options.get(index).map(|o| o.id.clone()) else {
            return Moved::Same;
        };
        if self.answers.is(&s.key, &id) {
            return Moved::Same;
        }
        let key = s.key.clone();
        self.answers.set(&key, &id);
        Moved::Changed
    }

    /// Option `index` of the current group step was held (chosen): the
    /// answer, and on an earlier step, on to the next.
    pub fn choose(&mut self, index: usize) -> Moved {
        let Some(i) = self.current() else {
            return Moved::Same;
        };
        let changed = self.turn(index);
        if self.is_last(i) {
            return changed;
        }
        self.advance(i);
        Moved::Advanced
    }

    fn advance(&mut self, from: usize) {
        self.picked = [false; MAX_PLAYERS];
        if let Some(j) = self.next_live_after(from) {
            self.phase = Phase::Step(j);
        }
    }

    /// A custom step's answer (the game's own id and the chip's words);
    /// on an earlier step, on to the next.
    pub fn custom_answer(&mut self, id: &str, label: &str) -> Moved {
        let Some(i) = self
            .current()
            .filter(|&i| self.steps[i].kind == StepKind::Custom)
        else {
            return Moved::Same;
        };
        let key = self.steps[i].key.clone();
        self.answers.set(&key, id);
        self.answers.set_label(&key, label);
        if self.is_last(i) {
            return Moved::Changed;
        }
        self.advance(i);
        Moved::Advanced
    }

    /// A seated player held option `index` of the current per-player step:
    /// their answer. Returns whether everyone asked has now chosen (on an
    /// earlier step the rail then moves on by itself).
    pub fn seat_choose(&mut self, seat: usize, index: usize) -> bool {
        let Some(i) = self
            .current()
            .filter(|&i| self.steps[i].kind == StepKind::PerPlayer)
        else {
            return false;
        };
        if seat >= MAX_PLAYERS {
            return false;
        }
        let Some(id) = self.steps[i].options.get(index).map(|o| o.id.clone()) else {
            return false;
        };
        let key = self.steps[i].key.clone();
        self.answers.set_seat(&key, seat, &id);
        self.picked[seat] = true;
        let done = self.everyone_picked();
        if done && !self.is_last(i) {
            self.advance(i);
        }
        done
    }

    /// Whether a seat has chosen on the current per-player step.
    pub fn picked(&self, seat: usize) -> bool {
        self.picked.get(seat).copied().unwrap_or(false)
    }

    /// A player's choice no longer counts (they left their seat).
    pub fn unpick(&mut self, seat: usize) {
        if seat < MAX_PLAYERS {
            self.picked[seat] = false;
        }
    }

    /// Every seated player the current per-player step asks has chosen.
    pub fn everyone_picked(&self) -> bool {
        let Some(i) = self.current() else {
            return false;
        };
        let s = &self.steps[i];
        let asked: Vec<usize> = (0..MAX_PLAYERS)
            .filter(|&k| self.seated[k] && s.asks[k])
            .collect();
        !asked.is_empty() && asked.iter().all(|&k| self.picked[k])
    }

    /// Back to step `i` (a chip held): the rail runs on from there.
    pub fn reopen(&mut self, i: usize) -> bool {
        if !self.live(i) || self.phase == Phase::Step(i) {
            return false;
        }
        self.phase = Phase::Step(i);
        self.picked = [false; MAX_PLAYERS];
        true
    }

    /// The chips to show: on the summary, every answer (per-player: one
    /// per seated player asked); on a step, the steps answered before it.
    pub fn chips(&self) -> Vec<Chip> {
        let upto = match self.phase {
            Phase::Ready => return Vec::new(),
            Phase::Summary => self.steps.len(),
            Phase::Step(i) => i,
        };
        let mut out = Vec::new();
        for i in (0..upto).filter(|&i| self.live(i)) {
            let s = &self.steps[i];
            match s.kind {
                StepKind::Group => {
                    let o = &s.options[self.index(i)];
                    out.push(Chip {
                        step: i,
                        seat: None,
                        label: o.label.clone(),
                        image: o.image.clone(),
                    });
                }
                StepKind::Custom => {
                    let label = self
                        .answers
                        .label(&s.key)
                        .or(self.answers.get(&s.key))
                        .unwrap_or("")
                        .to_string();
                    if !label.is_empty() {
                        out.push(Chip {
                            step: i,
                            seat: None,
                            label,
                            image: None,
                        });
                    }
                }
                StepKind::PerPlayer => {
                    for k in (0..MAX_PLAYERS).filter(|&k| self.seated[k] && s.asks[k]) {
                        let o = &s.options[self.seat_index(i, k)];
                        out.push(Chip {
                            step: i,
                            seat: Some(k),
                            label: o.label.clone(),
                            image: o.image.clone(),
                        });
                    }
                }
            }
        }
        out
    }

    // ---- memory ------------------------------------------------------

    /// The answers to keep for the session: (key, value) pairs.
    pub fn memo_entries(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for s in self.steps.iter().filter(|s| s.remember) {
            match s.kind {
                StepKind::PerPlayer => {
                    for (k, name) in SEAT_KEYS.iter().enumerate() {
                        if let Some(id) = self.answers.seat(&s.key, k) {
                            out.push((format!("card.{}.{name}", s.key), id.to_string()));
                        }
                    }
                }
                _ => {
                    if let Some(id) = self.answers.get(&s.key) {
                        out.push((format!("card.{}", s.key), id.to_string()));
                    }
                    if let Some(l) = self.answers.label(&s.key) {
                        out.push((format!("card.{}.label", s.key), l.to_string()));
                    }
                }
            }
        }
        out.dedup();
        out
    }

    /// Takes back the answers kept for the session (`recall` a key's
    /// value). Unknown option ids are ignored (the default stays).
    pub fn restore(&mut self, recall: impl Fn(&str) -> Option<String>) {
        for i in 0..self.steps.len() {
            let s = &self.steps[i];
            if !s.remember {
                continue;
            }
            let key = s.key.clone();
            match s.kind {
                StepKind::PerPlayer => {
                    for (k, name) in SEAT_KEYS.iter().enumerate() {
                        if let Some(id) = recall(&format!("card.{key}.{name}"))
                            .filter(|id| s.index_of(id).is_some())
                        {
                            self.answers.set_seat(&key, k, &id);
                        }
                    }
                }
                StepKind::Group => {
                    // (Two conditional steps may share a key: only an id
                    // one of them knows.)
                    if let Some(id) =
                        recall(&format!("card.{key}")).filter(|id| s.index_of(id).is_some())
                    {
                        self.answers.set(&key, &id);
                    }
                }
                StepKind::Custom => {
                    if let Some(id) = recall(&format!("card.{key}")) {
                        self.answers.set(&key, &id);
                    }
                    if let Some(l) = recall(&format!("card.{key}.label")) {
                        self.answers.set_label(&key, &l);
                    }
                }
            }
        }
    }

    /// Under a conditional step the options may change: an answer the
    /// step now doesn't know goes back to its default.
    pub fn tidy(&mut self) {
        for i in 0..self.steps.len() {
            if !self.live(i) || self.steps[i].kind != StepKind::Group {
                continue;
            }
            let s = &self.steps[i];
            let known = self
                .answers
                .get(&s.key)
                .is_some_and(|id| s.index_of(id).is_some());
            if !known {
                let (key, id) = (s.key.clone(), s.default_id_str());
                self.answers.set(&key, &id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ponds() -> Step {
        Step::group("pond", "Which pond?")
            .option(Opt::new("sunny", "SUNNY"))
            .option(Opt::new("creek", "CREEK"))
            .option(Opt::new("night", "NIGHT"))
    }

    /// Leisure Lounge-like: game, then the length that follows the game, then
    /// lights (a single option: skipped).
    fn lounge() -> Rail {
        Rail::new(vec![
            Step::group("game", "Which game?")
                .option(Opt::new("bowling", "BOWLING"))
                .option(Opt::new("tennis", "TABLE TENNIS")),
            Step::group("length", "How long?")
                .when(|a| a.is("game", "bowling"))
                .option(Opt::new("f5", "5 FRAMES"))
                .option(Opt::new("f10", "10 FRAMES")),
            Step::group("length", "How long?")
                .when(|a| a.is("game", "tennis"))
                .option(Opt::new("r7", "TO 7"))
                .option(Opt::new("r11", "TO 11")),
            Step::group("lights", "Lights?").option(Opt::new("day", "DAY")),
        ])
    }

    #[test]
    fn a_step_with_one_option_skips_itself() {
        let mut r = Rail::new(vec![
            Step::group("only", "?").option(Opt::new("a", "A")),
            ponds(),
        ]);
        assert_eq!(r.live_steps(), vec![1]);
        r.begin(false);
        assert_eq!(r.phase(), Phase::Step(1));
        // Still answered: by its one option.
        assert_eq!(r.answers.get("only"), Some("a"));
        // The last step: its middle card is the choice; the ready check
        // (cursor raises aside) starts.
        assert_eq!(r.ready_mode(), READY_CHOOSING);
        assert_eq!(r.turn(1), Moved::Changed);
        assert_eq!(r.answers.get("pond"), Some("creek"));
        assert_eq!(r.phase(), Phase::Step(1));
    }

    #[test]
    fn no_steps_is_just_the_ready_check() {
        let mut r = Rail::new(vec![]);
        r.begin(true);
        assert_eq!(r.phase(), Phase::Ready);
        assert_eq!(r.ready_mode(), READY_HANDS);
        assert!(r.chips().is_empty());
    }

    #[test]
    fn conditional_steps_follow_the_earlier_answer() {
        let mut r = lounge();
        // Bowling (the default): its length step; lights has one option.
        assert_eq!(r.live_steps(), vec![0, 1]);
        r.begin(false);
        assert_eq!(r.phase(), Phase::Step(0));
        // An earlier step: no ready check; holding the middle card moves on.
        assert_eq!(r.ready_mode(), 0);
        assert_eq!(r.choose(1), Moved::Advanced);
        assert_eq!(r.answers.get("game"), Some("tennis"));
        // Table tennis: the other length step, with its own options.
        assert_eq!(r.phase(), Phase::Step(2));
        assert!(r.is_last(2));
        r.tidy();
        assert_eq!(r.answers.get("length"), Some("r7"));
        assert_eq!(r.ready_mode(), READY_CHOOSING);
        // The chips over it: the game.
        let chips = r.chips();
        assert_eq!(chips.len(), 1);
        assert_eq!(
            (chips[0].step, chips[0].label.as_str()),
            (0, "TABLE TENNIS")
        );
        // Holding that chip reopens the game step; the rail runs on again.
        assert!(r.reopen(0));
        assert_eq!(r.choose(0), Moved::Advanced);
        assert_eq!(r.phase(), Phase::Step(1));
        r.tidy();
        assert_eq!(r.answers.get("length"), Some("f5"));
    }

    #[test]
    fn per_player_steps_are_each_players_own_and_holding_is_ready() {
        let mut r = Rail::new(vec![
            ponds(),
            Step::per_player("level", "How lively?")
                .option(Opt::new("gentle", "GENTLE"))
                .option(Opt::new("lively", "LIVELY"))
                .option(Opt::new("wild", "WILD")),
        ]);
        r.seated = [true, true, false, false];
        r.begin(false);
        assert_eq!(r.choose(2), Moved::Advanced);
        assert_eq!(r.phase(), Phase::Step(1));
        // The last step, per player: only the players' own holds count.
        assert_eq!(r.ready_mode(), READY_MARKED);
        assert!(!r.seat_choose(0, 1));
        assert!(r.picked(0) && !r.picked(1));
        assert!(r.seat_choose(1, 0));
        assert_eq!(r.answers.seat("level", 0), Some("lively"));
        assert_eq!(r.answers.seat("level", 1), Some("gentle"));
        // A third player sits down: they're asked too.
        r.seated[2] = true;
        assert!(!r.everyone_picked());
        // Unanswered seats read the default.
        assert_eq!(r.seat_index(1, 2), 0);
        // Remembered per seat colour.
        let memo = r.memo_entries();
        assert!(memo.contains(&("card.level.red".into(), "lively".into())));
        assert!(memo.contains(&("card.level.blue".into(), "gentle".into())));
        assert!(memo.contains(&("card.pond".into(), "night".into())));
    }

    /// Steel Showdown-like: Versus or Team up, asked only with two seated,
    /// then the pond (anything after it).
    fn duo_rail() -> Rail {
        Rail::new(vec![
            Step::group("mode", "How to play?")
                .option(Opt::new("versus", "VERSUS"))
                .option(Opt::new("team", "TEAM UP"))
                .default_id("team")
                .when_seated(|n| n >= 2),
            ponds(),
        ])
    }

    #[test]
    fn a_step_on_the_seat_count_comes_and_goes_with_the_players() {
        let mut r = duo_rail();
        // Alone: the mode step skips itself; the pond is the only step.
        r.seated = [true, false, false, false];
        r.begin(false);
        assert_eq!(r.live_steps(), vec![1]);
        assert_eq!(r.phase(), Phase::Step(1));
        // A second player sits down while the pond is up: the mode step is
        // back, but the rail doesn't jump back to it (it's behind the
        // current step, with the earlier answers, on its default).
        r.seated[1] = true;
        r.settle();
        assert_eq!(r.live_steps(), vec![0, 1]);
        assert_eq!(r.phase(), Phase::Step(1));
        assert_eq!(r.answers.get("mode"), Some("team"));
        // Holding it reopens it; they choose Versus and move on.
        assert!(r.reopen(0));
        assert_eq!(r.choose(0), Moved::Advanced);
        assert_eq!(r.answers.get("mode"), Some("versus"));
        // Blue leaves: the step goes, its answer kept...
        r.seated[1] = false;
        r.settle();
        assert_eq!(r.live_steps(), vec![1]);
        assert_eq!(r.answers.get("mode"), Some("versus"));
        // ... and it's there again, on Versus, when they come back.
        r.seated[1] = true;
        r.settle();
        assert!(r.live(0));
        assert_eq!(r.index(0), 0);
        let memo = r.memo_entries();
        assert!(memo.contains(&("card.mode".into(), "versus".into())));
    }

    #[test]
    fn express_stays_on_its_live_carousel_when_a_seat_count_step_appears() {
        // A second visit alone: one step asked, so express is the live
        // carousel on the pond, not the summary.
        let mut r = duo_rail();
        r.seated = [true, false, false, false];
        r.begin(true);
        assert_eq!(r.phase(), Phase::Step(1));
        // Blue sits down mid-card: the mode step comes back behind it, but
        // the card doesn't switch to the summary's chips.
        r.seated[1] = true;
        r.settle();
        assert_eq!(r.phase(), Phase::Step(1));
        assert!(r.live(0));
    }

    #[test]
    fn a_seat_count_step_that_is_up_moves_on_when_it_goes() {
        let mut r = duo_rail();
        r.seated = [true, true, false, false];
        r.begin(false);
        assert_eq!(r.phase(), Phase::Step(0));
        // Blue leaves while the mode step is the one up: the rail moves on
        // to the next step asked (no stuck, hidden step).
        r.seated[1] = false;
        r.settle();
        assert_eq!(r.phase(), Phase::Step(1));
        assert!(r.is_last(1));
    }

    #[test]
    fn an_earlier_per_player_step_moves_on_when_everyone_has_chosen() {
        let mut r = Rail::new(vec![
            Step::per_player("bot", "Your robot?")
                .option(Opt::new("a", "A"))
                .option(Opt::new("b", "B")),
            ponds(),
        ]);
        r.seated = [true, false, true, false];
        r.begin(false);
        assert_eq!(r.ready_mode(), 0);
        r.seat_choose(0, 1);
        assert_eq!(r.phase(), Phase::Step(0));
        r.seat_choose(2, 0);
        assert_eq!(r.phase(), Phase::Step(1));
    }

    #[test]
    fn who_asks_only_those_recognised() {
        let mut r = Rail::new(vec![ponds(), Step::who()]);
        r.seated = [true, true, false, false];
        // Nobody recognised: the step skips itself, the ponds are last.
        r.steps[1].asks = [false; MAX_PLAYERS];
        assert_eq!(r.last_live(), Some(0));
        // Blue is recognised: only Blue is asked.
        r.steps[1].asks = [false, true, false, false];
        assert_eq!(r.last_live(), Some(1));
        r.begin(false);
        r.choose(0);
        assert_eq!(r.phase(), Phase::Step(1));
        assert!(r.seat_choose(1, 0));
        assert_eq!(r.steps[1].options[0].label, "That's me!");
        assert_eq!(r.steps[1].options[1].label, "Someone else");
        // Never remembered.
        assert!(
            r.memo_entries()
                .iter()
                .all(|(k, _)| !k.starts_with("card.who"))
        );
        // Blue confirmed: no longer asked, the rail settles back.
        r.steps[1].asks = [false; MAX_PLAYERS];
        r.settle();
        assert_eq!(r.phase(), Phase::Step(0));
    }

    #[test]
    fn express_opens_on_the_summary_and_a_chip_reopens_its_step() {
        let mut r = lounge();
        r.begin(false);
        r.choose(1);
        r.tidy();
        r.turn(1);
        let memo = r.memo_entries();
        // A later visit this session: the answers come back, as chips.
        let mut r = lounge();
        r.restore(|k| memo.iter().find(|(m, _)| m == k).map(|(_, v)| v.clone()));
        r.begin(true);
        assert_eq!(r.phase(), Phase::Summary);
        // One raised hand (the host's cursor aside) plays the same again.
        assert_eq!(r.ready_mode(), READY_CHOOSING);
        let labels: Vec<String> = r.chips().into_iter().map(|c| c.label).collect();
        assert_eq!(labels, vec!["TABLE TENNIS", "TO 11"]);
        // Holding the length chip reopens it: it's the last step, so the
        // ready check is on again there.
        assert!(r.reopen(2));
        assert_eq!(r.phase(), Phase::Step(2));
        assert_eq!(r.ready_mode(), READY_CHOOSING);
        assert_eq!(r.chips().len(), 1);
    }

    #[test]
    fn a_single_step_is_its_own_express() {
        let mut r = Rail::new(vec![ponds()]);
        r.restore(|k| (k == "card.pond").then(|| "night".to_string()));
        r.begin(true);
        // The live carousel, opened on the remembered pond: one raise plays.
        assert_eq!(r.phase(), Phase::Step(0));
        assert_eq!(r.answers.get("pond"), Some("night"));
        assert_eq!(r.ready_mode(), READY_CHOOSING);
        assert!(r.chips().is_empty());
    }

    #[test]
    fn a_fresh_start_opens_on_the_defaults() {
        let mut r = Rail::new(vec![ponds().default_id("creek")]);
        r.restore(|_| None);
        r.begin(false);
        assert_eq!(r.answers.get("pond"), Some("creek"));
        assert_eq!(r.phase(), Phase::Step(0));
        // An id no step knows (an older build's) is ignored.
        let mut r = Rail::new(vec![ponds()]);
        r.restore(|k| (k == "card.pond").then(|| "moon".to_string()));
        assert_eq!(r.answers.get("pond"), Some("sunny"));
    }

    #[test]
    fn a_custom_step_keeps_the_games_answer_and_chip() {
        let mut r = Rail::new(vec![Step::custom("buddy", "Who comes along?"), ponds()]);
        r.begin(false);
        assert_eq!(r.phase(), Phase::Step(0));
        assert_eq!(r.custom_answer("owl", "OWL"), Moved::Advanced);
        assert_eq!(r.phase(), Phase::Step(1));
        assert_eq!(r.chips()[0].label, "OWL");
        let memo = r.memo_entries();
        let mut again = Rail::new(vec![Step::custom("buddy", "Who comes along?"), ponds()]);
        again.restore(|k| memo.iter().find(|(m, _)| m == k).map(|(_, v)| v.clone()));
        again.begin(true);
        assert_eq!(again.chips()[0].label, "OWL");
    }

    #[test]
    fn no_fixed_step_cap() {
        let steps: Vec<Step> = (0..7)
            .map(|k| {
                Step::group(&format!("s{k}"), "?")
                    .option(Opt::new("a", "A"))
                    .option(Opt::new("b", "B"))
            })
            .collect();
        let mut r = Rail::new(steps);
        r.begin(false);
        for k in 0..6 {
            assert_eq!(r.phase(), Phase::Step(k));
            assert_eq!(r.choose(1), Moved::Advanced);
        }
        assert_eq!(r.phase(), Phase::Step(6));
        assert_eq!(r.ready_mode(), READY_CHOOSING);
        assert_eq!(r.chips().len(), 6);
    }
}
