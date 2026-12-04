//! The Play Card: one shared setup screen for every game, "on rails"
//! (docs/SETUP.md).
//!
//! A game describes its setup as a rail of one-question [`Step`]s (a
//! place, a song, a mode; a per-player choice; a condition on an earlier
//! answer; one step of its own). The card draws it the same way in every
//! game, keeps the answers for the session (in memory only, until the app
//! closes), runs the core's ready check and its one count-in (with the
//! game's start line), and the core's end band (KEEP PLAYING / GO BACK, a
//! quiet time-out back to the card). The game only says what the steps
//! are, shows a live preview when an answer changes, and plays on
//! [`CardEvent::Start`].
//!
//! ```ignore
//! let card = PlayCard::new("Hop home to the frog family!")
//!     .title(&[("LILY", pink), ("HOP", green)])
//!     .start_line("Hop home, little frog!", "Hop home together, little frogs!")
//!     .step(Step::group("pond", "Which pond?")
//!         .option(Opt::new("sunny", "SUNNY POND").image("cards/sunny.jpg"))
//!         .option(Opt::new("creek", "STEPPING STONES").image("cards/creek.jpg"))
//!         .option(Opt::new("night", "FIREFLY NIGHT").image("cards/night.jpg")));
//! // new(): card.open(ctx);  each frame: match card.update(ctx) { ... }
//! // the round's celebration done: card.round_over(ctx);
//! ```

mod card;
mod rail;

pub use card::{CardEvent, PlayCard, Setting};
pub use rail::{Answers, Chip, Moved, Opt, Phase, Rail, SEAT_KEYS, Step, StepKind};

use crate::Ctx;
use crate::protocol::{self, op};

impl Ctx {
    /// The core has the Play Card's pieces (protocol::FLAG_CARD): ready
    /// check modes and marks, the count-in's start line, session memory,
    /// the end choice's quiet time-out.
    pub fn has_card(&self) -> bool {
        self.input.flags & protocol::FLAG_CARD != 0
    }

    /// The end choice closed by itself this frame (nobody chose for
    /// protocol::END_QUIET_SECS): go back to the card.
    pub fn end_timed_out(&self) -> bool {
        self.input.flags & protocol::FLAG_END_TIMEOUT != 0
    }

    /// The ready check in a mode (protocol::READY_HANDS, READY_CHOOSING,
    /// READY_MARKED), or off (0). An older core gets the plain check.
    pub fn ready_check_mode(&mut self, mode: u8) {
        let mode = if mode != 0 && !self.has_card() {
            protocol::READY_HANDS
        } else {
            mode
        };
        self.out.u8(op::READY_CHECK).u8(mode);
    }

    /// The player in `slot` is ready (or not) in the ready check on now:
    /// holding their own choice on a per-player step. (Skipped on an
    /// older core.)
    pub fn ready_mark(&mut self, slot: usize, ready: bool) {
        if self.has_card() {
            self.out
                .u8(op::READY_MARK)
                .u8(slot.min(255) as u8)
                .u8(ready as u8);
        }
    }

    /// The game's start line, shown big with the core's "Starting in N"
    /// while the ready check counts in ("Hop home, little frog!"); empty:
    /// none. With it, a game runs no count-in of its own. (Skipped on an
    /// older core: check [`Ctx::has_card`] and keep your own then.)
    pub fn count_in_line(&mut self, line: &str) {
        if self.has_card() {
            self.out.u8(op::COUNT_IN_LINE).str(line);
        }
    }

    /// The core's head marks (the host's badge) keep off `node`'s area of
    /// `size`, centred on it (Vec2::ZERO: no longer). Buttons are kept
    /// clear already; this is for a choice that isn't one. (Skipped on an
    /// older core.)
    pub fn keep_clear(&mut self, node: crate::Node, size: crate::Vec2) {
        if self.has_card() {
            self.out
                .u8(op::KEEP_CLEAR)
                .u32(node.0)
                .f32(size.x)
                .f32(size.y);
        }
    }

    /// A value kept for this game for the session (op::MEMO_SET), in
    /// memory only: a fresh app start has none.
    pub fn memo(&self, key: &str) -> Option<&str> {
        self.memo
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// Keeps a value for the session (empty: forget it). Keys are 1..=64
    /// of [A-Za-z0-9_.-]; values up to protocol::MEMO_VALUE_MAX bytes.
    pub fn memo_set(&mut self, key: &str, value: &str) {
        if !protocol::save_key_ok(key) || value.len() > protocol::MEMO_VALUE_MAX {
            self.log(&format!("memo: refused {key:?}"));
            return;
        }
        if self.memo(key) == Some(value) || (value.is_empty() && self.memo(key).is_none()) {
            return;
        }
        self.memo.retain(|(k, _)| k != key);
        if !value.is_empty() {
            self.memo.push((key.into(), value.into()));
        }
        if self.has_card() {
            self.out.u8(op::MEMO_SET).str(key).str(value);
        }
    }

    /// The game has ended: the core's end band (KEEP PLAYING / GO BACK)
    /// with its quiet time-out back to the card (FLAG_END_TIMEOUT). On an
    /// older core, [`Ctx::game_over`].
    pub fn game_over_quiet(&mut self) {
        if !self.has_card() {
            self.game_over();
        } else if self.has_end_choice() {
            self.out.u8(op::END_CHOICE).u8(2);
        }
    }
}
