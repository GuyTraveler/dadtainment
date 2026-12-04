//! Spoken lines (docs/SDK-SPEECH.md): `ctx.say("Which is more?", Voice::Guide)`.
//!
//! Games speak to help the youngest players (who can't read the board
//! yet), to praise, and to give hints. The core speaks a line from, in
//! order:
//! 1. **the package's pre-rendered clip** for it: `say/<voice>-<hash>.ogg`
//!    ([`clip_name`]), made at build time by the `tools/tts` prerender tool (a
//!    neural voice on the build machine, so nothing heavy runs, and nothing
//!    heats, on the phone);
//! 2. on the phone, without a clip, **the phone's own text-to-speech** (the
//!    system engine: nothing bundled), for dynamic text such as names;
//! 3. on the desktop, without a clip, it is logged (`say: ...`).
//!
//! One line at a time: a new line stops the last, unless queued. Lines are
//! matched to clips by their [`normalise`]d text, so "Great thinking!" and
//! "great  thinking!" share a clip.

use crate::Ctx;
use crate::protocol::{self, op};

/// Who speaks. Pre-rendered clips use a different voice per kind; the
/// phone's engine changes its pitch and pace.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(u8)]
pub enum Voice {
    /// The warm, unhurried narrator: questions, hints, praise.
    #[default]
    Guide = 0,
    /// A brighter, quicker voice: a pet or a friendly creature.
    Bright = 1,
}

impl Voice {
    pub fn from_wire(v: u8) -> Voice {
        if v == 1 { Voice::Bright } else { Voice::Guide }
    }
}

/// A line's text as clips are matched: trimmed, lower case, runs of
/// white space as one space, without a final full stop. Symbols stay
/// ("3 + 2" and "3 - 2" are different lines).
pub fn normalise(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut s = words.join(" ").to_lowercase();
    while s.ends_with('.') {
        s.pop();
    }
    s
}

/// The package file of a line's pre-rendered clip:
/// `say/<voice>-<FNV-1a 64 of the normalised text, hex>.ogg`.
/// (tools/tts names them the same way.)
pub fn clip_name(text: &str, voice: Voice) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in normalise(text).bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("say/{}-{h:016x}.ogg", voice as u8)
}

impl Ctx {
    /// The core can speak (op::SAY). An older core can't: show the words.
    pub fn has_speech(&self) -> bool {
        self.input.flags & protocol::FLAG_SPEECH != 0
    }

    /// Speaks a line now (stopping any line still being spoken).
    pub fn say(&mut self, text: &str, voice: Voice) {
        self.say_with(text, voice, 0);
    }

    /// Speaks a line after the one being spoken.
    pub fn say_next(&mut self, text: &str, voice: Voice) {
        self.say_with(text, voice, op::SAYF_QUEUE);
    }

    /// Reads a learning line aloud (a question, an answer, a hint) after
    /// the one being spoken: never dropped as a repeat (`op::SAYF_READ`).
    /// Space these yourself; keep praise and chatter on `say`/`say_next`.
    pub fn say_read(&mut self, text: &str, voice: Voice) {
        self.say_with(text, voice, op::SAYF_QUEUE | op::SAYF_READ);
    }

    /// Stops speaking.
    pub fn say_stop(&mut self) {
        self.say_with("", Voice::Guide, 0);
    }

    fn say_with(&mut self, text: &str, voice: Voice, flags: u8) {
        if self.has_speech() {
            self.out.u8(op::SAY).u8(voice as u8).u8(flags).str(text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_match_clips_by_their_words() {
        assert_eq!(normalise("  Great   thinking!  "), "great thinking!");
        assert_eq!(normalise("How many?."), "how many?");
        assert_eq!(
            clip_name("Great thinking!", Voice::Guide),
            clip_name("great thinking! ", Voice::Guide)
        );
        assert_ne!(
            clip_name("3 + 2", Voice::Guide),
            clip_name("3 - 2", Voice::Guide)
        );
        assert_ne!(
            clip_name("Hi", Voice::Guide),
            clip_name("Hi", Voice::Bright)
        );
        // The same hash as tools/tts (FNV-1a 64).
        assert_eq!(clip_name("", Voice::Guide), "say/0-cbf29ce484222325.ogg");
        assert_eq!(clip_name("a", Voice::Guide), "say/0-af63dc4c8601ec8c.ogg");
    }

    #[test]
    fn an_older_core_is_never_sent_the_op() {
        let mut ctx = Ctx::new();
        ctx.say("Hello", Voice::Guide);
        assert!(ctx.commands().is_empty());
        let mut w = protocol::Writer::default();
        protocol::Input {
            flags: protocol::FLAG_SPEECH,
            ..Default::default()
        }
        .encode(&mut w);
        assert!(ctx.begin_frame(&w.buf));
        ctx.say("Hello", Voice::Bright);
        let mut r = protocol::Reader::new(ctx.commands());
        assert_eq!((r.u8(), r.u8(), r.u8(), r.str()), (op::SAY, 1, 0, "Hello"));
    }
}
