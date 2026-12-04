//! Who is playing, and what a game keeps for them (docs/SDK-PROFILES.md).
//!
//! The family's profiles live on the device (quick profiles a game
//! makes: a name, a colour, the look seen then). When someone sits down, the core
//! guesses who they are from their look ([`Identity::guess`]); the game
//! asks them ("Hi Maya?") and confirms it ([`Ctx::confirm_identity`]),
//! once a session: from then on [`Identity::confirmed`] follows that
//! person into every game. A game keeps its own small key/value saves per
//! profile, in its own space ([`Ctx::save_set`], [`Ctx::save_load`]).
//! Nothing leaves the device; guests keep nothing.
//!
//! ```ignore
//! if ctx.has_profiles() {
//!     let id = ctx.identity(slot);
//!     match id.confirmed {
//!         Who::Unknown => { /* ask: id.guess is the core's guess */ }
//!         Who::Profile(p) => { ctx.save_load(p); /* read ctx.saves_for(p) next frame */ }
//!         Who::Guest => { /* play without saving */ }
//!     }
//! }
//! ```

use crate::protocol::{self, FamilyProfile, PROFILE_GUEST, PROFILE_NONE, op};
use crate::{Color, Ctx};

/// Who a player is.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Who {
    /// Not known (not confirmed, or no guess).
    #[default]
    Unknown,
    /// A family profile (its id).
    Profile(u32),
    /// Plays as a guest: nothing is kept.
    Guest,
}

impl Who {
    pub fn from_wire(v: u32) -> Who {
        match v {
            PROFILE_NONE => Who::Unknown,
            PROFILE_GUEST => Who::Guest,
            id => Who::Profile(id),
        }
    }

    pub fn to_wire(self) -> u32 {
        match self {
            Who::Unknown => PROFILE_NONE,
            Who::Guest => PROFILE_GUEST,
            Who::Profile(id) => id,
        }
    }

    /// The profile, if a family profile.
    pub fn profile(self) -> Option<u32> {
        match self {
            Who::Profile(id) => Some(id),
            _ => None,
        }
    }
}

/// A seat's identity this frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Identity {
    /// The core's guess from their look (a profile id), while unconfirmed.
    pub guess: Option<u32>,
    /// Who they said they are (Unknown until confirmed).
    pub confirmed: Who,
}

impl Ctx {
    /// The core has profiles and saves (else IDENTIFY .. SAVE_SET would
    /// stop the frame): without them, play everyone as a guest.
    pub fn has_profiles(&self) -> bool {
        self.input.flags & protocol::FLAG_PROFILES != 0
    }

    /// The family's profiles on this device.
    pub fn family(&self) -> &[FamilyProfile] {
        &self.input.family
    }

    /// One family profile by id.
    pub fn family_profile(&self, id: u32) -> Option<&FamilyProfile> {
        self.input.family.iter().find(|p| p.id == id)
    }

    /// The player in `slot`: the core's guess and who they confirmed.
    pub fn identity(&self, slot: usize) -> Identity {
        let (guess, confirmed) = self
            .input
            .identity
            .get(slot)
            .copied()
            .unwrap_or((PROFILE_NONE, PROFILE_NONE));
        Identity {
            guess: Who::from_wire(guess).profile(),
            confirmed: Who::from_wire(confirmed),
        }
    }

    /// The player in `slot` says who they are (a profile or a guest;
    /// `Who::Unknown` forgets it, to ask again). The core keeps it for that
    /// person for the session. Check [`Ctx::has_profiles`] first.
    pub fn confirm_identity(&mut self, slot: usize, who: Who) {
        self.out
            .u8(op::IDENTIFY)
            .u8(slot.min(255) as u8)
            .u32(who.to_wire());
    }

    /// A new family profile for the player in `slot` (a quick one: a name
    /// and a colour; their look as the camera sees it now is what finds
    /// them next time), confirmed for them. It shows in [`Ctx::family`] and
    /// [`Ctx::identity`] from a later frame.
    pub fn new_profile(&mut self, slot: usize, name: &str, colour: Color) {
        let to_srgb = |l: f32| {
            if l <= 0.003_130_8 {
                l * 12.92
            } else {
                1.055 * l.max(0.0).powf(1.0 / 2.4) - 0.055
            }
        };
        let c = colour.to_linear_array();
        self.out
            .u8(op::PROFILE_NEW)
            .u8(slot.min(255) as u8)
            .str(name)
            .f32s(&[to_srgb(c[0]), to_srgb(c[1]), to_srgb(c[2])]);
    }

    /// Asks for this game's saved values for `profile`: they arrive once,
    /// in a later frame's [`Ctx::saves_for`] (empty when there are none).
    pub fn save_load(&mut self, profile: u32) {
        self.out.u8(op::SAVE_LOAD).u32(profile);
    }

    /// This frame's answer to [`Ctx::save_load`] for `profile`, if it came.
    pub fn saves_for(&self, profile: u32) -> Option<&[(String, String)]> {
        self.input
            .saves
            .iter()
            .find(|b| b.profile == profile)
            .map(|b| b.values.as_slice())
    }

    /// Keeps `value` under `key` for `profile`, in this game's own space
    /// (an empty value deletes it). Keys are 1..=64 of [A-Za-z0-9_.-],
    /// values up to 8 KB of text; the core refuses others (and guests).
    pub fn save_set(&mut self, profile: u32, key: &str, value: &str) {
        if profile == PROFILE_NONE
            || profile == PROFILE_GUEST
            || !protocol::save_key_ok(key)
            || value.len() > protocol::SAVE_VALUE_MAX
        {
            return;
        }
        self.out.u8(op::SAVE_SET).u32(profile).str(key).str(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{Input, Reader, SaveBlock, Writer};

    fn ctx_with(input: Input) -> Ctx {
        let mut w = Writer::default();
        input.encode(&mut w);
        let mut ctx = Ctx::new();
        assert!(ctx.begin_frame(&w.buf));
        ctx
    }

    #[test]
    fn identity_reads_guess_and_confirmation() {
        let mut i = Input {
            flags: protocol::FLAG_PROFILES,
            ..Default::default()
        };
        i.identity[0] = (5, PROFILE_NONE);
        i.identity[1] = (5, 7);
        i.identity[2] = (PROFILE_NONE, PROFILE_GUEST);
        i.family.push(FamilyProfile {
            id: 7,
            name: "Leo".into(),
            ..Default::default()
        });
        i.saves.push(SaveBlock {
            profile: 7,
            values: vec![("k".into(), "v".into())],
        });
        let ctx = ctx_with(i);
        assert!(ctx.has_profiles());
        assert_eq!(
            ctx.identity(0),
            Identity {
                guess: Some(5),
                confirmed: Who::Unknown
            }
        );
        assert_eq!(ctx.identity(1).confirmed, Who::Profile(7));
        assert_eq!(
            ctx.identity(2),
            Identity {
                guess: None,
                confirmed: Who::Guest
            }
        );
        assert_eq!(ctx.identity(9), Identity::default());
        assert_eq!(ctx.family_profile(7).map(|p| p.name.as_str()), Some("Leo"));
        assert_eq!(
            ctx.saves_for(7),
            Some(&[("k".to_string(), "v".to_string())][..])
        );
        assert_eq!(ctx.saves_for(5), None);
    }

    #[test]
    fn ops_are_written_and_bad_saves_are_not() {
        let mut ctx = ctx_with(Input::default());
        assert!(!ctx.has_profiles());
        ctx.confirm_identity(1, Who::Profile(3));
        ctx.save_set(3, "seeds", "12");
        ctx.save_set(PROFILE_GUEST, "seeds", "1");
        ctx.save_set(3, "bad key", "1");
        ctx.save_load(3);
        ctx.new_profile(0, "Owl", Color::srgb(1.0, 0.5, 0.0));
        let mut r = Reader::new(ctx.commands());
        assert_eq!((r.u8(), r.u8(), r.u32()), (op::IDENTIFY, 1, 3));
        assert_eq!(
            (r.u8(), r.u32(), r.str(), r.str()),
            (op::SAVE_SET, 3, "seeds", "12")
        );
        assert_eq!((r.u8(), r.u32()), (op::SAVE_LOAD, 3));
        assert_eq!((r.u8(), r.u8(), r.str()), (op::PROFILE_NEW, 0, "Owl"));
        let c = [r.f32(), r.f32(), r.f32()];
        assert!((c[0] - 1.0).abs() < 1e-3 && (c[1] - 0.5).abs() < 1e-2 && c[2].abs() < 1e-3);
        assert!(r.done());
        assert_eq!(Who::from_wire(Who::Guest.to_wire()), Who::Guest);
    }
}
