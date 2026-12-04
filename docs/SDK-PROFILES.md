# Who's playing, and what games keep: SDK ops 62–65

Games can know **who** is in each seat (a family profile, or a guest) and keep **small saves per profile**: a child's progress follows them from day to day. Number Garden (the adaptive maths game) was the first to need it.

The feature is **additive**:
- The protocol stays at version 1.
- Older games are unaffected: they never send the new ops and stop reading the input before the new fields.
- A new game on an older core sees no `FLAG_PROFILES` and plays everyone as a guest.

The game-side API is in `crates/dadtainment-sdk/src/profiles.rs` (`Ctx::identity`, `Ctx::confirm_identity`, `Ctx::save_load` and so on). The core side is `src/profiles/`: the profiles (`store.rs`), who is who (`mod.rs`) and the saves (`saves.rs`).

## How it fits together

```
 game ──PROFILE_NEW──▶ profiles.txt (name, colour, look then, fingerprint)
                                │
 camera ─▶ looks.rs fingerprint ┴─▶ profiles: guess per seat (identity links)
                                          │
 game ◀── input: identity (guess, confirmed), family, saves ──┤
 game ──▶ IDENTIFY / PROFILE_NEW ─▶ profiles: confirmed per person (identity seed)
 game ──▶ SAVE_SET / SAVE_LOAD ──▶ saves.txt (per profile, per game id)
```

- **Guess, then confirm.** The core links people to profiles by their look (profiles/mod.rs: skin, hair and build, clothes when they match). That link is the seat's **guess**. A game asks the child ("Hi Maya?") and **confirms** it with `IDENTIFY`, or the child picks themselves, plays as a guest, or makes a quick new profile (`PROFILE_NEW`).
- **A confirmation belongs to the person, not the seat.** It is kept against their identity seed (looks.rs), so it follows them into every game for the rest of the session: they're asked once. Someone else sitting down has their own seed and is asked afresh.
- **A confirmed person's link is fixed.** The core stops re-guessing them, and doesn't drop the link when the fingerprint wobbles. One person per profile: confirming a profile unlinks anyone else who was linked to it. A guest has no profile.
- **Saves are per profile, per game.** The core keeps each game's values in its own space, named by the package id, which the game can't choose: a game can't read or write another's.

## Ops

All little-endian, like the rest of the protocol (`str` is a u32 length and UTF-8 bytes). An older core stops reading a frame's commands at the first op it doesn't know, so check `ctx.has_profiles()` (`FLAG_PROFILES`) before sending them.

| # | Op | Payload | Semantics |
|---|---|---|---|
| 62 | `IDENTIFY` | slot u8, profile u32 | The player in the seat is this profile, or `PROFILE_GUEST` (0xFFFFFFFF); `PROFILE_NONE` (0) forgets it, to ask again. Ignored (logged) while the core hasn't seen the person properly yet, or for an unknown profile id; the game sends it again until the input shows it. |
| 63 | `PROFILE_NEW` | slot u8, name str, colour 3 × f32 (sRGB) | A quick family profile for the player in the seat: the name (trimmed, one line, at most 24 characters) and a favourite colour, their likeness from their live look, their fingerprint as the camera sees it now (so they're recognised next time). Confirmed for them at once. The avatar studio's full scan can improve it later. |
| 64 | `SAVE_LOAD` | profile u32 | The next frame's input carries this game's values for the profile, once (`Input::saves`), empty when there are none. |
| 65 | `SAVE_SET` | profile u32, key str, value str | Keeps one value (an empty value deletes it). Keys are 1–64 bytes of `[A-Za-z0-9_.-]`; values up to 8 KB of text; up to 128 keys per game per profile. The core refuses (and logs) anything else, and anything for a guest. |

## Input additions (appended after `frame_load`)

| Field | Wire | Meaning |
|---|---|---|
| `FLAG_PROFILES` (4096) | flags | The core has profiles and saves. |
| `identity` | per slot: guess u32, confirmed u32 | `guess`: the profile the core thinks the player is (0 when unsure or once confirmed). `confirmed`: what they confirmed, a profile id or `PROFILE_GUEST` (0 until then). Both 0 for an empty slot. |
| `family` | u32 n (≤ 32), then per profile: id u32, name str, has_colour u8, colour 3 × f32, skin 3 × f32, hair 3 × f32, top 3 × f32, long_hair u8, persona str | The family's profiles on this device, enough to draw a little portrait (colours sRGB 0–1). `name` may be empty (an older profile never named): show the picture. `persona` is always "" now (personalities were removed on 2026-11-16; the field stays on the wire for games that read it). |
| `saves` | u32 n, then per block: profile u32, u32 count, (key str, value str)·count | Answers to `SAVE_LOAD`, each once. |

## The game side

```rust
use dadtainment_sdk::{Who, Identity};

if ctx.has_profiles() {
    let id: Identity = ctx.identity(slot);       // guess and confirmed
    match id.confirmed {
        Who::Unknown => { /* ask "Hi <name>?" for id.guess, or show a picker of ctx.family() */ }
        Who::Profile(p) => ctx.save_load(p),      // then ctx.saves_for(p) in a later frame
        Who::Guest => { /* play; keep nothing */ }
    }
}
ctx.confirm_identity(slot, Who::Profile(3));      // or Who::Guest
ctx.new_profile(slot, "Fox", Color::srgb(1.0, 0.55, 0.2));
ctx.save_set(3, "ladder", "count5:4:55:8:7:0:3:1;...");
```

House rules that apply:
- Ask once a session. If `confirmed` is already set when a player sits down, they said who they are in an earlier game: don't ask again.
- Show players by colour until they're known, and never compare one child's progress with another's.
- Guests and older cores: play everything, keep nothing.

## Storage and privacy

- `saves.txt` beside `profiles.txt`: the app's own files on the phone (`files_dir()`); on the desktop next to `DAD_PROFILES` (default `profiles/saves.txt`, not in git). Plain text, one `[save]` block per profile and game, values escaped to one line.
- Written atomically (a temporary file, then a rename) a second after the last change, and when a game ends.
- Nothing leaves the device: no accounts, no network, no images, no face recognition. A profile is a name, a colour, the look's colours when it was made and the appearance fingerprint (numbers only). Older files from the avatar studio still load; their personality and scan lines are skipped.
- Deleting a profile (there is no in-app delete yet) would leave its saves orphaned and harmless.

## Desktop testing

- `DAD_PROFILES=<scratch>/profiles.txt` keeps test profiles (and `saves.txt` beside them) away from the real ones.
- The simulated players have fixed looks (looks.rs `sim_look`), so a profile made for a bot with `PROFILE_NEW` (Number Garden: `DAD_GAME_ARGS=who=new`) is recognised in the next run, which then asks "Hi Fox?".

## Status

| Part | State |
|---|---|
| SDK (ops, input, `Ctx` API) | Implemented, with tests (`cargo test -p dadtainment-sdk`: round trips, older input, key rules). |
| Core (confirmations, quick profiles, saves) | Implemented in `src/profiles/` (`saves.rs`, `mod.rs`, `store.rs`), with tests (store round trip, recognition, limits, one person per profile). |
| Phone | Untested on the phone: needs a check that `saves.txt` lands in the app's files and survives an app update. |
