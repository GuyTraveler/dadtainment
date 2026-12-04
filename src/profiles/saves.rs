//! Who is playing, for games, and what games keep for each of them
//! (docs/SDK-PROFILES.md).
//!
//! - **Identity per person.** The core guesses who a seated player is from
//!   their look (the identity links in mod.rs); the game asks them and
//!   confirms it (op::IDENTIFY), or makes them a quick profile
//!   (op::PROFILE_NEW: a name and a colour, their look as seen now). The
//!   confirmation belongs to the person (their identity seed, looks.rs),
//!   not the seat: it follows them into every game for the session, and a
//!   different person sitting down is asked afresh.
//! - **Saves per profile, per game.** Small key/value text (op::SAVE_SET,
//!   op::SAVE_LOAD), each game in its own space (its package id, which the
//!   core supplies: a game can't read or write another's). Guests keep
//!   nothing.
//!
//! Privacy, as for the profiles: a text file in the app's own files
//! (`saves.txt` beside `profiles.txt`), never uploaded, no network.

use std::collections::BTreeMap;
use std::sync::Mutex;

use bevy::prelude::*;
use dadtainment_sdk::protocol::{self, FamilyProfile, PROFILE_GUEST, PROFILE_NONE, SaveBlock};

use super::store::Appearance;
use super::{Identities, Profiles};
use crate::pose::looks::{Fingerprint, PRINT_FLOATS, PlayerLooks, TrackedLooks};
use crate::pose::{MAX_PLAYERS, Players};

const HEADER: &str = "# DadTainment game saves: kept on this device only, never uploaded.";

/// The saves: per (profile, game id), key -> value.
#[derive(Default, Debug, Clone, PartialEq)]
pub struct SaveStore {
    pub map: BTreeMap<(u32, String), BTreeMap<String, String>>,
}

/// Why a save was refused.
#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    Guest,
    Key,
    Value,
    Full,
}

impl SaveStore {
    /// Keeps (or with an empty value, deletes) one value.
    pub fn set(&mut self, profile: u32, game: &str, key: &str, value: &str) -> Result<(), Refused> {
        if profile == PROFILE_NONE || profile == PROFILE_GUEST {
            return Err(Refused::Guest);
        }
        if !protocol::save_key_ok(key) || game.is_empty() {
            return Err(Refused::Key);
        }
        if value.len() > protocol::SAVE_VALUE_MAX {
            return Err(Refused::Value);
        }
        let space = self.map.entry((profile, game.to_string())).or_default();
        if value.is_empty() {
            space.remove(key);
        } else if space.len() >= protocol::SAVE_KEYS_MAX && !space.contains_key(key) {
            return Err(Refused::Full);
        } else {
            space.insert(key.to_string(), value.to_string());
        }
        if space.is_empty() {
            self.map.remove(&(profile, game.to_string()));
        }
        Ok(())
    }

    /// A profile's values for one game (none: empty).
    pub fn values(&self, profile: u32, game: &str) -> Vec<(String, String)> {
        self.map
            .get(&(profile, game.to_string()))
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default()
    }
}

/// One line per value: backslashes, newlines and carriage returns escaped.
fn escape(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unescape(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    let mut chars = v.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some(o) => out.push(o),
            None => out.push('\\'),
        }
    }
    out
}

pub fn to_text(store: &SaveStore) -> String {
    let mut out = String::from(HEADER);
    out.push('\n');
    for ((profile, game), values) in &store.map {
        out.push_str(&format!("\n[save]\nprofile={profile}\ngame={game}\n"));
        for (k, v) in values {
            out.push_str(&format!("v.{k}={}\n", escape(v)));
        }
    }
    out
}

pub fn from_text(text: &str) -> SaveStore {
    let mut store = SaveStore::default();
    for block in text.split("\n[save]").skip(1) {
        let (mut profile, mut game, mut values) = (0u32, String::new(), Vec::new());
        for line in block.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k {
                "profile" => profile = v.trim().parse().unwrap_or(0),
                "game" => game = v.trim().to_string(),
                _ => {
                    if let Some(key) = k.strip_prefix("v.") {
                        values.push((key.to_string(), unescape(v)));
                    }
                }
            }
        }
        for (k, v) in values {
            let _ = store.set(profile, &game, &k, &v);
        }
    }
    store
}

/// Where the saves live: beside the profiles.
pub fn path() -> Option<std::path::PathBuf> {
    super::store::path().map(|p| p.with_file_name("saves.txt"))
}

fn save_to(path: &std::path::Path, store: &SaveStore) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, to_text(store))?;
    std::fs::rename(&tmp, path)
}

/// What a game asked of the core this frame (its ops), served in the next
/// frame's pose systems (`serve`), before the game's next frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    Identify {
        slot: usize,
        who: u32,
    },
    New {
        slot: usize,
        name: String,
        colour: [f32; 3],
    },
    Load {
        game: String,
        profile: u32,
    },
    Set {
        game: String,
        profile: u32,
        key: String,
        value: String,
    },
}

static REQUESTS: Mutex<Vec<Request>> = Mutex::new(Vec::new());

/// From the module host (modules/mod.rs) as it applies a game's ops.
pub fn request(r: Request) {
    if let Ok(mut q) = REQUESTS.lock() {
        if q.len() < 256 {
            q.push(r);
        }
    }
}

/// The games' view: per slot (guess, confirmed), the family, and the
/// answers to this frame's loads.
#[derive(Resource, Default)]
pub struct GameProfiles {
    pub saves: SaveStore,
    path: Option<std::path::PathBuf>,
    dirty_since: Option<f32>,
    pub identity: [(u32, u32); MAX_PLAYERS],
    pub family: Vec<FamilyProfile>,
    /// Answers for the game's next frame (taken by the module host).
    pub answers: Vec<SaveBlock>,
}

impl GameProfiles {
    fn flush(&mut self) {
        self.dirty_since = None;
        if let Some(path) = &self.path {
            match save_to(path, &self.saves) {
                Ok(()) => info!(
                    "saves: {} game save(s) kept on this device",
                    self.saves.map.len()
                ),
                Err(e) => warn!("saves: not written ({e})"),
            }
        }
    }
}

pub struct SavesPlugin;

impl Plugin for SavesPlugin {
    fn build(&self, app: &mut App) {
        let path = path();
        let saves = path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|t| from_text(&t))
            .unwrap_or_default();
        app.insert_resource(GameProfiles {
            saves,
            path,
            ..default()
        })
        .add_systems(
            Update,
            serve
                .in_set(crate::pose::PoseSystems)
                .after(super::identify),
        )
        .add_systems(OnExit(crate::launcher::Mode::Module), flush_on_leave);
    }
}

fn flush_on_leave(mut gp: ResMut<GameProfiles>) {
    // Loads the game didn't live to read are dropped (the next game asks
    // its own).
    gp.answers.clear();
    if gp.dirty_since.is_some() {
        gp.flush();
    }
}

fn srgb(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| {
        Color::LinearRgba(LinearRgba::new(v, 0.0, 0.0, 1.0))
            .to_srgba()
            .red
    })
}

/// A new profile's appearance: someone's look as the camera sees it.
fn appearance_of(look: &crate::pose::looks::Look) -> Appearance {
    let lin = |c: Color| {
        let l = c.to_linear();
        [l.red, l.green, l.blue]
    };
    Appearance {
        skin: lin(look.skin),
        hair: lin(look.hair),
        top: lin(look.shirt),
        bottom: lin(look.trousers),
        long_hair: look.traits.long_hair,
    }
}

/// Serves the games' requests, then sets each slot's identity and the
/// family list for the next module frame.
#[allow(clippy::too_many_arguments)]
pub fn serve(
    time: Res<Time>,
    players: Res<Players>,
    looks: Res<PlayerLooks>,
    tracked_looks: Res<TrackedLooks>,
    seats: Res<crate::seats::Seats>,
    mut ids: ResMut<Identities>,
    mut profiles: ResMut<Profiles>,
    mut gp: ResMut<GameProfiles>,
) {
    let now = time.elapsed_secs();
    let requests = REQUESTS
        .lock()
        .map(|mut q| std::mem::take(&mut *q))
        .unwrap_or_default();
    let seed = |slot: usize| looks.drawn(slot).map(|l| l.seed);
    for r in requests {
        match r {
            Request::Identify { slot, who } => match seed(slot.min(MAX_PLAYERS - 1)) {
                Some(s)
                    if who == PROFILE_GUEST
                        || who == PROFILE_NONE
                        || profiles.get(who).is_some() =>
                {
                    info!(
                        "saves: {} is {}",
                        dadtainment_sdk::ui::player_name(slot),
                        if who == PROFILE_GUEST {
                            "a guest".into()
                        } else {
                            format!("profile {who}")
                        }
                    );
                    ids.confirm(s, who);
                }
                _ => warn!(
                    "saves: can't confirm slot {slot} as {who} (not seen yet, or no such profile)"
                ),
            },
            Request::New { slot, name, colour } => {
                let slot = slot.min(MAX_PLAYERS - 1);
                let (Some(look), Some(s)) = (looks.drawn(slot), seed(slot)) else {
                    warn!("saves: no look for slot {slot} yet: no new profile");
                    continue;
                };
                let tracked = if seats.capacity() == 0 {
                    Some(slot)
                } else {
                    seats.tracked_of(slot)
                };
                let print = tracked
                    .and_then(|t| tracked_looks.fingerprint(t))
                    .unwrap_or_else(|| Fingerprint::from_floats(&[f32::NAN; PRINT_FLOATS]));
                let id = profiles.add(appearance_of(&look), print);
                if let Some(p) = profiles.get_mut(id) {
                    p.name = super::store::clean_name(&name);
                    p.colour = Some(colour.map(|c| c.clamp(0.0, 1.0)));
                }
                profiles.touch(now);
                info!(
                    "saves: new profile {id} for {}",
                    dadtainment_sdk::ui::player_name(slot)
                );
                ids.confirm(s, id);
            }
            Request::Load { game, profile } => {
                let values = gp.saves.values(profile, &game);
                gp.answers.retain(|b| b.profile != profile);
                gp.answers.push(SaveBlock { profile, values });
            }
            Request::Set {
                game,
                profile,
                key,
                value,
            } => match gp.saves.set(profile, &game, &key, &value) {
                Ok(()) => {
                    gp.dirty_since.get_or_insert(now);
                }
                Err(e) => warn!("saves: {game} {key} for {profile} refused ({e:?})"),
            },
        }
    }
    // Who each player is, for the games.
    for slot in 0..MAX_PLAYERS {
        let s = seed(slot).filter(|_| players.slots[slot].is_some());
        gp.identity[slot] = match s.and_then(|s| ids.confirmed(s)) {
            Some(who) if who == PROFILE_GUEST || profiles.get(who).is_some() => (PROFILE_NONE, who),
            _ if s.is_some() => (ids.profile[slot].unwrap_or(PROFILE_NONE), PROFILE_NONE),
            _ => (PROFILE_NONE, PROFILE_NONE),
        };
    }
    // The family (rebuilt only when the profiles changed).
    let changed = gp.family.len() != profiles.list.len()
        || gp
            .family
            .iter()
            .zip(&profiles.list)
            .any(|(f, p)| f.id != p.id || f.name != p.name)
        || profiles.is_changed();
    if changed {
        gp.family = profiles
            .list
            .iter()
            .take(protocol::FAMILY_MAX)
            .map(|p| FamilyProfile {
                id: p.id,
                name: p.name.clone(),
                colour: p.colour,
                skin: srgb(p.look.skin),
                hair: srgb(p.look.hair),
                top: srgb(p.look.top),
                long_hair: p.look.long_hair,
                // Personalities are gone (the avatar section was removed):
                // always empty; the field stays in the protocol.
                persona: String::new(),
            })
            .collect();
    }
    if gp.dirty_since.is_some_and(|t| now - t > 1.0) {
        gp.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_are_kept_per_profile_and_per_game() {
        let mut s = SaveStore::default();
        s.set(3, "number-garden", "skills", "0:4;1:2").unwrap();
        s.set(3, "number-garden", "seeds", "12").unwrap();
        s.set(3, "lily-pond", "seeds", "99").unwrap();
        s.set(4, "number-garden", "seeds", "5").unwrap();
        assert_eq!(
            s.values(3, "number-garden"),
            vec![
                ("seeds".to_string(), "12".to_string()),
                ("skills".to_string(), "0:4;1:2".to_string())
            ]
        );
        assert_eq!(
            s.values(4, "number-garden"),
            vec![("seeds".to_string(), "5".to_string())]
        );
        assert!(s.values(5, "number-garden").is_empty());
        // Overwrite, delete; an emptied space goes.
        s.set(4, "number-garden", "seeds", "6").unwrap();
        assert_eq!(s.values(4, "number-garden")[0].1, "6");
        s.set(4, "number-garden", "seeds", "").unwrap();
        assert!(!s.map.contains_key(&(4, "number-garden".to_string())));
        // Guests, bad keys, big values and too many keys are refused.
        assert_eq!(s.set(PROFILE_GUEST, "g", "k", "v"), Err(Refused::Guest));
        assert_eq!(s.set(PROFILE_NONE, "g", "k", "v"), Err(Refused::Guest));
        assert_eq!(s.set(3, "g", "a key", "v"), Err(Refused::Key));
        assert_eq!(s.set(3, "", "k", "v"), Err(Refused::Key));
        assert_eq!(
            s.set(3, "g", "k", &"x".repeat(protocol::SAVE_VALUE_MAX + 1)),
            Err(Refused::Value)
        );
        for i in 0..protocol::SAVE_KEYS_MAX {
            s.set(9, "g", &format!("k{i}"), "1").unwrap();
        }
        assert_eq!(s.set(9, "g", "one-more", "1"), Err(Refused::Full));
        assert!(s.set(9, "g", "k0", "2").is_ok());
    }

    #[test]
    fn saves_round_trip_through_text_and_a_file() {
        let mut s = SaveStore::default();
        s.set(3, "number-garden", "note", "two\nlines \\ and = signs\r")
            .unwrap();
        s.set(3, "number-garden", "seeds", "12").unwrap();
        s.set(7, "lily-pond", "best", "x").unwrap();
        let text = to_text(&s);
        assert!(text.starts_with(HEADER));
        assert_eq!(from_text(&text), s);
        // Junk is skipped; a file without saves is empty.
        assert_eq!(
            from_text("[save]\nprofile=x\ngame=\nv.k=1\n"),
            SaveStore::default()
        );
        assert_eq!(from_text(""), SaveStore::default());
        let dir = std::env::temp_dir().join(format!("dad_saves_test_{}", std::process::id()));
        let path = dir.join("saves.txt");
        save_to(&path, &s).unwrap();
        assert_eq!(from_text(&std::fs::read_to_string(&path).unwrap()), s);
        assert!(!path.with_extension("tmp").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn requests_queue_in_order() {
        request(Request::Set {
            game: "g".into(),
            profile: 1,
            key: "k".into(),
            value: "v".into(),
        });
        request(Request::Load {
            game: "g".into(),
            profile: 1,
        });
        let q: Vec<Request> = REQUESTS
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap();
        let mine: Vec<&Request> = q.iter().filter(|r| matches!(r, Request::Set { game, .. } | Request::Load { game, .. } if game == "g")).collect();
        assert_eq!(mine.len(), 2);
        assert!(matches!(mine[0], Request::Set { .. }) && matches!(mine[1], Request::Load { .. }));
    }
}
