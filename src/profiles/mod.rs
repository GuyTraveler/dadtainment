//! The family profiles and who is who (docs/SDK-PROFILES.md).
//!
//! Each profile (store.rs) is a name, a favourite colour, how the person
//! looked when it was made and their appearance fingerprint
//! (pose/looks.rs). Games make them (op::PROFILE_NEW) and keep small saves
//! per profile (saves.rs).
//!
//! Who is who: when someone comes into view, their settled fingerprint is
//! compared with the profiles (skin, hair and build; clothes when they
//! match) and, if one clearly fits, their identity seed is linked to it for
//! the session: [`Identities`] says, per player slot, which profile it is.
//! A game can confirm it (op::IDENTIFY), and then it is never guessed again
//! for the session. The players' drawn looks are not changed by any of
//! this: they stay what the camera samples (pose/looks.rs).
//!
//! Privacy: the profiles are numbers and names in the app's own files; no
//! image is kept, nothing is uploaded, there is no network.

pub mod saves;
pub mod store;

use std::collections::HashMap;

use bevy::prelude::*;

use crate::pose::looks::{PlayerLooks, TrackedLooks};
use crate::pose::{MAX_PLAYERS, Players, PoseSystems};
use store::{Appearance, Profile};

/// The profiles on this device.
#[derive(Resource)]
pub struct Profiles {
    pub list: Vec<Profile>,
    path: Option<std::path::PathBuf>,
    /// Changed since (seconds; saved a moment later, once).
    dirty_since: Option<f32>,
}

impl Profiles {
    pub fn get(&self, id: u32) -> Option<&Profile> {
        self.list.iter().find(|p| p.id == id)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut Profile> {
        self.list.iter_mut().find(|p| p.id == id)
    }

    /// A new profile; its id.
    pub fn add(&mut self, look: Appearance, print: crate::pose::looks::Fingerprint) -> u32 {
        let id = self.list.iter().map(|p| p.id).max().unwrap_or(0) + 1;
        self.list.push(Profile {
            id,
            look,
            print,
            name: String::new(),
            colour: None,
        });
        id
    }

    /// Save soon (several changes in a row write once).
    pub fn touch(&mut self, now: f32) {
        self.dirty_since.get_or_insert(now);
    }

    fn save(&mut self) {
        self.dirty_since = None;
        if let Some(path) = &self.path {
            match store::save_to(path, &self.list) {
                Ok(()) => info!(
                    "profiles: {} profile(s) saved on this device",
                    self.list.len()
                ),
                Err(e) => warn!("profiles: not saved ({e})"),
            }
        }
    }
}

/// Who each player is: identity seeds (this session) linked to profiles,
/// guessed from their look or confirmed by a game.
#[derive(Resource, Default)]
pub struct Identities {
    /// Per slot: the profile (id) linked to the player drawn there.
    pub profile: [Option<u32>; MAX_PLAYERS],
    /// Identity seeds linked to profiles.
    links: HashMap<u32, u32>,
    /// Identity seeds whose person said who they are in a game (saves.rs:
    /// a profile id, or PROFILE_GUEST): their link is that, never guessed
    /// again or dropped, for the session.
    confirmed: HashMap<u32, u32>,
    /// When a seed was last compared with the profiles; a linked one last
    /// checked against its profile; last learned from.
    checked: HashMap<u32, f32>,
    verified: HashMap<u32, f32>,
    learned: HashMap<u32, f32>,
}

impl Identities {
    /// The person with this seed said who they are (a profile id or
    /// PROFILE_GUEST; PROFILE_NONE forgets it): linked to that profile, or
    /// to none for a guest. One person per profile: anyone else linked to
    /// it (a guess, or an older confirmation) is unlinked.
    pub fn confirm(&mut self, seed: u32, who: u32) {
        use dadtainment_sdk::protocol::{PROFILE_GUEST, PROFILE_NONE};
        if who == PROFILE_NONE {
            self.confirmed.remove(&seed);
            self.links.remove(&seed);
            self.checked.remove(&seed);
            return;
        }
        self.confirmed.insert(seed, who);
        if who == PROFILE_GUEST {
            self.links.remove(&seed);
        } else {
            self.links.retain(|s, id| *s == seed || *id != who);
            self.confirmed.retain(|s, id| *s == seed || *id != who);
            self.links.insert(seed, who);
        }
    }

    /// Who the person with this seed confirmed they are, if they did.
    pub fn confirmed(&self, seed: u32) -> Option<u32> {
        self.confirmed.get(&seed).copied()
    }
}

/// A seed is compared with the profiles again after this long (its
/// fingerprint settles as the build is learned).
const RECHECK_SECS: f32 = 3.0;

pub struct ProfilesPlugin;

impl Plugin for ProfilesPlugin {
    fn build(&self, app: &mut App) {
        let path = store::path();
        let list = path.as_deref().map(store::load_from).unwrap_or_default();
        if !list.is_empty() {
            info!("profiles: {} on this device", list.len());
        }
        app.insert_resource(Profiles {
            list,
            path,
            dirty_since: None,
        })
        .init_resource::<Identities>()
        .add_systems(
            Update,
            identify
                .in_set(PoseSystems)
                .after(crate::seats::update_players),
        )
        .add_systems(Update, save_profiles)
        .add_plugins(saves::SavesPlugin);
    }
}

/// Links the people in view to their profiles (after the seats write the
/// players' looks), and keeps checking the links.
fn identify(
    time: Res<Time>,
    players: Res<Players>,
    tracked_looks: Res<TrackedLooks>,
    seats: Res<crate::seats::Seats>,
    looks: Res<PlayerLooks>,
    mut ids: ResMut<Identities>,
    mut profiles: ResMut<Profiles>,
) {
    let now = time.elapsed_secs();
    let p = &mut *ids;
    for slot in 0..MAX_PLAYERS {
        let seed = looks.drawn(slot).map(|l| l.seed);
        let tracked = if seats.capacity() == 0 {
            Some(slot)
        } else {
            seats.tracked_of(slot)
        };
        // Compare a new face with the profiles (now and then until linked).
        if let Some(seed) =
            seed.filter(|s| !p.links.contains_key(s) && !p.confirmed.contains_key(s))
        {
            let due = p.checked.get(&seed).is_none_or(|t| now - t >= RECHECK_SECS);
            if due && players.slots[slot].is_some() {
                if let Some(fp) = tracked.and_then(|t| tracked_looks.fingerprint(t)) {
                    p.checked.insert(seed, now);
                    if let Some(i) = store::recognise(&profiles.list, &fp) {
                        let id = profiles.list[i].id;
                        // One person per profile: someone else in view who
                        // already is them keeps it (a mix-up of the
                        // tracker's slots is not a second them).
                        let taken = (0..MAX_PLAYERS).any(|s| {
                            s != slot
                                && looks.drawn(s).is_some_and(|l| {
                                    l.seed != seed && p.links.get(&l.seed) == Some(&id)
                                })
                        });
                        if !taken {
                            info!(
                                "profiles: {} recognised (profile {id})",
                                dadtainment_sdk::ui::player_name(slot)
                            );
                            p.links.insert(seed, id);
                        }
                    }
                }
            }
        }
        let id = seed
            .and_then(|s| p.links.get(&s).copied())
            .filter(|id| profiles.get(*id).is_some());
        p.profile[slot] = id;
        // Keep checking a linked person (every few seconds): if the body
        // their identity follows no longer looks like them (the tracker
        // mixed two people up), the link goes, and they are found again
        // once they're told apart. When it fits well, it learns a little
        // from today's look (the light, the clothes): recognised more
        // surely next time; saved with the next write.
        if let (Some(id), Some(seed)) = (id, seed.filter(|s| !p.confirmed.contains_key(s))) {
            let due = p
                .verified
                .get(&seed)
                .is_none_or(|t| now - t >= RECHECK_SECS);
            if due {
                p.verified.insert(seed, now);
                let fp = tracked.and_then(|t| tracked_looks.fingerprint(t));
                let d = fp
                    .zip(profiles.get(id))
                    .and_then(|(fp, pr)| store::distance(&pr.print, &fp));
                match d {
                    Some(d) if d > store::RECOGNISE * 1.6 => {
                        info!(
                            "profiles: {} no longer looks like profile {id}; it waits until they're told apart",
                            dadtainment_sdk::ui::player_name(slot)
                        );
                        p.links.remove(&seed);
                        p.checked.insert(seed, now);
                    }
                    Some(d)
                        if d < store::RECOGNISE * 0.5
                            && p.learned.get(&seed).is_none_or(|t| now - t >= 30.0) =>
                    {
                        p.learned.insert(seed, now);
                        if let (Some(fp), Some(pr)) = (fp, profiles.get_mut(id)) {
                            pr.print.learn(&fp, 0.1);
                            profiles.touch(now);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Writes the profiles a moment after they change (once for a burst of
/// changes).
fn save_profiles(time: Res<Time>, mut profiles: ResMut<Profiles>) {
    if profiles
        .dirty_since
        .is_some_and(|t| time.elapsed_secs() - t > 2.0)
    {
        profiles.save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Identities {
        fn link(&mut self, seed: u32, id: u32) {
            self.links.insert(seed, id);
        }
        fn linked(&self, seed: u32) -> Option<u32> {
            self.links.get(&seed).copied()
        }
    }

    #[test]
    fn a_confirmation_links_one_person_per_profile() {
        use dadtainment_sdk::protocol::{PROFILE_GUEST, PROFILE_NONE};
        let mut p = Identities::default();
        // A guess (seed 10 looks like profile 2), then seed 11 says they
        // are profile 2: the guess goes, the confirmation stays.
        p.link(10, 2);
        p.confirm(11, 2);
        assert_eq!(p.linked(11), Some(2));
        assert_eq!(p.linked(10), None);
        assert_eq!(p.confirmed(11), Some(2));
        // A guest wears no profile.
        p.link(12, 3);
        p.confirm(12, PROFILE_GUEST);
        assert_eq!(p.linked(12), None);
        assert_eq!(p.confirmed(12), Some(PROFILE_GUEST));
        // Someone else confirming profile 2 takes it over.
        p.confirm(13, 2);
        assert_eq!((p.confirmed(11), p.linked(11)), (None, None));
        assert_eq!(p.linked(13), Some(2));
        // Forgetting asks again.
        p.confirm(13, PROFILE_NONE);
        assert_eq!((p.confirmed(13), p.linked(13)), (None, None));
    }
}
