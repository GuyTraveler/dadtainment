//! Each tracked player's "fingerprint": the colours they wear (shirt,
//! trousers), their skin and hair, what they wear (sleeves, shorts or a
//! skirt, long hair) and their body proportions, for avatars that look like
//! them (the dancer style, avatar.rs; and the avatar types to come).
//!
//! Privacy: only these few numbers exist. On the phone the camera pipeline
//! samples a handful of pixels per body region about twice a second
//! (LookSampler.java) and passes their medians; no image is kept or sent.
//! The simulator gives each bot a fixed outfit so the feature is testable
//! on the desktop.
//!
//! Consistency: each look carries an identity `seed` (an avatar's
//! details). When a player leaves and someone dressed alike joins (the
//! same person stepping back in), they get the departed player's seed
//! back, so their character stays theirs all session.

use bevy::prelude::*;

use super::{LANDMARK_COUNT, MAX_PLAYERS, Tracked, landmark as lm};

/// Sampled regions: shirt, trousers, skin (face), hair (above the face),
/// forearm, shin, between the thighs, beside the neck.
pub const REGIONS: usize = 8;

/// Region colours per pose on the wire (sRGB 0..1, REGIONS x RGB), then a
/// mask of which regions were seen (bit per region).
pub const LOOK_FLOATS: usize = REGIONS * 3 + 1;

/// A fingerprint as plain numbers (`Fingerprint::to_floats`): the regions'
/// linear colours, then the build.
pub const PRINT_FLOATS: usize = REGIONS * 3 + 3;

pub(crate) const SHIRT: usize = 0;
pub(crate) const TROUSERS: usize = 1;
pub(crate) const SKIN: usize = 2;
pub(crate) const HAIR: usize = 3;
pub(crate) const FOREARM: usize = 4;
const SHIN: usize = 5;
const BETWEEN: usize = 6;
pub(crate) const NECK: usize = 7;

/// Body proportions in torso lengths (shoulder centre to hip centre).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Proportions {
    pub shoulder_width: f32,
    pub arm: f32,
    pub leg: f32,
    /// Nose to ankles.
    pub height: f32,
}

impl Default for Proportions {
    fn default() -> Self {
        Self {
            shoulder_width: 0.8,
            arm: 1.1,
            leg: 1.6,
            height: 3.0,
        }
    }
}

/// A body's build as ratios to its torso (so the same near or far from the
/// camera), for telling players apart when they dress alike: children have
/// larger heads and shorter legs for their torso than grown-ups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Build {
    /// Nose to the shoulders' centre.
    pub head: f32,
    pub shoulders: f32,
    /// Hip to ankle (the longer, straighter side).
    pub legs: f32,
}

impl Build {
    /// From one pose's joints (world units) and visibilities; None when the
    /// joints it needs are not clearly seen.
    pub fn of(
        joints: &[Vec2; LANDMARK_COUNT],
        visibility: &[f32; LANDMARK_COUNT],
    ) -> Option<Build> {
        let j = |i: usize| (visibility[i] >= super::VISIBLE).then_some(joints[i]);
        let shoulders = (j(lm::LEFT_SHOULDER)?, j(lm::RIGHT_SHOULDER)?);
        let hips = (j(lm::LEFT_HIP)?, j(lm::RIGHT_HIP)?);
        let (sc, hc) = ((shoulders.0 + shoulders.1) * 0.5, (hips.0 + hips.1) * 0.5);
        let torso = sc.distance(hc);
        if torso < 20.0 {
            return None;
        }
        // Sitting (the knees barely under the hips: the thighs point at the
        // camera), the legs look short: no build then, or a player who sits
        // down (Play Place's ball pit) would look like someone else.
        if [lm::LEFT_KNEE, lm::RIGHT_KNEE]
            .iter()
            .filter_map(|&k| j(k))
            .any(|k| (hips.0.y + hips.1.y) * 0.5 - k.y < 0.5 * torso)
        {
            return None;
        }
        let leg = |hip: Vec2, knee: usize, ankle: usize| {
            Some(hip.distance(j(knee)?) + j(knee)?.distance(j(ankle)?))
        };
        let legs = match (
            leg(hips.0, lm::LEFT_KNEE, lm::LEFT_ANKLE),
            leg(hips.1, lm::RIGHT_KNEE, lm::RIGHT_ANKLE),
        ) {
            (Some(a), Some(b)) => a.max(b),
            (a, b) => a.or(b)?,
        };
        Some(Build {
            head: j(lm::NOSE)?.distance(sc) / torso,
            shoulders: shoulders.0.distance(shoulders.1) / torso,
            legs: legs / torso,
        })
    }

    fn distance(&self, other: &Build) -> f32 {
        ((self.head - other.head).powi(2)
            + (self.shoulders - other.shoulders).powi(2)
            + (self.legs - other.legs).powi(2))
        .sqrt()
            / 3f32.sqrt()
    }

    fn blend(&self, other: &Build, k: f32) -> Build {
        Build {
            head: self.head + (other.head - self.head) * k,
            shoulders: self.shoulders + (other.shoulders - self.shoulders) * k,
            legs: self.legs + (other.legs - self.legs) * k,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Legs {
    #[default]
    Trousers,
    Shorts,
    Skirt,
}

/// What the player wears, from how the regions' colours compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Traits {
    pub short_sleeves: bool,
    pub legs: Legs,
    pub long_hair: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub shirt: Color,
    pub trousers: Color,
    pub skin: Color,
    pub hair: Color,
    pub traits: Traits,
    pub proportions: Proportions,
    /// Identity: the same person keeps it all session (avatar details).
    pub seed: u32,
    /// Bumped when the colours or traits change noticeably (avatars
    /// rebuild then).
    pub version: u32,
}

/// Smoothed estimates per region (linear RGB) and whether any were seen.
#[derive(Clone, Copy, Default)]
struct Acc {
    regions: [Option<[f32; 3]>; REGIONS],
    /// Colour samples taken (re-identification waits for a few).
    samples: u32,
    /// Samples per region (the look settles on enough of each).
    region_samples: [u32; REGIONS],
    /// Colours and traits last published (to bump `version` only on real
    /// changes).
    published: [[f32; 3]; 4],
    traits: Traits,
    proportions: Option<Proportions>,
    /// Settled build (identity) and the frames it has from.
    build: Option<Build>,
    build_frames: u32,
    seed: u32,
    /// Compared with departed players once.
    matched: bool,
    version: u32,
}

/// Per tracked slot ([`Tracked`]): the person's look (None while the slot
/// is free), and what it is learned from.
#[derive(Resource, Default)]
pub struct TrackedLooks {
    pub slots: [Option<Look>; MAX_PLAYERS],
    acc: [Option<Acc>; MAX_PLAYERS],
    /// Players who left (newest last): their colours and seed.
    departed: Vec<Acc>,
    next_seed: u32,
    /// Slots whose identity estimates must not learn this frame (the
    /// tracker sets it while deciding a swap: those bodies may be in each
    /// other's slots).
    pub held: [bool; MAX_PLAYERS],
    /// Per tracked slot: the newest colour sample and how many came so far
    /// (no reader since the avatar capture was removed; kept small).
    pub last_sample: [Option<([f32; LOOK_FLOATS], u32)>; MAX_PLAYERS],
}

/// Per sample: ~2 a second on the phone, so the estimate settles in a few
/// seconds and ignores a frame where someone walked in front.
const COLOUR_ALPHA: f32 = 0.3;
/// Per frame (30 a second).
const PROPORTION_ALPHA: f32 = 0.03;
/// A published colour changes when a channel moves this much (linear).
const REPUBLISH: f32 = 0.06;
/// Samples before a new player is compared with departed ones (~2 s).
const MATCH_AFTER: u32 = 4;
/// Largest outfit difference (mean sRGB distance) that is the same person.
const SAME_PERSON: f32 = 0.12;
const DEPARTED_MAX: usize = 8;
/// Swap two players' slots when their samples fit the other way round
/// this much better (sum of distances)...
const SWAP_RATIO: f32 = 0.6;
/// ...and each fits there at least this well (in typical spreads of one
/// sample against a settled estimate: SAME_PERSON_SPREADS of them).
const SAME_PERSON_SPREADS: f32 = 2.5;
/// One sample's typical spread from its person's settled estimate: colour
/// (mean distance over the regions, as `dist`) and build (`Build::distance`).
const COLOUR_SPREAD: f32 = 0.08;
const BUILD_SPREAD: f32 = 0.06;
/// Per frame, slow (~3 s): a body briefly in the wrong slot barely moves it.
const BUILD_ALPHA: f32 = 0.01;
/// Frames of build before it counts (~2 s).
const BUILD_AFTER: u32 = 60;
/// Bodies closer than this (torso lengths, centre to centre) overlap: their
/// joints get mixed up, so neither's build is learned meanwhile.
pub(super) const OVERLAP: f32 = 1.2;

pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Distance between two linear colours, compared in a roughly perceptual
/// (gamma) space.
pub(crate) fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let g = |v: f32| v.max(0.0).sqrt();
    ((g(a[0]) - g(b[0])).powi(2) + (g(a[1]) - g(b[1])).powi(2) + (g(a[2]) - g(b[2])).powi(2)).sqrt()
}

/// Fallback colours before (or without) camera samples: an outfit in the
/// player's colour.
fn fallback(slot: usize, region: usize) -> [f32; 3] {
    let shirts = [
        [0.85, 0.2, 0.25],
        [0.15, 0.4, 0.9],
        [0.2, 0.75, 0.4],
        [0.6, 0.35, 0.9],
    ];
    match region {
        0 => shirts[slot % 4],
        1 => [0.12, 0.14, 0.22],
        2 => [0.62, 0.42, 0.32],
        _ => [0.08, 0.05, 0.04],
    }
}

/// Sleeves, legs and hair from the regions' colours (linear); unseen
/// regions keep the previous answer.
fn traits(r: &[Option<[f32; 3]>; REGIONS], old: Traits) -> Traits {
    let mut t = old;
    // A colour clearly closer to `a` than to `b`.
    let closer = |c: [f32; 3], a: [f32; 3], b: [f32; 3]| dist(c, a) < 0.75 * dist(c, b);
    if let (Some(fore), Some(skin), Some(shirt)) = (r[FOREARM], r[SKIN], r[SHIRT]) {
        if closer(fore, skin, shirt) {
            t.short_sleeves = true;
        } else if closer(fore, shirt, skin) {
            t.short_sleeves = false;
        }
    }
    if let (Some(shin), Some(skin), Some(trousers)) = (r[SHIN], r[SKIN], r[TROUSERS]) {
        if closer(shin, skin, trousers) {
            // Bare shins: a skirt when the fabric also fills the gap
            // between the thighs.
            let skirt =
                r[BETWEEN].is_some_and(|b| closer(b, trousers, skin) && dist(b, trousers) < 0.15);
            t.legs = if skirt { Legs::Skirt } else { Legs::Shorts };
        } else if closer(shin, trousers, skin) {
            t.legs = Legs::Trousers;
        }
    }
    if let (Some(neck), Some(hair), Some(skin), Some(shirt)) = (r[NECK], r[HAIR], r[SKIN], r[SHIRT])
    {
        let hairy = dist(neck, hair) < 0.6 * dist(neck, skin).min(dist(neck, shirt))
            && dist(hair, skin) > 0.12;
        let bare = dist(neck, hair) > 0.9 * dist(neck, skin).min(dist(neck, shirt));
        if hairy {
            t.long_hair = true;
        } else if bare {
            t.long_hair = false;
        }
    }
    t
}

/// How alike two players' outfits are (mean distance over the regions
/// both have seen; None when too few).
fn outfit_distance(a: &Acc, b: &Acc) -> Option<f32> {
    let pairs: Vec<f32> = [SHIRT, TROUSERS, SKIN, HAIR]
        .iter()
        .filter_map(|&r| Some(dist(a.regions[r]?, b.regions[r]?)))
        .collect();
    (pairs.len() >= 3).then(|| pairs.iter().sum::<f32>() / pairs.len() as f32)
}

/// What a person looks like, settled: their colours and build. seats.rs
/// keeps one per seated player, apart from the tracker's slots (whose
/// estimates follow whatever body is in them), to notice when a seat's
/// tracked body has become someone else and to find its player again.
#[derive(Clone, Copy, Debug)]
pub struct Fingerprint {
    regions: [Option<[f32; 3]>; REGIONS],
    build: Option<Build>,
}

impl Fingerprint {
    /// From one colour sample alone (the simulator's outfits: autoplay
    /// knows its spectators by them).
    pub fn of_sample(sample: &[f32; LOOK_FLOATS]) -> Fingerprint {
        let mask = sample[LOOK_FLOATS - 1] as u32;
        let regions = std::array::from_fn(|r| {
            (mask & (1 << r) != 0)
                .then(|| [0, 1, 2].map(|k| srgb_to_linear(sample[r * 3 + k].clamp(0.0, 1.0))))
        });
        Fingerprint {
            regions,
            build: None,
        }
    }

    /// How unlike two people are, colours and build each in typical
    /// spreads of one sample and combined (as `identity_distance`); None
    /// when they share too little to say.
    pub fn distance(&self, other: &Fingerprint) -> Option<f32> {
        let pairs: Vec<f32> = (0..REGIONS)
            .filter_map(|r| Some(dist(self.regions[r]?, other.regions[r]?)))
            .collect();
        let colour = (pairs.len() >= 3)
            .then(|| pairs.iter().sum::<f32>() / pairs.len() as f32 / COLOUR_SPREAD);
        let body = self
            .build
            .zip(other.build)
            .map(|(a, b)| a.distance(&b) / BUILD_SPREAD);
        match (colour, body) {
            (Some(c), Some(b)) => Some(((c * c + b * b) * 0.5).sqrt()),
            (c, b) => c.or(b),
        }
    }

    /// From its parts (linear colours per region; the build): a stored
    /// player profile's fingerprint, in the profiles' tests.
    #[cfg(test)]
    pub fn from_parts(regions: [Option<[f32; 3]>; REGIONS], build: Option<Build>) -> Fingerprint {
        Fingerprint { regions, build }
    }

    /// A region's settled colour (linear), if seen.
    pub fn region(&self, r: usize) -> Option<[f32; 3]> {
        self.regions.get(r).copied().flatten()
    }

    /// The settled build, if known.
    pub fn build(&self) -> Option<Build> {
        self.build
    }

    /// As plain numbers, for the on-device player profiles (profiles/
    /// store.rs): per region three linear channels (NaN when unseen), then
    /// the build's three ratios (NaN when unknown).
    pub fn to_floats(&self) -> [f32; PRINT_FLOATS] {
        let mut out = [f32::NAN; PRINT_FLOATS];
        for (r, c) in self.regions.iter().enumerate() {
            if let Some(c) = c {
                out[r * 3..r * 3 + 3].copy_from_slice(c);
            }
        }
        if let Some(b) = self.build {
            out[REGIONS * 3..].copy_from_slice(&[b.head, b.shoulders, b.legs]);
        }
        out
    }

    /// Back from [`Fingerprint::to_floats`].
    pub fn from_floats(f: &[f32; PRINT_FLOATS]) -> Fingerprint {
        let regions = std::array::from_fn(|r| {
            let c = [f[r * 3], f[r * 3 + 1], f[r * 3 + 2]];
            c.iter().all(|v| v.is_finite()).then_some(c)
        });
        let b = &f[REGIONS * 3..];
        let build = b.iter().all(|v| v.is_finite()).then(|| Build {
            head: b[0],
            shoulders: b[1],
            legs: b[2],
        });
        Fingerprint { regions, build }
    }

    /// Learns a little (`k` of the way) from a newer fingerprint of the
    /// same person (the light changes as they move about the room).
    pub fn learn(&mut self, other: &Fingerprint, k: f32) {
        for r in 0..REGIONS {
            self.regions[r] = match (self.regions[r], other.regions[r]) {
                (Some(a), Some(b)) => Some([0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * k)),
                (a, b) => a.or(b),
            };
        }
        self.build = match (self.build, other.build) {
            (Some(a), Some(b)) => Some(a.blend(&b, k)),
            (a, b) => a.or(b),
        };
    }
}

/// Per player slot ([`super::Players`]): each player's look, by the same
/// slots as the players (seats.rs writes it with them through `set`).
#[derive(Resource, Default)]
pub struct PlayerLooks {
    pub slots: [Option<Look>; MAX_PLAYERS],
    /// The looks of the people joining (Players::joining; avatars only).
    pub joining: [Option<Look>; MAX_PLAYERS],
    locks: Locks,
}

impl PlayerLooks {
    /// The look of whoever the avatars draw in a slot.
    pub fn drawn(&self, slot: usize) -> Option<Look> {
        self.slots[slot].or(self.joining[slot])
    }

    /// Whether the slot's player has their look for good (`Locks`).
    pub fn locked(&self, slot: usize) -> bool {
        self.slots[slot].is_some_and(|l| self.locks.frozen.contains_key(&l.seed))
    }

    /// This frame's looks: the players' (`settled`: their colours seen well
    /// enough, `TrackedLooks::settled`) through the locks; the joining
    /// people's as they are, or their frozen look if they had one.
    pub fn set(
        &mut self,
        slots: [Option<Look>; MAX_PLAYERS],
        settled: [bool; MAX_PLAYERS],
        joining: [Option<Look>; MAX_PLAYERS],
        now: f32,
    ) {
        self.slots = std::array::from_fn(|i| slots[i].map(|l| self.locks.lock(l, settled[i], now)));
        self.joining =
            joining.map(|j| j.map(|l| self.locks.frozen.get(&l.seed).copied().unwrap_or(l)));
    }
}

/// A player's look stays the same once they've joined (2026-11-12: their
/// avatar must not change while they play). The camera's reading of their
/// colours wanders (someone at the edge of the picture, the light), so a
/// newly seen person's look settles for LOCK_MIN_SECS, or until each of
/// their shirt, trousers, skin and hair has SETTLE_SAMPLES samples, whichever
/// is longer (at most LOCK_MAX_SECS); then it's frozen for that person (their
/// identity seed) for the session: in every game, on the menus, and when
/// they leave and come back (looks.rs gives a returning player their seed
/// back).
#[derive(Default)]
struct Locks {
    frozen: std::collections::HashMap<u32, Look>,
    /// Settling: since when, last seen.
    settling: std::collections::HashMap<u32, (f32, f32)>,
}

const LOCK_MIN_SECS: f32 = 3.0;
const LOCK_MAX_SECS: f32 = 6.0;
const SETTLE_SAMPLES: u32 = 8;
/// Out of view this long: their settling starts again.
const SETTLE_GAP_SECS: f32 = 1.0;

impl Locks {
    fn lock(&mut self, live: Look, settled: bool, now: f32) -> Look {
        if let Some(l) = self.frozen.get(&live.seed) {
            return *l;
        }
        let entry = self.settling.entry(live.seed).or_insert((now, now));
        if now - entry.1 > SETTLE_GAP_SECS {
            *entry = (now, now);
        }
        entry.1 = now;
        let age = now - entry.0;
        if (age >= LOCK_MIN_SECS && settled) || age >= LOCK_MAX_SECS {
            self.settling.remove(&live.seed);
            self.frozen.insert(live.seed, live);
            info!(
                "looks: {:08x}'s look is set (after {age:.1} s{})",
                live.seed,
                if settled { "" } else { ", not all seen" }
            );
        }
        live
    }
}

impl TrackedLooks {
    /// The person in `slot` has been seen well enough for their look to be
    /// set: SETTLE_SAMPLES samples each of shirt, trousers, skin and hair.
    pub fn settled(&self, slot: usize) -> bool {
        self.acc[slot].is_some_and(|a| {
            [SHIRT, TROUSERS, SKIN, HAIR]
                .iter()
                .all(|&r| a.region_samples[r] >= SETTLE_SAMPLES)
        })
    }

    fn new_seed(&mut self) -> u32 {
        self.next_seed = self.next_seed.wrapping_add(1);
        // A well-mixed seed per new player (splitmix-like).
        let mut x = self.next_seed.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
        x ^= x >> 15;
        x = x.wrapping_mul(0x2c1b_3c6d);
        x ^ (x >> 12)
    }

    /// A colour sample for `slot` (one pose's LOOK_FLOATS, sRGB).
    pub fn observe(&mut self, slot: usize, sample: &[f32; LOOK_FLOATS]) {
        if self.acc[slot].is_none() {
            let seed = self.new_seed();
            self.acc[slot] = Some(Acc {
                seed,
                ..Default::default()
            });
        }
        let count = self.last_sample[slot].map_or(0, |s| s.1) + 1;
        self.last_sample[slot] = Some((*sample, count));
        let acc = self.acc[slot].as_mut().unwrap();
        let mask = sample[LOOK_FLOATS - 1] as u32;
        for r in 0..REGIONS {
            if mask & (1 << r) == 0 {
                continue;
            }
            let c = [0, 1, 2].map(|k| srgb_to_linear(sample[r * 3 + k].clamp(0.0, 1.0)));
            acc.region_samples[r] += 1;
            acc.regions[r] = Some(match acc.regions[r] {
                Some(old) => [0, 1, 2].map(|k| old[k] + (c[k] - old[k]) * COLOUR_ALPHA),
                None => c,
            });
        }
        acc.samples += 1;
        acc.traits = traits(&acc.regions, acc.traits);
        // Someone who left and came back: their character again.
        if !acc.matched && acc.samples >= MATCH_AFTER {
            acc.matched = true;
            let now = *acc;
            let best = self
                .departed
                .iter()
                .enumerate()
                .filter_map(|(i, d)| Some((i, outfit_distance(&now, d)?)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, d)) = best.filter(|&(_, d)| d < SAME_PERSON) {
                let old = self.departed.remove(i);
                let acc = self.acc[slot].as_mut().unwrap();
                acc.seed = old.seed;
                debug!("looks: slot {slot} is a returning player ({d:.3})");
            }
        }
    }

    fn update(&mut self, slot: usize, proportions: Option<Proportions>, build: Option<Build>) {
        if self.acc[slot].is_none() {
            let seed = self.new_seed();
            self.acc[slot] = Some(Acc {
                seed,
                ..Default::default()
            });
        }
        let acc = self.acc[slot].as_mut().unwrap();
        if let Some(b) = build {
            acc.build = Some(acc.build.map_or(b, |o| o.blend(&b, BUILD_ALPHA)));
            acc.build_frames += 1;
        }
        if let Some(p) = proportions {
            acc.proportions = Some(match acc.proportions {
                Some(o) => Proportions {
                    shoulder_width: o.shoulder_width
                        + (p.shoulder_width - o.shoulder_width) * PROPORTION_ALPHA,
                    arm: o.arm + (p.arm - o.arm) * PROPORTION_ALPHA,
                    leg: o.leg + (p.leg - o.leg) * PROPORTION_ALPHA,
                    height: o.height + (p.height - o.height) * PROPORTION_ALPHA,
                },
                None => p,
            });
        }
        let current: [[f32; 3]; 4] = std::array::from_fn(|r| {
            acc.regions[r].unwrap_or_else(|| fallback(slot, r).map(srgb_to_linear))
        });
        let changed = current
            .iter()
            .zip(&acc.published)
            .any(|(a, b)| a.iter().zip(b).any(|(x, y)| (x - y).abs() > REPUBLISH));
        let seed_changed =
            self.slots[slot].is_some_and(|l| l.seed != acc.seed || l.traits != acc.traits);
        if changed || seed_changed || self.slots[slot].is_none() {
            acc.published = current;
            acc.version += 1;
        }
        let col = |c: [f32; 3]| Color::LinearRgba(LinearRgba::new(c[0], c[1], c[2], 1.0));
        let p = acc.published;
        self.slots[slot] = Some(Look {
            shirt: col(p[0]),
            trousers: col(p[1]),
            skin: col(p[2]),
            hair: col(p[3]),
            traits: acc.traits,
            proportions: acc.proportions.unwrap_or_default(),
            seed: acc.seed,
            version: acc.version,
        });
    }

    /// The person in `slot` as their estimates stand (None until their
    /// colours have settled; the build once it has).
    pub fn fingerprint(&self, slot: usize) -> Option<Fingerprint> {
        let acc = self.acc[slot]
            .as_ref()
            .filter(|a| a.samples >= MATCH_AFTER)?;
        Some(Fingerprint {
            regions: acc.regions,
            build: acc.build.filter(|_| acc.build_frames >= BUILD_AFTER),
        })
    }

    /// How unlike `slot`'s settled outfit a fresh sample is (mean distance
    /// over every region both have: shirt, trousers, skin and hair, and the
    /// ones that show sleeves, shorts or a skirt, and long hair; None until
    /// the slot has settled or when too little was seen).
    pub fn sample_distance(&self, slot: usize, sample: &[f32; LOOK_FLOATS]) -> Option<f32> {
        let acc = self.acc[slot]
            .as_ref()
            .filter(|a| a.samples >= MATCH_AFTER)?;
        let mask = sample[LOOK_FLOATS - 1] as u32;
        let pairs: Vec<f32> = (0..REGIONS)
            .filter(|&r| mask & (1 << r) != 0)
            .filter_map(|r| {
                Some(dist(
                    acc.regions[r]?,
                    [0, 1, 2].map(|k| srgb_to_linear(sample[r * 3 + k].clamp(0.0, 1.0))),
                ))
            })
            .collect();
        (pairs.len() >= 3).then(|| pairs.iter().sum::<f32>() / pairs.len() as f32)
    }

    /// How unlike the person in `slot` a body is, from its colour sample
    /// and its build, each in typical spreads of one sample and combined
    /// (None until the slot knows either).
    pub fn identity_distance(
        &self,
        slot: usize,
        sample: Option<&[f32; LOOK_FLOATS]>,
        build: Option<Build>,
    ) -> Option<f32> {
        let colour = sample
            .and_then(|s| self.sample_distance(slot, s))
            .map(|d| d / COLOUR_SPREAD);
        let settled = self.acc[slot]
            .as_ref()
            .filter(|a| a.build_frames >= BUILD_AFTER)
            .and_then(|a| a.build);
        let body = settled
            .zip(build)
            .map(|(s, b)| s.distance(&b) / BUILD_SPREAD);
        match (colour, body) {
            (Some(c), Some(b)) => Some(((c * c + b * b) * 0.5).sqrt()),
            (c, b) => c.or(b),
        }
    }

    /// Two bodies matched to slots `a` and `b` by position, with fresh
    /// samples `p` (now in `a`) and `q` (now in `b`) and their builds: do
    /// their outfits and builds say they are the other way round (players
    /// who crossed or traded places)? Alike in both, it abstains.
    pub fn swapped(
        &self,
        a: usize,
        p: Option<&[f32; LOOK_FLOATS]>,
        pb: Option<Build>,
        b: usize,
        q: Option<&[f32; LOOK_FLOATS]>,
        qb: Option<Build>,
    ) -> bool {
        // Build counts only when both slots have settled one, so both
        // sides of the comparison use the same cues.
        let settled = |slot: usize| {
            self.acc[slot]
                .as_ref()
                .is_some_and(|x| x.build_frames >= BUILD_AFTER)
        };
        let (pb, qb) = if settled(a) && settled(b) {
            (pb, qb)
        } else {
            (None, None)
        };
        let d = |slot: usize, s: Option<&[f32; LOOK_FLOATS]>, build: Option<Build>| {
            self.identity_distance(slot, s, build)
        };
        let (Some(pa), Some(pb_), Some(qa), Some(qb_)) =
            (d(a, p, pb), d(b, p, pb), d(a, q, qb), d(b, q, qb))
        else {
            return false;
        };
        // Clearly better the other way round, and each a good match there.
        pb_ + qa < SWAP_RATIO * (pa + qb_) && pb_.max(qa) < SAME_PERSON_SPREADS
    }

    /// The slot was freed: remember the player in case they come back.
    fn depart(&mut self, slot: usize) {
        self.slots[slot] = None;
        self.last_sample[slot] = None;
        if let Some(acc) = self.acc[slot].take() {
            if acc.samples >= MATCH_AFTER {
                if self.departed.len() >= DEPARTED_MAX {
                    self.departed.remove(0);
                }
                self.departed.push(acc);
            }
        }
    }
}

/// Measures proportions from the tracked joints and publishes each slot's
/// look; forgets a look when its slot is freed.
pub fn update_looks(players: Res<Tracked>, mut looks: ResMut<TrackedLooks>) {
    for slot in 0..MAX_PLAYERS {
        match &players.slots[slot] {
            None => {
                if looks.slots[slot].is_some() || looks.acc[slot].is_some() {
                    looks.depart(slot);
                }
            }
            Some(p) => {
                let j = |i: usize| p.joint(i);
                let torso = p.torso_length().max(40.0);
                let dist = |a: usize, b: usize| Some(j(a)?.distance(j(b)?));
                let measured = (|| {
                    let shoulder = dist(lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER)?;
                    let arm = (dist(lm::LEFT_SHOULDER, lm::LEFT_ELBOW)?
                        + dist(lm::LEFT_ELBOW, lm::LEFT_WRIST)?)
                    .max(
                        dist(lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW)?
                            + dist(lm::RIGHT_ELBOW, lm::RIGHT_WRIST)?,
                    );
                    let leg = (dist(lm::LEFT_HIP, lm::LEFT_KNEE)?
                        + dist(lm::LEFT_KNEE, lm::LEFT_ANKLE)?)
                    .max(
                        dist(lm::RIGHT_HIP, lm::RIGHT_KNEE)?
                            + dist(lm::RIGHT_KNEE, lm::RIGHT_ANKLE)?,
                    );
                    let ankles = (j(lm::LEFT_ANKLE)? + j(lm::RIGHT_ANKLE)?) * 0.5;
                    let height = j(lm::NOSE)?.distance(ankles);
                    Some(Proportions {
                        shoulder_width: shoulder / torso,
                        arm: arm / torso,
                        leg: leg / torso,
                        height: height / torso,
                    })
                })();
                // The build (identity) is learned only while this body is
                // clear of the others and not in a swap being decided.
                let anchor = p.anchor();
                let overlapping = players.iter().any(|(other, q)| {
                    other != slot && q.anchor().distance(anchor) < OVERLAP * torso
                });
                let build = (!overlapping && !looks.held[slot])
                    .then(|| Build::of(&p.joints, &p.visibility))
                    .flatten();
                looks.update(slot, measured, build);
            }
        }
    }
}

/// The simulator's bots: one fixed outfit each (sRGB), all regions seen.
pub fn sim_look(slot: usize) -> [f32; LOOK_FLOATS] {
    // Shirt, trousers, skin, hair; then forearm, shin, between the
    // thighs and beside the neck show what they wear: short sleeves,
    // a skirt and long hair; long sleeves and trousers; short sleeves
    // and shorts; long sleeves, trousers and long hair.
    const OUTFITS: [[[f32; 3]; 4]; MAX_PLAYERS] = [
        [
            [0.92, 0.32, 0.42],
            [0.18, 0.26, 0.48],
            [0.94, 0.76, 0.64],
            [0.32, 0.2, 0.12],
        ],
        [
            [0.98, 0.84, 0.3],
            [0.12, 0.12, 0.14],
            [0.55, 0.36, 0.25],
            [0.06, 0.05, 0.05],
        ],
        [
            [0.3, 0.75, 0.55],
            [0.55, 0.47, 0.36],
            [0.85, 0.63, 0.5],
            [0.85, 0.7, 0.4],
        ],
        [
            [0.45, 0.4, 0.85],
            [0.42, 0.44, 0.48],
            [0.4, 0.27, 0.2],
            [0.55, 0.22, 0.12],
        ],
    ];
    const WEARS: [(bool, u8, bool); MAX_PLAYERS] = [
        (true, 2, true),
        (false, 0, false),
        (true, 1, false),
        (false, 0, true),
    ];
    let o = OUTFITS[slot % MAX_PLAYERS];
    let (short_sleeves, legs, long_hair) = WEARS[slot % MAX_PLAYERS];
    let background = [0.2, 0.22, 0.25];
    let regions = [
        o[0],
        o[1],
        o[2],
        o[3],
        if short_sleeves { o[2] } else { o[0] },
        if legs == 0 { o[1] } else { o[2] },
        if legs == 2 { o[1] } else { background },
        if long_hair { o[3] } else { background },
    ];
    let mut s = [0.0; LOOK_FLOATS];
    for (r, c) in regions.iter().enumerate() {
        s[r * 3..r * 3 + 3].copy_from_slice(c);
    }
    s[LOOK_FLOATS - 1] = ((1 << REGIONS) - 1) as f32;
    s
}

#[allow(dead_code)]
const _: () = assert!(LANDMARK_COUNT == 33);

#[cfg(test)]
mod tests {
    use super::*;

    fn look_of(seed: u32, skin: f32) -> Look {
        Look {
            shirt: Color::WHITE,
            trousers: Color::BLACK,
            skin: Color::srgb(skin, 0.5, 0.4),
            hair: Color::BLACK,
            traits: Traits::default(),
            proportions: Proportions::default(),
            seed,
            version: 0,
        }
    }

    #[test]
    fn a_look_settles_then_stays_through_drifting_readings_and_comes_back() {
        let mut locks = Locks::default();
        // Settling: the live reading shows, until 3 s and seen well enough.
        let mut t = 0.0f32;
        while t < 2.9 {
            assert_eq!(
                locks.lock(look_of(7, 0.5 + t * 0.01), true, t).skin,
                look_of(7, 0.5 + t * 0.01).skin
            );
            t += 0.1;
        }
        let set = locks.lock(look_of(7, 0.6), true, 3.0);
        // Then minutes of wandering readings: always the same look.
        let mut t = 3.1f32;
        while t < 300.0 {
            let wander = 0.3 + 0.4 * ((t * 1.3).sin() * 0.5 + 0.5);
            assert_eq!(locks.lock(look_of(7, wander), true, t).skin, set.skin);
            t += 0.5;
        }
        // Gone and back (the same person): the same look at once.
        assert_eq!(locks.lock(look_of(7, 0.9), false, 400.0).skin, set.skin);
        // Someone else: their own look settles (and differs).
        assert_eq!(
            locks.lock(look_of(8, 0.2), false, 400.0).skin,
            look_of(8, 0.2).skin
        );
        // Not all seen: set anyway after 6 s in view.
        let mut t = 400.0f32;
        while t < 406.05 {
            locks.lock(look_of(8, 0.2 + (t - 400.0) * 0.01), false, t);
            t += 0.1;
        }
        let late = locks.frozen[&8];
        assert_eq!(locks.lock(look_of(8, 0.7), false, 450.0).skin, late.skin);
    }

    #[test]
    fn settling_waits_for_the_colours_and_restarts_after_a_gap() {
        let frames = |locks: &mut Locks, seed: u32, from: f32, to: f32, settled: bool| {
            let mut t = from;
            while t <= to + 1e-3 {
                locks.lock(look_of(seed, 0.5), settled, t);
                t += 0.1;
            }
        };
        // Not all seen: still settling at 5.9 s, set at 6 s.
        let mut locks = Locks::default();
        frames(&mut locks, 3, 0.0, 5.8, false);
        assert!(!locks.frozen.contains_key(&3));
        frames(&mut locks, 3, 5.9, 6.1, false);
        assert!(locks.frozen.contains_key(&3));
        // Seen well enough: set at 3 s.
        frames(&mut locks, 4, 10.0, 12.8, true);
        assert!(!locks.frozen.contains_key(&4));
        frames(&mut locks, 4, 12.9, 13.1, true);
        assert!(locks.frozen.contains_key(&4));
        // In view 2 s, gone 2 s: the count starts again on their return.
        frames(&mut locks, 5, 20.0, 22.0, false);
        frames(&mut locks, 5, 24.0, 29.8, false);
        assert!(!locks.frozen.contains_key(&5));
        frames(&mut locks, 5, 29.9, 30.2, false);
        assert!(locks.frozen.contains_key(&5));
    }

    #[test]
    fn colours_settle_and_version_bumps_only_on_change() {
        let mut looks = TrackedLooks::default();
        let s = sim_look(1);
        looks.observe(0, &s);
        looks.update(0, None, None);
        let v1 = looks.slots[0].unwrap().version;
        for _ in 0..5 {
            looks.observe(0, &s);
            looks.update(0, None, None);
        }
        assert_eq!(looks.slots[0].unwrap().version, v1);
        let mut red = s;
        red[0..3].copy_from_slice(&[1.0, 0.0, 0.0]);
        for _ in 0..10 {
            looks.observe(0, &red);
            looks.update(0, None, None);
        }
        assert!(looks.slots[0].unwrap().version > v1);
    }

    #[test]
    fn traits_from_the_sim_outfits() {
        let mut looks = TrackedLooks::default();
        for slot in 0..4 {
            for _ in 0..3 {
                looks.observe(slot, &sim_look(slot));
                looks.update(slot, None, None);
            }
        }
        let t = |s: usize| looks.slots[s].unwrap().traits;
        assert_eq!(
            t(0),
            Traits {
                short_sleeves: true,
                legs: Legs::Skirt,
                long_hair: true
            }
        );
        assert_eq!(
            t(1),
            Traits {
                short_sleeves: false,
                legs: Legs::Trousers,
                long_hair: false
            }
        );
        assert_eq!(
            t(2),
            Traits {
                short_sleeves: true,
                legs: Legs::Shorts,
                long_hair: false
            }
        );
        assert_eq!(
            t(3),
            Traits {
                short_sleeves: false,
                legs: Legs::Trousers,
                long_hair: true
            }
        );
    }

    #[test]
    fn a_returning_player_gets_their_character_back() {
        let mut looks = TrackedLooks::default();
        for _ in 0..MATCH_AFTER {
            looks.observe(0, &sim_look(2));
            looks.update(0, None, None);
            looks.observe(1, &sim_look(1));
            looks.update(1, None, None);
        }
        let seed = looks.slots[0].unwrap().seed;
        assert_ne!(seed, looks.slots[1].unwrap().seed);
        looks.depart(0);
        // They come back in another slot.
        for _ in 0..MATCH_AFTER {
            looks.observe(3, &sim_look(2));
            looks.update(3, None, None);
        }
        assert_eq!(looks.slots[3].unwrap().seed, seed);
        // Someone else gets a new seed.
        looks.depart(1);
        for _ in 0..MATCH_AFTER {
            looks.observe(2, &sim_look(0));
            looks.update(2, None, None);
        }
        assert_ne!(looks.slots[2].unwrap().seed, seed);
    }

    #[test]
    fn players_who_swap_places_are_told_apart() {
        let mut looks = TrackedLooks::default();
        for _ in 0..MATCH_AFTER {
            looks.observe(0, &sim_look(0));
            looks.observe(1, &sim_look(1));
        }
        // Matched as they were: no swap.
        assert!(!looks.swapped(0, Some(&sim_look(0)), None, 1, Some(&sim_look(1)), None));
        // Each body landed in the other's slot.
        assert!(looks.swapped(0, Some(&sim_look(1)), None, 1, Some(&sim_look(0)), None));
        // Still so in dimmer light (walking away from a lamp).
        let dim = |s: [f32; LOOK_FLOATS]| {
            let mut s = s;
            for v in &mut s[..LOOK_FLOATS - 1] {
                *v *= 0.85;
            }
            s
        };
        assert!(looks.swapped(
            0,
            Some(&dim(sim_look(1))),
            None,
            1,
            Some(&dim(sim_look(0))),
            None
        ));
        assert!(!looks.swapped(
            0,
            Some(&dim(sim_look(0))),
            None,
            1,
            Some(&dim(sim_look(1))),
            None
        ));
        // Not before the outfits have settled.
        let fresh = TrackedLooks::default();
        assert!(!fresh.swapped(0, Some(&sim_look(1)), None, 1, Some(&sim_look(0)), None));
    }

    /// Gaussian noise (Box-Muller over a fixed-seed LCG).
    struct Noise(u64);
    impl Noise {
        fn uniform(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
        }
        fn gauss(&mut self, sigma: f32) -> f32 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos() * sigma
        }
        fn look(&mut self, base: &[f32; LOOK_FLOATS]) -> [f32; LOOK_FLOATS] {
            let mut s = *base;
            for v in &mut s[..LOOK_FLOATS - 1] {
                *v = (*v + self.gauss(0.03)).clamp(0.0, 1.0);
            }
            s
        }
        fn build(&mut self, b: Build) -> Build {
            Build {
                head: b.head + self.gauss(0.04),
                shoulders: b.shoulders + self.gauss(0.04),
                legs: b.legs + self.gauss(0.04),
            }
        }
    }

    const ADULT: Build = Build {
        head: 0.42,
        shoulders: 0.86,
        legs: 1.62,
    };
    const CHILD: Build = Build {
        head: 0.58,
        shoulders: 0.78,
        legs: 1.34,
    };
    const ADULT2: Build = Build {
        head: 0.44,
        shoulders: 0.84,
        legs: 1.58,
    };

    /// Rates over many single decisions, colour only and colour + build:
    /// (bodies in each other's slots that a decision corrects, bodies in
    /// their own slots that a decision wrongly swaps).
    fn rates(outfits: (usize, usize), builds: (Build, Build)) -> [(f32, f32); 2] {
        let mut n = Noise(7);
        let mut looks = TrackedLooks::default();
        // Settle both slots: a few seconds of samples and frames.
        for _ in 0..20 {
            looks.observe(0, &n.look(&sim_look(outfits.0)));
            looks.observe(1, &n.look(&sim_look(outfits.1)));
        }
        for _ in 0..(BUILD_AFTER * 2) {
            looks.update(0, None, Some(n.build(builds.0)));
            looks.update(1, None, Some(n.build(builds.1)));
        }
        let trials = 2000;
        let mut out = [(0.0, 0.0); 2];
        for (k, use_build) in [false, true].into_iter().enumerate() {
            let (mut fixed, mut false_swaps) = (0, 0);
            for _ in 0..trials {
                let (sa, sb) = (n.look(&sim_look(outfits.0)), n.look(&sim_look(outfits.1)));
                let (ba, bb) = (n.build(builds.0), n.build(builds.1));
                let b = |x: Build| use_build.then_some(x);
                // Crossed: A's body in slot 1, B's in slot 0.
                if looks.swapped(0, Some(&sb), b(bb), 1, Some(&sa), b(ba)) {
                    fixed += 1;
                }
                // As they should be.
                if looks.swapped(0, Some(&sa), b(ba), 1, Some(&sb), b(bb)) {
                    false_swaps += 1;
                }
            }
            out[k] = (
                fixed as f32 / trials as f32,
                false_swaps as f32 / trials as f32,
            );
        }
        out
    }

    #[test]
    fn look_alike_players_are_told_apart_by_build() {
        // The same outfit on a grown-up and a child.
        let [colour, both] = rates((1, 1), (ADULT, CHILD));
        eprintln!(
            "same outfit, adult + child: colour only fixes {:.1}% (false {:.2}%), + build fixes {:.1}% (false {:.2}%)",
            colour.0 * 100.0,
            colour.1 * 100.0,
            both.0 * 100.0,
            both.1 * 100.0
        );
        assert!(colour.0 < 0.05, "colour alone can't tell them apart");
        assert!(both.0 > 0.9 && both.1 < 0.01);
        // The same outfit on two grown-ups of nearly the same build: it
        // abstains rather than guess (a claim chip settles it).
        // In between: a teenager and a grown-up (reported, not asserted).
        let teen = Build {
            head: 0.47,
            shoulders: 0.83,
            legs: 1.52,
        };
        let [_, mid] = rates((1, 1), (ADULT, teen));
        eprintln!(
            "same outfit, adult + teenager: + build fixes {:.1}% (false {:.2}%)",
            mid.0 * 100.0,
            mid.1 * 100.0
        );
        let [_, alike] = rates((1, 1), (ADULT, ADULT2));
        eprintln!(
            "same outfit, two similar adults: + build fixes {:.1}% (false {:.2}%)",
            alike.0 * 100.0,
            alike.1 * 100.0
        );
        assert!(alike.1 < 0.01);
        // Different outfits still work, with or without build.
        let [colour, both] = rates((0, 1), (ADULT, ADULT2));
        eprintln!(
            "different outfits: colour only fixes {:.1}% (false {:.2}%), + build fixes {:.1}% (false {:.2}%)",
            colour.0 * 100.0,
            colour.1 * 100.0,
            both.0 * 100.0,
            both.1 * 100.0
        );
        assert!(colour.0 > 0.95 && both.0 > 0.95 && colour.1 < 0.01 && both.1 < 0.01);
    }
}
