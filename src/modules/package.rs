//! Game packages (`.dadgame`): a zip with `manifest.json`, `game.wasm` and
//! the game's assets (sounds, music, data). The launcher lists each with
//! its manifest and card only; the whole package is read into memory when
//! the game opens.

use std::collections::HashMap;
use std::io::{Cursor, Read};

use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
pub struct Manifest {
    /// Unique, stable id ("popcorn"): `--es game <id>`, save data.
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub version: String,
    /// Protocol version the module was built for.
    #[serde(default = "one")]
    pub protocol: u32,
    /// Avatar types the game uses, in order of preference ("neon_suit",
    /// "cartoon", ...: avatar3d::AvatarType names). Drawn from the first
    /// frame; empty: the cartoon.
    #[serde(default)]
    pub avatars: Vec<String>,
    /// Seats: how many people play at once (seats.rs); the rest of the
    /// room isn't drawn and can't affect play.
    #[serde(default = "four")]
    pub max_players: usize,
    /// Each player keeps to their own stretch of floor (games of big
    /// swings): the spots spread wide, and a round waits while anyone is
    /// over the line (seats.rs). `true`: a zone per seat. A number N:
    /// N zones, seat i in zone i % N (the Game Room: 4 seats, a lane's
    /// half each for 2 bowlers).
    #[serde(default)]
    pub zones: Zones,
}

/// The manifest's `zones`: `true`/`false` or a number of zones.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(untagged)]
pub enum Zones {
    On(bool),
    Count(usize),
}

impl Default for Zones {
    fn default() -> Self {
        Zones::On(false)
    }
}

impl Zones {
    /// How many zones for `seats` seats (0: none).
    pub fn count(self, seats: usize) -> usize {
        match self {
            Zones::On(on) => {
                if on {
                    seats
                } else {
                    0
                }
            }
            Zones::Count(n) => n.min(seats),
        }
    }
}

fn one() -> u32 {
    1
}

fn four() -> usize {
    4
}

pub struct Package {
    pub manifest: Manifest,
    pub wasm: Vec<u8>,
    pub files: HashMap<String, Vec<u8>>,
    /// Where it was read from (modules::rescan's name: "bundled:<file>" or
    /// a path), to read it in full when it's opened.
    pub source: String,
    /// Only the files the launcher needs (manifest.json, card.jpg); no
    /// wasm: [`crate::modules::full_package`] reads the rest on opening.
    pub partial: bool,
}

/// The files a launcher entry keeps (all games' packages are listed at
/// once; their sounds, music and pictures are read only when one opens).
pub const LISTED_FILES: [&str; 2] = ["manifest.json", "card.jpg"];

impl Package {
    pub fn from_zip(bytes: &[u8]) -> Result<Package, String> {
        Self::read_zip(bytes, None)
    }

    /// The manifest and the launcher's files only ([`LISTED_FILES`]): a
    /// game's sounds and music aren't held in memory until it's opened
    /// (seventeen bundled games are ~80 MB in full).
    pub fn listing_from_zip(bytes: &[u8]) -> Result<Package, String> {
        Self::read_zip(bytes, Some(&LISTED_FILES))
    }

    fn read_zip(bytes: &[u8], only: Option<&[&str]>) -> Result<Package, String> {
        let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
        let mut files = HashMap::new();
        let mut has_wasm = false;
        for i in 0..zip.len() {
            let mut f = zip.by_index(i).map_err(|e| e.to_string())?;
            if f.is_dir() {
                continue;
            }
            if let Some(only) = only {
                let name = f.name().replace('\\', "/");
                has_wasm |= name == "game.wasm";
                if !only.contains(&name.as_str()) {
                    continue;
                }
            }
            let mut data = Vec::with_capacity(f.size() as usize);
            f.read_to_end(&mut data).map_err(|e| e.to_string())?;
            // Forward slashes whatever packed it.
            files.insert(f.name().replace('\\', "/"), data);
        }
        let manifest: Manifest =
            serde_json::from_slice(files.get("manifest.json").ok_or("no manifest.json")?)
                .map_err(|e| format!("manifest.json: {e}"))?;
        if only.is_some() {
            if !has_wasm {
                return Err("no game.wasm".into());
            }
            return Ok(Package {
                manifest,
                wasm: Vec::new(),
                files,
                source: String::new(),
                partial: true,
            });
        }
        let wasm = files.remove("game.wasm").ok_or("no game.wasm")?;
        Ok(Package {
            manifest,
            wasm,
            files,
            source: String::new(),
            partial: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The launcher's listing of a package keeps its manifest and card only
    /// (no wasm, sounds or music); the full read has everything.
    #[test]
    fn a_listing_keeps_only_the_manifest_and_card() {
        let bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bundled/games/popcorn.dadgame"),
        )
        .expect("bundled popcorn");
        let listed = Package::listing_from_zip(&bytes).unwrap();
        let full = Package::from_zip(&bytes).unwrap();
        assert!(listed.partial && !full.partial);
        assert_eq!(listed.manifest.id, full.manifest.id);
        assert!(listed.wasm.is_empty() && !full.wasm.is_empty());
        assert!(
            listed
                .files
                .keys()
                .all(|k| LISTED_FILES.contains(&k.as_str())),
            "{:?}",
            listed.files.keys()
        );
        let size = |p: &Package| p.files.values().map(Vec::len).sum::<usize>() + p.wasm.len();
        assert!(
            size(&listed) * 20 < size(&full),
            "listing {} of {} bytes",
            size(&listed),
            size(&full)
        );
    }
}
