//! The family profiles: each person's name, favourite colour, how they
//! looked when the profile was made (for the games' pictures of them) and
//! their appearance fingerprint (pose/looks.rs), so the console knows them
//! next time. On this device only: a small text file in the app's own
//! files (the desktop: `DAD_PROFILES`, else `profiles/profiles.txt`,
//! git-ignored), never uploaded, no network. Only numbers and names are
//! stored; no image.
//!
//! Recognition leans on what stays the same from day to day (skin, hair,
//! build); clothes help when they match (the same day) but a change of
//! clothes doesn't make someone a stranger. Unsure (two profiles nearly as
//! close), it abstains: the game asks who they are instead of guessing.

use crate::pose::looks::{self, Build, Fingerprint, PRINT_FLOATS, REGIONS};

/// How someone looked when their profile was made (linear RGB).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Appearance {
    pub skin: [f32; 3],
    pub hair: [f32; 3],
    pub top: [f32; 3],
    pub bottom: [f32; 3],
    pub long_hair: bool,
}

impl Default for Appearance {
    fn default() -> Self {
        Appearance {
            skin: [0.62, 0.42, 0.32].map(looks::srgb_to_linear),
            hair: [0.2, 0.13, 0.08].map(looks::srgb_to_linear),
            top: [0.5, 0.5, 0.55].map(looks::srgb_to_linear),
            bottom: [0.15, 0.17, 0.25].map(looks::srgb_to_linear),
            long_hair: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub id: u32,
    pub look: Appearance,
    pub print: Fingerprint,
    /// What games call them ("" if never named: games show the picture).
    pub name: String,
    /// Their favourite colour (sRGB 0..1), if they chose one.
    pub colour: Option<[f32; 3]>,
}

/// A profile's name as kept: one line, trimmed, at most 24 characters.
pub fn clean_name(name: &str) -> String {
    name.trim()
        .chars()
        .filter(|c| !c.is_control())
        .take(24)
        .collect::<String>()
        .trim_end()
        .to_string()
}

impl PartialEq for Fingerprint {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (self.to_floats(), other.to_floats());
        a.iter()
            .zip(&b)
            .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
    }
}

const HEADER: &str = "# DadTainment player profiles: kept on this device only, never uploaded.";

fn floats(v: &[f32]) -> String {
    v.iter()
        .map(|x| {
            if x.is_finite() {
                format!("{x:.4}")
            } else {
                "nan".into()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse<const N: usize>(s: &str) -> Option<[f32; N]> {
    let v: Vec<f32> = s
        .split_whitespace()
        .map(|t| t.parse::<f32>().unwrap_or(f32::NAN))
        .collect();
    v.try_into().ok()
}

pub fn to_text(profiles: &[Profile]) -> String {
    let mut out = String::from(HEADER);
    out.push('\n');
    for p in profiles {
        let l = &p.look;
        out.push_str("\n[profile]\n");
        out.push_str(&format!("id={}\n", p.id));
        if !p.name.is_empty() {
            out.push_str(&format!("name={}\n", clean_name(&p.name)));
        }
        if let Some(c) = p.colour {
            out.push_str(&format!("colour={}\n", floats(&c)));
        }
        out.push_str(&format!(
            "skin={}\nhair={}\ntop={}\nbottom={}\n",
            floats(&l.skin),
            floats(&l.hair),
            floats(&l.top),
            floats(&l.bottom)
        ));
        out.push_str(&format!(
            "hair_length={}\n",
            if l.long_hair { "long" } else { "short" }
        ));
        out.push_str(&format!("print={}\n", floats(&p.print.to_floats())));
    }
    out
}

/// Reads the profiles (files from before the avatar section was removed
/// too: their personality, scan build and coverage lines are skipped).
pub fn from_text(text: &str) -> Vec<Profile> {
    let mut out = Vec::new();
    for block in text.split("[profile]").skip(1) {
        let mut p = Profile {
            id: 0,
            look: Appearance::default(),
            print: Fingerprint::from_floats(&[f32::NAN; PRINT_FLOATS]),
            name: String::new(),
            colour: None,
        };
        let mut ok = false;
        for line in block.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim();
            let l = &mut p.look;
            match k.trim() {
                "id" => {
                    p.id = v.parse().unwrap_or(0);
                    ok = p.id != 0;
                }
                "name" => p.name = clean_name(v),
                "colour" => {
                    p.colour = parse(v).filter(|c: &[f32; 3]| c.iter().all(|x| x.is_finite()))
                }
                "skin" => l.skin = parse(v).unwrap_or(l.skin),
                "hair" => l.hair = parse(v).unwrap_or(l.hair),
                "top" => l.top = parse(v).unwrap_or(l.top),
                "bottom" => l.bottom = parse(v).unwrap_or(l.bottom),
                // Older files also said "medium" (long enough to show).
                "hair_length" => l.long_hair = v != "short",
                "print" => {
                    if let Some(f) = parse::<PRINT_FLOATS>(v) {
                        p.print = Fingerprint::from_floats(&f);
                    }
                }
                _ => {}
            }
        }
        if ok {
            out.push(p);
        }
    }
    out
}

/// Where the profiles live on this device.
pub fn path() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "android")]
    {
        crate::pose::android::files_dir().map(|d| d.join("profiles.txt"))
    }
    #[cfg(not(target_os = "android"))]
    {
        Some(
            std::env::var_os("DAD_PROFILES")
                .map(Into::into)
                .unwrap_or_else(|| std::path::PathBuf::from("profiles/profiles.txt")),
        )
    }
}

pub fn load_from(path: &std::path::Path) -> Vec<Profile> {
    std::fs::read_to_string(path)
        .map(|t| from_text(&t))
        .unwrap_or_default()
}

/// Written whole to a temporary file beside it, then renamed over it (a
/// crash mid-write keeps the old file).
pub fn save_to(path: &std::path::Path, profiles: &[Profile]) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, to_text(profiles))?;
    std::fs::rename(&tmp, path)
}

/// One sample's typical spread (as looks.rs): colour, build.
const COLOUR_SPREAD: f32 = 0.08;
const BUILD_SPREAD: f32 = 0.06;
/// Recognised within this many spreads...
pub const RECOGNISE: f32 = 2.2;
/// ...and this much closer than anyone else.
const MARGIN: f32 = 0.6;

/// How unlike a stored person someone is (in typical spreads; None when
/// too little is known): skin, hair and build always; the clothes only
/// when they match (the same day), so changing clothes doesn't count
/// against them.
pub fn distance(stored: &Fingerprint, now: &Fingerprint) -> Option<f32> {
    let colour = |r: usize| Some(looks::dist(stored.region(r)?, now.region(r)?) / COLOUR_SPREAD);
    let stable: Vec<f32> = [looks::SKIN, looks::HAIR]
        .iter()
        .filter_map(|&r| colour(r))
        .collect();
    let build = stored
        .build()
        .zip(now.build())
        .map(|(a, b): (Build, Build)| {
            (((a.head - b.head).powi(2)
                + (a.shoulders - b.shoulders).powi(2)
                + (a.legs - b.legs).powi(2))
                / 3.0)
                .sqrt()
                / BUILD_SPREAD
        });
    if stable.is_empty() && build.is_none() {
        return None;
    }
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    let mut cues = stable.clone();
    cues.extend(build);
    // Without a build only the colours speak: someone dressed alike with
    // the same skin and hair could be anyone; ask for a clear match.
    let base = if build.is_some() {
        rms(&cues)
    } else {
        rms(&cues) * 1.5
    };
    let clothes: Vec<f32> = [looks::SHIRT, looks::TROUSERS]
        .iter()
        .filter_map(|&r| colour(r))
        .collect();
    if clothes.len() == 2 && rms(&clothes) < 1.5 {
        cues.extend(clothes);
        return Some(base.min(rms(&cues)));
    }
    Some(base)
}

/// The stored person someone is, if clearly one (index into `profiles`).
pub fn recognise(profiles: &[Profile], now: &Fingerprint) -> Option<usize> {
    let mut scored: Vec<(usize, f32)> = profiles
        .iter()
        .enumerate()
        .filter_map(|(i, p)| Some((i, distance(&p.print, now)?)))
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (best, d) = *scored.first()?;
    let clear = scored.get(1).is_none_or(|s| s.1 - d > MARGIN);
    (d < RECOGNISE && clear).then_some(best)
}

#[allow(dead_code)]
const _: () = assert!(PRINT_FLOATS == REGIONS * 3 + 3);

#[cfg(test)]
mod tests {
    use super::*;

    fn print(
        skin: [f32; 3],
        hair: [f32; 3],
        shirt: [f32; 3],
        trousers: [f32; 3],
        build: Option<Build>,
    ) -> Fingerprint {
        let mut regions = [None; REGIONS];
        regions[looks::SKIN] = Some(skin);
        regions[looks::HAIR] = Some(hair);
        regions[looks::SHIRT] = Some(shirt);
        regions[looks::TROUSERS] = Some(trousers);
        Fingerprint::from_parts(regions, build)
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

    fn profile(id: u32, f: Fingerprint) -> Profile {
        let look = Appearance {
            long_hair: true,
            ..Appearance::default()
        };
        Profile {
            id,
            look,
            print: f,
            name: String::new(),
            colour: None,
        }
    }

    #[test]
    fn profiles_round_trip_through_text_and_a_file() {
        let a = profile(
            1,
            print(
                [0.5, 0.3, 0.2],
                [0.05, 0.03, 0.02],
                [0.8, 0.1, 0.1],
                [0.1, 0.1, 0.2],
                Some(ADULT),
            ),
        );
        let mut b = profile(
            2,
            print(
                [0.3, 0.2, 0.1],
                [0.4, 0.3, 0.1],
                [0.1, 0.6, 0.2],
                [0.2, 0.2, 0.2],
                None,
            ),
        );
        b.name = "Owl".into();
        b.colour = Some([0.2, 0.6, 1.0]);
        b.look.long_hair = false;
        let text = to_text(&[a.clone(), b.clone()]);
        assert!(text.starts_with(HEADER));
        let back = from_text(&text);
        assert_eq!(back.len(), 2);
        for (x, y) in back.iter().zip([&a, &b]) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.name, y.name);
            assert_eq!(x.colour.is_some(), y.colour.is_some());
            assert_eq!(x.look.long_hair, y.look.long_hair);
            for (p, q) in x.print.to_floats().iter().zip(y.print.to_floats()) {
                assert!((p - q).abs() < 1e-3 || (p.is_nan() && q.is_nan()));
            }
            for (p, q) in x.look.skin.iter().zip(y.look.skin) {
                assert!((p - q).abs() < 1e-3);
            }
        }
        // Junk is skipped (and an older file's personality, scan build and
        // coverage lines); "medium" hair counts as long.
        let odd = from_text(
            "[profile]\nid=9\nrev=4\npersona=wizard\nhair_length=medium\nbuild=1 1 1 1 1 1 1\ncoverage=0.9\nprint=1 2\nname=  A very long name that goes on and on  \ncolour=1 nan 0\n[profile]\nno id here\n",
        );
        assert_eq!(odd.len(), 1);
        assert!(odd[0].look.long_hair);
        assert_eq!(odd[0].name, "A very long name that go");
        assert_eq!(odd[0].colour, None);
        // A profile never named has none.
        assert!(back[0].name.is_empty() && back[0].colour.is_none());
        // Through a file (written atomically).
        let dir = std::env::temp_dir().join(format!("dad_profiles_test_{}", std::process::id()));
        let path = dir.join("profiles.txt");
        save_to(&path, &[a.clone()]).unwrap();
        let loaded = load_from(&path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, 1);
        assert!(!path.with_extension("tmp").exists());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(load_from(&dir.join("missing.txt")).is_empty());
    }

    #[test]
    fn recognised_by_skin_hair_and_build_even_in_other_clothes() {
        let (skin, hair) = ([0.52, 0.33, 0.22], [0.05, 0.03, 0.02]);
        let parent = profile(
            1,
            print(skin, hair, [0.8, 0.1, 0.1], [0.1, 0.1, 0.2], Some(ADULT)),
        );
        let child = profile(
            2,
            print(
                skin,
                [0.3, 0.18, 0.07],
                [0.2, 0.7, 0.3],
                [0.3, 0.3, 0.3],
                Some(CHILD),
            ),
        );
        let all = [parent.clone(), child.clone()];
        // The parent the next day, in a blue jumper.
        let today = print(
            skin,
            hair,
            [0.1, 0.2, 0.8],
            [0.1, 0.1, 0.15],
            Some(Build {
                head: 0.43,
                shoulders: 0.85,
                legs: 1.6,
            }),
        );
        assert_eq!(recognise(&all, &today), Some(0));
        // The child, slightly different light.
        let kid = print(
            skin.map(|v| v * 0.95),
            [0.29, 0.17, 0.07],
            [0.2, 0.7, 0.3],
            [0.3, 0.3, 0.3],
            Some(CHILD),
        );
        assert_eq!(recognise(&all, &kid), Some(1));
        // A visitor: different skin and hair, a grown-up's build.
        let guest = print(
            [0.85, 0.65, 0.55],
            [0.75, 0.6, 0.3],
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.2],
            Some(Build {
                head: 0.45,
                shoulders: 0.9,
                legs: 1.55,
            }),
        );
        assert_eq!(recognise(&all, &guest), None);
        // Two stored people nearly alike: it abstains rather than guess.
        let twin = profile(
            3,
            print(
                skin,
                hair,
                [0.8, 0.1, 0.1],
                [0.1, 0.1, 0.2],
                Some(Build {
                    head: 0.425,
                    shoulders: 0.855,
                    legs: 1.61,
                }),
            ),
        );
        assert_eq!(recognise(&[parent, twin], &today), None);
        // Nothing known yet: nobody.
        assert_eq!(
            recognise(&all, &Fingerprint::from_parts([None; REGIONS], None)),
            None
        );
        assert_eq!(recognise(&[], &today), None);
    }
}
