//! Francci's chart tool: turns a piece of music (Ogg Vorbis or WAV) into the
//! game's chart files, one per difficulty, next to it (or into a folder).
//!
//! usage: francci_chart [--v2] <music.ogg/.wav> [...] [--out DIR] [--summary]
//!   v1: writes <name>_easy.chart, <name>_normal.chart, <name>_hard.chart
//!   --v2: writes <name>_v2_normal.chart, <name>_v2_hard.chart,
//!         <name>_v2_expert.chart (Catch and Slash) and <name>_fingerprint.txt
//!
//! The engine is deterministic: the same file always gives the same charts.

use std::path::{Path, PathBuf};

use dadtainment::francci_chart::v2::{self, CatchNote, KEY_NAMES, Level, SlashNote};
use dadtainment::francci_chart::{Difficulty, Hand, analyze, decode_audio, make_chart};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args
        .iter()
        .position(|a| a == "--out")
        .map(|i| PathBuf::from(&args[i + 1]));
    let summary = args.iter().any(|a| a == "--summary");
    let version2 = args.iter().any(|a| a == "--v2");
    let files: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && (*i == 0 || args[i - 1] != "--out"))
        .map(|(_, a)| a)
        .collect();
    if files.is_empty() {
        eprintln!("usage: francci_chart [--v2] <music.ogg/.wav> [...] [--out DIR] [--summary]");
        std::process::exit(2);
    }
    for file in files {
        let path = Path::new(file);
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{file}: {e}"));
        let (samples, rate) = decode_audio(&bytes).unwrap_or_else(|e| panic!("{file}: {e}"));
        let t0 = std::time::Instant::now();
        let analysis = analyze(&samples, rate);
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let dir = out
            .clone()
            .unwrap_or_else(|| path.parent().unwrap().to_path_buf());
        if version2 {
            let fp = v2::fingerprint(&analysis);
            let secs = t0.elapsed().as_secs_f32();
            std::fs::write(dir.join(format!("{stem}_fingerprint.txt")), fp.to_text()).unwrap();
            let choruses: Vec<String> = fp
                .sections
                .iter()
                .filter(|s| s.chorus)
                .map(|s| format!("{:.0}-{:.0}", s.start, s.end))
                .collect();
            println!(
                "{stem}: {:.0} s, {:.1} BPM, key {} {}, pulse {:.2}, {} sections, choruses [{}], analysed in {:.2} s",
                fp.duration,
                fp.bpm,
                KEY_NAMES[fp.key as usize],
                if fp.minor { "minor" } else { "major" },
                fp.pulse,
                fp.sections.len(),
                choruses.join(", "),
                secs
            );
            for level in Level::ALL {
                let chart = v2::make_chart_v2(&analysis, &fp, level);
                std::fs::write(
                    dir.join(format!("{stem}_v2_{}.chart", level.name())),
                    chart.to_text(),
                )
                .unwrap();
                let c = |f: fn(&CatchNote) -> bool| chart.catch.iter().filter(|n| f(n)).count();
                let s = |f: fn(&SlashNote) -> bool| chart.slash.iter().filter(|n| f(n)).count();
                println!(
                    "  {:6} catch: {} tap {} double {} hold {} swipe {} wheel {} burst | slash: {} arrow {} circle {} lean {} tunnel {} dodge",
                    level.name(),
                    c(|n| matches!(n, CatchNote::Tap { .. })),
                    c(|n| matches!(n, CatchNote::Double { .. })),
                    c(|n| matches!(n, CatchNote::Hold { .. })),
                    c(|n| matches!(n, CatchNote::Swipe { .. })),
                    c(|n| matches!(n, CatchNote::Wheel { .. })),
                    c(|n| matches!(n, CatchNote::Burst { .. })),
                    s(|n| matches!(n, SlashNote::Arrow { .. })),
                    s(|n| matches!(n, SlashNote::Circle { .. })),
                    s(|n| matches!(n, SlashNote::Lean { .. })),
                    s(|n| matches!(n, SlashNote::Tunnel { .. })),
                    s(|n| matches!(n, SlashNote::Dodge { .. })),
                );
            }
            if summary {
                for x in &fp.sections {
                    println!(
                        "    section {:6.1}-{:6.1} s  energy {:.2}  label {}{}",
                        x.start,
                        x.end,
                        x.energy,
                        x.label,
                        if x.chorus { "  CHORUS" } else { "" }
                    );
                }
            }
            continue;
        }
        print!(
            "{stem}: {:.0} s, {:.1} BPM, {} beats, analysed in {:.2} s;",
            analysis.duration,
            analysis.bpm,
            analysis.beats.len(),
            t0.elapsed().as_secs_f32()
        );
        for d in Difficulty::ALL {
            let chart = make_chart(&analysis, d);
            std::fs::write(
                dir.join(format!("{stem}_{}.chart", d.name())),
                chart.to_text(),
            )
            .unwrap();
            let both = chart.notes.iter().filter(|n| n.hand == Hand::Both).count();
            let holds = chart.notes.iter().filter(|n| n.hold > 0.0).count();
            print!(
                " {} {} stars ({both} both, {holds} holds)",
                d.name(),
                chart.notes.len()
            );
        }
        println!();
        if summary {
            // Beat-to-beat spacing, to eyeball tracking stability.
            let gaps: Vec<f32> = analysis.beats.windows(2).map(|w| w[1] - w[0]).collect();
            let (min, max) = gaps
                .iter()
                .fold((f32::MAX, 0.0f32), |(lo, hi), &g| (lo.min(g), hi.max(g)));
            println!("  beat spacing {min:.3}-{max:.3} s");
        }
    }
}
