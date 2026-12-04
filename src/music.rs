//! The players' own music, a core service for game modules: one imported
//! piece. It arrives as a file (Ogg Vorbis or WAV) from the Android picker
//! (MusicImport.java decodes any audio format to a WAV in the app's files
//! and passes its path; the last import comes back at every start), a file
//! dropped on the desktop window, or `DAD_MUSIC=<file>`. The chart engine
//! (crates/dadtainment-chart) analyses it on a background thread
//! (deterministic: the same file always gives the same charts) and modules
//! read the results as package files: "user:music" (the audio),
//! "user:chart:<easy|normal|hard>" (v1), "user:v2:<normal|hard|expert>"
//! and "user:fingerprint" (src/modules/mod.rs).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use bevy::audio::AudioSource;
use bevy::prelude::*;
use bevy::tasks::{AsyncComputeTaskPool, Task, block_on, poll_once};
use dadtainment_chart::{Chart, Difficulty, analyze, decode_audio, make_chart, v2};

/// Longest piece imported (s): longer ones are cut (a round, not a concert).
const MAX_SECS: f32 = 600.0;

/// Files waiting to be imported: (path, title).
static INBOX: Mutex<Option<(String, String)>> = Mutex::new(None);
/// A game asks for the phone's music picker (music_picker.rs).
pub static PICK_REQUESTED: AtomicBool = AtomicBool::new(false);

/// Queues a file for import (from the phone's music library, a dropped
/// file or the environment).
pub fn import(path: impl Into<String>, title: impl Into<String>) {
    if let Ok(mut inbox) = INBOX.lock() {
        *inbox = Some((path.into(), title.into()));
    }
}

/// Asks for a music file: the phone's music picker; on the desktop, a hint.
pub fn request_pick(music: &mut UserMusic) {
    if cfg!(target_os = "android") {
        PICK_REQUESTED.store(true, Ordering::Relaxed);
    } else {
        music.status = Some("Drop a music file (.ogg or .wav) on the window".into());
    }
}

pub struct UserTrack {
    pub title: String,
    pub audio: Handle<AudioSource>,
    /// The music's charts and fingerprint as files for game modules, by
    /// name: "user:chart:<v1 difficulty>", "user:v2:<level>" and
    /// "user:fingerprint".
    pub module_files: std::sync::Arc<Vec<(String, String)>>,
}

#[derive(Resource, Default)]
pub struct UserMusic {
    pub track: Option<UserTrack>,
    /// What the import is doing, for a game's menu ("Reading ...", errors).
    pub status: Option<String>,
    /// Bumped when `track` or `status` changes (menus refresh).
    pub version: u32,
    task: Option<Task<Result<Imported, String>>>,
}

struct Imported {
    title: String,
    bytes: Vec<u8>,
    /// Duration, BPM and v1 note counts, for the log.
    summary: String,
    module_files: Vec<(String, String)>,
}

pub struct MusicPlugin;

impl Plugin for MusicPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UserMusic>()
            .add_systems(Update, (dropped_files, start_import, finish_import).chain());
        #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
        if let Ok(path) = std::env::var("DAD_MUSIC") {
            import(path.clone(), title_of(&path));
        }
    }
}

/// A file's name without folder or extension.
pub fn title_of(path: &str) -> String {
    let name = std::path::Path::new(path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    name.replace(['_', '-'], " ").trim().to_string()
}

fn dropped_files(mut events: EventReader<FileDragAndDrop>) {
    for e in events.read() {
        if let FileDragAndDrop::DroppedFile { path_buf, .. } = e {
            let path = path_buf.to_string_lossy().into_owned();
            import(path.clone(), title_of(&path));
        }
    }
}

fn start_import(mut music: ResMut<UserMusic>) {
    if music.task.is_some() {
        return;
    }
    let Some((path, title)) = INBOX.lock().ok().and_then(|mut i| i.take()) else {
        return;
    };
    info!("music: importing {path}");
    music.status = Some(format!("Reading {title}..."));
    music.version += 1;
    music.task = Some(AsyncComputeTaskPool::get().spawn(async move {
        // MusicImport.java could not decode it.
        if path.is_empty() {
            return Err(format!("{title}: the phone cannot play it"));
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{title}: {e}"))?;
        let (mut samples, rate) = decode_audio(&bytes).map_err(|e| format!("{title}: {e}"))?;
        samples.truncate((MAX_SECS * rate as f32) as usize);
        let analysis = analyze(&samples, rate);
        if analysis.beats.len() < 8 {
            return Err(format!("{title}: no beat found"));
        }
        let charts: Vec<Chart> = Difficulty::ALL
            .iter()
            .map(|&d| make_chart(&analysis, d))
            .collect();
        // FNV-1a of the file: tells two decodes of the same music apart
        // (the Rust and Java decoders must give the same WAV).
        let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
        });
        let summary = format!(
            "{:.0} s, {:.0} BPM, {} / {} / {} stars, {} bytes, hash {hash:016x}",
            charts[0].duration,
            charts[0].bpm,
            charts[0].notes.len(),
            charts[1].notes.len(),
            charts[2].notes.len(),
            bytes.len()
        );
        let fp = v2::fingerprint(&analysis);
        let mut module_files: Vec<(String, String)> = Difficulty::ALL
            .iter()
            .zip(&charts)
            .map(|(d, c)| (format!("user:chart:{}", d.name()), c.to_text()))
            .collect();
        module_files.extend(v2::Level::ALL.iter().map(|&l| {
            (
                format!("user:v2:{}", l.name()),
                v2::make_chart_v2(&analysis, &fp, l).to_text(),
            )
        }));
        module_files.push(("user:fingerprint".into(), fp.to_text()));
        Ok(Imported {
            title,
            bytes,
            summary,
            module_files,
        })
    }));
}

fn finish_import(mut music: ResMut<UserMusic>, mut audio: ResMut<Assets<AudioSource>>) {
    let Some(done) = music.task.as_mut().and_then(|t| block_on(poll_once(t))) else {
        return;
    };
    music.task = None;
    music.version += 1;
    match done {
        Ok(imported) => {
            info!("music: imported {} ({})", imported.title, imported.summary);
            music.track = Some(UserTrack {
                title: imported.title,
                audio: audio.add(AudioSource {
                    bytes: imported.bytes.into(),
                }),
                module_files: std::sync::Arc::new(imported.module_files),
            });
            music.status = None;
        }
        Err(e) => {
            warn!("music: import failed: {e}");
            music.status = Some(format!("Could not use {e}"));
        }
    }
}
