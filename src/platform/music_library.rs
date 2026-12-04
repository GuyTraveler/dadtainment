//! The players' own music for Francci, without Java.
//!
//! The system file picker answers through an activity result, which a
//! NativeActivity cannot receive. Instead the game lists the music already
//! on the phone (Android's MediaStore, the library music apps show; asking
//! once for "music and audio" access) and the players pick a song in game
//! (music_picker.rs), hands-free like every other button. The pick is
//! decoded by Android's codecs (media.rs) into a mono 16-bit WAV in the
//! app's files, at most 10 minutes; the last import comes back at every
//! start. Files pushed with adb also work (`--es importmusic PATH`).

use std::path::{Path, PathBuf};

/// A song in the phone's music library.
#[derive(Clone, Debug, PartialEq)]
pub struct Song {
    pub id: i64,
    pub title: String,
    pub artist: String,
    pub seconds: u32,
}

const WAV: &str = "user_music.wav";
const TITLE: &str = "user_music.txt";
const MAX_SECONDS: u32 = 600;

/// A file name as a song title ("My_Song.mp3" -> "My Song").
pub fn title_from_file(name: &str) -> String {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let t = stem.replace('_', " ").trim().to_string();
    if t.is_empty() { "My music".into() } else { t }
}

fn files() -> Option<PathBuf> {
    #[cfg(target_os = "android")]
    {
        super::host::internal_dir()
    }
    #[cfg(not(target_os = "android"))]
    {
        None
    }
}

/// Hands the last import (if any) to the game.
pub fn restore() {
    let Some(dir) = files() else {
        return;
    };
    let (wav, title) = (dir.join(WAV), dir.join(TITLE));
    if wav.is_file() {
        if let Ok(name) = std::fs::read_to_string(&title) {
            crate::music::import(wav.to_string_lossy().into_owned(), name);
        }
    }
}

/// Decodes an open file (`fd`, `len` bytes) and hands it to the game as `title`.
#[cfg(target_os = "android")]
fn decode_and_import(fd: i32, len: i64, title: &str) -> Result<(), String> {
    let dir = files().ok_or("no files directory")?;
    let part = dir.join(format!("{WAV}.part"));
    let t0 = std::time::Instant::now();
    let seconds = super::media::decode_to_wav(fd, len, &part, MAX_SECONDS).inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    })?;
    let wav = dir.join(WAV);
    std::fs::rename(&part, &wav).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(TITLE), title).map_err(|e| e.to_string())?;
    bevy::log::info!(
        "MusicImport: {title}: {seconds} s decoded in {:.1} s",
        t0.elapsed().as_secs_f32()
    );
    crate::music::import(wav.to_string_lossy().into_owned(), title.to_string());
    Ok(())
}

/// Imports a file on the phone (tests: `--es importmusic PATH`).
pub fn import_file(path: &Path) {
    #[cfg(target_os = "android")]
    {
        use std::os::fd::AsRawFd;
        let title = title_from_file(
            &path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        );
        let result = std::fs::File::open(path)
            .map_err(|e| e.to_string())
            .and_then(|f| {
                decode_and_import(
                    f.as_raw_fd(),
                    f.metadata().map(|m| m.len() as i64).unwrap_or(0),
                    &title,
                )
            });
        if let Err(e) = result {
            bevy::log::warn!("MusicImport: {}: {e}", path.display());
            crate::music::import(String::new(), title);
        }
    }
    #[cfg(not(target_os = "android"))]
    let _ = path;
}

#[cfg(target_os = "android")]
mod android {
    use jni::objects::{JObject, JValue};

    use super::super::host;
    use super::Song;

    /// The permission to read the music library (Android 13+, else storage).
    fn permission() -> &'static str {
        if super::super::device::property(c"ro.build.version.sdk")
            .parse::<u32>()
            .unwrap_or(0)
            >= 33
        {
            "android.permission.READ_MEDIA_AUDIO"
        } else {
            "android.permission.READ_EXTERNAL_STORAGE"
        }
    }

    fn audio_uri<'a>(env: &mut jni::JNIEnv<'a>) -> jni::errors::Result<JObject<'a>> {
        env.get_static_field(
            "android/provider/MediaStore$Audio$Media",
            "EXTERNAL_CONTENT_URI",
            "Landroid/net/Uri;",
        )?
        .l()
    }

    /// The phone's music, newest first (asks for access once).
    pub fn list_songs() -> Result<Vec<Song>, String> {
        if !host::ensure_permissions(&[permission()], std::time::Duration::from_secs(120)) {
            return Err("no access to the music on this phone".into());
        }
        host::with_activity(|env, activity| {
            let resolver = env.call_method(activity, "getContentResolver", "()Landroid/content/ContentResolver;", &[])?.l()?;
            let uri = audio_uri(env)?;
            let columns = env.new_object_array(4, "java/lang/String", JObject::null())?;
            for (i, c) in ["_id", "title", "artist", "duration"].iter().enumerate() {
                let s = env.new_string(c)?;
                env.set_object_array_element(&columns, i as i32, s)?;
            }
            // Songs, not ringtones or voice notes: music, at least 30 s.
            let selection = env.new_string("is_music != 0 AND duration >= 30000")?;
            let order = env.new_string("date_added DESC")?;
            let cursor = env
                .call_method(
                    &resolver,
                    "query",
                    "(Landroid/net/Uri;[Ljava/lang/String;Ljava/lang/String;[Ljava/lang/String;Ljava/lang/String;)Landroid/database/Cursor;",
                    &[JValue::Object(&uri), JValue::Object(&columns), JValue::Object(&selection), JValue::Object(&JObject::null()), JValue::Object(&order)],
                )?
                .l()?;
            let mut songs = Vec::new();
            if cursor.is_null() {
                return Ok(songs);
            }
            while env.call_method(&cursor, "moveToNext", "()Z", &[])?.z()? && songs.len() < 50 {
                let id = env.call_method(&cursor, "getLong", "(I)J", &[JValue::Int(0)])?.j()?;
                let text = |env: &mut jni::JNIEnv, column: i32| -> jni::errors::Result<String> {
                    let s = env.call_method(&cursor, "getString", "(I)Ljava/lang/String;", &[JValue::Int(column)])?.l()?;
                    Ok(if s.is_null() { String::new() } else { env.get_string(&jni::objects::JString::from(s))?.into() })
                };
                let title = text(env, 1)?;
                let artist = text(env, 2)?;
                let ms = env.call_method(&cursor, "getLong", "(I)J", &[JValue::Int(3)])?.j()?;
                songs.push(Song { id, title, artist: if artist == "<unknown>" { String::new() } else { artist }, seconds: (ms / 1000) as u32 });
            }
            env.call_method(&cursor, "close", "()V", &[])?;
            Ok(songs)
        })
        .ok_or_else(|| "the music library could not be read".to_string())
    }

    /// Decodes a song from the library and hands it to the game.
    pub fn import_song(song: &Song) -> Result<(), String> {
        let opened = host::with_activity(|env, activity| {
            let resolver = env
                .call_method(
                    activity,
                    "getContentResolver",
                    "()Landroid/content/ContentResolver;",
                    &[],
                )?
                .l()?;
            let base = audio_uri(env)?;
            let uri = env
                .call_static_method(
                    "android/content/ContentUris",
                    "withAppendedId",
                    "(Landroid/net/Uri;J)Landroid/net/Uri;",
                    &[JValue::Object(&base), JValue::Long(song.id)],
                )?
                .l()?;
            let mode = env.new_string("r")?;
            let pfd = env
                .call_method(
                    &resolver,
                    "openFileDescriptor",
                    "(Landroid/net/Uri;Ljava/lang/String;)Landroid/os/ParcelFileDescriptor;",
                    &[JValue::Object(&uri), JValue::Object(&mode)],
                )?
                .l()?;
            if pfd.is_null() {
                return Ok(None);
            }
            // Our own descriptor (the ParcelFileDescriptor closes its one).
            let fd = env.call_method(&pfd, "detachFd", "()I", &[])?.i()?;
            Ok(Some(fd))
        })
        .flatten()
        .ok_or("the song could not be opened")?;
        // SAFETY: a descriptor detached for us, closed when the file drops.
        let file = unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(opened) };
        let len = file.metadata().map(|m| m.len() as i64).unwrap_or(0);
        use std::os::fd::AsRawFd;
        super::decode_and_import(
            file.as_raw_fd(),
            len,
            if song.title.is_empty() {
                "My music"
            } else {
                &song.title
            },
        )
    }
}

#[cfg(target_os = "android")]
pub use android::{import_song, list_songs};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_from_file_names() {
        assert_eq!(
            title_from_file("My_Favourite-Song.ogg"),
            "My Favourite-Song"
        );
        assert_eq!(title_from_file("track"), "track");
        assert_eq!(title_from_file(".mp3"), "My music");
    }
}
