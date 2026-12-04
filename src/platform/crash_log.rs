//! Panics recorded to a file in the app's files (`crashes.log`, next to
//! games/ and recordings/), so a crash during play explains itself later
//! without a PC attached: the log's ring buffer had rolled over by the time
//! a crash during a Popcorn round (Pixel 9a, docked) could be looked
//! at, and the tombstone keeps only addresses.
//!
//! Each entry: when, which thread, the panic message and source line, and
//! a backtrace. The previous hook (Bevy's, the default) still runs.

use std::io::Write;

/// Keeps the file small: older entries are dropped past this size.
const MAX_BYTES: u64 = 256 * 1024;

pub fn install() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_default();
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "(non-text panic)".into());
        let when = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let entry = format!(
            "=== panic at unix {when} on thread '{}': {message}\n    at {location}\n{}\n",
            thread.name().unwrap_or("?"),
            std::backtrace::Backtrace::force_capture()
        );
        bevy::log::error!(
            "PANIC on '{}': {message} at {location}",
            thread.name().unwrap_or("?")
        );
        if let Some(dir) = crate::pose::android::files_dir() {
            let path = dir.join("crashes.log");
            if std::fs::metadata(&path).is_ok_and(|m| m.len() > MAX_BYTES) {
                let _ = std::fs::rename(&path, dir.join("crashes.old.log"));
            }
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                let _ = f.write_all(entry.as_bytes());
            }
        }
        previous(info);
    }));
}
