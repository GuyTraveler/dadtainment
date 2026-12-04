//! Android paths the game needs (set by the host, platform/host.rs).

/// The app's external files directory (installed game packages live in
/// its games/, recordings and results beside them).
static FILES_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

pub fn files_dir() -> Option<std::path::PathBuf> {
    FILES_DIR.get().cloned()
}

pub fn set_files_dir(path: std::path::PathBuf) {
    let _ = FILES_DIR.set(path);
}
