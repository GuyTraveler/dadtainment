//! The Android platform in Rust: the app has no Java (docs/PLATFORM.md
//! "Rust only"). The host (host.rs) runs the NativeActivity's side of
//! things; the rest are its services. Their logic is plain Rust, tested on
//! the desktop; the NDK and JNI parts are Android-only.

pub mod bench;
#[cfg(target_os = "android")]
pub mod crash_log;
pub mod device;
pub mod displays;
// Full screen in Samsung DeX (the FULL SCREEN chip: src/fullscreen.rs).
pub mod dex_window;
pub mod dsp_pace;
#[cfg(target_os = "android")]
pub mod host;
pub mod media;
pub mod music_library;
pub mod orientation;
pub mod render_scale;
pub mod thermal_guard;
