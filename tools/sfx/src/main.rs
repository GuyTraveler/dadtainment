//! Synthesizes the engine's generated audio into assets/ (16-bit mono WAV,
//! 44.1 kHz; see src/sfx.rs):
//!
//!   sfx sounds [out dir]   Popcorn Party's effects and music loop
//!   sfx home [out dir]     the home screen's theme (home.wav)
//!
//! The out dir defaults to the repository's assets/.

mod dsp;
mod home;
mod rng;
mod sounds;
mod ziggurat;

use std::path::PathBuf;

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let default = || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets");
    let out = args.get(1).map(PathBuf::from).unwrap_or_else(default);
    let result = match args.first().map(String::as_str) {
        Some("sounds") if args.len() <= 2 => sounds::make(&out),
        Some("home") if args.len() <= 2 => home::make(&out),
        _ => Err("usage: sfx sounds|home [out dir]".into()),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sfx: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
