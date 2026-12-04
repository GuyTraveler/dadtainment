//! The finishes (protocol AV3F_*, the flags' high four bits): how a
//! game draws the avatar to match its art. avatar_rim.wgsl does the
//! shading (params.w); low-poly and blocky are also baked (kit::Tess).

pub const REALISTIC: u8 = 0;
pub const COMIC: u8 = 1;
pub const LOWPOLY: u8 = 2;
pub const STARLIGHT: u8 = 3;
pub const NEON: u8 = 4;
pub const BLOCKY: u8 = 5;

/// The part of a finish that changes the bake (the others are shading).
pub fn baked(finish: u8) -> u8 {
    if matches!(finish, LOWPOLY | BLOCKY) {
        finish
    } else {
        REALISTIC
    }
}

/// A finish's material: rim power, rim strength (times the game's), core
/// alpha, outline width and whether the outline is black ink.
pub fn shading(finish: u8, alpha: f32, outline: f32) -> (f32, f32, f32, f32, bool) {
    match finish {
        COMIC => (4.0, 0.0, 1.0, 0.014, true),
        LOWPOLY => (4.0, 0.25, 1.0, 0.0, false),
        STARLIGHT => (2.0, 1.0, alpha.min(0.45), outline.min(0.006), false),
        NEON => (2.2, 1.2, 1.0, outline, false),
        BLOCKY => (4.0, 0.3, 1.0, 0.006, true),
        _ => (4.0, 0.4, 1.0, outline.min(0.008), false),
    }
}
