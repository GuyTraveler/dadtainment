//! Scales the two 1024 px logo renders from `make_icons.sh` into the
//! launcher icons:
//!
//!   icon-pack <render dir> <android res dir> <ico path>
//!
//! `<render dir>` holds `foreground.svg.png` (the adaptive icon's layer) and
//! `legacy.svg.png` (the square icon). Writes, for every density,
//! `mipmap-<density>/ic_launcher_foreground.png` (108 dp) and
//! `mipmap-<density>/ic_launcher.png` (48 dp), then the Windows icon with a
//! PNG entry at each size Windows asks for (16 to 256 px).
//!
//! Scaling is Lanczos-3 on premultiplied alpha, so the transparent edge
//! pixels don't bleed colour into the logo's outline, in two passes rounded
//! to 8-bit levels (as the icons have always been made: they match the
//! earlier renders to within a level or two).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use image::codecs::ico::{IcoEncoder, IcoFrame};
use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::imageops::{self, FilterType};
use image::{ExtendedColorType, ImageEncoder, Rgba, Rgba32FImage, RgbaImage};

/// Android densities and their scale from mdpi.
const DENSITIES: [(&str, f64); 5] = [
    ("mdpi", 1.0),
    ("hdpi", 1.5),
    ("xhdpi", 2.0),
    ("xxhdpi", 3.0),
    ("xxxhdpi", 4.0),
];

/// The Windows icon's sizes.
const ICO_SIZES: [u32; 7] = [16, 24, 32, 48, 64, 128, 256];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [renders, res, ico] = args.as_slice() else {
        eprintln!("usage: icon-pack <render dir> <android res dir> <ico path>");
        return ExitCode::from(2);
    };
    match run(Path::new(renders), Path::new(res), Path::new(ico)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("icon-pack: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(renders: &Path, res: &Path, ico: &Path) -> Result<(), String> {
    let foreground = premultiplied(&load(&renders.join("foreground.svg.png"))?);
    let legacy = premultiplied(&load(&renders.join("legacy.svg.png"))?);

    for (name, k) in DENSITIES {
        let fg = (108.0 * k + 0.5) as u32;
        let sq = (48.0 * k + 0.5) as u32;
        let dir = res.join(format!("mipmap-{name}"));
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        write_png(
            &dir.join("ic_launcher_foreground.png"),
            &scale(&foreground, fg),
        )?;
        write_png(&dir.join("ic_launcher.png"), &scale(&legacy, sq))?;
        println!("{name}: foreground {fg}px, legacy {sq}px");
    }

    let mut frames = Vec::new();
    for size in ICO_SIZES {
        let png = png_bytes(&scale(&legacy, size))?;
        frames.push(
            IcoFrame::with_encoded(png, size, size, ExtendedColorType::Rgba8)
                .map_err(|e| format!("ico frame {size}: {e}"))?,
        );
    }
    let file = fs::File::create(ico).map_err(|e| format!("{}: {e}", ico.display()))?;
    IcoEncoder::new(std::io::BufWriter::new(file))
        .encode_images(&frames)
        .map_err(|e| format!("{}: {e}", ico.display()))?;
    Ok(())
}

fn load(path: &PathBuf) -> Result<RgbaImage, String> {
    Ok(image::open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .to_rgba8())
}

/// The render with its colour multiplied by alpha, kept at 8-bit levels
/// (as 0..1 floats, which is what the resampler works in).
fn premultiplied(img: &RgbaImage) -> Rgba32FImage {
    Rgba32FImage::from_fn(img.width(), img.height(), |x, y| {
        let [r, g, b, a] = img.get_pixel(x, y).0.map(u32::from);
        let mul = |c: u32| ((c * a + 127) / 255) as f32 / 255.0;
        Rgba([mul(r), mul(g), mul(b), a as f32 / 255.0])
    })
}

/// Rounds every channel to the nearest 8-bit level.
fn quantized(mut img: Rgba32FImage) -> Rgba32FImage {
    for v in img.iter_mut() {
        *v = (v.clamp(0.0, 1.0) * 255.0).round() / 255.0;
    }
    img
}

/// Scales a premultiplied render to `size` x `size` and back to straight
/// 8-bit RGBA: across, then down, rounding to 8-bit levels after each pass.
fn scale(src: &Rgba32FImage, size: u32) -> RgbaImage {
    let across = quantized(imageops::resize(
        src,
        size,
        src.height(),
        FilterType::Lanczos3,
    ));
    let small = quantized(imageops::resize(&across, size, size, FilterType::Lanczos3));
    RgbaImage::from_fn(size, size, |x, y| {
        let [r, g, b, a] = small.get_pixel(x, y).0.map(|v| (v * 255.0).round() as u32);
        let straight = |c: u32| match a {
            0 | 255 => c as u8,
            _ => (c * 255 / a).min(255) as u8,
        };
        Rgba([straight(r), straight(g), straight(b), a as u8])
    })
}

fn png_bytes(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Best, PngFilter::Adaptive)
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("png: {e}"))?;
    Ok(out)
}

fn write_png(path: &Path, img: &RgbaImage) -> Result<(), String> {
    fs::write(path, png_bytes(img)?).map_err(|e| format!("{}: {e}", path.display()))
}
