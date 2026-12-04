//! Builds a game module and packs it as a DadTainment game package.
//!
//! A package (`<id>.dadgame`) is a zip: manifest.json, game.wasm and the
//! game's assets (any files under its assets/ folder, stored by name).
//!
//! usage: dadgame-pack <module dir> <out dir>
//!          e.g. dadgame-pack game-modules/popcorn bundled/games
//!        dadgame-pack --list <package.dadgame>
//! The module dir holds Cargo.toml, manifest.json and optionally assets/.

mod json;
mod zip;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// Already-compressed media are stored as they are.
const STORED_SUFFIXES: [&str; 4] = ["ogg", "mp3", "png", "jpg"];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        [flag, package] if flag == "--list" => list(Path::new(package)),
        [module, out] if !module.starts_with('-') => pack(Path::new(module), Path::new(out)),
        _ => Err("usage: dadgame-pack <module dir> <out dir>\n       dadgame-pack --list <package.dadgame>".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dadgame-pack: {e}");
            ExitCode::FAILURE
        }
    }
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn cargo(module: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let manifest = module.join("Cargo.toml");
    let out = Command::new(cargo)
        .args(args)
        .arg("--manifest-path")
        .arg(&manifest)
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "cargo {} failed for {}",
            args[0],
            manifest.display()
        ));
    }
    Ok(out.stdout)
}

fn pack(module: &Path, out: &Path) -> Result<(), String> {
    let module = std::path::absolute(module).map_err(|e| e.to_string())?;
    let out = std::path::absolute(out).map_err(|e| e.to_string())?;
    let text = String::from_utf8(read(&module.join("manifest.json"))?)
        .map_err(|e| format!("manifest.json: {e}"))?;
    let manifest = json::parse(&text).map_err(|e| format!("manifest.json: {e}"))?;
    let id = manifest
        .get("id")
        .and_then(json::Value::as_str)
        .ok_or("manifest.json: no \"id\"")?;
    let dir_name = module.file_name().unwrap_or_default().to_string_lossy();
    let crate_name = manifest
        .get("crate")
        .and_then(json::Value::as_str)
        .unwrap_or(&dir_name)
        .replace('-', "_");

    let build = cargo(
        &module,
        &["build", "--release", "--target", "wasm32-unknown-unknown"],
    )?;
    std::io::Write::write_all(&mut std::io::stdout(), &build).ok();
    let wasm_rel = format!("wasm32-unknown-unknown/release/{crate_name}.wasm");
    let mut wasm = module.join("target").join(&wasm_rel);
    if !wasm.exists() {
        // Inside a workspace, the target dir is the workspace's.
        let meta = cargo(&module, &["metadata", "--format-version", "1", "--no-deps"])?;
        let meta = json::parse(&String::from_utf8_lossy(&meta))
            .map_err(|e| format!("cargo metadata: {e}"))?;
        let target = meta
            .get("target_directory")
            .and_then(json::Value::as_str)
            .ok_or("cargo metadata: no target_directory")?;
        wasm = PathBuf::from(target).join(&wasm_rel);
    }
    let wasm_bytes = read(&wasm)?;

    let mut z = zip::ZipWriter::default();
    z.add(
        "manifest.json",
        json::to_string_indent1(&manifest).as_bytes(),
        zip::DEFLATED,
        zip::WRITTEN_ATTR,
    )?;
    z.add("game.wasm", &wasm_bytes, zip::DEFLATED, zip::FILE_ATTR)?;
    let assets = module.join("assets");
    if assets.is_dir() {
        for rel in asset_files(&assets)? {
            let path = assets.join(&rel);
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            let method = if STORED_SUFFIXES.contains(&ext) {
                zip::STORED
            } else {
                zip::DEFLATED
            };
            z.add(&rel, &read(&path)?, method, zip::FILE_ATTR)?;
        }
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let target = out.join(format!("{id}.dadgame"));
    let bytes = z.finish();
    std::fs::write(&target, &bytes).map_err(|e| format!("{}: {e}", target.display()))?;
    println!(
        "{}: {} KB (game.wasm {} KB)",
        target.display(),
        bytes.len() / 1024,
        wasm_bytes.len() / 1024
    );
    Ok(())
}

/// Every file under `dir` as a `/`-separated relative path, sorted by
/// path components compared case-insensitively (the packer's order).
fn asset_files(dir: &Path) -> Result<Vec<String>, String> {
    let mut found = Vec::new();
    let mut stack = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        let entries = std::fs::read_dir(dir.join(&rel))
            .map_err(|e| format!("{}: {e}", dir.join(&rel).display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|n| format!("non-UTF-8 file name {n:?}"))?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            let path = entry.path();
            if kind.is_dir() || (kind.is_symlink() && path.is_dir()) {
                stack.push(rel.join(&name));
            } else if path.is_file() {
                let parts: Vec<String> = rel
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .chain([name])
                    .collect();
                found.push(parts);
            }
        }
    }
    found.sort_by_cached_key(|parts| parts.iter().map(|p| p.to_lowercase()).collect::<Vec<_>>());
    Ok(found.into_iter().map(|parts| parts.join("/")).collect())
}

fn list(package: &Path) -> Result<(), String> {
    for e in zip::read(&read(package)?)? {
        let how = if e.method == zip::DEFLATED {
            "deflate"
        } else {
            "stored"
        };
        println!(
            "{:>9} {:>9} {how:7} crc {:08x} made {:04x} need {:04x} flags {:04x} attr {:08x} time {:04x} {:04x}  {}",
            e.size, e.csize, e.crc, e.made_by, e.needed, e.flags, e.attr, e.date, e.time, e.name
        );
        if zip::crc32(&e.data) != e.crc {
            return Err(format!("{}: CRC mismatch", e.name));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assets_sort_by_components_ignoring_case() {
        let dir = std::env::temp_dir().join(format!("dadgame-pack-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for f in ["a-b.txt", "a/z.txt", "B.png", "a/Y/x.ogg", "c.wav"] {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, f).unwrap();
        }
        let files = asset_files(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(files, ["a/Y/x.ogg", "a/z.txt", "a-b.txt", "B.png", "c.wav"]);
    }
}
