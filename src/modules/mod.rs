//! Game modules: games as WebAssembly packages (`.dadgame`, see
//! crates/dadtainment-sdk) run by the core. The core keeps everything heavy or
//! latency-critical (camera, pose tracking, rendering, audio, the TV); a
//! module only runs its rules, once a frame, inside wasmtime (Cranelift
//! compiles it to native code once; measured on the S21 FE at native speed
//! for a busy game frame, ~7 us).
//!
//! Each frame: the players, gestures, buttons and music positions go into
//! the module's memory as one input block, `dp_update` runs, and the
//! command buffer it returns is applied to a retained Bevy scene (meshes
//! uploaded once, nodes spawned once, then moved). docs/PLATFORM.md.

pub mod package;

use std::collections::HashMap;
use std::sync::Arc;

use bevy::audio::{AudioSink, PlaybackMode, Volume};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use dadtainment_sdk::protocol::{self, Input, Reader, Writer, op};

use crate::art::{ArtMaterial, OpaqueArt};
use crate::avatar::{AvatarDim, AvatarFade};
use crate::avatar3d::{AvatarRequest, AvatarType, AvatarView};
use crate::gesture::{ButtonPressed, GestureEvent, GestureKind, HoverButton};
use crate::launcher::{AUTOPLAY, Mode};
use crate::music::{UserMusic, request_pick};
use crate::pose::sim::{BotReach, BotTarget};
use crate::pose::{LANDMARK_COUNT, Players, PoseSourceKind, PoseStats, PoseSystems};
use crate::sfx::{Loops, Sounds};
use crate::theme::{GameFont, set_label, spawn_label};
use package::Package;

/// Installed and bundled packages, in launcher order.
#[derive(Resource, Default)]
pub struct Library {
    pub packages: Vec<Arc<Package>>,
    /// What the last scan found (name, size, modified), to skip rescans.
    seen: Vec<(String, u64, Option<std::time::SystemTime>)>,
}

/// Start options for modules ("key=value ..."): `DAD_GAME_ARGS` on the
/// desktop, `--es gameargs` on the phone.
pub static GAME_ARGS: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// The Play Card's session memory (op::MEMO_SET): per game id, kept in
/// memory only until the app closes, never written to the phone
/// (2026-11-27: a fresh start opens on each game's defaults).
static MEMO: std::sync::Mutex<Vec<(String, Vec<(String, String)>)>> =
    std::sync::Mutex::new(Vec::new());

fn memo_for(game: &str) -> Vec<(String, String)> {
    MEMO.lock()
        .ok()
        .and_then(|m| m.iter().find(|(g, _)| g == game).map(|(_, v)| v.clone()))
        .unwrap_or_default()
}

fn memo_set(game: &str, key: &str, value: &str) {
    if !protocol::save_key_ok(key) || value.len() > protocol::MEMO_VALUE_MAX {
        warn!("game {game}: memo {key:?} refused");
        return;
    }
    let Ok(mut m) = MEMO.lock() else { return };
    let i = match m.iter().position(|(g, _)| g == game) {
        Some(i) => i,
        None => {
            m.push((game.to_string(), Vec::new()));
            m.len() - 1
        }
    };
    let values = &mut m[i].1;
    values.retain(|(k, _)| k != key);
    if !value.is_empty() {
        if values.len() >= protocol::MEMO_KEYS_MAX {
            warn!("game {game}: memo full, {key:?} refused");
            return;
        }
        values.push((key.to_string(), value.to_string()));
    }
}

/// The package the running `Mode::Module` game comes from.
#[derive(Resource, Default)]
pub struct ActiveModule(pub Option<Arc<Package>>);

#[derive(Resource)]
struct WasmEngine(wasmtime::Engine);

struct HostState {
    package: Arc<Package>,
    /// The players' own music's charts and fingerprint ("user:...", library.rs).
    user_files: Arc<Vec<(String, String)>>,
}

/// A running module and its scene.
#[derive(Resource)]
struct Session {
    store: wasmtime::Store<HostState>,
    memory: wasmtime::Memory,
    input_buffer: wasmtime::TypedFunc<u32, u32>,
    update: wasmtime::TypedFunc<(), u32>,
    commands: wasmtime::TypedFunc<(), u32>,
    root: Entity,
    nodes: HashMap<u32, Entity>,
    buttons: HashMap<Entity, u32>,
    /// Buttons switched off (BUTTON_ENABLED), to restore.
    disabled: HashMap<Entity, HoverButton>,
    meshes: HashMap<u32, (Handle<Mesh>, bool)>,
    /// Pictures (KIND_IMAGE), decoded once per asset.
    images: HashMap<String, Option<Handle<Image>>>,
    audio: HashMap<String, Handle<AudioSource>>,
    music: HashMap<u32, (Entity, f32, bool)>,
    started: bool,
    failed: bool,
    writer: Writer,
    /// Paused under the leave panel (leave.rs): the hum level to restore.
    paused: Option<f32>,
    /// Time spent paused, kept off the game's clock.
    paused_total: f32,
    /// Under the end-of-game choice (leave.rs, op::END_CHOICE): the game's
    /// buttons hidden, with the visibility each had (or was given since).
    choice_hidden: HashMap<Entity, Visibility>,
    /// The ready check the game has on (op::READY_CHECK), held back while
    /// the end choice is up (KEEP PLAYING passes it).
    ready_wanted: bool,
    /// The end choice was up last frame.
    choice_was: bool,
}

/// Marks everything a module spawned.
#[derive(Component)]
pub(crate) struct ModuleNode;

/// The module's frame (its commands applied); the 3D tier runs after it.
#[derive(SystemSet, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ModuleFrame;

pub struct ModulesPlugin;

impl Plugin for ModulesPlugin {
    fn build(&self, app: &mut App) {
        let mut config = wasmtime::Config::new();
        config.cranelift_opt_level(wasmtime::OptLevel::Speed);
        let engine = wasmtime::Engine::new(&config).expect("wasmtime engine");
        app.insert_resource(WasmEngine(engine))
            .init_resource::<Library>()
            .init_resource::<ActiveModule>()
            .add_systems(OnEnter(Mode::Module), start_session)
            .add_systems(OnExit(Mode::Module), end_session)
            .add_systems(
                Update,
                run_frame
                    .in_set(ModuleFrame)
                    .after(PoseSystems)
                    .run_if(in_state(Mode::Module)),
            );
    }
}

/// Bundled packages (embedded in the app) and installed ones (a folder:
/// the app's files on Android, `DAD_GAMES` or ./games on the desktop).
/// The launcher calls this each time it opens, so a newly installed game
/// shows up; unchanged files are not read again.
pub fn rescan(library: &mut Library) {
    let mut found: Vec<(String, u64, Option<std::time::SystemTime>)> = bundled::list()
        .into_iter()
        .map(|(n, len)| (format!("bundled:{n}"), len, None))
        .collect();
    if let Some(dir) = installed_dir() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "dadgame") {
                    let meta = e.metadata().ok();
                    found.push((
                        p.display().to_string(),
                        meta.as_ref().map_or(0, |m| m.len()),
                        meta.and_then(|m| m.modified().ok()),
                    ));
                }
            }
        }
    }
    // Bundled ones first, so an installed copy (loaded after) replaces its
    // bundled game: sorting by name alone put "/..." and "C:\..." paths
    // before "bundled:", and the bundled copy won.
    found.sort_by(|a, b| {
        (!a.0.starts_with("bundled:"), &a.0).cmp(&(!b.0.starts_with("bundled:"), &b.0))
    });
    if found == library.seen {
        return;
    }
    library.seen = found.clone();
    library.packages.clear();
    for (name, _, _) in found {
        let Some(bytes) = read_source(&name) else {
            continue;
        };
        // The listing only (manifest and card): the rest is read when the
        // game opens (full_package), so the launcher doesn't hold every
        // game's sounds and music (~80 MB) in memory.
        match Package::listing_from_zip(&bytes).map(|p| Package {
            source: name.clone(),
            ..p
        }) {
            Ok(p) if p.manifest.protocol == protocol::PROTOCOL_VERSION => {
                info!(
                    "game package {} ({} {}) from {name}",
                    p.manifest.id, p.manifest.title, p.manifest.version
                );
                // An installed copy of a game replaces the bundled one.
                library.packages.retain(|q| q.manifest.id != p.manifest.id);
                library.packages.push(Arc::new(p));
            }
            Ok(p) => warn!(
                "{name}: protocol {} (this core speaks {})",
                p.manifest.protocol,
                protocol::PROTOCOL_VERSION
            ),
            Err(e) => warn!("{name}: not a game package: {e}"),
        }
    }
}

/// `DAD_AS_PHONE` (desktop): games are told they run on a phone
/// (FLAG_PHONE: their phone quality tiers and phone-only paths).
fn desktop_as_phone() -> bool {
    #[cfg(not(target_os = "android"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DAD_AS_PHONE").is_ok())
    }
    #[cfg(target_os = "android")]
    false
}

fn read_source(name: &str) -> Option<Vec<u8>> {
    match name.strip_prefix("bundled:") {
        Some(n) => bundled::read(n),
        None => std::fs::read(name).ok(),
    }
}

/// A launcher entry's whole package (its wasm, sounds and pictures), read
/// from where it was listed when the game opens. A package that is already
/// whole is returned as it is.
pub fn full_package(listed: &Arc<Package>) -> Result<Arc<Package>, String> {
    if !listed.partial {
        return Ok(listed.clone());
    }
    let bytes =
        read_source(&listed.source).ok_or_else(|| format!("{}: can't be read", listed.source))?;
    let p = Package::from_zip(&bytes)?;
    if p.manifest.id != listed.manifest.id {
        return Err(format!(
            "{}: now holds {}, not {}",
            listed.source, p.manifest.id, listed.manifest.id
        ));
    }
    Ok(Arc::new(Package {
        source: listed.source.clone(),
        ..p
    }))
}

/// Packages that ship with the app: `bundled/games/*.dadgame` (in the APK's
/// assets on Android, stored uncompressed; read from the repo on the
/// desktop). An installed package with the same id replaces one.
mod bundled {
    #[cfg(target_os = "android")]
    pub fn list() -> Vec<(String, u64)> {
        let Some(app) = bevy::window::ANDROID_APP.get() else {
            return Vec::new();
        };
        let assets = app.asset_manager();
        let Some(dir) = assets.open_dir(c"games") else {
            return Vec::new();
        };
        dir.filter_map(|name| {
            let name = name.into_string().ok()?;
            let len = assets
                .open(&std::ffi::CString::new(format!("games/{name}")).ok()?)?
                .length() as u64;
            name.ends_with(".dadgame").then_some((name, len))
        })
        .collect()
    }

    #[cfg(target_os = "android")]
    pub fn read(name: &str) -> Option<Vec<u8>> {
        use std::io::Read;
        let app = bevy::window::ANDROID_APP.get()?;
        let mut asset = app
            .asset_manager()
            .open(&std::ffi::CString::new(format!("games/{name}")).ok()?)?;
        let mut bytes = Vec::new();
        asset.read_to_end(&mut bytes).ok()?;
        Some(bytes)
    }

    #[cfg(not(target_os = "android"))]
    pub fn list() -> Vec<(String, u64)> {
        let Ok(entries) = std::fs::read_dir("bundled/games") else {
            return Vec::new();
        };
        entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                name.ends_with(".dadgame")
                    .then_some((name, e.metadata().ok()?.len()))
            })
            .collect()
    }

    #[cfg(not(target_os = "android"))]
    pub fn read(name: &str) -> Option<Vec<u8>> {
        std::fs::read(std::path::Path::new("bundled/games").join(name)).ok()
    }
}

fn installed_dir() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "android")]
    {
        crate::pose::android::files_dir().map(|d| d.join("games"))
    }
    #[cfg(not(target_os = "android"))]
    {
        Some(
            std::env::var("DAD_GAMES")
                .map(Into::into)
                .unwrap_or_else(|_| "games".into()),
        )
    }
}

fn start_session(
    mut commands: Commands,
    engine: Res<WasmEngine>,
    active: Res<ActiveModule>,
    mut next: ResMut<NextState<Mode>>,
    mut avatars: ResMut<AvatarRequest>,
    mut seats: ResMut<crate::seats::Seats>,
    (mut w3d, mut std_mats): (
        ResMut<crate::scene3d::World3d>,
        ResMut<Assets<StandardMaterial>>,
    ),
) {
    // The 3D tier starts empty and off for every game (2D games never
    // turn it on).
    crate::scene3d::start(&mut commands, &mut w3d, &mut std_mats);
    let Some(package) = active.0.as_ref().and_then(|p| {
        full_package(p)
            .map_err(|e| warn!("{}: {e}", p.manifest.id))
            .ok()
    }) else {
        next.set(Mode::Launcher);
        return;
    };
    // Its seats, all free (seats.rs): the game's players are whoever sits.
    let capacity = package.manifest.max_players;
    seats.start(capacity, package.manifest.zones.count(capacity));
    // The pause pose is on in every game until it says otherwise (also
    // reset on leaving, which a stopped module goes through too).
    crate::leave::set_pause_gesture(true);
    // The avatar types the game declares (manifest "avatars"), from its
    // first frame; the game may change them (Ctx::avatar_type).
    let declared: Vec<AvatarType> = package
        .manifest
        .avatars
        .iter()
        .filter_map(|n| AvatarType::from_name(n))
        .collect();
    if !declared.is_empty() {
        avatars.0 = declared;
    }
    let t0 = std::time::Instant::now();
    match instantiate(&engine.0, package.clone()) {
        Ok(mut session) => {
            session.root = commands
                .spawn((
                    Transform::default(),
                    Visibility::default(),
                    ModuleNode,
                    StateScoped(Mode::Module),
                ))
                .id();
            info!(
                "game {}: started in {:.1} ms",
                package.manifest.id,
                t0.elapsed().as_secs_f32() * 1e3
            );
            commands.insert_resource(session);
        }
        Err(e) => {
            error!("game {}: {e}", package.manifest.id);
            next.set(Mode::Launcher);
        }
    }
}

/// The module compiled to native code: from the cache when this exact
/// module was compiled by this exact engine before (start-up then skips
/// Cranelift), else compiled and cached.
fn compile(engine: &wasmtime::Engine, package: &Package) -> Result<wasmtime::Module, String> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    package.wasm.hash(&mut h);
    engine.precompile_compatibility_hash().hash(&mut h);
    let cache = installed_dir().map(|d| {
        d.join(".compiled")
            .join(format!("{}-{:016x}.cwasm", package.manifest.id, h.finish()))
    });
    if let Some(path) = &cache {
        if let Ok(bytes) = std::fs::read(path) {
            // Safety: the file is one this engine wrote (keyed by its
            // compatibility hash) into the app's private storage.
            if let Ok(m) = unsafe { wasmtime::Module::deserialize(engine, &bytes) } {
                return Ok(m);
            }
        }
    }
    let module = wasmtime::Module::new(engine, &package.wasm).map_err(|e| e.to_string())?;
    if let (Some(path), Ok(bytes)) = (&cache, module.serialize()) {
        if let Some(dir) = path.parent() {
            // Old compilations of this game go.
            if let Ok(entries) = std::fs::read_dir(dir) {
                for e in entries.flatten() {
                    if e.file_name()
                        .to_string_lossy()
                        .starts_with(&format!("{}-", package.manifest.id))
                    {
                        let _ = std::fs::remove_file(e.path());
                    }
                }
            }
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(path, bytes);
    }
    Ok(module)
}

fn instantiate(engine: &wasmtime::Engine, package: Arc<Package>) -> Result<Session, String> {
    let module = compile(engine, &package)?;
    let mut linker = wasmtime::Linker::<HostState>::new(engine);
    linker
        .func_wrap(
            "dadtainment",
            "read_asset",
            |mut caller: wasmtime::Caller<'_, HostState>,
             name: u32,
             name_len: u32,
             dst: u32,
             cap: u32|
             -> i32 {
                let Some(mem) = caller.get_export("memory").and_then(|e| e.into_memory()) else {
                    return -1;
                };
                let mut name_buf = vec![0u8; name_len as usize];
                if mem.read(&caller, name as usize, &mut name_buf).is_err() {
                    return -1;
                }
                let name = String::from_utf8_lossy(&name_buf).into_owned();
                let user = caller
                    .data()
                    .user_files
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, text)| text.clone().into_bytes());
                let package = caller.data().package.clone();
                let Some(data) = user.as_ref().or_else(|| package.files.get(&name)) else {
                    return -1;
                };
                if cap > 0 {
                    let n = data.len().min(cap as usize);
                    if mem.write(&mut caller, dst as usize, &data[..n]).is_err() {
                        return -1;
                    }
                }
                data.len() as i32
            },
        )
        .map_err(|e| e.to_string())?;
    let mut store = wasmtime::Store::new(
        engine,
        HostState {
            package,
            user_files: Default::default(),
        },
    );
    let instance = linker
        .instantiate(&mut store, &module)
        .map_err(|e| e.to_string())?;
    let memory = instance
        .get_memory(&mut store, "memory")
        .ok_or("no memory export")?;
    let version: u32 = instance
        .get_typed_func::<(), u32>(&mut store, "dp_protocol")
        .and_then(|f| f.call(&mut store, ()))
        .map_err(|e| e.to_string())?;
    if version != protocol::PROTOCOL_VERSION {
        return Err(format!("module speaks protocol {version}"));
    }
    Ok(Session {
        input_buffer: instance
            .get_typed_func(&mut store, "dp_input_buffer")
            .map_err(|e| e.to_string())?,
        update: instance
            .get_typed_func(&mut store, "dp_update")
            .map_err(|e| e.to_string())?,
        commands: instance
            .get_typed_func(&mut store, "dp_commands")
            .map_err(|e| e.to_string())?,
        store,
        memory,
        root: Entity::PLACEHOLDER,
        nodes: HashMap::new(),
        buttons: HashMap::new(),
        disabled: HashMap::new(),
        meshes: HashMap::new(),
        images: HashMap::new(),
        audio: HashMap::new(),
        music: HashMap::new(),
        started: false,
        failed: false,
        writer: Writer::default(),
        paused: None,
        paused_total: 0.0,
        choice_hidden: HashMap::new(),
        ready_wanted: false,
        choice_was: false,
    })
}

fn end_session(
    mut commands: Commands,
    (mut fade, mut dim): (ResMut<AvatarFade>, ResMut<AvatarDim>),
    mut loops: ResMut<Loops>,
    mut request: ResMut<AvatarRequest>,
    mut view: ResMut<AvatarView>,
    mut seats: ResMut<crate::seats::Seats>,
    (mut w3d, mut ambient): (ResMut<crate::scene3d::World3d>, ResMut<AmbientLight>),
) {
    commands.remove_resource::<Session>();
    crate::scene3d::end(&mut w3d, &mut ambient);
    crate::scene3d::paint::reset();
    crate::leave::set_back_label("");
    crate::leave::set_pause_gesture(true);
    // (A time-out nobody read goes with the game.)
    crate::leave::take_end_timeout();
    // Back home: no seats (nor a game's limit on them), everyone shown.
    seats.end();
    fade.0 = false;
    *dim = AvatarDim::default();
    *request = AvatarRequest::default();
    *view = AvatarView::default();
    // Back on the home screen its own theme plays (launcher.rs), not the
    // game's music. Leaving from the panel skips the game's own clean-up.
    loops.music = 0.0;
    loops.hum = 0.0;
}

/// Everything a frame's commands touch in the Bevy world.
#[derive(bevy::ecs::system::SystemParam)]
struct Scene<'w, 's> {
    commands: Commands<'w, 's>,
    meshes: ResMut<'w, Assets<Mesh>>,
    colors: ResMut<'w, Assets<ColorMaterial>>,
    audio_assets: ResMut<'w, Assets<AudioSource>>,
    blend: Res<'w, ArtMaterial>,
    opaque: Res<'w, OpaqueArt>,
    font: Res<'w, GameFont>,
    sounds: Res<'w, Sounds>,
    texts: Query<'w, 's, &'static mut Text2d>,
    children: Query<'w, 's, &'static Children>,
    transforms: Query<'w, 's, (&'static mut Transform, &'static mut Visibility), With<ModuleNode>>,
    sinks: Query<'w, 's, &'static AudioSink>,
    outlines: Query<'w, 's, (), With<crate::theme::LabelOutline>>,
    hover: Query<'w, 's, &'static HoverButton>,
    fade: ResMut<'w, AvatarFade>,
    dim: ResMut<'w, AvatarDim>,
    avatars: ResMut<'w, AvatarRequest>,
    view: ResMut<'w, AvatarView>,
    detail: Res<'w, crate::avatar3d::AvatarDetail>,
    loops: ResMut<'w, Loops>,
    next: ResMut<'w, NextState<Mode>>,
    user_music: ResMut<'w, UserMusic>,
    seats: ResMut<'w, crate::seats::Seats>,
    /// The 3D tier's state and assets (scene3d).
    s3d: crate::scene3d::Params<'w>,
}

#[allow(clippy::too_many_arguments)]
fn run_frame(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    players: Res<Players>,
    field: Res<crate::pose::PlayField>,
    stats: Res<PoseStats>,
    looks: Res<crate::pose::looks::PlayerLooks>,
    mut game_profiles: ResMut<crate::profiles::saves::GameProfiles>,
    session: Option<ResMut<Session>>,
    mut pressed: EventReader<ButtonPressed>,
    mut gestures: EventReader<GestureEvent>,
    buttons: Query<&HoverButton>,
    pointer: Res<crate::gesture::Pointer>,
    mut scene: Scene,
) {
    let Some(mut session) = session else {
        return;
    };
    if session.failed {
        return;
    }
    let s = &mut *session;

    // Paused under the leave panel (leave.rs), or while a player is over
    // the line into someone else's zone (seats.rs): the module isn't run,
    // so its clock stands still, and its music and the popper's hum pause
    // with it.
    let playing = |s: &Session| {
        s.music
            .values()
            .filter(|t| t.2)
            .map(|t| t.0)
            .collect::<Vec<_>>()
    };
    if crate::leave::open() || scene.seats.zone_hold() {
        if s.paused.is_none() {
            s.paused = Some(scene.loops.hum);
            scene.loops.hum = 0.0;
            for e in playing(s) {
                if let Ok(sink) = scene.sinks.get(e) {
                    sink.pause();
                }
            }
        }
        s.paused_total += time.delta_secs();
        return;
    }
    if let Some(hum) = s.paused.take() {
        scene.loops.hum = hum;
        for e in playing(s) {
            if let Ok(sink) = scene.sinks.get(e) {
                sink.play();
            }
        }
    }

    // Input block.
    let mut input = Input {
        time: time.elapsed_secs() - s.paused_total,
        dt: time.delta_secs(),
        field: field.size.into(),
        ..Default::default()
    };
    if AUTOPLAY.load(std::sync::atomic::Ordering::Relaxed) {
        input.flags |= protocol::FLAG_AUTOPLAY;
    }
    if stats.source == Some(PoseSourceKind::Camera) {
        input.flags |= protocol::FLAG_CAMERA;
    }
    if keys.just_pressed(KeyCode::Enter) {
        input.flags |= protocol::FLAG_KEY_ENTER;
    }
    if keys.just_pressed(KeyCode::KeyM) {
        input.flags |= protocol::FLAG_KEY_M;
    }
    if keys.just_pressed(KeyCode::ArrowLeft) {
        input.flags |= protocol::FLAG_KEY_LEFT;
    }
    if keys.just_pressed(KeyCode::ArrowRight) {
        input.flags |= protocol::FLAG_KEY_RIGHT;
    }
    // The end-of-game choice (leave.rs): KEEP PLAYING tells the game, and
    // passes a ready check it has on (choosing was the "ready").
    input.flags |= protocol::FLAG_END_CHOICE;
    if crate::leave::take_keep_playing() {
        input.flags |= protocol::FLAG_KEEP_PLAYING;
        if s.ready_wanted {
            input.flags |= protocol::FLAG_ALL_READY;
            s.ready_wanted = false;
            scene.seats.set_ready_check(false);
        }
    }
    if scene.seats.take_all_ready() {
        input.flags |= protocol::FLAG_ALL_READY;
        s.ready_wanted = false;
    }
    if scene.seats.take_players_changed() {
        input.flags |= protocol::FLAG_PLAYERS_CHANGED;
    }
    if crate::leave::take_back() {
        input.flags |= protocol::FLAG_BACK;
    }
    // The Play Card's pieces (docs/SETUP.md): the end band's quiet time-out.
    input.flags |= protocol::FLAG_CARD;
    if crate::leave::take_end_timeout() {
        input.flags |= protocol::FLAG_END_TIMEOUT;
    }
    if cfg!(target_os = "android") || desktop_as_phone() {
        input.flags |= protocol::FLAG_PHONE;
    }
    input.thermal_level = crate::thermal::level().min(255) as u8;
    input.avatar_detail = scene.detail.level;
    // The 3D tier: its capability, paint coverage, failed shaders, and
    // where the players' 3D bodies were drawn.
    input.flags |= protocol::FLAG_3D
        | protocol::FLAG_SPLIT3D
        | protocol::FLAG_AVATAR_POSE
        | protocol::FLAG_AVATAR_MOOD
        | protocol::FLAG_AVATAR_LIMBS;
    input.frame_load = crate::scene3d::load::frame_load();
    {
        let w = &mut *scene.s3d.w;
        input.paint = w.paint.reports.clone();
        input.material_errors = std::mem::take(&mut w.errors);
        for (slot, out) in input.avatar3d.iter_mut().enumerate() {
            *out = w.avatars.joints_out[slot]
                .or(w.cards.joints_out[slot])
                .map(|j| j.map(|t| t.translation.to_array()));
        }
        // dad_time() in game shaders follows the game's clock (Bevy's
        // wrapped clock minus the time spent paused).
        let offset = s.paused_total % 3600.0;
        if (w.time_offset - offset).abs() > 1e-4 {
            w.time_offset = offset;
            let ids: Vec<_> = scene.s3d.game.ids().collect();
            for id in ids {
                if let Some(m) = scene.s3d.game.get_mut(id) {
                    m.u.misc.x = offset;
                }
            }
        }
    }
    // The players' fingerprints, for games that dress or describe them.
    for (out, look) in input.looks.iter_mut().zip(&looks.slots) {
        *out = look.map(|l| {
            let rgb = |c: Color| {
                let c = c.to_srgba();
                [c.red, c.green, c.blue]
            };
            let p = l.proportions;
            protocol::PlayerLook {
                shirt: rgb(l.shirt),
                trousers: rgb(l.trousers),
                skin: rgb(l.skin),
                hair: rgb(l.hair),
                proportions: [p.shoulder_width, p.arm, p.leg, p.height],
                version: l.version,
            }
        });
    }
    // Who is playing, the family, and saves the game asked for.
    input.flags |= protocol::FLAG_PROFILES;
    input.flags |= protocol::FLAG_SPEECH;
    input.identity = game_profiles.identity;
    input.family = game_profiles.family.clone();
    input.saves = std::mem::take(&mut game_profiles.answers);
    if !s.started {
        input.flags |= protocol::FLAG_ENTERED;
        // What the game kept this session (in memory only).
        input.memo = memo_for(&s.store.data().package.manifest.id);
    }
    for (slot, p) in players.slots.iter().enumerate() {
        input.players[slot] = p.as_ref().map(|p| {
            let mut j = [[0.0f32; 3]; protocol::LANDMARKS];
            for (i, out) in j.iter_mut().enumerate().take(LANDMARK_COUNT) {
                let v = p.joints[i];
                *out = [
                    v.x,
                    v.y,
                    if p.joint(i).is_some() {
                        p.visibility[i].max(0.5)
                    } else {
                        0.0
                    },
                ];
            }
            j
        });
    }
    input.pressed = pressed
        .read()
        .filter_map(|p| s.buttons.get(&p.0).copied())
        .collect();
    // Touch and mouse: a tap no button took is the game's (gesture.rs).
    input.pointer = pointer.at.map(|p| p.to_array());
    input.tap = pointer
        .tap()
        .filter(|_| !crate::leave::modal())
        .map(|p| p.to_array());
    for (&entity, &node) in &s.buttons {
        if let Ok(b) = buttons.get(entity) {
            input.buttons.push((node, b.progress, b.hovered));
        }
    }
    input.gestures = gestures
        .read()
        .map(|g| {
            let kind = match g.kind {
                GestureKind::HandsUp => protocol::GESTURE_HANDS_UP,
                GestureKind::Jump => protocol::GESTURE_JUMP,
                GestureKind::Squat => protocol::GESTURE_SQUAT,
            };
            (kind, g.player as u8)
        })
        .collect();
    for (handle, track) in s.music.iter_mut() {
        if track.2 {
            track.1 += time.delta_secs();
        }
        input.music.push((*handle, track.1, track.2));
    }
    input.args = GAME_ARGS.lock().map(|a| a.clone()).unwrap_or_default();
    // The players' own music (the core's import service).
    let user = &scene.user_music;
    input.user_music = protocol::UserMusic {
        version: user.version,
        ready: user.track.is_some(),
        title: user
            .track
            .as_ref()
            .map(|t| t.title.clone())
            .unwrap_or_default(),
        status: user.status.clone().unwrap_or_default(),
    };
    if let Some(track) = &user.track {
        if !Arc::ptr_eq(&s.store.data().user_files, &track.module_files) {
            s.store.data_mut().user_files = track.module_files.clone();
        }
    }

    // Run the module.
    s.writer.buf.clear();
    input.encode(&mut s.writer);
    let len = s.writer.buf.len() as u32;
    let result = (|| -> Result<Vec<u8>, String> {
        let at = s
            .input_buffer
            .call(&mut s.store, len)
            .map_err(|e| e.to_string())? as usize;
        s.memory
            .write(&mut s.store, at, &s.writer.buf)
            .map_err(|e| e.to_string())?;
        let n = s.update.call(&mut s.store, ()).map_err(|e| e.to_string())? as usize;
        let at = s
            .commands
            .call(&mut s.store, ())
            .map_err(|e| e.to_string())? as usize;
        let data = s.memory.data(&s.store);
        Ok(data
            .get(at..at + n)
            .ok_or("command buffer out of bounds")?
            .to_vec())
    })();
    let buf = match result {
        Ok(b) => b,
        Err(e) => {
            error!("game module stopped: {e}");
            s.failed = true;
            scene.next.set(Mode::Launcher);
            return;
        }
    };
    s.started = true;
    apply(s, &buf, &mut scene);
    end_choice_frame(s, &mut scene);
}

/// Under the end-of-game choice (leave.rs): the game's own buttons hidden
/// (each restored as it was, or as the game set it since, when the choice
/// goes), and a ready check the game has on held back.
fn end_choice_frame(s: &mut Session, scene: &mut Scene) {
    let open = crate::leave::end_choice_open();
    if open {
        for &e in s.buttons.keys() {
            if s.choice_hidden.contains_key(&e) {
                continue;
            }
            if let Ok((_, mut vis)) = scene.transforms.get_mut(e) {
                s.choice_hidden.insert(e, *vis);
                vis.set_if_neq(Visibility::Hidden);
            }
        }
        if !s.choice_was && s.ready_wanted {
            scene.seats.set_ready_check(false);
        }
    } else if s.choice_was {
        for (e, v) in s.choice_hidden.drain() {
            if let Ok((_, mut vis)) = scene.transforms.get_mut(e) {
                vis.set_if_neq(v);
            }
        }
        // Taken away by the game (not KEEP PLAYING): its check goes on.
        if s.ready_wanted {
            scene.seats.set_ready_check(true);
        }
    }
    s.choice_was = open;
}

fn apply(s: &mut Session, buf: &[u8], scene: &mut Scene) {
    let mut r = Reader::new(buf);
    while !r.done() {
        match r.u8() {
            op::MESH => {
                let (id, opaque, nv, ni) =
                    (r.u32(), r.u8() != 0, r.u32() as usize, r.u32() as usize);
                let pos: Vec<[f32; 3]> = (0..nv).map(|_| [r.f32(), r.f32(), 0.0]).collect();
                let col: Vec<[f32; 4]> = (0..nv)
                    .map(|_| [r.f32(), r.f32(), r.f32(), r.f32()])
                    .collect();
                let idx: Vec<u32> = (0..ni)
                    .map(|_| r.u32())
                    .filter(|&i| (i as usize) < nv)
                    .collect();
                let mesh = Mesh::new(
                    PrimitiveTopology::TriangleList,
                    RenderAssetUsages::RENDER_WORLD,
                )
                .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
                .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
                .with_inserted_indices(Indices::U32(idx));
                s.meshes.insert(id, (scene.meshes.add(mesh), opaque));
            }
            op::SPAWN => {
                let (id, parent, kind) = (r.u32(), r.u32(), r.u8());
                let entity = match kind {
                    op::KIND_MESH => {
                        let mesh = r.u32();
                        let (handle, opaque) = s.meshes.get(&mesh).cloned().unwrap_or_default();
                        let material = if opaque {
                            scene.opaque.0.clone()
                        } else {
                            scene.blend.0.clone()
                        };
                        scene
                            .commands
                            .spawn((Mesh2d(handle), MeshMaterial2d(material)))
                            .id()
                    }
                    op::KIND_TEXT => {
                        let (size, c, outline) =
                            (r.f32(), [r.f32(), r.f32(), r.f32(), r.f32()], r.f32());
                        let text = r.str();
                        let color = Color::LinearRgba(LinearRgba::new(c[0], c[1], c[2], c[3]));
                        if outline > 0.0 {
                            spawn_label(
                                &mut scene.commands,
                                &scene.font,
                                text,
                                size,
                                color,
                                outline,
                                Vec3::ZERO,
                            )
                        } else {
                            // Plain text: one entity, no outline.
                            let font = TextFont {
                                font: scene.font.0.clone(),
                                font_size: size,
                                ..default()
                            };
                            scene
                                .commands
                                .spawn((Text2d::new(text), font, TextColor(color)))
                                .id()
                        }
                    }
                    op::KIND_IMAGE => {
                        let name = r.str().to_string();
                        let (w, h, radius) = (r.f32(), r.f32(), r.f32());
                        let tint = [r.f32(), r.f32(), r.f32(), r.f32()];
                        let package = s.store.data().package.clone();
                        let images = &mut scene.s3d.images;
                        let image = s
                            .images
                            .entry(name.clone())
                            .or_insert_with(|| {
                                let bytes = package.files.get(&name)?;
                                let decoded = if name.to_ascii_lowercase().ends_with(".png") {
                                    Image::from_buffer(
                                        bytes,
                                        bevy::image::ImageType::Extension("png"),
                                        bevy::image::CompressedImageFormats::NONE,
                                        true,
                                        bevy::image::ImageSampler::linear(),
                                        RenderAssetUsages::RENDER_WORLD,
                                    )
                                    .map_err(|e| warn!("game image {name}: {e}"))
                                    .ok()
                                } else {
                                    crate::home::card_image(bytes)
                                };
                                decoded.map(|i| images.add(i))
                            })
                            .clone();
                        match image {
                            Some(texture) => {
                                let size = Vec2::new(w.max(1.0), h.max(1.0));
                                let mesh = scene.meshes.add(crate::home::image_panel_radius(
                                    Vec2::ZERO,
                                    size,
                                    radius.clamp(0.0, size.min_element() * 0.5),
                                ));
                                let material = scene.colors.add(ColorMaterial {
                                    color: Color::LinearRgba(LinearRgba::new(
                                        tint[0], tint[1], tint[2], tint[3],
                                    )),
                                    alpha_mode: bevy::sprite::AlphaMode2d::Blend,
                                    texture: Some(texture),
                                });
                                scene
                                    .commands
                                    .spawn((Mesh2d(mesh), MeshMaterial2d(material)))
                                    .id()
                            }
                            None => {
                                warn!("game image {name}: not in the package");
                                scene.commands.spawn_empty().id()
                            }
                        }
                    }
                    _ => scene.commands.spawn_empty().id(),
                };
                let tf = read_tf(&mut r);
                let visible = r.u8() != 0;
                scene.commands.entity(entity).insert((
                    tf,
                    if visible {
                        Visibility::Inherited
                    } else {
                        Visibility::Hidden
                    },
                    ModuleNode,
                ));
                let parent = s.nodes.get(&parent).copied().unwrap_or(s.root);
                scene.commands.entity(parent).add_child(entity);
                s.nodes.insert(id, entity);
            }
            op::TRANSFORM => {
                let id = r.u32();
                let tf = read_tf(&mut r);
                if let Some(&e) = s.nodes.get(&id) {
                    match scene.transforms.get_mut(e) {
                        Ok((mut t, _)) => {
                            if *t != tf {
                                *t = tf;
                            }
                        }
                        // Spawned this frame: not queryable until applied.
                        Err(_) => {
                            scene.commands.entity(e).insert(tf);
                        }
                    }
                }
            }
            op::VISIBLE => {
                let (id, visible) = (r.u32(), r.u8() != 0);
                let v = if visible {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
                if let Some(&e) = s.nodes.get(&id) {
                    // A button hidden under the end choice: as it will be.
                    if let Some(kept) = s.choice_hidden.get_mut(&e) {
                        *kept = v;
                        continue;
                    }
                    match scene.transforms.get_mut(e) {
                        Ok((_, mut vis)) => {
                            vis.set_if_neq(v);
                        }
                        Err(_) => {
                            scene.commands.entity(e).insert(v);
                        }
                    }
                }
            }
            op::TEXT => {
                let (id, text) = (r.u32(), r.str());
                if let Some(&e) = s.nodes.get(&id) {
                    set_label(e, text, &mut scene.texts, &scene.children);
                }
            }
            op::DESPAWN => {
                let id = r.u32();
                if let Some(e) = s.nodes.remove(&id) {
                    s.buttons.remove(&e);
                    s.choice_hidden.remove(&e);
                    // It may have gone with a parent despawned before it.
                    if let Some(c) = scene.commands.get_entity(e) {
                        c.despawn_recursive();
                    }
                }
            }
            op::BUTTON => {
                let (id, w, h, hold) = (r.u32(), r.f32(), r.f32(), r.f32());
                if let Some(&e) = s.nodes.get(&id) {
                    scene.commands.entity(e).insert(HoverButton {
                        hold_secs: hold,
                        ..HoverButton::new(Vec2::new(w, h))
                    });
                    s.buttons.insert(e, id);
                }
            }
            op::BOT_REACH => {
                let (id, right, due) = (r.u32(), r.u8() != 0, r.f32());
                if let Some(&e) = s.nodes.get(&id) {
                    scene.commands.entity(e).insert(BotReach {
                        side: if right { 1 } else { -1 },
                        due,
                    });
                }
            }
            op::SOUND => {
                let (name, volume) = (r.str().to_string(), r.f32());
                if let Some(h) = audio(s, scene, &name) {
                    crate::sfx::play(&mut scene.commands, &h, volume);
                }
            }
            op::MUSIC_PLAY => {
                let (handle, name, volume, looped) =
                    (r.u32(), r.str().to_string(), r.f32(), r.u8() != 0);
                if let Some(h) = audio(s, scene, &name) {
                    let mode = if looped {
                        PlaybackMode::Loop
                    } else {
                        PlaybackMode::Despawn
                    };
                    let settings = PlaybackSettings {
                        mode,
                        volume: Volume::new(volume),
                        ..default()
                    };
                    let e = scene
                        .commands
                        .spawn((
                            AudioPlayer::new(h),
                            settings,
                            ModuleNode,
                            StateScoped(Mode::Module),
                        ))
                        .id();
                    s.music.insert(handle, (e, 0.0, true));
                }
            }
            op::MUSIC_CTRL => {
                let (handle, action, value) = (r.u32(), r.u8(), r.f32());
                if let Some(track) = s.music.get_mut(&handle) {
                    let sink = scene.sinks.get(track.0).ok();
                    match action {
                        op::MUSIC_PAUSE => {
                            track.2 = false;
                            sink.inspect(|k| k.pause());
                        }
                        op::MUSIC_RESUME => {
                            track.2 = true;
                            sink.inspect(|k| k.play());
                        }
                        op::MUSIC_VOLUME => {
                            sink.inspect(|k| k.set_volume(value));
                        }
                        _ => {
                            // A finished (non-looping) track has already
                            // despawned itself.
                            if let Some(e) = scene.commands.get_entity(track.0) {
                                e.despawn_recursive();
                            }
                            s.music.remove(&handle);
                        }
                    }
                }
            }
            op::TEXT_COLOR => {
                let (id, c) = (r.u32(), [r.f32(), r.f32(), r.f32(), r.f32()]);
                if let Some(&e) = s.nodes.get(&id) {
                    scene
                        .commands
                        .entity(e)
                        .insert(TextColor(Color::LinearRgba(LinearRgba::new(
                            c[0], c[1], c[2], c[3],
                        ))));
                    // The outline (a child, see theme::spawn_label) fades with it.
                    if let Ok(kids) = scene.children.get(e) {
                        for &k in kids {
                            if scene.outlines.contains(k) {
                                scene
                                    .commands
                                    .entity(k)
                                    .insert(TextColor(crate::theme::INK.with_alpha(c[3])));
                            }
                        }
                    }
                }
            }
            op::BUTTON_ENABLED => {
                let (id, enabled) = (r.u32(), r.u8() != 0);
                if let Some(&e) = s.nodes.get(&id) {
                    match (enabled, s.disabled.remove(&e)) {
                        (true, Some(button)) => {
                            scene.commands.entity(e).insert(button);
                        }
                        (false, None) => {
                            if let Ok(b) = scene.hover.get(e) {
                                s.disabled.insert(
                                    e,
                                    HoverButton {
                                        size: b.size,
                                        hold_secs: b.hold_secs,
                                        ..HoverButton::new(b.size)
                                    },
                                );
                                scene.commands.entity(e).remove::<HoverButton>();
                            }
                        }
                        (_, Some(b)) => {
                            s.disabled.insert(e, b);
                        }
                        _ => {}
                    }
                }
            }
            op::SET_MESH => {
                let (id, mesh) = (r.u32(), r.u32());
                if let (Some(&e), Some((handle, opaque))) =
                    (s.nodes.get(&id), s.meshes.get(&mesh).cloned())
                {
                    let material = if opaque {
                        scene.opaque.0.clone()
                    } else {
                        scene.blend.0.clone()
                    };
                    scene
                        .commands
                        .entity(e)
                        .insert((Mesh2d(handle), MeshMaterial2d(material)));
                }
            }
            op::BOT_TARGET => {
                if let Some(&e) = s.nodes.get(&r.u32()) {
                    scene.commands.entity(e).insert(BotTarget);
                }
            }
            op::PICK_MUSIC => request_pick(&mut scene.user_music),
            op::HUM => scene.loops.hum = r.f32().clamp(0.0, 1.0),
            // The tracker keeps following everyone in view (seats.rs): a
            // game's narrower count would let a bystander be detected in
            // place of a seated player, and nobody could take a free seat.
            op::WANTED_POSES => {
                r.u32();
            }
            op::SEATS => {
                let mode = crate::seats::SeatMode::from_op(r.u8());
                // A round starting takes the end choice away.
                if mode == crate::seats::SeatMode::Round && scene.seats.mode != mode {
                    crate::leave::set_end_choice(false);
                }
                scene.seats.mode = mode;
            }
            op::READY_CHECK => {
                // (READY_HANDS, READY_CHOOSING, READY_MARKED; 0 off.)
                let mode = r.u8();
                let on = mode != 0;
                s.ready_wanted = on;
                scene.seats.set_ready_mode(mode);
                // (Held back under the end choice: end_choice_frame.)
                if !on || !crate::leave::end_choice_open() {
                    scene.seats.set_ready_check(on);
                }
            }
            op::READY_MARK => {
                let (slot, ready) = (r.u8() as usize, r.u8() != 0);
                scene.seats.mark_ready(slot, ready);
            }
            op::COUNT_IN_LINE => scene.seats.set_count_line(r.str()),
            op::MEMO_SET => {
                let (key, value) = (r.str(), r.str());
                memo_set(&s.store.data().package.manifest.id, key, value);
            }
            op::KEEP_CLEAR => {
                let (id, w, h) = (r.u32(), r.f32(), r.f32());
                if let Some(&e) = s.nodes.get(&id) {
                    if w > 0.0 && h > 0.0 {
                        scene
                            .commands
                            .entity(e)
                            .insert(crate::marks::KeepClear(Vec2::new(w, h)));
                    } else {
                        scene.commands.entity(e).remove::<crate::marks::KeepClear>();
                    }
                }
            }
            op::END_CHOICE => {
                let v = r.u8();
                crate::leave::set_end_choice_quiet(v != 0, v == 2);
            }
            op::SEAT_LIMIT => scene.seats.set_limit(r.u8() as usize),
            op::PAUSE_GESTURE => crate::leave::set_pause_gesture(r.u8() != 0),
            op::ZONE_CENTRE => scene.seats.set_centre(r.u8() != 0),
            op::AVATAR_FADE => scene.fade.0 = r.u8() != 0,
            op::PLAYER_DIM => {
                let (slot, dim) = (r.u8() as usize, r.u8() != 0);
                if slot < scene.dim.0.len() && scene.dim.0[slot] != dim {
                    scene.dim.0[slot] = dim;
                }
            }
            op::AVATAR_STYLE => {
                // The older call: one of the 2D types.
                let t = AvatarType::from_id(r.u8().min(2)).unwrap_or(AvatarType::Cartoon);
                if scene.avatars.0 != [t] {
                    scene.avatars.0 = vec![t];
                }
            }
            op::AVATAR_TYPE => {
                let n = r.u8() as usize;
                let types: Vec<AvatarType> =
                    (0..n).filter_map(|_| AvatarType::from_id(r.u8())).collect();
                if !types.is_empty() && scene.avatars.0 != types {
                    scene.avatars.0 = types;
                }
            }
            op::AVATAR_VIEW => {
                let back = r.u8() != 0;
                if scene.view.back != back {
                    scene.view.back = back;
                }
            }
            op::AMBIENT => scene.loops.music = r.f32().clamp(0.0, 1.0),
            op::BACK_TO => crate::leave::set_back_label(r.str()),
            op::EXIT => scene.next.set(Mode::Launcher),
            op::LOG => info!("game: {}", r.str()),
            // Profiles and saves (profiles/saves.rs serves them before the
            // game's next frame), in the game's own save space: its id.
            op::IDENTIFY => {
                let (slot, who) = (r.u8() as usize, r.u32());
                crate::profiles::saves::request(crate::profiles::saves::Request::Identify {
                    slot,
                    who,
                });
            }
            op::PROFILE_NEW => {
                let (slot, name) = (r.u8() as usize, r.str().to_string());
                let colour = [r.f32(), r.f32(), r.f32()];
                crate::profiles::saves::request(crate::profiles::saves::Request::New {
                    slot,
                    name,
                    colour,
                });
            }
            op::SAVE_LOAD => {
                let game = s.store.data().package.manifest.id.clone();
                crate::profiles::saves::request(crate::profiles::saves::Request::Load {
                    game,
                    profile: r.u32(),
                });
            }
            op::SAVE_SET => {
                let game = s.store.data().package.manifest.id.clone();
                let (profile, key, value) = (r.u32(), r.str().to_string(), r.str().to_string());
                crate::profiles::saves::request(crate::profiles::saves::Request::Set {
                    game,
                    profile,
                    key,
                    value,
                });
            }
            // A spoken line (src/tts.rs): the package's clip for it, if any.
            op::SAY => {
                let (voice, flags, text) = (r.u8(), r.u8(), r.str().to_string());
                let clip = if text.trim().is_empty() {
                    None
                } else {
                    audio(
                        s,
                        scene,
                        &dadtainment_sdk::speech::clip_name(
                            &text,
                            dadtainment_sdk::Voice::from_wire(voice),
                        ),
                    )
                };
                crate::tts::say(&mut scene.commands, clip, &text, voice, flags);
            }
            code if (op::SCENE3D..=op::PLAYER_CARD_LIGHT).contains(&code)
                || code == op::CAMERA3D_VIEW
                || code == op::AVATAR3D_POSE
                || code == op::AVATAR3D_MOOD
                || code == op::AVATAR3D_LIMB
                || code == op::AVATAR3D_BODY =>
            {
                let package = s.store.data().package.clone();
                let offset = scene.s3d.w.time_offset;
                crate::scene3d::apply_op(
                    code,
                    &mut r,
                    &mut scene.commands,
                    &mut scene.meshes,
                    &mut s.nodes,
                    &package.files,
                    offset,
                    &mut scene.s3d,
                );
            }
            other => {
                warn!("game module: unknown command {other}; ignoring the rest of this frame");
                break;
            }
        }
    }
}

fn read_tf(r: &mut Reader) -> Transform {
    let (x, y, z, rot, sx, sy) = (r.f32(), r.f32(), r.f32(), r.f32(), r.f32(), r.f32());
    Transform {
        translation: Vec3::new(x, y, z),
        rotation: Quat::from_rotation_z(rot),
        scale: Vec3::new(sx, sy, 1.0),
    }
}

/// A package sound (cached), or a core one ("core:catch").
fn audio(s: &mut Session, scene: &mut Scene, name: &str) -> Option<Handle<AudioSource>> {
    if let Some(core) = name.strip_prefix("core:") {
        let snd = &scene.sounds;
        return Some(
            match core {
                "catch" => &snd.catch,
                "golden" => &snd.golden,
                "combo" => &snd.combo,
                "beep" => &snd.beep,
                "go" => &snd.go,
                "whistle" => &snd.whistle,
                "cheer" => &snd.cheer,
                "fanfare" => &snd.fanfare,
                "join" => &snd.join,
                "tick" => &snd.tick,
                "pop" => &snd.pops[0],
                "pop2" => &snd.pops[1],
                "pop3" => &snd.pops[2],
                _ => return None,
            }
            .clone(),
        );
    }
    if name == "user:music" {
        return scene.user_music.track.as_ref().map(|t| t.audio.clone());
    }
    if let Some(h) = s.audio.get(name) {
        return Some(h.clone());
    }
    let package = s.store.data().package.clone();
    let bytes = package.files.get(name)?;
    let h = scene.audio_assets.add(AudioSource {
        bytes: bytes.clone().into(),
    });
    s.audio.insert(name.to_string(), h.clone());
    Some(h)
}
