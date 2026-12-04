//! The Android host in Rust: the app runs as a NativeActivity with no Java
//! (AndroidManifest: android.app.NativeActivity, android:hasCode="false").
//! What MainActivity.java used to do happens here, through the NDK and,
//! where Android only offers a Java API, JNI calls from Rust into the
//! framework:
//!
//! - the launch options: the intent's extras (`adb shell am start ... --es
//!   game popcorn --ez autoplay true`), read once at start;
//! - the screen stays on, without the status bar;
//! - the camera permission (asked for, then polled until granted);
//! - the device check, the thermal guard and what its levels pause, the
//!   last imported music, the benchmark modes;
//! - a destroyed activity ends the process: the native side is bound to the
//!   first activity instance (moving between the phone screen and the DeX
//!   display recreates it), so Android starts the app afresh.
//!
//! Not possible without Java: hiding the navigation bar (a View call that
//! must run on the UI thread). In DeX the window has the desktop's taskbar
//! anyway; on the phone screen the navigation bar stays visible.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::Duration;

use bevy::window::ANDROID_APP;
use jni::JNIEnv;
use jni::objects::{JObject, JObjectArray, JString, JValue};

/// Whether the lock screen is up (the app then runs behind it, starved:
/// timings taken now are not representative).
pub fn keyguard_locked() -> bool {
    with_activity(|env, activity| {
        let name = env.new_string("keyguard")?;
        let keyguard = env
            .call_method(
                activity,
                "getSystemService",
                "(Ljava/lang/String;)Ljava/lang/Object;",
                &[JValue::Object(&name)],
            )?
            .l()?;
        if keyguard.is_null() {
            return Ok(false);
        }
        env.call_method(&keyguard, "isKeyguardLocked", "()Z", &[])?
            .z()
    })
    .unwrap_or(false)
}

/// A launch option from the intent (`--ez`, `--ei`, `--ef`, `--es`).
#[derive(Clone, Debug, PartialEq)]
pub enum Extra {
    Bool(bool),
    Int(i32),
    Float(f32),
    Str(String),
}

static EXTRAS: OnceLock<HashMap<String, Extra>> = OnceLock::new();

/// Runs `f` with this thread's JNI environment and the activity (the
/// thread is attached for good: host threads call in repeatedly). Java
/// exceptions are cleared and become None.
pub fn with_activity<R>(
    f: impl FnOnce(&mut JNIEnv, &JObject) -> jni::errors::Result<R>,
) -> Option<R> {
    let app = ANDROID_APP.get()?;
    // SAFETY: the VM and activity pointers come from android-activity and
    // stay valid for the process (the activity as a global reference).
    let vm = unsafe { jni::JavaVM::from_raw(app.vm_as_ptr() as *mut jni::sys::JavaVM) }.ok()?;
    let mut env = vm.attach_current_thread_permanently().ok()?;
    let activity = unsafe { JObject::from_raw(app.activity_as_ptr() as jni::sys::jobject) };
    let result = env.with_local_frame(64, |env| f(env, &activity));
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_describe();
        let _ = env.exception_clear();
    }
    match result {
        Ok(r) => Some(r),
        Err(e) => {
            bevy::log::warn!("host: JNI call failed: {e}");
            None
        }
    }
}

fn read_extras(
    env: &mut JNIEnv,
    activity: &JObject,
) -> jni::errors::Result<HashMap<String, Extra>> {
    let mut extras = HashMap::new();
    let intent = env
        .call_method(activity, "getIntent", "()Landroid/content/Intent;", &[])?
        .l()?;
    if intent.is_null() {
        return Ok(extras);
    }
    // Launch options are for tests started with `adb shell am start`. A
    // player opening the app from Recents gets the task's first intent
    // again (with FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY): after a test run
    // that was the test's, so the game opened in a test mode (recorded
    // players, autoplay). From Recents or the launcher: no options.
    const FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY: i32 = 0x0010_0000;
    let flags = env.call_method(&intent, "getFlags", "()I", &[])?.i()?;
    let category = env.new_string("android.intent.category.LAUNCHER")?;
    let from_launcher = env
        .call_method(
            &intent,
            "hasCategory",
            "(Ljava/lang/String;)Z",
            &[JValue::Object(&category)],
        )?
        .z()?;
    if flags & FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0 || from_launcher {
        bevy::log::info!(
            "host: opened from {}: no launch options",
            if from_launcher {
                "the launcher"
            } else {
                "Recents"
            }
        );
        return Ok(extras);
    }
    let bundle = env
        .call_method(&intent, "getExtras", "()Landroid/os/Bundle;", &[])?
        .l()?;
    if bundle.is_null() {
        return Ok(extras);
    }
    let keys = env
        .call_method(&bundle, "keySet", "()Ljava/util/Set;", &[])?
        .l()?;
    let keys = JObjectArray::from(
        env.call_method(&keys, "toArray", "()[Ljava/lang/Object;", &[])?
            .l()?,
    );
    for i in 0..env.get_array_length(&keys)? {
        let key = JString::from(env.get_object_array_element(&keys, i)?);
        let name: String = env.get_string(&key)?.into();
        let value = env
            .call_method(
                &bundle,
                "get",
                "(Ljava/lang/String;)Ljava/lang/Object;",
                &[JValue::Object(&key)],
            )?
            .l()?;
        if value.is_null() {
            continue;
        }
        let extra = if env.is_instance_of(&value, "java/lang/Boolean")? {
            Extra::Bool(env.call_method(&value, "booleanValue", "()Z", &[])?.z()?)
        } else if env.is_instance_of(&value, "java/lang/Integer")? {
            Extra::Int(env.call_method(&value, "intValue", "()I", &[])?.i()?)
        } else if env.is_instance_of(&value, "java/lang/Long")? {
            Extra::Int(env.call_method(&value, "longValue", "()J", &[])?.j()? as i32)
        } else if env.is_instance_of(&value, "java/lang/Float")? {
            Extra::Float(env.call_method(&value, "floatValue", "()F", &[])?.f()?)
        } else if env.is_instance_of(&value, "java/lang/Double")? {
            Extra::Float(env.call_method(&value, "doubleValue", "()D", &[])?.d()? as f32)
        } else {
            let s = JString::from(
                env.call_method(&value, "toString", "()Ljava/lang/String;", &[])?
                    .l()?,
            );
            Extra::Str(env.get_string(&s)?.into())
        };
        extras.insert(name, extra);
    }
    Ok(extras)
}

/// The launch options (read from the intent on first use).
pub fn extras() -> &'static HashMap<String, Extra> {
    EXTRAS.get_or_init(|| {
        let extras = with_activity(read_extras).unwrap_or_default();
        if !extras.is_empty() {
            bevy::log::info!("host: launch options {extras:?}");
        }
        extras
    })
}

pub fn has(key: &str) -> bool {
    extras().contains_key(key)
}

pub fn string(key: &str) -> Option<String> {
    match extras().get(key)? {
        Extra::Str(s) => Some(s.clone()),
        Extra::Int(i) => Some(i.to_string()),
        Extra::Float(f) => Some(f.to_string()),
        Extra::Bool(b) => Some(b.to_string()),
    }
}

pub fn string_or(key: &str, default: &str) -> String {
    string(key).unwrap_or_else(|| default.to_string())
}

pub fn bool_or(key: &str, default: bool) -> bool {
    match extras().get(key) {
        Some(Extra::Bool(b)) => *b,
        Some(Extra::Str(s)) => s == "true",
        Some(Extra::Int(i)) => *i != 0,
        _ => default,
    }
}

pub fn int_or(key: &str, default: i32) -> i32 {
    match extras().get(key) {
        Some(Extra::Int(i)) => *i,
        Some(Extra::Float(f)) => *f as i32,
        Some(Extra::Str(s)) => s.parse().unwrap_or(default),
        _ => default,
    }
}

pub fn float_or(key: &str, default: f32) -> f32 {
    match extras().get(key) {
        Some(Extra::Float(f)) => *f,
        Some(Extra::Int(i)) => *i as f32,
        Some(Extra::Str(s)) => s.parse().unwrap_or(default),
        _ => default,
    }
}

/// Whether the app holds a runtime permission ("android.permission.CAMERA").
pub fn has_permission(name: &str) -> bool {
    with_activity(|env, activity| {
        let p = env.new_string(name)?;
        env.call_method(
            activity,
            "checkSelfPermission",
            "(Ljava/lang/String;)I",
            &[JValue::Object(&p)],
        )?
        .i()
    }) == Some(0)
}

/// Shows the system's permission dialog (the answer comes as a granted
/// permission: poll `has_permission`).
pub fn request_permissions(names: &[&str]) {
    with_activity(|env, activity| {
        let array =
            env.new_object_array(names.len() as i32, "java/lang/String", JObject::null())?;
        for (i, name) in names.iter().enumerate() {
            let s = env.new_string(name)?;
            env.set_object_array_element(&array, i as i32, s)?;
        }
        env.call_method(
            activity,
            "requestPermissions",
            "([Ljava/lang/String;I)V",
            &[JValue::Object(&array), JValue::Int(1)],
        )?;
        Ok(())
    });
}

/// Asks for `names` if needed and waits until all are granted (polling);
/// false if the player said no (still not granted after `timeout`).
pub fn ensure_permissions(names: &[&str], timeout: Duration) -> bool {
    if names.iter().all(|n| has_permission(n)) {
        return true;
    }
    request_permissions(names);
    let start = std::time::Instant::now();
    while start.elapsed() < timeout {
        std::thread::sleep(Duration::from_millis(250));
        if names.iter().all(|n| has_permission(n)) {
            return true;
        }
    }
    false
}

/// The app's private files (getFilesDir) and its external files
/// (getExternalFilesDir: adb-pushable game packages, recordings, results).
pub fn internal_dir() -> Option<std::path::PathBuf> {
    ANDROID_APP.get()?.internal_data_path()
}

pub fn external_dir() -> Option<std::path::PathBuf> {
    ANDROID_APP
        .get()?
        .external_data_path()
        .or_else(internal_dir)
}

/// The activity window's size in pixels, caption included (the native
/// window's surface covers it all; the content rect leaves DeX's caption
/// bar out).
pub fn window_size() -> Option<(u32, u32)> {
    with_activity(|env, activity| {
        let wm = env
            .call_method(
                activity,
                "getWindowManager",
                "()Landroid/view/WindowManager;",
                &[],
            )?
            .l()?;
        let metrics = env
            .call_method(
                &wm,
                "getCurrentWindowMetrics",
                "()Landroid/view/WindowMetrics;",
                &[],
            )?
            .l()?;
        let bounds = env
            .call_method(&metrics, "getBounds", "()Landroid/graphics/Rect;", &[])?
            .l()?;
        let w = env.call_method(&bounds, "width", "()I", &[])?.i()?;
        let h = env.call_method(&bounds, "height", "()I", &[])?.i()?;
        Ok((w.max(0) as u32, h.max(0) as u32))
    })
}

/// Ends the process once the activity is destroyed (see the module notes);
/// also closes the app when the player leaves it with Back.
fn watch_for_destroy() {
    let _ = std::thread::Builder::new()
        .name("HostWatch".into())
        .spawn(|| {
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let gone = with_activity(|env, activity| {
                    Ok(env.call_method(activity, "isDestroyed", "()Z", &[])?.z()?
                        || env.call_method(activity, "isFinishing", "()Z", &[])?.z()?)
                });
                if gone == Some(true) {
                    bevy::log::info!(
                        "host: activity gone, ending the process (Android starts a fresh one)"
                    );
                    std::process::exit(0);
                }
            }
        });
}

/// The game's launch options (as MainActivity applied them).
fn apply_game_options() {
    use crate::pose::DEBUG_VIEW;
    DEBUG_VIEW.store(bool_or("debug", false), Ordering::Relaxed);
    crate::launcher::AUTOPLAY.store(bool_or("autoplay", false), Ordering::Relaxed);
    if let Some(game) = string("game") {
        crate::launcher::request_game(&game);
    }
    if let (Some(args), Ok(mut slot)) = (string("gameargs"), crate::modules::GAME_ARGS.lock()) {
        *slot = args;
    }
    crate::render_exp::RENDER_EXP.store(int_or("renderexp", 0) as u32, Ordering::Relaxed);
    if let Some(style) = string("avatar") {
        crate::avatar::set_style_override(&style);
    }
    // Avatar tests: a fixed detail level, the back view.
    crate::avatar3d::set_fixed_detail(int_or("avatardetail", 0).clamp(0, 5) as u8);
    crate::avatar3d::set_back_override(bool_or("avatarback", false));
}

/// Pauses the camera while the thermal guard pauses the game (level 2).
fn follow_thermal_level() {
    let _ = std::thread::Builder::new()
        .name("ThermalPause".into())
        .spawn(|| {
            let mut applied = 0;
            loop {
                let level = crate::thermal::level();
                if level != applied {
                    if level >= 2 && applied < 2 {
                        crate::pose::rustpipe::pause(true);
                    } else if level < 2 && applied >= 2 {
                        crate::pose::rustpipe::pause(false);
                    }
                    bevy::log::info!("ThermalGuard: level {applied} -> {level}");
                    applied = level;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        });
}

/// Starts the host's work: called from `main` on Android before the game
/// loop runs; the slow parts (device check, models, the camera) run on a
/// thread of their own.
pub fn start() {
    let _ = std::thread::Builder::new().name("Host".into()).spawn(|| {
        // The activity is registered before main runs (android_main).
        if let Some(app) = ANDROID_APP.get() {
            use bevy::window::android_activity::WindowManagerFlags;
            // Players move, they don't touch: keep the TV awake.
            app.set_window_flags(
                WindowManagerFlags::KEEP_SCREEN_ON | WindowManagerFlags::FULLSCREEN,
                WindowManagerFlags::empty(),
            );
        }
        apply_game_options();
        if let Some(dir) = external_dir() {
            crate::pose::android::set_files_dir(dir);
        }
        watch_for_destroy();
        // DeX opened the game in a window: full screen (dex_window.rs).
        super::dex_window::watch();

        // Eases the graphics off, then pauses, as the phone warms.
        let maker = super::device::property(c"ro.product.manufacturer");
        if super::thermal_guard::start(super::thermal_guard::profile_for(
            &string_or("thermal", ""),
            &maker,
        )) {
            follow_thermal_level();
        } else {
            bevy::log::warn!(
                "host: no NDK thermal manager: the game runs without the thermal guard"
            );
        }

        // Benchmarks instead of the game (`--es npubench MODEL`, `--ez tpuprobe true`).
        if super::bench::run_if_asked() {
            return;
        }

        // Is this phone one we support (TV output + usable AI accelerator)?
        match with_activity(|env, activity| Ok(super::device::check_this_phone(env, activity)))
            .flatten()
        {
            Some((level, note)) => {
                bevy::log::info!("DeviceSupport: {level}: {note}");
                crate::home::set_device_note(level, note);
            }
            None => bevy::log::warn!("DeviceSupport: check failed"),
        }

        // Francci's own music: the last import (and the test hooks: a file,
        // or the picker as a game would open it; `picksong` then picks).
        super::music_library::restore();
        if let Some(path) = string("importmusic") {
            super::music_library::import_file(std::path::Path::new(&path));
        }
        if bool_or("pickmusic", false) {
            crate::music::PICK_REQUESTED.store(true, Ordering::Relaxed);
        }

        // The camera, once allowed.
        if ensure_permissions(&["android.permission.CAMERA"], Duration::from_secs(600)) {
            crate::pose::rustpipe::start_from_options();
        } else {
            bevy::log::error!("host: no camera permission: no players can be seen");
        }
    });
}
