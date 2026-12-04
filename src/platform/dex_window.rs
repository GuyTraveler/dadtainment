//! Full screen in Samsung DeX. DeX may open the game in a window (One UI
//! 4.1 on the S10e did, 2026-11-18) although the manifest asks for full
//! screen three ways (Samsung's `com.samsung.android.dex.launchwidth` /
//! `launchheight` 0, and Android's freeform `<layout>` at 100%). The game
//! then offers a FULL SCREEN chip (src/fullscreen.rs), and at start tries
//! once by itself: the activity starts itself again in a new task with
//! launch bounds of 0,0,0,0, which Samsung documents as "launched in full
//! screen in Samsung DeX mode" (developer.samsung.com/samsung-dex/
//! modify-optional.html), and the windowed task closes. The new activity
//! comes up in a fresh process (lib.rs: a second activity in this process
//! restarts it), as when the app moves between the phone and the TV.
//!
//! No Java: the checks are JNI calls from a host thread (host.rs), once a
//! second.

use std::sync::atomic::{AtomicBool, Ordering};

static WINDOWED: AtomicBool = AtomicBool::new(false);
static RELAUNCHED: AtomicBool = AtomicBool::new(false);

/// In DeX and in a window smaller than the screen (the FULL SCREEN chip
/// shows).
pub fn windowed() -> bool {
    WINDOWED.load(Ordering::Relaxed)
}

/// This activity was itself started to go full screen (and still came up
/// in a window: the chip then says to use the window's maximise button).
pub fn relaunched() -> bool {
    RELAUNCHED.load(Ordering::Relaxed)
}

/// The launch option marking a relaunch for full screen (an intent extra).
pub const RELAUNCH_EXTRA: &str = "dexfullscreen";

/// A window of `current` size (w, h) on a screen whose largest window is
/// `max` is "windowed": clearly smaller than the screen. A maximised DeX
/// window, short only of the taskbar and its caption bar, isn't.
pub fn is_windowed(current: (i32, i32), max: (i32, i32)) -> bool {
    if max.0 <= 0 || max.1 <= 0 || current.0 <= 0 || current.1 <= 0 {
        return false;
    }
    (current.0 as f32) < max.0 as f32 * 0.9 || (current.1 as f32) < max.1 as f32 * 0.85
}

#[cfg(target_os = "android")]
pub use android::*;

#[cfg(target_os = "android")]
mod android {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use jni::JNIEnv;
    use jni::objects::{JObject, JValue};

    use super::super::host::{bool_or, with_activity};
    use super::{RELAUNCH_EXTRA, RELAUNCHED, WINDOWED, is_windowed};

    /// Samsung's DeX (desktop mode) is on: the configuration's desk UI mode,
    /// or Samsung's own `semDesktopModeEnabled`.
    fn in_desktop(env: &mut JNIEnv, activity: &JObject) -> jni::errors::Result<bool> {
        let resources = env
            .call_method(
                activity,
                "getResources",
                "()Landroid/content/res/Resources;",
                &[],
            )?
            .l()?;
        let config = env
            .call_method(
                &resources,
                "getConfiguration",
                "()Landroid/content/res/Configuration;",
                &[],
            )?
            .l()?;
        let ui_mode = env.get_field(&config, "uiMode", "I")?.i()?;
        // Configuration.UI_MODE_TYPE_MASK, UI_MODE_TYPE_DESK.
        if ui_mode & 0x0f == 2 {
            return Ok(true);
        }
        // Samsung's field (absent elsewhere: NoSuchFieldError, cleared).
        let clear = |env: &mut JNIEnv| {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
        };
        let sem = env
            .get_field(&config, "semDesktopModeEnabled", "I")
            .and_then(|v| v.i());
        clear(env);
        if sem.is_err() {
            return Ok(false);
        }
        let on = env
            .get_static_field(
                "android/content/res/Configuration",
                "SEM_DESKTOP_MODE_ENABLED",
                "I",
            )
            .and_then(|v| v.i());
        clear(env);
        Ok(matches!((sem, on), (Ok(a), Ok(b)) if a == b))
    }

    fn bounds(env: &mut JNIEnv, metrics: &JObject) -> jni::errors::Result<(i32, i32)> {
        let rect = env
            .call_method(metrics, "getBounds", "()Landroid/graphics/Rect;", &[])?
            .l()?;
        Ok((
            env.call_method(&rect, "width", "()I", &[])?.i()?,
            env.call_method(&rect, "height", "()I", &[])?.i()?,
        ))
    }

    /// In DeX and windowed (WindowMetrics: Android 11+).
    fn check(env: &mut JNIEnv, activity: &JObject) -> jni::errors::Result<bool> {
        if !in_desktop(env, activity)? {
            return Ok(false);
        }
        let wm = env
            .call_method(
                activity,
                "getWindowManager",
                "()Landroid/view/WindowManager;",
                &[],
            )?
            .l()?;
        let current = env
            .call_method(
                &wm,
                "getCurrentWindowMetrics",
                "()Landroid/view/WindowMetrics;",
                &[],
            )?
            .l()?;
        let max = env
            .call_method(
                &wm,
                "getMaximumWindowMetrics",
                "()Landroid/view/WindowMetrics;",
                &[],
            )?
            .l()?;
        Ok(is_windowed(bounds(env, &current)?, bounds(env, &max)?))
    }

    /// Starts this activity again in a new task launched full screen in
    /// DeX, and closes this one (see the module notes).
    pub fn relaunch_full_screen() {
        bevy::log::info!("dex: relaunching full screen");
        let done = with_activity(|env, activity| {
            let old = env
                .call_method(activity, "getIntent", "()Landroid/content/Intent;", &[])?
                .l()?;
            let intent = env.new_object(
                "android/content/Intent",
                "(Landroid/content/Intent;)V",
                &[JValue::Object(&old)],
            )?;
            // FLAG_ACTIVITY_NEW_TASK | FLAG_ACTIVITY_MULTIPLE_TASK: a task of
            // its own, so the launch bounds apply.
            env.call_method(
                &intent,
                "setFlags",
                "(I)Landroid/content/Intent;",
                &[JValue::Int(0x1000_0000 | 0x0800_0000)],
            )?;
            let key = env.new_string(RELAUNCH_EXTRA)?;
            env.call_method(
                &intent,
                "putExtra",
                "(Ljava/lang/String;Z)Landroid/content/Intent;",
                &[JValue::Object(&key), JValue::Bool(1)],
            )?;
            let options = env
                .call_static_method(
                    "android/app/ActivityOptions",
                    "makeBasic",
                    "()Landroid/app/ActivityOptions;",
                    &[],
                )?
                .l()?;
            let rect = env.new_object(
                "android/graphics/Rect",
                "(IIII)V",
                &[
                    JValue::Int(0),
                    JValue::Int(0),
                    JValue::Int(0),
                    JValue::Int(0),
                ],
            )?;
            env.call_method(
                &options,
                "setLaunchBounds",
                "(Landroid/graphics/Rect;)Landroid/app/ActivityOptions;",
                &[JValue::Object(&rect)],
            )?;
            let bundle = env
                .call_method(&options, "toBundle", "()Landroid/os/Bundle;", &[])?
                .l()?;
            env.call_method(
                activity,
                "startActivity",
                "(Landroid/content/Intent;Landroid/os/Bundle;)V",
                &[JValue::Object(&intent), JValue::Object(&bundle)],
            )?;
            env.call_method(activity, "finishAndRemoveTask", "()V", &[])?;
            Ok(())
        });
        if done.is_none() {
            bevy::log::warn!("dex: relaunch failed");
        }
    }

    /// Watches whether the game is windowed in DeX, once a second; early
    /// on, once, goes full screen by itself (`--ez autofullscreen false`:
    /// not).
    pub fn watch() {
        let relaunched = bool_or(RELAUNCH_EXTRA, false);
        RELAUNCHED.store(relaunched, Ordering::Relaxed);
        let auto = bool_or("autofullscreen", true) && !relaunched;
        let _ = std::thread::Builder::new()
            .name("DexWindow".into())
            .spawn(move || {
                let start = Instant::now();
                let mut tried = false;
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let windowed = with_activity(check).unwrap_or(false);
                    if windowed != WINDOWED.swap(windowed, Ordering::Relaxed) {
                        bevy::log::info!("dex: windowed {windowed}");
                    }
                    // Within the first seconds only: later, a window is the
                    // player's own choice.
                    if windowed && auto && !tried && start.elapsed() < Duration::from_secs(8) {
                        tried = true;
                        relaunch_full_screen();
                    }
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dex_window_is_windowed_and_a_maximised_one_isnt() {
        // DeX's default window on a 1920 x 1080 TV.
        assert!(is_windowed((1280, 760), (1920, 1080)));
        // Maximised: the full width, short of the taskbar.
        assert!(!is_windowed((1920, 1032), (1920, 1080)));
        assert!(!is_windowed((1920, 1080), (1920, 1080)));
        // Not known yet.
        assert!(!is_windowed((0, 0), (1920, 1080)));
    }
}
