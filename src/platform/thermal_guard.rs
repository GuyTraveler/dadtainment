//! Keeps the phone cool (the Rust port of ThermalGuard.java): from
//! Android's thermal status (0 none, 1 light, 2 moderate, 3 severe = the
//! phone throttles, ...) and, where the phone reports it, the 30 s headroom
//! forecast (1.0 = severe expected), it sets the game's level
//! (src/thermal.rs): 1 eased (lighter anti-aliasing, smaller render scale),
//! 2 paused (camera and pose engine off under a "cooling down" card).
//!
//! A level is entered at once and left only after the profile's recovery
//! time below it, so it does not flip back and forth around a threshold.
//! Profiles: "standard", every phone's, eases at moderate and pauses at
//! severe: Android's own definitions (light: "UX is not impacted";
//! moderate: "not largely impacted"; severe: "largely impacted") and what
//! games commonly do (Unity's Android provider treats moderate as
//! throttling). "strict" (`--es thermal strict`) eases at light and pauses
//! at moderate, or earlier when the forecast says severe is near; it was
//! the Pixel 9a's until 2026-10-26, when it moved to the standard
//! (on the dock, charging, its forecast eased the game within seconds at
//! thermal status 0).
//!
//! The NDK thermal API (libandroid, API 30; the forecast from API 31,
//! looked up at run time). What Java still does with a level: the render
//! scale (SurfaceHolder) and pausing the Java camera when it runs; it polls
//! `nativeThermalLevel` (MainActivity).

use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    pub name: &'static str,
    pub ease_at_status: i32,
    pub pause_at_status: i32,
    /// Forecast headroom to ease / pause at (NaN: not used).
    pub ease_at_headroom: f32,
    pub pause_at_headroom: f32,
    pub recover: Duration,
}

pub const STANDARD: Profile = Profile {
    name: "standard",
    ease_at_status: 2,
    pause_at_status: 3,
    ease_at_headroom: f32::NAN,
    pause_at_headroom: f32::NAN,
    recover: Duration::from_secs(60),
};
pub const STRICT: Profile = Profile {
    name: "strict",
    ease_at_status: 1,
    pause_at_status: 2,
    ease_at_headroom: 0.75,
    pause_at_headroom: 0.9,
    recover: Duration::from_secs(90),
};

/// The named profile, or the standard one.
pub fn profile_for(name: &str, _manufacturer: &str) -> Profile {
    if name == "strict" { STRICT } else { STANDARD }
}

/// The level and its hysteresis (pure: unit-tested below).
#[derive(Default)]
pub struct Governor {
    pub level: i32,
    cool_since: Option<Instant>,
}

impl Governor {
    /// Feeds one reading; returns the new level when it changes.
    pub fn update(
        &mut self,
        profile: &Profile,
        status: i32,
        forecast: f32,
        now: Instant,
    ) -> Option<i32> {
        // NaN thresholds compare false: the standard profile ignores the forecast.
        let headroom = if profile.pause_at_headroom.is_nan() {
            f32::NAN
        } else {
            forecast
        };
        let want = if status >= profile.pause_at_status || headroom >= profile.pause_at_headroom {
            2
        } else if status >= profile.ease_at_status || headroom >= profile.ease_at_headroom {
            1
        } else {
            0
        };
        if want > self.level {
            self.level = want;
            self.cool_since = None;
            return Some(want);
        }
        if want < self.level {
            match self.cool_since {
                None => self.cool_since = Some(now),
                Some(since) if now.duration_since(since) >= profile.recover => {
                    self.level = want;
                    self.cool_since = None;
                    return Some(want);
                }
                _ => {}
            }
        } else {
            self.cool_since = None;
        }
        None
    }
}

// ---- the NDK thermal API (Android only) ------------------------------------

#[cfg(target_os = "android")]
pub use ndk::start;

#[cfg(target_os = "android")]
mod ndk {
    use std::ffi::{c_char, c_void};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    use super::{Governor, Profile};
    use crate::thermal::{THERMAL_HEADROOM, THERMAL_LEVEL, THERMAL_STATUS};

    type StatusCallback = unsafe extern "C" fn(data: *mut c_void, status: i32);

    unsafe extern "C" {
        fn AThermal_acquireManager() -> *mut c_void;
        fn AThermal_getCurrentThermalStatus(manager: *mut c_void) -> i32;
        fn AThermal_registerThermalStatusListener(
            manager: *mut c_void,
            callback: StatusCallback,
            data: *mut c_void,
        ) -> i32;
        fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    type GetHeadroom = unsafe extern "C" fn(manager: *mut c_void, forecast_seconds: i32) -> f32;

    /// Forecast horizon, and how often the guard polls (the forecast API allows
    /// about one call a second).
    const FORECAST_SECONDS: i32 = 30;
    const POLL: Duration = Duration::from_secs(5);

    static RUNNING: AtomicBool = AtomicBool::new(false);
    static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

    /// A status change: wake the guard to read it (and the forecast) now.
    unsafe extern "C" fn on_status(_data: *mut c_void, _status: i32) {
        if let Ok(mut woken) = WAKE.0.lock() {
            *woken = true;
            WAKE.1.notify_one();
        }
    }

    /// Starts the guard on its own thread; false when the NDK thermal manager
    /// is unavailable (Java's ThermalGuard then runs instead).
    pub fn start(profile: Profile) -> bool {
        if RUNNING.swap(true, Ordering::Relaxed) {
            return true;
        }
        // SAFETY: NDK thermal calls; the manager is used only by the guard's
        // thread and the listener (which only stores a status).
        let manager = unsafe { AThermal_acquireManager() };
        if manager.is_null() {
            RUNNING.store(false, Ordering::Relaxed);
            return false;
        }
        let headroom: Option<GetHeadroom> = unsafe {
            let lib = dlopen(c"libandroid.so".as_ptr(), 2);
            let sym = if lib.is_null() {
                std::ptr::null_mut()
            } else {
                dlsym(lib, c"AThermal_getThermalHeadroom".as_ptr())
            };
            (!sym.is_null()).then(|| std::mem::transmute::<*mut c_void, GetHeadroom>(sym))
        };
        unsafe {
            AThermal_registerThermalStatusListener(manager, on_status, std::ptr::null_mut());
        }
        let manager = manager as usize;
        bevy::log::info!(
            "thermal guard (rust): profile {}, forecast {}",
            profile.name,
            if headroom.is_some() { "yes" } else { "no" }
        );
        std::thread::Builder::new()
            .name("ThermalGuard".into())
            .spawn(move || {
                let manager = manager as *mut c_void;
                let mut governor = Governor::default();
                while RUNNING.load(Ordering::Relaxed) {
                    // SAFETY: a live manager (never released while running).
                    let status = unsafe { AThermal_getCurrentThermalStatus(manager) };
                    let forecast = headroom.map_or(f32::NAN, |f| unsafe { f(manager, FORECAST_SECONDS) });
                    THERMAL_STATUS.store(status.max(0) as u32, Ordering::Relaxed);
                    THERMAL_HEADROOM.store(forecast.to_bits(), Ordering::Relaxed);
                    if let Some(level) = governor.update(&profile, status, forecast, Instant::now()) {
                        bevy::log::info!(
                            "thermal guard (rust): level {} (status {status}, headroom {forecast:.2}, {})",
                            level,
                            profile.name
                        );
                        THERMAL_LEVEL.store(level as u32, Ordering::Relaxed);
                    }
                    // Until the next poll, or at once when the status changes.
                    if let Ok(woken) = WAKE.0.lock() {
                        if let Ok((mut woken, _)) = WAKE.1.wait_timeout_while(woken, POLL, |w| !*w) {
                            *woken = false;
                        }
                    }
                }
            })
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_eases_at_moderate_pauses_at_severe_and_recovers_slowly() {
        let p = STANDARD;
        let mut g = Governor::default();
        let t = Instant::now();
        assert_eq!(
            g.update(&p, 1, 0.95, t),
            None,
            "light, and the forecast is ignored"
        );
        assert_eq!(g.update(&p, 2, f32::NAN, t), Some(1));
        assert_eq!(g.update(&p, 3, f32::NAN, t), Some(2));
        // Cool again: only after 60 s below.
        assert_eq!(g.update(&p, 0, f32::NAN, t), None);
        assert_eq!(g.update(&p, 0, f32::NAN, t + Duration::from_secs(59)), None);
        assert_eq!(
            g.update(&p, 0, f32::NAN, t + Duration::from_secs(60)),
            Some(0)
        );
    }

    #[test]
    fn strict_uses_the_forecast() {
        let p = STRICT;
        let mut g = Governor::default();
        let t = Instant::now();
        assert_eq!(g.update(&p, 0, 0.5, t), None);
        assert_eq!(g.update(&p, 0, 0.8, t), Some(1));
        assert_eq!(g.update(&p, 0, 0.92, t), Some(2));
        // A warm reading in between restarts the recovery clock.
        assert_eq!(g.update(&p, 0, 0.5, t), None);
        assert_eq!(g.update(&p, 0, 0.95, t + Duration::from_secs(30)), None);
        assert_eq!(g.update(&p, 0, 0.5, t + Duration::from_secs(40)), None);
        assert_eq!(g.update(&p, 0, 0.5, t + Duration::from_secs(129)), None);
        assert_eq!(g.update(&p, 0, 0.5, t + Duration::from_secs(130)), Some(0));
    }

    #[test]
    fn profiles_by_name_and_maker() {
        assert_eq!(profile_for("", "Google").name, "standard");
        assert_eq!(profile_for("", "samsung").name, "standard");
        assert_eq!(profile_for("strict", "Google").name, "strict");
    }
}
