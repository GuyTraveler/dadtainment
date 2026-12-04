//! Which way up the phone stands, from the accelerometer (as Android's
//! OrientationEventListener computes it). In DeX the activity's display
//! (the TV) says nothing about how the phone itself stands, and camera
//! frames are turned upright by it (a phone mount may hold it upside down).

/// The device orientation in degrees (0, 90, 180, 270) for an
/// accelerometer reading, or None while the phone lies flat
/// (OrientationEventListener's formula, then rounded to a quarter turn).
pub fn quarter_turn(ax: f32, ay: f32, az: f32) -> Option<i32> {
    let (x, y, z) = (-ax, -ay, -az);
    if (x * x + y * y) * 4.0 < z * z {
        return None;
    }
    let angle = (-y).atan2(x) * 57.295_78;
    let orientation = (90 - angle.round() as i32).rem_euclid(360);
    Some((orientation + 45) / 90 * 90 % 360)
}

#[cfg(target_os = "android")]
pub fn start() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use ndk_sys::*;

    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("Orientation".into())
        .spawn(|| {
            // SAFETY: NDK sensor calls on this thread's own looper; the event
            // queue and looper live as long as the thread (the process).
            unsafe {
                let manager = ASensorManager_getInstanceForPackage(c"org.dadtainment.app".as_ptr());
                if manager.is_null() {
                    bevy::log::warn!("orientation: no sensor manager");
                    return;
                }
                let sensor =
                    ASensorManager_getDefaultSensor(manager, ASENSOR_TYPE_ACCELEROMETER as i32);
                if sensor.is_null() {
                    bevy::log::warn!("orientation: no accelerometer");
                    return;
                }
                let looper = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS as i32);
                let queue =
                    ASensorManager_createEventQueue(manager, looper, 1, None, std::ptr::null_mut());
                // 5 readings a second is plenty for which way up it stands.
                ASensorEventQueue_registerSensor(queue, sensor, 200_000, 0);
                let mut current = -1;
                let mut events: [ASensorEvent; 8] = std::mem::zeroed();
                loop {
                    ALooper_pollOnce(
                        -1,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    );
                    loop {
                        let n =
                            ASensorEventQueue_getEvents(queue, events.as_mut_ptr(), events.len());
                        if n <= 0 {
                            break;
                        }
                        let a = events[n as usize - 1]
                            .__bindgen_anon_1
                            .__bindgen_anon_1
                            .acceleration
                            .__bindgen_anon_1
                            .v;
                        // Unknown while lying flat: keep the last good value.
                        if let Some(d) = quarter_turn(a[0], a[1], a[2]) {
                            if d != current {
                                current = d;
                                crate::pose::rustpipe::set_device_orientation(d);
                            }
                        }
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_turns() {
        // Upright portrait: gravity along -y in device axes reads +9.8 on y.
        assert_eq!(quarter_turn(0.0, 9.8, 0.0), Some(0));
        // Landscape, left side down / right side down.
        assert_eq!(quarter_turn(9.8, 0.0, 0.0), Some(270));
        assert_eq!(quarter_turn(-9.8, 0.0, 0.0), Some(90));
        // Upside down.
        assert_eq!(quarter_turn(0.0, -9.8, 0.0), Some(180));
        // Flat on a table.
        assert_eq!(quarter_turn(0.1, 0.2, 9.8), None);
    }
}
