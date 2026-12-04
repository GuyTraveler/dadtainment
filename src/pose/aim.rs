//! Where the camera looks (2026-11-16, the S10e: the phone tipped up, the
//! top half of the picture ceiling with two bright lights, the room and
//! the people under them dark). Two parts, both pure (tested on the
//! desktop):
//!
//! - **Metering** for the camera's auto-exposure: a region over the lower
//!   and middle part of the upright picture, where people are, instead of
//!   the whole frame (the lights pull exposure down), mapped to the
//!   sensor's active array (Camera2's `CONTROL_AE_REGIONS`; rustpipe's
//!   camera.rs applies it). Static: exposure never chases anyone.
//! - **Aim hint**: when the camera sees mostly ceiling (people only low in
//!   the picture) or bright lights over dark people, the home screen
//!   suggests tipping the phone down a little ([`AimHint`]).

use std::sync::Mutex;

/// The upright picture's metered part (normalized x0, y0, x1, y1): the
/// middle three quarters across (the ultra-wide's edges are dark and soft)
/// and from a third of the way down to the bottom (people, not ceiling).
pub const PEOPLE_REGION: [f32; 4] = [0.12, 0.33, 0.88, 1.0];

/// The upright region as the sensor has it, for a frame turned `rotation`
/// degrees to be upright. The engines take landscape frames only (0 or
/// 180); other turns give None (the camera meters as it likes).
pub fn sensor_region(upright: [f32; 4], rotation: i32) -> Option<[f32; 4]> {
    let [x0, y0, x1, y1] = upright;
    match rotation.rem_euclid(360) {
        0 => Some(upright),
        180 => Some([1.0 - x1, 1.0 - y1, 1.0 - x0, 1.0 - y0]),
        _ => None,
    }
}

/// A sensor-normalized region in the active array's pixels, for a stream
/// of `stream` (w, h) cut from the array's centre at its own aspect ratio
/// (Camera2: 16:9 from a 4:3 array is letterboxed; after a zoom ratio the
/// array stands for the zoomed field of view). Returns (x0, y0, x1, y1).
pub fn active_rect(region: [f32; 4], active: (i32, i32), stream: (i32, i32)) -> [i32; 4] {
    let (aw, ah) = (active.0 as f32, active.1 as f32);
    let aspect = stream.0 as f32 / stream.1.max(1) as f32;
    // The stream's part of the array.
    let (vw, vh) = if aw / ah > aspect {
        (ah * aspect, ah)
    } else {
        (aw, aw / aspect)
    };
    let (ox, oy) = ((aw - vw) * 0.5, (ah - vh) * 0.5);
    let x = |f: f32| (ox + f.clamp(0.0, 1.0) * vw).round() as i32;
    let y = |f: f32| (oy + f.clamp(0.0, 1.0) * vh).round() as i32;
    [x(region[0]), y(region[1]), x(region[2]), y(region[3])]
}

/// Brightness of the upright picture's top and bottom.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Light {
    /// Mean luma (0-255) of the top half and of the bottom third.
    pub upper: f32,
    pub lower: f32,
    /// Share of the top half that is blown out (luma 245 or more).
    pub upper_blown: f32,
}

impl Light {
    /// Bright lights over a dark room: lamps or windows in the top half,
    /// and the bottom third (where people are) under half as bright.
    pub fn lights_over_dark(&self) -> bool {
        self.upper_blown >= 0.02 && self.lower < 0.5 * self.upper
    }
}

/// [`Light`] of an RGBA frame turned `rotation` (0 or 180) to be upright,
/// on a sparse 32x18 grid (576 pixels).
pub fn frame_light(rgba: &[u8], w: usize, h: usize, rotation: i32) -> Light {
    let (mut upper, mut lower, mut blown, mut nu, mut nl) = (0.0f32, 0.0f32, 0u32, 0u32, 0u32);
    if w < 2 || h < 2 || rgba.len() < w * h * 4 {
        return Light::default();
    }
    for gy in 0..18 {
        for gx in 0..32 {
            let (x, y) = ((gx * 2 + 1) * (w - 1) / 64, (gy * 2 + 1) * (h - 1) / 36);
            let p = &rgba[(y * w + x) * 4..];
            let luma = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            // Upright row (0 top) of this sample.
            let row = if rotation.rem_euclid(360) == 180 {
                17 - gy
            } else {
                gy
            };
            if row < 9 {
                upper += luma;
                nu += 1;
                blown += (luma >= 245.0) as u32;
            } else if row >= 12 {
                lower += luma;
                nl += 1;
            }
        }
    }
    Light {
        upper: upper / nu.max(1) as f32,
        lower: lower / nl.max(1) as f32,
        upper_blown: blown as f32 / nu.max(1) as f32,
    }
}

/// The camera thread's latest [`Light`] (a few times a second), for the hint.
static LIGHT: Mutex<Option<Light>> = Mutex::new(None);

#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn submit_light(light: Light) {
    if let Ok(mut l) = LIGHT.lock() {
        *l = Some(light);
    }
}

pub fn take_light() -> Option<Light> {
    LIGHT.lock().ok().and_then(|mut l| l.take())
}

/// Seconds a sign must hold before the hint shows, and be gone before it hides.
const HINT_ON: f32 = 5.0;
const HINT_OFF: f32 = 4.0;
/// Everyone's shoulders below this (normalized, 0 top) for the hint: in
/// the bottom part of the picture, as from a phone tipped up (the S10e:
/// someone on the couch at 0.71). Standing grown-ups are near the top,
/// seated ones and children a little above the middle with the phone
/// level.
const ALL_LOW: f32 = 0.62;
/// With bright lights over a dark room, everyone's shoulders below this.
const LOW_WITH_LIGHTS: f32 = 0.45;
/// A light reading counts this long.
const LIGHT_FRESH: f32 = 2.0;

/// "Tip the phone down a little": shown after the camera has seen mostly
/// ceiling or bright lights over dark people for HINT_ON, hidden after
/// HINT_OFF without. Never with nobody in view (nothing to judge by).
#[derive(Default, Debug)]
pub struct AimHint {
    pub showing: bool,
    for_secs: f32,
    light: Option<(Light, f32)>,
}

impl AimHint {
    /// `highest_shoulders`: the highest shoulders of anyone tracked
    /// (normalized y, 0 top), None with nobody; `light`: a new reading.
    pub fn step(&mut self, highest_shoulders: Option<f32>, light: Option<Light>, dt: f32) -> bool {
        if let Some(l) = light {
            self.light = Some((l, 0.0));
        } else if let Some((_, age)) = self.light.as_mut() {
            *age += dt;
        }
        let lights = self
            .light
            .is_some_and(|(l, age)| age < LIGHT_FRESH && l.lights_over_dark());
        let tipped =
            highest_shoulders.is_some_and(|y| y > ALL_LOW || (lights && y > LOW_WITH_LIGHTS));
        if tipped != self.showing {
            self.for_secs += dt;
            if self.for_secs >= if tipped { HINT_ON } else { HINT_OFF } {
                self.showing = tipped;
                self.for_secs = 0.0;
            }
        } else {
            self.for_secs = 0.0;
        }
        self.showing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_region_turns_with_the_frame() {
        assert_eq!(sensor_region(PEOPLE_REGION, 0), Some(PEOPLE_REGION));
        let r = sensor_region(PEOPLE_REGION, 180).unwrap();
        // Upside down: the bottom of the picture is the top of the sensor.
        assert!((r[1] - 0.0).abs() < 1e-6 && (r[3] - 0.67).abs() < 1e-6);
        assert!((r[0] - 0.12).abs() < 1e-6 && (r[2] - 0.88).abs() < 1e-6);
        assert_eq!(sensor_region(PEOPLE_REGION, 90), None);
    }

    #[test]
    fn a_16_9_stream_is_letterboxed_on_a_4_3_array() {
        // The NDK's example: a 2000x1500 array, a 1280x720 stream covers
        // (0, 187)-(2000, 1312).
        assert_eq!(
            active_rect([0.0, 0.0, 1.0, 1.0], (2000, 1500), (1280, 720)),
            [0, 188, 2000, 1313]
        );
        // A 16:9 array: the whole of it.
        assert_eq!(
            active_rect([0.0, 0.5, 1.0, 1.0], (4000, 2250), (640, 360)),
            [0, 1125, 4000, 2250]
        );
    }

    fn frame(top: u8, bottom: u8, lamp: bool) -> Vec<u8> {
        let (w, h) = (64, 36);
        let mut f = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = if lamp && y < 18 && (20..30).contains(&x) && (4..10).contains(&y) {
                    255
                } else if y < 18 {
                    top
                } else {
                    bottom
                };
                f[(y * w + x) * 4..][..4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        f
    }

    #[test]
    fn lights_over_a_dark_room_are_seen_either_way_up() {
        let f = frame(110, 35, true);
        let l = frame_light(&f, 64, 36, 0);
        assert!(l.lights_over_dark(), "{l:?}");
        // The same frame upside down is a bright floor under a dark ceiling.
        let l = frame_light(&f, 64, 36, 180);
        assert!(!l.lights_over_dark(), "{l:?}");
        // An evenly lit room.
        assert!(!frame_light(&frame(120, 110, false), 64, 36, 0).lights_over_dark());
    }

    #[test]
    fn the_hint_shows_for_a_camera_tipped_up_and_not_otherwise() {
        let dt = 1.0 / 30.0;
        let run = |shoulders: Option<f32>, light: Option<Light>, secs: f32| {
            let mut h = AimHint::default();
            let mut shown_at = None;
            for k in 0..(secs * 30.0) as usize {
                if h.step(shoulders, if k % 15 == 0 { light } else { None }, dt) {
                    shown_at.get_or_insert(k as f32 * dt);
                }
            }
            shown_at
        };
        let lamps = Light {
            upper: 100.0,
            lower: 35.0,
            upper_blown: 0.05,
        };
        let even = Light {
            upper: 110.0,
            lower: 100.0,
            upper_blown: 0.0,
        };
        // The S10e evening: on the couch at 0.71 -> after ~5 s.
        assert!(run(Some(0.71), Some(lamps), 10.0).is_some_and(|t| (4.9..5.5).contains(&t)));
        // Standing under the lamps at 0.53 (the guided recording).
        assert!(run(Some(0.53), Some(lamps), 10.0).is_some());
        // ... but not with even light; nor someone standing near the top.
        assert!(run(Some(0.53), Some(even), 30.0).is_none());
        assert!(run(Some(0.3), Some(lamps), 30.0).is_none());
        // Nobody in view: nothing to say.
        assert!(run(None, Some(lamps), 30.0).is_none());
        // A brief dip low (sitting down for a moment) doesn't show it.
        assert!(run(Some(0.71), None, 3.0).is_none());
    }
}
