//! Latency-priority auto-exposure (a port of LatencyExposure.java). Android
//! stamps a frame at the start of its exposure, so the exposure time is
//! camera latency: on the S21 FE's ultra-wide camera at night auto-exposure
//! picks the longest it can (33 ms at ISO 1600). The camera's own
//! auto-exposure meters first; when it settles above the cap, this takes
//! over with the same brightness (exposure x ISO) at the cap and a higher
//! gain (sensor ISO x post-RAW boost), then follows the scene with a slow
//! loop on the frames' mean brightness. Only when the gain is exhausted
//! does the exposure grow past the cap.
//!
//! Pure logic: the camera feeds it capture results and frame brightness and
//! applies the settings it returns.

/// Frames between brightness corrections, and the gain per correction.
const ADJUST_EVERY: u32 = 15;
const DAMPING: f64 = 0.5;
/// Results with the same exposure and ISO before auto-exposure counts as
/// settled (the S21 FE reports its AE state as inactive throughout).
const STABLE_RESULTS: u32 = 15;
/// The dimmest image accepted to keep the exposure short.
const DIMMEST: f64 = 0.6;

/// Manual exposure to request (auto-exposure off).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub exposure_ns: i64,
    pub iso: i32,
    /// Post-RAW digital boost (100 = none).
    pub boost: i32,
    pub frame_ns: i64,
}

pub struct LatencyExposure {
    cap_ns: i64,
    frame_ns: i64,
    iso_min: i32,
    iso_max: i32,
    boost_max: i32,
    /// Brightness to keep: exposure (ns) x gain; < 0 while auto-exposure runs.
    product: f64,
    target_luma: f64,
    requested_iso: i32,
    requested_exposure: i64,
    settle_frames: u32,
    frames: u32,
    flicker_ns: i64,
    last_exposure: i64,
    last_iso: i32,
    stable_results: u32,
    /// Brightness given / needed (< 1 when the cap leaves the image dimmer).
    applied_fraction: f64,
}

impl LatencyExposure {
    pub fn new(cap_ns: i64, frame_ns: i64, iso_min: i32, iso_max: i32, boost_max: i32) -> Self {
        LatencyExposure {
            cap_ns,
            frame_ns,
            iso_min,
            iso_max,
            boost_max,
            product: -1.0,
            target_luma: -1.0,
            requested_iso: 0,
            requested_exposure: 0,
            settle_frames: 0,
            frames: 0,
            flicker_ns: 8_333_333,
            last_exposure: 0,
            last_iso: 0,
            stable_results: 0,
            applied_fraction: 1.0,
        }
    }

    /// Every capture result: the exposure, ISO and boost the camera used.
    pub fn on_result(&mut self, exposure: i64, iso: i32, boost: Option<i32>) -> Option<Settings> {
        if self.product < 0.0 {
            self.stable_results = if exposure == self.last_exposure && iso == self.last_iso {
                self.stable_results + 1
            } else {
                0
            };
            self.last_exposure = exposure;
            self.last_iso = iso;
            if self.stable_results >= STABLE_RESULTS && exposure > self.cap_ns {
                self.product = exposure as f64 * iso as f64 * boost.unwrap_or(100) as f64 / 100.0;
                // Mains lighting flickers at 100 or 120 Hz; auto-exposure
                // picks multiples of that period, so its choice tells which.
                let (r60, r50) = (
                    exposure as f64 / 8_333_333.0,
                    exposure as f64 / 10_000_000.0,
                );
                self.flicker_ns =
                    if (r50 - r50.round_ties_even()).abs() < (r60 - r60.round_ties_even()).abs() {
                        10_000_000
                    } else {
                        8_333_333
                    };
                bevy::log::info!(
                    "rustpipe exposure: taking over from auto-exposure at {} us, ISO {iso}, flicker period {} us",
                    exposure / 1000,
                    self.flicker_ns / 1000
                );
                return Some(self.apply());
            }
        } else if exposure == self.requested_exposure
            && self.requested_iso > iso
            && iso >= self.iso_min
        {
            // The camera clamps the ISO lower than its advertised range
            // (judged only on results of the current request: they lag).
            self.iso_max = self.iso_max.min(iso);
        }
        None
    }

    /// Every analysed frame, with a closure measuring its mean luma (only
    /// called on the frames the loop looks at).
    pub fn on_frame(&mut self, luma: impl FnOnce() -> f64) -> Option<Settings> {
        if self.product < 0.0 {
            return None;
        }
        self.frames += 1;
        if !self.frames.is_multiple_of(ADJUST_EVERY) {
            return None;
        }
        let luma = luma();
        if self.settle_frames > 0 {
            self.settle_frames -= 1;
            return None;
        }
        if self.target_luma < 0.0 {
            // The brightness auto-exposure chose.
            self.target_luma = luma.max(8.0);
            return None;
        }
        let ratio = (self.target_luma * self.applied_fraction / luma.max(1.0)).clamp(0.6, 1.6);
        if (ratio - 1.0).abs() > 0.06 {
            self.product *= ratio.powf(DAMPING);
            return Some(self.apply());
        }
        None
    }

    fn apply(&mut self) -> Settings {
        // Whole flicker periods (no banding) up to the cap; shorter only in
        // light bright enough for the lowest ISO.
        let wanted = (self.cap_ns as f64).min(self.product / self.iso_min as f64);
        let periods = ((self.cap_ns as f64).min(wanted) / self.flicker_ns as f64).floor() as i64;
        let mut exposure = if periods >= 1 {
            periods * self.flicker_ns
        } else {
            wanted.max(100_000.0) as i64
        };
        let gain_max = self.iso_max as f64 * self.boost_max as f64 / 100.0;
        let mut gain = self.product / exposure as f64;
        if gain > gain_max {
            // Too dark at the cap: first accept a dimmer image, then expose
            // longer, in whole flicker periods.
            let needed = self.product * DIMMEST / gain_max;
            if needed > exposure as f64 {
                exposure = self
                    .frame_ns
                    .min((needed / self.flicker_ns as f64).ceil() as i64 * self.flicker_ns);
            }
            gain = gain_max.min(self.product / exposure as f64);
        }
        let iso = (gain.round() as i64).clamp(self.iso_min as i64, self.iso_max as i64) as i32;
        let boost = ((gain / iso as f64 * 100.0).round() as i64)
            .clamp(100, self.boost_max.max(100) as i64) as i32;
        self.applied_fraction =
            (exposure as f64 * (iso as f64 * boost as f64 / 100.0) / self.product).min(1.0);
        self.requested_iso = iso;
        self.requested_exposure = exposure;
        self.settle_frames = 1;
        Settings {
            exposure_ns: exposure,
            iso,
            boost,
            frame_ns: self.frame_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes over at the cap with the same brightness, in flicker periods.
    #[test]
    fn takes_over_at_the_cap() {
        let mut e = LatencyExposure::new(16_700_000, 33_333_333, 50, 800, 800);
        let mut s = None;
        for _ in 0..=STABLE_RESULTS {
            s = s.or(e.on_result(33_333_333, 400, Some(100)));
        }
        let s = s.expect("took over");
        assert_eq!(s.exposure_ns, 16_666_666);
        assert!(
            (s.exposure_ns as f64 * s.iso as f64 * s.boost as f64 / 100.0 - 33_333_333.0 * 400.0)
                .abs()
                / (33_333_333.0 * 400.0)
                < 0.01
        );
    }

    /// Short exposures stay with auto-exposure.
    #[test]
    fn leaves_short_exposures_alone() {
        let mut e = LatencyExposure::new(16_700_000, 33_333_333, 50, 800, 800);
        for _ in 0..40 {
            assert!(e.on_result(8_000_000, 100, None).is_none());
        }
    }
}
