//! One-Euro filter (Casiez et al., 2012): smooths jitter when a joint is
//! still while staying responsive when it moves fast.

use bevy::math::Vec2;

pub struct OneEuroParams {
    /// Cutoff frequency (Hz) at rest. Lower = smoother, laggier.
    pub min_cutoff: f32,
    /// How much the cutoff rises with speed (per world unit/second).
    pub beta: f32,
    /// Cutoff for the speed estimate itself.
    pub d_cutoff: f32,
}

#[derive(Clone, Copy, Default)]
pub struct OneEuro2 {
    /// Previous filtered value and filtered derivative.
    prev: Option<(Vec2, Vec2)>,
}

impl OneEuro2 {
    pub fn filter(&mut self, x: Vec2, dt: f32, p: &OneEuroParams) -> Vec2 {
        let Some((prev_x, prev_dx)) = self.prev else {
            self.prev = Some((x, Vec2::ZERO));
            return x;
        };
        let dx = (x - prev_x) / dt;
        let edx = prev_dx.lerp(dx, alpha(dt, p.d_cutoff));
        let cutoff = p.min_cutoff + p.beta * edx.length();
        let ex = prev_x.lerp(x, alpha(dt, cutoff));
        self.prev = Some((ex, edx));
        ex
    }
}

pub fn alpha(dt: f32, cutoff: f32) -> f32 {
    let tau = 1.0 / (std::f32::consts::TAU * cutoff);
    1.0 / (1.0 + tau / dt)
}
