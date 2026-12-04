//! Render scale: the game draws into fewer pixels
//! than the window has, and the compositor scales them up while it
//! composes the window anyway: at 3/4 size the S21 FE's GPU did ~20% less
//! work for a picture that is hard to tell apart on a TV; 2/3 while the
//! phone is warm (the thermal guard's level 1). `--ef renderscale 1` draws
//! at full size.
//!
//! With the Java host this was SurfaceView.setFixedSize. Without it, the
//! window's buffers are sized with ANativeWindow_setBuffersGeometry ("if
//! these are different than the window's physical size, then its buffer
//! will be scaled to match that size when compositing it to the screen")
//! and Bevy's surface is configured at the same size.
//!
//! A NativeActivity's surface also covers DeX's caption bar (the Java host's
//! SurfaceView sat below it): the game camera draws into the content rect's
//! part of the surface only, so the caption hides nothing of the game.

use bevy::prelude::*;

pub const RENDER_SCALE: f32 = 0.75;
pub const WARM_RENDER_SCALE: f32 = 0.667;

/// The buffers' size over the window's, per axis (f32 bits; 1.0 until set).
static TOUCH_SCALE: [std::sync::atomic::AtomicU32; 2] = [
    std::sync::atomic::AtomicU32::new(0x3F80_0000),
    std::sync::atomic::AtomicU32::new(0x3F80_0000),
];

/// What turns a touch's position into the game window's: Android reports
/// touches in the window's own pixels, while Bevy's window is the smaller
/// buffers' size (gesture.rs's Pointer). 1 x 1 off the phone.
pub fn touch_scale() -> Vec2 {
    use std::sync::atomic::Ordering::Relaxed;
    Vec2::new(
        f32::from_bits(TOUCH_SCALE[0].load(Relaxed)),
        f32::from_bits(TOUCH_SCALE[1].load(Relaxed)),
    )
}

/// The touch scale for buffers of `buffer` size covering a `window`.
pub fn touch_scale_for(buffer: (u32, u32), window: (u32, u32)) -> Vec2 {
    let axis = |b: u32, w: u32| {
        if b == 0 || w == 0 {
            1.0
        } else {
            b as f32 / w as f32
        }
    };
    Vec2::new(axis(buffer.0, window.0), axis(buffer.1, window.1))
}

/// The buffer size for a window of `w` x `h` at `scale` (even sizes;
/// None = draw at the window's own size).
pub fn scaled(w: u32, h: u32, scale: f32) -> Option<(u32, u32)> {
    if scale >= 1.0 || w == 0 || h == 0 {
        return None;
    }
    let s = |v: u32| ((v as f32 * scale).round() as u32 & !1).max(2);
    Some((s(w), s(h)))
}

/// Where the content rect (`left, top, right, bottom` in window pixels)
/// lies in buffers of `buffer` size covering a `window`: the game camera's
/// viewport as (x, y, width, height). None: the content fills the window.
pub fn content_viewport(
    buffer: (u32, u32),
    window: (u32, u32),
    rect: (i32, i32, i32, i32),
) -> Option<(u32, u32, u32, u32)> {
    let (l, t, r, b) = rect;
    // (An empty rect: not known yet.)
    if window.0 == 0
        || window.1 == 0
        || r <= l
        || b <= t
        || (l, t) == (0, 0) && (r, b) == (window.0 as i32, window.1 as i32)
    {
        return None;
    }
    let (sx, sy) = (
        buffer.0 as f32 / window.0 as f32,
        buffer.1 as f32 / window.1 as f32,
    );
    let x = ((l.max(0) as f32 * sx).round() as u32).min(buffer.0 - 1);
    let y = ((t.max(0) as f32 * sy).round() as u32).min(buffer.1 - 1);
    let w = ((r.min(window.0 as i32) as f32 * sx).round() as u32)
        .saturating_sub(x)
        .max(1);
    let h = ((b.min(window.1 as i32) as f32 * sy).round() as u32)
        .saturating_sub(y)
        .max(1);
    Some((x, y, w.min(buffer.0 - x), h.min(buffer.1 - y)))
}

pub struct RenderScalePlugin;

impl Plugin for RenderScalePlugin {
    fn build(&self, app: &mut App) {
        #[cfg(target_os = "android")]
        app.add_systems(First, android::apply);
        #[cfg(not(target_os = "android"))]
        let _ = app;
    }
}

#[cfg(target_os = "android")]
mod android {
    use super::*;
    use bevy::render::camera::{RenderTarget, Viewport};
    use bevy::window::{PrimaryWindow, WindowRef, WindowResized};

    unsafe extern "C" {
        fn ANativeWindow_setBuffersGeometry(
            window: *mut std::ffi::c_void,
            width: i32,
            height: i32,
            format: i32,
        ) -> i32;
    }

    #[derive(Default)]
    pub struct Applied {
        window: usize,
        rect: (i32, i32, i32, i32),
        scale: f32,
        /// Buffer size, and the game's viewport within it.
        size: (u32, u32),
        viewport: Option<(u32, u32, u32, u32)>,
        base: Option<f32>,
    }

    pub fn apply(
        mut windows: Query<(Entity, &mut Window), With<PrimaryWindow>>,
        mut cameras: Query<&mut Camera, With<Camera2d>>,
        mut resized: EventWriter<WindowResized>,
        mut applied: Local<Applied>,
    ) {
        let Some(app) = bevy::window::ANDROID_APP.get() else {
            return;
        };
        let Some(native) = app.native_window() else {
            return;
        };
        let base = *applied
            .base
            .get_or_insert_with(|| super::super::host::float_or("renderscale", RENDER_SCALE));
        let scale = if crate::thermal::level() >= 1 {
            base.min(WARM_RENDER_SCALE)
        } else {
            base
        };
        let r = app.content_rect();
        let rect = (r.left, r.top, r.right, r.bottom);
        let ptr = native.ptr().as_ptr() as usize;
        if ptr != applied.window || rect != applied.rect || scale != applied.scale {
            // The whole window's size (the buffers' size changes with the
            // geometry set here, so it is asked of the window manager).
            let window = super::super::host::window_size().unwrap_or((
                (r.right - r.left).max(0) as u32,
                (r.bottom - r.top).max(0) as u32,
            ));
            let target = scaled(window.0, window.1, scale);
            let (bw, bh) = target.map_or((0, 0), |(a, b)| (a as i32, b as i32));
            // SAFETY: a live window from android-activity; 0 x 0 restores
            // the window's own size, format 0 keeps the format.
            unsafe { ANativeWindow_setBuffersGeometry(ptr as *mut std::ffi::c_void, bw, bh, 0) };
            applied.size = target.unwrap_or(window);
            applied.viewport = content_viewport(applied.size, window, rect);
            let touch = touch_scale_for(applied.size, window);
            for (slot, v) in TOUCH_SCALE.iter().zip([touch.x, touch.y]) {
                slot.store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            info!(
                "render scale: {scale:.3} of {}x{} -> {:?}, content {rect:?} -> viewport {:?}",
                window.0, window.1, target, applied.viewport
            );
            applied.window = ptr;
            applied.rect = rect;
            applied.scale = scale;
        }
        // Bevy's surface at the buffers' size (winit reports the window's).
        // Without change detection: bevy_winit would "resize" the window
        // back (on Android it answers any size request with the display's
        // size). The surface follows the extracted size every frame; the
        // event updates the cameras and UI.
        let (sw, sh) = applied.size;
        if sw == 0 || sh == 0 {
            return;
        }
        for (entity, mut window) in &mut windows {
            if window.resolution.physical_width() != sw || window.resolution.physical_height() != sh
            {
                let window = window.bypass_change_detection();
                window.resolution.set_physical_resolution(sw, sh);
                resized.send(WindowResized {
                    window: entity,
                    width: window.resolution.width(),
                    height: window.resolution.height(),
                });
            }
        }
        let viewport = applied.viewport.map(|(x, y, w, h)| Viewport {
            physical_position: UVec2::new(x, y),
            physical_size: UVec2::new(w, h),
            ..default()
        });
        for mut camera in &mut cameras {
            if !matches!(camera.target, RenderTarget::Window(WindowRef::Primary)) {
                continue;
            }
            let same = match (&camera.viewport, &viewport) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.physical_position == b.physical_position && a.physical_size == b.physical_size
                }
                _ => false,
            };
            if !same {
                camera.viewport = viewport.clone();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_quarters_of_a_tv_window() {
        assert_eq!(scaled(1920, 1040, RENDER_SCALE), Some((1440, 780)));
        assert_eq!(scaled(1920, 1040, WARM_RENDER_SCALE), Some((1280, 694)));
        assert_eq!(scaled(1920, 1040, 1.0), None);
    }

    #[test]
    fn viewport_below_the_caption() {
        // A maximized DeX window: a 40 px caption over a 1920 x 1080 surface.
        assert_eq!(
            content_viewport((1440, 810), (1920, 1080), (0, 40, 1920, 1080)),
            Some((0, 30, 1440, 780))
        );
        assert_eq!(
            content_viewport((1920, 1080), (1920, 1080), (0, 40, 1920, 1080)),
            Some((0, 40, 1920, 1040))
        );
        assert_eq!(
            content_viewport((1440, 810), (1920, 1080), (0, 0, 1920, 1080)),
            None
        );
    }

    #[test]
    fn touches_scale_to_the_smaller_buffers() {
        // A tap at the window's centre lands at the buffers' centre.
        let s = touch_scale_for((1440, 810), (1920, 1080));
        assert_eq!(Vec2::new(960.0, 540.0) * s, Vec2::new(720.0, 405.0));
        assert_eq!(touch_scale_for((1920, 1080), (1920, 1080)), Vec2::ONE);
        assert_eq!(touch_scale_for((0, 0), (1920, 1080)), Vec2::ONE);
    }
}
