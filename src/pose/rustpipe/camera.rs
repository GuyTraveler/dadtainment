//! The rear camera through Android's NDK Camera2 C API: the same choice and
//! settings as PoseTracker.java's CameraX setup (the widest back camera,
//! the Samsung ultra-wide through the logical camera's lowest zoom ratio,
//! 640x360 YUV at 30 fps, latency-priority exposure), with frames handed
//! straight to a callback as native plane memory (no Java, no Bitmap).

use std::ffi::{CStr, CString, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use ndk_sys::*;

use crate::pose::exposure::{LatencyExposure, Settings};
use crate::pose::sampler::Yuv;

// The NDK's camera library (ndk-sys declares the functions, not the link).
#[link(name = "camera2ndk")]
unsafe extern "C" {}

/// One camera frame, valid during the callback.
pub struct Frame<'a> {
    pub yuv: Yuv<'a>,
    /// Sensor timestamp (start of exposure), in `clock` time.
    pub timestamp_ns: i64,
}

pub struct Config {
    /// A camera id to use instead of the widest back camera.
    pub camera_id: Option<String>,
    pub width: i32,
    pub height: i32,
    pub fps: i32,
    /// Latency-priority exposure cap (0: the camera's own auto-exposure).
    pub exposure_cap_ns: i64,
    /// Meter auto-exposure on where people are (pose/aim.rs), not the
    /// whole frame (`--es aemeter off` for the camera's own metering).
    pub metering: bool,
    /// Auto-exposure compensation, in the camera's steps (`--ei aecomp`;
    /// at most +-1 EV).
    pub ae_comp: i32,
    /// A step or two more (up to +1/3 EV) while bright lights are in the
    /// top of the picture over a dark room (`--ez aecompauto true`).
    pub ae_comp_auto: bool,
}

/// What the frame callback learns about the camera.
#[derive(Clone, Copy, Debug)]
pub struct Info {
    /// Degrees the sensor image needs (with the device's orientation) to be upright.
    pub sensor_orientation: i32,
    /// Timestamps are CLOCK_BOOTTIME (else unknown base).
    pub realtime_timestamps: bool,
}

type FrameFn = dyn FnMut(&Frame, &mut Controls) + Send;

/// Shared between the camera callbacks and the owner.
struct Shared {
    on_frame: Mutex<Box<FrameFn>>,
    controls: Mutex<Controls>,
}

/// Exposure state and the repeating request it updates.
pub struct Controls {
    session: *mut ACameraCaptureSession,
    request: *mut ACaptureRequest,
    exposure: Option<LatencyExposure>,
    capture_callbacks: ACameraCaptureSession_captureCallbacks,
    running: bool,
    log_every: u32,
    results: u32,
    pub latency_log: bool,
    /// Auto-exposure metering (see Config): the active array and stream
    /// sizes the region maps between, how many AE regions the camera
    /// takes, the region applied (active-array pixels).
    metering: bool,
    active: (i32, i32),
    stream: (i32, i32),
    max_ae_regions: i32,
    region: Option<[i32; 4]>,
    /// Exposure compensation: the range (steps), one step in EV, the base
    /// and the automatic extra, and the extra applied.
    comp_range: (i32, i32),
    comp_step: f32,
    comp_base: i32,
    comp_auto: bool,
    comp_extra: i32,
    /// Capture results until the camera's own report of the metering
    /// region and compensation is logged (0: nothing to log).
    report_in: u32,
}

// SAFETY: the NDK camera objects are thread-safe handles; access is
// serialized by the Mutex around Controls.
unsafe impl Send for Controls {}

impl Controls {
    /// The frame loop's brightness check (latency-priority exposure).
    pub fn on_frame_luma(&mut self, luma: impl FnOnce() -> f64) {
        if let Some(s) = self.exposure.as_mut().and_then(|e| e.on_frame(luma)) {
            self.apply(s);
        }
    }

    /// Meters auto-exposure on `region` (sensor-normalized x0, y0, x1, y1;
    /// pose/aim.rs), once per change. The camera's AE keeps its 30 fps
    /// target range, so the exposure time never passes the frame time.
    pub fn meter(&mut self, region: Option<[f32; 4]>) {
        let Some(region) =
            region.filter(|_| self.metering && self.max_ae_regions > 0 && self.active.0 > 0)
        else {
            return;
        };
        let r = crate::pose::aim::active_rect(region, self.active, self.stream);
        if self.region == Some(r) {
            return;
        }
        self.region = Some(r);
        let entry = [r[0], r[1], r[2], r[3], 1000];
        // SAFETY: request and session are live while the camera runs.
        unsafe {
            ACaptureRequest_setEntry_i32(
                self.request,
                acamera_metadata_tag::ACAMERA_CONTROL_AE_REGIONS.0,
                5,
                entry.as_ptr(),
            );
            if self.running {
                self.repeat();
            }
        }
        self.report_in = 15;
        bevy::log::info!(
            "rustpipe camera: auto-exposure metered on {:?} of the {}x{} active array (sensor-normalized {:.2?}; the people's part of the picture, pose/aim.rs)",
            r,
            self.active.0,
            self.active.1,
            region
        );
    }

    /// A reading of the picture's light (pose/aim.rs), a few times a
    /// second: the automatic compensation, if on, follows bright lights
    /// in the top of the picture (on at once, off once they're gone).
    pub fn light(&mut self, light: &crate::pose::aim::Light) {
        if !self.comp_auto || self.comp_step <= 0.0 {
            return;
        }
        let extra = if light.lights_over_dark() {
            // +1/3 EV, at least one step.
            ((1.0 / 3.0) / self.comp_step).round().max(1.0) as i32
        } else if light.upper_blown < 0.005 {
            0
        } else {
            self.comp_extra
        };
        if extra != self.comp_extra {
            self.comp_extra = extra;
            self.set_comp();
        }
    }

    /// Applies the base and automatic compensation, within +-1 EV and the
    /// camera's range.
    fn set_comp(&mut self) {
        let most = (1.0 / self.comp_step.max(1e-3)).round() as i32;
        let steps = (self.comp_base + self.comp_extra)
            .clamp(-most, most)
            .clamp(self.comp_range.0, self.comp_range.1);
        // SAFETY: as above.
        unsafe {
            ACaptureRequest_setEntry_i32(
                self.request,
                acamera_metadata_tag::ACAMERA_CONTROL_AE_EXPOSURE_COMPENSATION.0,
                1,
                &steps,
            );
            if self.running {
                self.repeat();
            }
        }
        self.report_in = 15;
        bevy::log::info!(
            "rustpipe camera: exposure compensation {steps} steps ({:+.2} EV)",
            steps as f32 * self.comp_step
        );
    }

    fn apply(&mut self, s: Settings) {
        // SAFETY: request and session are live while the camera runs.
        unsafe {
            let off = [
                acamera_metadata_enum_acamera_control_ae_mode::ACAMERA_CONTROL_AE_MODE_OFF.0 as u8,
            ];
            ACaptureRequest_setEntry_u8(
                self.request,
                acamera_metadata_tag::ACAMERA_CONTROL_AE_MODE.0,
                1,
                off.as_ptr(),
            );
            ACaptureRequest_setEntry_i64(
                self.request,
                acamera_metadata_tag::ACAMERA_SENSOR_EXPOSURE_TIME.0,
                1,
                &s.exposure_ns,
            );
            ACaptureRequest_setEntry_i32(
                self.request,
                acamera_metadata_tag::ACAMERA_SENSOR_SENSITIVITY.0,
                1,
                &s.iso,
            );
            ACaptureRequest_setEntry_i32(
                self.request,
                acamera_metadata_tag::ACAMERA_CONTROL_POST_RAW_SENSITIVITY_BOOST.0,
                1,
                &s.boost,
            );
            ACaptureRequest_setEntry_i64(
                self.request,
                acamera_metadata_tag::ACAMERA_SENSOR_FRAME_DURATION.0,
                1,
                &s.frame_ns,
            );
            if self.running {
                self.repeat();
            }
        }
    }

    /// (Re)submits the repeating request.
    unsafe fn repeat(&mut self) {
        let mut req = self.request;
        let mut seq = 0;
        let cb = &mut self.capture_callbacks as *mut _;
        // SAFETY: as above.
        let s = unsafe {
            ACameraCaptureSession_setRepeatingRequest(self.session, cb, 1, &mut req, &mut seq)
        };
        if s != camera_status_t::ACAMERA_OK {
            bevy::log::warn!("rustpipe camera: setRepeatingRequest failed ({})", s.0);
        }
    }
}

pub struct Camera {
    manager: *mut ACameraManager,
    device: *mut ACameraDevice,
    reader: *mut AImageReader,
    container: *mut ACaptureSessionOutputContainer,
    output: *mut ACaptureSessionOutput,
    target: *mut ACameraOutputTarget,
    shared: Arc<Shared>,
    pub info: Info,
    pub id: String,
    // Kept alive for the C side.
    _device_callbacks: Box<ACameraDevice_StateCallbacks>,
    _session_callbacks: Box<ACameraCaptureSession_stateCallbacks>,
    _listener: Box<AImageReader_ImageListener>,
}

// SAFETY: see Controls.
unsafe impl Send for Camera {}

fn ok(s: camera_status_t, what: &str) -> Result<(), String> {
    if s == camera_status_t::ACAMERA_OK {
        Ok(())
    } else {
        Err(format!("{what} failed ({})", s.0))
    }
}

fn media_ok(s: media_status_t, what: &str) -> Result<(), String> {
    if s == media_status_t::AMEDIA_OK {
        Ok(())
    } else {
        Err(format!("{what} failed ({})", s.0))
    }
}

/// A static-metadata entry, if present.
unsafe fn entry(
    meta: *const ACameraMetadata,
    tag: acamera_metadata_tag,
) -> Option<ACameraMetadata_const_entry> {
    let mut e: ACameraMetadata_const_entry = unsafe { std::mem::zeroed() };
    // SAFETY: meta is a live metadata object.
    (unsafe { ACameraMetadata_getConstEntry(meta, tag.0, &mut e) } == camera_status_t::ACAMERA_OK
        && e.count > 0)
        .then_some(e)
}

unsafe fn entry_i32(
    meta: *const ACameraMetadata,
    tag: acamera_metadata_tag,
    i: usize,
) -> Option<i32> {
    let e = unsafe { entry(meta, tag)? };
    (i < e.count as usize).then(|| unsafe { *e.data.i32_.add(i) })
}

unsafe fn entry_u8(meta: *const ACameraMetadata, tag: acamera_metadata_tag) -> Option<u8> {
    let e = unsafe { entry(meta, tag)? };
    Some(unsafe { *e.data.u8_ })
}

unsafe fn entry_i64(meta: *const ACameraMetadata, tag: acamera_metadata_tag) -> Option<i64> {
    let e = unsafe { entry(meta, tag)? };
    Some(unsafe { *e.data.i64_ })
}

unsafe fn entry_f32(
    meta: *const ACameraMetadata,
    tag: acamera_metadata_tag,
    i: usize,
) -> Option<f32> {
    let e = unsafe { entry(meta, tag)? };
    (i < e.count as usize).then(|| unsafe { *e.data.f.add(i) })
}

/// The back camera with the widest horizontal field of view (as
/// PoseTracker.widestCamera), or `wanted`.
unsafe fn pick_camera(
    manager: *mut ACameraManager,
    wanted: Option<&str>,
) -> Result<String, String> {
    let mut list: *mut ACameraIdList = null_mut();
    ok(
        unsafe { ACameraManager_getCameraIdList(manager, &mut list) },
        "getCameraIdList",
    )?;
    let ids: Vec<String> = unsafe {
        (0..(*list).numCameras as usize)
            .map(|i| {
                CStr::from_ptr(*(*list).cameraIds.add(i))
                    .to_string_lossy()
                    .into_owned()
            })
            .collect()
    };
    unsafe { ACameraManager_deleteCameraIdList(list) };
    if let Some(w) = wanted.filter(|w| ids.iter().any(|i| i == w)) {
        return Ok(w.to_string());
    }
    let mut best: Option<(f64, String)> = None;
    for id in &ids {
        let cid = CString::new(id.as_str()).map_err(|e| e.to_string())?;
        let mut meta: *mut ACameraMetadata = null_mut();
        if unsafe { ACameraManager_getCameraCharacteristics(manager, cid.as_ptr(), &mut meta) }
            != camera_status_t::ACAMERA_OK
        {
            continue;
        }
        let back = unsafe { entry_u8(meta, acamera_metadata_tag::ACAMERA_LENS_FACING) }
            == Some(acamera_metadata_enum_acamera_lens_facing::ACAMERA_LENS_FACING_BACK.0 as u8);
        let focal = unsafe {
            entry_f32(
                meta,
                acamera_metadata_tag::ACAMERA_LENS_INFO_AVAILABLE_FOCAL_LENGTHS,
                0,
            )
        };
        let sensor_w = unsafe {
            entry_f32(
                meta,
                acamera_metadata_tag::ACAMERA_SENSOR_INFO_PHYSICAL_SIZE,
                0,
            )
        };
        unsafe { ACameraMetadata_free(meta) };
        if let (true, Some(f), Some(sw)) = (back, focal, sensor_w) {
            let fov = 2.0 * (sw as f64 / (2.0 * f as f64)).atan();
            if best.as_ref().is_none_or(|b| fov > b.0) {
                best = Some((fov, id.clone()));
            }
        }
    }
    best.map(|b| b.1).ok_or_else(|| "no back camera".into())
}

unsafe extern "C" fn on_image(context: *mut c_void, reader: *mut AImageReader) {
    // SAFETY: context is the Arc<Shared> pointer the camera keeps alive.
    let shared = unsafe { &*(context as *const Shared) };
    let mut image: *mut AImage = null_mut();
    if unsafe { AImageReader_acquireLatestImage(reader, &mut image) } != media_status_t::AMEDIA_OK
        || image.is_null()
    {
        return;
    }
    let plane = |i: i32| -> Option<(&[u8], usize, usize)> {
        let (mut data, mut len, mut row, mut px) = (null_mut(), 0, 0, 0);
        unsafe {
            if AImage_getPlaneData(image, i, &mut data, &mut len) != media_status_t::AMEDIA_OK
                || AImage_getPlaneRowStride(image, i, &mut row) != media_status_t::AMEDIA_OK
                || AImage_getPlanePixelStride(image, i, &mut px) != media_status_t::AMEDIA_OK
            {
                return None;
            }
            Some((
                std::slice::from_raw_parts(data, len as usize),
                row as usize,
                px as usize,
            ))
        }
    };
    let (mut w, mut h, mut ts) = (0, 0, 0);
    unsafe {
        AImage_getWidth(image, &mut w);
        AImage_getHeight(image, &mut h);
        AImage_getTimestamp(image, &mut ts);
    }
    if let (Some(y), Some(mut u), Some(mut v)) = (plane(0), plane(1), plane(2)) {
        // Interleaved chroma (NV21 or NV12): the plane that starts first
        // ends one byte before the other's last byte, so as reported it is
        // one byte short of whole rows. Both lie in the same buffer: give
        // the first one the full interleaved extent, which is what SIMD
        // converters read (sampler.rs).
        if u.2 == 2 && v.2 == 2 {
            let (pu, pv) = (u.0.as_ptr() as usize, v.0.as_ptr() as usize);
            // SAFETY: the other plane's bytes lie within [first, first + other len + 1).
            unsafe {
                if pv + 1 == pu {
                    v.0 = std::slice::from_raw_parts(v.0.as_ptr(), v.0.len().max(u.0.len() + 1));
                } else if pu + 1 == pv {
                    u.0 = std::slice::from_raw_parts(u.0.as_ptr(), u.0.len().max(v.0.len() + 1));
                }
            }
        }
        let frame = Frame {
            yuv: Yuv {
                width: w as usize,
                height: h as usize,
                y: y.0,
                y_stride: y.1,
                u: u.0,
                v: v.0,
                uv_stride: u.1,
                uv_pixel: u.2,
            },
            timestamp_ns: ts,
        };
        if let (Ok(mut f), Ok(mut c)) = (shared.on_frame.lock(), shared.controls.lock()) {
            (f)(&frame, &mut c);
        }
    }
    unsafe { AImage_delete(image) };
}

unsafe extern "C" fn on_capture_completed(
    context: *mut c_void,
    _s: *mut ACameraCaptureSession,
    _r: *mut ACaptureRequest,
    result: *const ACameraMetadata,
) {
    // SAFETY: as on_image.
    let shared = unsafe { &*(context as *const Shared) };
    let Ok(mut c) = shared.controls.lock() else {
        return;
    };
    let exposure = unsafe { entry_i64(result, acamera_metadata_tag::ACAMERA_SENSOR_EXPOSURE_TIME) };
    let iso = unsafe { entry_i32(result, acamera_metadata_tag::ACAMERA_SENSOR_SENSITIVITY, 0) };
    let boost = unsafe {
        entry_i32(
            result,
            acamera_metadata_tag::ACAMERA_CONTROL_POST_RAW_SENSITIVITY_BOOST,
            0,
        )
    };
    c.results += 1;
    if c.report_in > 0 {
        c.report_in -= 1;
        if c.report_in == 0 {
            // What the camera says it used: the region it meters on (the
            // part inside its crop) and the compensation.
            let e = unsafe { entry(result, acamera_metadata_tag::ACAMERA_CONTROL_AE_REGIONS) };
            let regions: Vec<i32> = e
                .map(|e| {
                    (0..e.count as usize)
                        .map(|i| unsafe { *e.data.i32_.add(i) })
                        .collect()
                })
                .unwrap_or_default();
            let comp = unsafe {
                entry_i32(
                    result,
                    acamera_metadata_tag::ACAMERA_CONTROL_AE_EXPOSURE_COMPENSATION,
                    0,
                )
            };
            bevy::log::info!(
                "rustpipe camera reports: AE regions {regions:?}, compensation {comp:?}, exposure {:?} us, ISO {:?}",
                exposure.map(|e| e / 1000),
                iso
            );
        }
    }
    if c.latency_log && c.results.is_multiple_of(c.log_every) {
        bevy::log::info!(
            "rustpipe exposure {:?} us, ISO {:?}, boost {:?}",
            exposure.map(|e| e / 1000),
            iso,
            boost
        );
    }
    if let (Some(e), Some(i)) = (exposure, iso) {
        if let Some(s) = c.exposure.as_mut().and_then(|x| x.on_result(e, i, boost)) {
            c.apply(s);
        }
    }
}

unsafe extern "C" fn on_disconnected(_c: *mut c_void, _d: *mut ACameraDevice) {
    bevy::log::warn!("rustpipe camera: disconnected");
}

unsafe extern "C" fn on_error(_c: *mut c_void, _d: *mut ACameraDevice, e: i32) {
    bevy::log::warn!("rustpipe camera: error {e}");
}

unsafe extern "C" fn on_session_state(_c: *mut c_void, _s: *mut ACameraCaptureSession) {}

impl Camera {
    /// Opens the camera and starts streaming frames to `on_frame` (on the
    /// image reader's thread).
    pub fn open(config: &Config, on_frame: Box<FrameFn>) -> Result<Camera, String> {
        unsafe {
            let manager = ACameraManager_create();
            let id = pick_camera(manager, config.camera_id.as_deref())?;
            let cid = CString::new(id.as_str()).map_err(|e| e.to_string())?;
            let mut meta: *mut ACameraMetadata = null_mut();
            ok(
                ACameraManager_getCameraCharacteristics(manager, cid.as_ptr(), &mut meta),
                "getCameraCharacteristics",
            )?;
            let info = Info {
                sensor_orientation: entry_i32(meta, acamera_metadata_tag::ACAMERA_SENSOR_ORIENTATION, 0).unwrap_or(90),
                realtime_timestamps: entry_u8(meta, acamera_metadata_tag::ACAMERA_SENSOR_INFO_TIMESTAMP_SOURCE)
                    == Some(acamera_metadata_enum_acamera_sensor_info_timestamp_source::ACAMERA_SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME.0 as u8),
            };
            let iso_range = (
                entry_i32(
                    meta,
                    acamera_metadata_tag::ACAMERA_SENSOR_INFO_SENSITIVITY_RANGE,
                    0,
                )
                .unwrap_or(100),
                entry_i32(
                    meta,
                    acamera_metadata_tag::ACAMERA_SENSOR_INFO_SENSITIVITY_RANGE,
                    1,
                )
                .unwrap_or(1600),
            );
            let boost_max = entry_i32(
                meta,
                acamera_metadata_tag::ACAMERA_CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE,
                1,
            )
            .unwrap_or(100);
            let zoom_min = entry_f32(
                meta,
                acamera_metadata_tag::ACAMERA_CONTROL_ZOOM_RATIO_RANGE,
                0,
            );
            // Metering: the active array (left, top, width, height), AE
            // regions supported, the compensation range and step.
            let active = (
                entry_i32(
                    meta,
                    acamera_metadata_tag::ACAMERA_SENSOR_INFO_ACTIVE_ARRAY_SIZE,
                    2,
                )
                .unwrap_or(0),
                entry_i32(
                    meta,
                    acamera_metadata_tag::ACAMERA_SENSOR_INFO_ACTIVE_ARRAY_SIZE,
                    3,
                )
                .unwrap_or(0),
            );
            let max_ae_regions =
                entry_i32(meta, acamera_metadata_tag::ACAMERA_CONTROL_MAX_REGIONS, 0).unwrap_or(0);
            let comp_range = (
                entry_i32(
                    meta,
                    acamera_metadata_tag::ACAMERA_CONTROL_AE_COMPENSATION_RANGE,
                    0,
                )
                .unwrap_or(0),
                entry_i32(
                    meta,
                    acamera_metadata_tag::ACAMERA_CONTROL_AE_COMPENSATION_RANGE,
                    1,
                )
                .unwrap_or(0),
            );
            let comp_step = entry(
                meta,
                acamera_metadata_tag::ACAMERA_CONTROL_AE_COMPENSATION_STEP,
            )
            .map(|e| {
                let r = *e.data.r;
                if r.denominator != 0 {
                    r.numerator as f32 / r.denominator as f32
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
            ACameraMetadata_free(meta);

            let shared = Arc::new(Shared {
                on_frame: Mutex::new(on_frame),
                controls: Mutex::new(Controls {
                    session: null_mut(),
                    request: null_mut(),
                    exposure: (config.exposure_cap_ns > 0).then(|| {
                        LatencyExposure::new(
                            config.exposure_cap_ns,
                            1_000_000_000 / config.fps as i64,
                            iso_range.0,
                            iso_range.1,
                            // Up to 8x digital gain (as PoseTracker).
                            boost_max.min(800),
                        )
                    }),
                    capture_callbacks: std::mem::zeroed(),
                    running: false,
                    log_every: 60,
                    results: 0,
                    latency_log: false,
                    metering: config.metering,
                    active,
                    stream: (config.width, config.height),
                    max_ae_regions,
                    region: None,
                    comp_range,
                    comp_step,
                    comp_base: config.ae_comp,
                    comp_auto: config.ae_comp_auto,
                    comp_extra: 0,
                    report_in: 0,
                }),
            });
            let ctx = Arc::as_ptr(&shared) as *mut c_void;

            let mut device_callbacks = Box::new(ACameraDevice_StateCallbacks {
                context: ctx,
                onDisconnected: Some(on_disconnected),
                onError: Some(on_error),
            });
            let mut device: *mut ACameraDevice = null_mut();
            ok(
                ACameraManager_openCamera(
                    manager,
                    cid.as_ptr(),
                    &mut *device_callbacks,
                    &mut device,
                ),
                "openCamera",
            )?;

            let mut reader: *mut AImageReader = null_mut();
            media_ok(
                AImageReader_new(
                    config.width,
                    config.height,
                    AIMAGE_FORMATS::AIMAGE_FORMAT_YUV_420_888.0 as i32,
                    3,
                    &mut reader,
                ),
                "AImageReader_new",
            )?;
            let mut listener = Box::new(AImageReader_ImageListener {
                context: ctx,
                onImageAvailable: Some(on_image),
            });
            media_ok(
                AImageReader_setImageListener(reader, &mut *listener),
                "setImageListener",
            )?;
            let mut window: *mut ANativeWindow = null_mut();
            media_ok(AImageReader_getWindow(reader, &mut window), "getWindow")?;

            let mut container: *mut ACaptureSessionOutputContainer = null_mut();
            ok(
                ACaptureSessionOutputContainer_create(&mut container),
                "outputContainer",
            )?;
            let mut output: *mut ACaptureSessionOutput = null_mut();
            ok(
                ACaptureSessionOutput_create(window, &mut output),
                "sessionOutput",
            )?;
            ok(
                ACaptureSessionOutputContainer_add(container, output),
                "container add",
            )?;
            let mut target: *mut ACameraOutputTarget = null_mut();
            ok(
                ACameraOutputTarget_create(window, &mut target),
                "outputTarget",
            )?;
            // CameraX's ImageAnalysis-only binding uses the preview template.
            let mut request: *mut ACaptureRequest = null_mut();
            ok(
                ACameraDevice_createCaptureRequest(
                    device,
                    ACameraDevice_request_template::TEMPLATE_PREVIEW,
                    &mut request,
                ),
                "createCaptureRequest",
            )?;
            ok(ACaptureRequest_addTarget(request, target), "addTarget")?;
            // Auto-exposure otherwise settles on 24 fps indoors.
            let fps = [config.fps, config.fps];
            ACaptureRequest_setEntry_i32(
                request,
                acamera_metadata_tag::ACAMERA_CONTROL_AE_TARGET_FPS_RANGE.0,
                2,
                fps.as_ptr(),
            );
            // Samsung exposes the ultra-wide lens through the main logical
            // camera as zoom ratios below 1.0; zooming all the way out selects it.
            if let Some(z) = zoom_min.filter(|&z| z < 1.0) {
                ACaptureRequest_setEntry_float(
                    request,
                    acamera_metadata_tag::ACAMERA_CONTROL_ZOOM_RATIO.0,
                    1,
                    &z,
                );
                bevy::log::info!("rustpipe camera: zoomed out to {z}x (ultra-wide)");
            }

            let mut session_callbacks = Box::new(ACameraCaptureSession_stateCallbacks {
                context: ctx,
                onClosed: Some(on_session_state),
                onReady: Some(on_session_state),
                onActive: Some(on_session_state),
            });
            let mut session: *mut ACameraCaptureSession = null_mut();
            ok(
                ACameraDevice_createCaptureSession(
                    device,
                    container,
                    &*session_callbacks,
                    &mut session,
                ),
                "createCaptureSession",
            )?;
            {
                let mut c = shared.controls.lock().map_err(|e| e.to_string())?;
                c.session = session;
                c.request = request;
                c.capture_callbacks.context = ctx;
                c.capture_callbacks.onCaptureCompleted = Some(on_capture_completed);
                if c.comp_base != 0 && comp_step > 0.0 {
                    c.set_comp();
                }
                c.running = true;
                c.repeat();
            }
            bevy::log::info!(
                "rustpipe camera: metering {} (active array {}x{}, AE regions up to {max_ae_regions}), compensation {:?} steps of {comp_step:.3} EV, base {}, automatic {}",
                if config.metering {
                    "on the people's part of the picture"
                } else {
                    "the camera's own"
                },
                active.0,
                active.1,
                comp_range,
                config.ae_comp,
                config.ae_comp_auto
            );
            let _ = &mut session_callbacks;
            bevy::log::info!(
                "rustpipe camera {id}: {}x{} YUV at {} fps, sensor orientation {}, ISO {iso_range:?}, boost max {boost_max}, realtime timestamps {}",
                config.width,
                config.height,
                config.fps,
                info.sensor_orientation,
                info.realtime_timestamps
            );
            Ok(Camera {
                manager,
                device,
                reader,
                container,
                output,
                target,
                shared,
                info,
                id,
                _device_callbacks: device_callbacks,
                _session_callbacks: session_callbacks,
                _listener: listener,
            })
        }
    }

    pub fn set_latency_log(&self, on: bool) {
        if let Ok(mut c) = self.shared.controls.lock() {
            c.latency_log = on;
        }
    }

    /// Thermal pause: no frames (and no inference) until resumed.
    pub fn pause(&self) {
        if let Ok(mut c) = self.shared.controls.lock() {
            if c.running {
                c.running = false;
                // SAFETY: the session is live.
                unsafe { ACameraCaptureSession_stopRepeating(c.session) };
            }
        }
    }

    pub fn resume(&self) {
        if let Ok(mut c) = self.shared.controls.lock() {
            if !c.running {
                c.running = true;
                // SAFETY: the session is live.
                unsafe { c.repeat() };
            }
        }
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        // SAFETY: tearing down in reverse order of creation; the session's
        // repeating request stops before the device and reader go.
        unsafe {
            let (session, request) = match self.shared.controls.lock() {
                Ok(mut c) => {
                    c.running = false;
                    (
                        std::mem::replace(&mut c.session, null_mut()),
                        std::mem::replace(&mut c.request, null_mut()),
                    )
                }
                Err(_) => (null_mut(), null_mut()),
            };
            if !session.is_null() {
                ACameraCaptureSession_stopRepeating(session);
                ACameraCaptureSession_close(session);
            }
            ACameraDevice_close(self.device);
            if !request.is_null() {
                ACaptureRequest_free(request);
            }
            ACameraOutputTarget_free(self.target);
            ACaptureSessionOutputContainer_free(self.container);
            ACaptureSessionOutput_free(self.output);
            AImageReader_delete(self.reader);
            ACameraManager_delete(self.manager);
        }
    }
}
