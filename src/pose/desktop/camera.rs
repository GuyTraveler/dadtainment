//! The webcam through Media Foundation's Source Reader, on a thread of its
//! own: the camera's native mode closest to 1280x720 at 30 fps (never
//! larger: a C920 asked for 1080p over DirectShow wedged until replugged),
//! uncompressed NV12 or YUY2 when the camera gives that at full rate, else
//! MJPG decoded by Media Foundation's own decoder. Every frame overwrites
//! the one before it in the hand-over slot, so inference always takes the
//! newest and a slow frame never queues the next ones behind it.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use windows::Win32::Media::DirectShow::{CameraControl_Flags_Manual, IAMCameraControl};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::core::{GUID, Interface, PWSTR};

/// A frame's pixel layout, rows packed top-down (`stride` bytes per row of
/// the first plane).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Y plane, then interleaved UV at half resolution.
    Nv12,
    /// Y0 U Y1 V per pixel pair.
    Yuy2,
    /// B G R X per pixel.
    Bgrx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subtype {
    Nv12,
    Yuy2,
    Mjpg,
    Other,
}

/// One mode the camera offers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    pub subtype: Subtype,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
}

/// The mode to open: the largest that fits `max_w` x `max_h` (never
/// larger), at `fps` or close to it, of the frame's shape; at the same size
/// and rate uncompressed beats MJPG (no decoding). A mode below 25 fps only
/// when there is no other (the C920's YUY2 at 720p is 10 fps).
pub fn choose(modes: &[Mode], max_w: u32, max_h: u32, fps: f32) -> Option<usize> {
    let wide =
        |m: &Mode| (m.width as f32 / m.height as f32 - max_w as f32 / max_h as f32).abs() < 0.05;
    let kind = |m: &Mode| match m.subtype {
        Subtype::Nv12 => 3,
        Subtype::Yuy2 => 2,
        Subtype::Mjpg => 1,
        Subtype::Other => 0,
    };
    modes
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m.width <= max_w && m.height <= max_h && m.subtype != Subtype::Other && m.width >= 320
        })
        .max_by_key(|(_, m)| {
            let fluid = m.fps >= fps.min(25.0);
            // Rate up to the one asked for counts; more is no better.
            let rate = (m.fps.min(fps) * 10.0) as u32;
            (fluid, wide(m), m.width * m.height, rate, kind(m))
        })
        .map(|(i, _)| i)
}

/// A camera frame as it arrived.
pub struct RawFrame {
    pub format: Format,
    pub width: usize,
    pub height: usize,
    /// Bytes per row of the first plane.
    pub stride: usize,
    pub data: Vec<u8>,
    /// Studio-swing YUV (16-235), as webcams send; false: full range.
    pub limited: bool,
    pub arrived: Instant,
    /// Capture (the driver's timestamp) to arrival here, when the driver
    /// stamps frames.
    pub capture_to_arrival: Option<Duration>,
    pub index: u64,
}

/// The newest frame, handed from the camera thread to inference.
#[derive(Default)]
pub struct Latest {
    slot: Mutex<Option<RawFrame>>,
    ready: Condvar,
    /// Frames from the camera, and frames overwritten before they were taken.
    pub frames: AtomicU32,
    pub dropped: AtomicU32,
    pub stop: AtomicBool,
}

impl Latest {
    pub fn put(&self, frame: RawFrame) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if slot.replace(frame).is_some() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
        self.frames.fetch_add(1, Ordering::Relaxed);
        self.ready.notify_one();
    }

    /// The newest frame, waiting up to `timeout` for one.
    pub fn take(&self, timeout: Duration) -> Option<RawFrame> {
        let slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let (mut slot, _) = self
            .ready
            .wait_timeout_while(slot, timeout, |s| s.is_none())
            .unwrap_or_else(|e| e.into_inner());
        slot.take()
    }
}

/// A capture device's name, in Media Foundation's order.
pub fn list() -> Result<Vec<String>, String> {
    com_init();
    Ok(devices()?.into_iter().map(|(name, _)| name).collect())
}

fn com_init() {
    // SAFETY: plain COM and Media Foundation start-up, once per thread
    // (repeats return S_FALSE and are harmless).
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let _ = MFStartup(MF_VERSION, MFSTARTUP_LITE);
    }
}

fn err(e: windows::core::Error) -> String {
    format!("{} ({:#010x})", e.message(), e.code().0)
}

fn devices() -> Result<Vec<(String, IMFActivate)>, String> {
    // SAFETY: Media Foundation calls with valid out pointers; the activate
    // array is taken over (each element moved out) and freed once.
    unsafe {
        let mut attrs = None;
        MFCreateAttributes(&mut attrs, 1).map_err(err)?;
        let attrs = attrs.ok_or("no attributes")?;
        attrs
            .SetGUID(
                &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
            )
            .map_err(err)?;
        let mut array: *mut Option<IMFActivate> = std::ptr::null_mut();
        let mut count = 0u32;
        MFEnumDeviceSources(&attrs, &mut array, &mut count).map_err(err)?;
        let mut out = Vec::new();
        if !array.is_null() {
            for item in std::slice::from_raw_parts_mut(array, count as usize) {
                if let Some(activate) = item.take() {
                    let mut name = PWSTR::null();
                    let mut len = 0u32;
                    let label = if activate
                        .GetAllocatedString(
                            &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME,
                            &mut name,
                            &mut len,
                        )
                        .is_ok()
                    {
                        let s = name.to_string().unwrap_or_default();
                        CoTaskMemFree(Some(name.0 as *const _));
                        s
                    } else {
                        String::from("(unnamed camera)")
                    };
                    out.push((label, activate));
                }
            }
            CoTaskMemFree(Some(array as *const _));
        }
        Ok(out)
    }
}

/// `which`: a device index in Media Foundation's order, or part of its name
/// ("C920"), case-insensitive.
fn pick(devices: &[(String, IMFActivate)], which: &str) -> Option<usize> {
    if let Ok(i) = which.trim().parse::<usize>() {
        return (i < devices.len()).then_some(i);
    }
    let w = which.trim().to_lowercase();
    devices
        .iter()
        .position(|(name, _)| name.to_lowercase().contains(&w))
}

fn subtype_of(g: &GUID) -> Subtype {
    if *g == MFVideoFormat_NV12 {
        Subtype::Nv12
    } else if *g == MFVideoFormat_YUY2 {
        Subtype::Yuy2
    } else if *g == MFVideoFormat_MJPG {
        Subtype::Mjpg
    } else {
        Subtype::Other
    }
}

fn split(v: u64) -> (u32, u32) {
    ((v >> 32) as u32, v as u32)
}

/// A media type's subtype, size and rate.
unsafe fn mode_of(t: &IMFMediaType) -> Option<Mode> {
    // SAFETY: attribute reads on a valid media type.
    unsafe {
        let subtype = subtype_of(&t.GetGUID(&MF_MT_SUBTYPE).ok()?);
        let (width, height) = split(t.GetUINT64(&MF_MT_FRAME_SIZE).ok()?);
        let (num, den) = split(t.GetUINT64(&MF_MT_FRAME_RATE).unwrap_or(0));
        Some(Mode {
            subtype,
            width,
            height,
            fps: if den > 0 {
                num as f32 / den as f32
            } else {
                0.0
            },
        })
    }
}

/// The open camera, read on the calling thread.
struct Reader {
    reader: IMFSourceReader,
    source: IMFMediaSource,
    format: Format,
    width: usize,
    height: usize,
    limited: bool,
    qpc_per_100ns: f64,
    /// Exposure priority to switch back on at close (DAD_CAMERA_KEEP_FPS).
    restore: Option<(IAMCameraControl, (i32, i32))>,
}

const STREAM: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
/// KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY (ksmedia.h): IAMCameraControl
/// passes property ids through to the driver.
const AUTO_EXPOSURE_PRIORITY: i32 = 19;

impl Reader {
    fn open(
        which: &str,
        max_w: u32,
        max_h: u32,
        fps: f32,
        keep_fps: bool,
    ) -> Result<(Reader, String), String> {
        com_init();
        let t0 = Instant::now();
        let mut devices = devices()?;
        if devices.is_empty() {
            return Err("no camera found".into());
        }
        let names: Vec<&str> = devices.iter().map(|(n, _)| n.as_str()).collect();
        bevy::log::info!("desktop camera: devices {names:?}");
        let i =
            pick(&devices, which).ok_or_else(|| format!("no camera {which:?} among {names:?}"))?;
        let (name, activate) = devices.swap_remove(i);
        // SAFETY: Media Foundation calls on objects it returned, with valid
        // out pointers.
        unsafe {
            let source: IMFMediaSource = activate.ActivateObject().map_err(err)?;
            let mut attrs = None;
            MFCreateAttributes(&mut attrs, 2).map_err(err)?;
            let attrs = attrs.ok_or("no attributes")?;
            // Frames as they come, no extra buffering.
            attrs.SetUINT32(&MF_LOW_LATENCY, 1).map_err(err)?;
            let reader = MFCreateSourceReaderFromMediaSource(&source, &attrs).map_err(err)?;
            reader
                .SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false)
                .map_err(err)?;
            reader.SetStreamSelection(STREAM, true).map_err(err)?;
            let mut modes = Vec::new();
            let mut types = Vec::new();
            for k in 0.. {
                let Ok(t) = reader.GetNativeMediaType(STREAM, k) else {
                    break;
                };
                if let Some(m) = mode_of(&t) {
                    modes.push(m);
                    types.push(t);
                }
            }
            let chosen = choose(&modes, max_w, max_h, fps)
                .ok_or_else(|| format!("{name}: no usable mode among {modes:?}"))?;
            let mode = modes[chosen];
            reader
                .SetCurrentMediaType(STREAM, None, &types[chosen])
                .map_err(err)?;
            if mode.subtype == Subtype::Mjpg {
                // Decoded by Media Foundation's MJPEG decoder: NV12 or YUY2.
                let mut decoded = false;
                for out in [MFVideoFormat_NV12, MFVideoFormat_YUY2] {
                    let t = MFCreateMediaType().map_err(err)?;
                    t.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                        .map_err(err)?;
                    t.SetGUID(&MF_MT_SUBTYPE, &out).map_err(err)?;
                    if reader.SetCurrentMediaType(STREAM, None, &t).is_ok() {
                        decoded = true;
                        break;
                    }
                }
                if !decoded {
                    return Err(format!(
                        "{name}: MJPG {}x{} cannot be decoded here",
                        mode.width, mode.height
                    ));
                }
            }
            // Opt-in: the camera keeps its frame rate in dim light (a darker
            // picture) instead of lengthening the exposure (a C920 drops to
            // 15 fps in a lamp-lit room). KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY
            // through the camera's DirectShow control interface; put back
            // when the camera closes (the setting outlives the process).
            let mut restore = None;
            let priority = if keep_fps {
                match source.cast::<IAMCameraControl>() {
                    Ok(control) => match {
                        let (mut value, mut flags) = (1i32, CameraControl_Flags_Manual.0);
                        let _ = control.Get(AUTO_EXPOSURE_PRIORITY, &mut value, &mut flags);
                        control
                            .Set(AUTO_EXPOSURE_PRIORITY, 0, CameraControl_Flags_Manual.0)
                            .map(|()| (value, flags))
                    } {
                        Ok(was) => {
                            restore = Some((control, was));
                            "; frame rate before exposure"
                        }
                        Err(_) => "; this camera cannot keep its frame rate in dim light",
                    },
                    Err(_) => "; no camera controls",
                }
            } else {
                ""
            };
            let current = reader.GetCurrentMediaType(STREAM).map_err(err)?;
            let out = mode_of(&current).ok_or("no current media type")?;
            let format = match out.subtype {
                Subtype::Nv12 => Format::Nv12,
                Subtype::Yuy2 => Format::Yuy2,
                _ if current.GetGUID(&MF_MT_SUBTYPE).ok() == Some(MFVideoFormat_RGB32) => {
                    Format::Bgrx
                }
                s => return Err(format!("{name}: unexpected output {s:?}")),
            };
            // Webcams send studio swing unless they say otherwise.
            let limited = current
                .GetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE)
                .map(|r| r as i32 != MFNominalRange_0_255.0)
                .unwrap_or(true);
            let mut freq = 0i64;
            let _ = QueryPerformanceFrequency(&mut freq);
            let what = format!(
                "{name}: {:?} {}x{} at {:.1} fps -> {:?} (of {} modes; opened in {} ms{priority})",
                mode.subtype,
                mode.width,
                mode.height,
                mode.fps,
                format,
                modes.len(),
                t0.elapsed().as_millis()
            );
            let reader = Reader {
                reader,
                source,
                format,
                width: out.width as usize,
                height: out.height as usize,
                limited,
                qpc_per_100ns: freq as f64 / 1e7,
                restore,
            };
            Ok((reader, what))
        }
    }

    /// The next frame (blocking), None at a stream tick; Err when the
    /// camera stopped.
    fn read(&mut self, index: u64) -> Result<Option<RawFrame>, String> {
        // SAFETY: a blocking ReadSample with valid out pointers; buffers
        // are locked and unlocked in pairs and copied out while locked.
        unsafe {
            let mut flags = 0u32;
            let mut sample = None;
            self.reader
                .ReadSample(STREAM, 0, None, Some(&mut flags), None, Some(&mut sample))
                .map_err(err)?;
            if flags & (MF_SOURCE_READERF_ERROR.0 as u32 | MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)
                != 0
            {
                return Err(format!("camera stopped (flags {flags:#x})"));
            }
            let Some(sample) = sample else {
                return Ok(None);
            };
            let arrived = Instant::now();
            // The driver's capture time, on the performance counter's clock.
            let capture_to_arrival = sample
                .GetUINT64(&MFSampleExtension_DeviceTimestamp)
                .ok()
                .and_then(|ts| {
                    let mut now = 0i64;
                    QueryPerformanceCounter(&mut now).ok()?;
                    let ago = (now as f64 / self.qpc_per_100ns - ts as f64) * 100e-9;
                    (0.0..2.0)
                        .contains(&ago)
                        .then(|| Duration::from_secs_f64(ago))
                });
            let buffer = sample.GetBufferByIndex(0).map_err(err)?;
            let (w, h) = (self.width, self.height);
            let (row, rows) = match self.format {
                Format::Nv12 => (w, h + h / 2),
                Format::Yuy2 => (w * 2, h),
                Format::Bgrx => (w * 4, h),
            };
            let mut data = vec![0u8; row * rows];
            if let Ok(b2) = buffer.cast::<IMF2DBuffer>() {
                let mut scan0 = std::ptr::null_mut();
                let mut pitch = 0i32;
                b2.Lock2D(&mut scan0, &mut pitch).map_err(err)?;
                for (y, out) in data.chunks_exact_mut(row).enumerate() {
                    let src = scan0.offset(y as isize * pitch as isize);
                    std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), row);
                }
                let _ = b2.Unlock2D();
            } else {
                let mut p = std::ptr::null_mut();
                let mut len = 0u32;
                buffer.Lock(&mut p, None, Some(&mut len)).map_err(err)?;
                let n = (len as usize).min(data.len());
                std::ptr::copy_nonoverlapping(p, data.as_mut_ptr(), n);
                let _ = buffer.Unlock();
            }
            Ok(Some(RawFrame {
                format: self.format,
                width: w,
                height: h,
                stride: row,
                data,
                limited: self.limited,
                arrived,
                capture_to_arrival,
                index,
            }))
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // SAFETY: stops the device so it is free for the next user.
        unsafe {
            if let Some((control, (value, flags))) = &self.restore {
                let _ = control.Set(AUTO_EXPOSURE_PRIORITY, *value, *flags);
            }
            let _ = self.source.Shutdown();
        }
    }
}

/// Opens camera `which` and delivers its frames into `latest` from a
/// thread of its own until `latest.stop`. Returns once the camera is open
/// (or failed to open), with what was opened.
pub fn start(
    which: &str,
    max_w: u32,
    max_h: u32,
    fps: f32,
    keep_fps: bool,
    latest: Arc<Latest>,
) -> Result<String, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    let which = which.to_string();
    std::thread::Builder::new()
        .name("desktop camera".into())
        .spawn(move || {
            let mut reader = match Reader::open(&which, max_w, max_h, fps, keep_fps) {
                Ok((r, what)) => {
                    let _ = tx.send(Ok(what));
                    r
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            let mut index = 0u64;
            while !latest.stop.load(Ordering::Relaxed) {
                match reader.read(index) {
                    Ok(Some(frame)) => {
                        index += 1;
                        latest.put(frame);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        bevy::log::warn!("desktop camera: {e}");
                        break;
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    rx.recv_timeout(Duration::from_secs(30))
        .map_err(|_| "the camera did not open within 30 s".to_string())?
}

/// A frame as packed RGBA (`width * 4` per row), into `out`.
pub fn to_rgba(f: &RawFrame, out: &mut Vec<u8>) -> bool {
    use yuv::{YuvBiPlanarImage, YuvConversionMode, YuvPackedImage, YuvRange, YuvStandardMatrix};
    let (w, h) = (f.width, f.height);
    out.resize(w * h * 4, 0);
    let range = if f.limited {
        YuvRange::Limited
    } else {
        YuvRange::Full
    };
    let matrix = YuvStandardMatrix::Bt601;
    match f.format {
        Format::Nv12 => {
            let (y, uv) = f.data.split_at(f.stride * h);
            let image = YuvBiPlanarImage {
                y_plane: y,
                y_stride: f.stride as u32,
                uv_plane: uv,
                uv_stride: f.stride as u32,
                width: w as u32,
                height: h as u32,
            };
            yuv::yuv_nv12_to_rgba(
                &image,
                out,
                (w * 4) as u32,
                range,
                matrix,
                YuvConversionMode::Fast,
            )
            .is_ok()
        }
        Format::Yuy2 => {
            let image = YuvPackedImage {
                yuy: &f.data,
                yuy_stride: f.stride as u32,
                width: w as u32,
                height: h as u32,
            };
            yuv::yuyv422_to_rgba(&image, out, (w * 4) as u32, range, matrix).is_ok()
        }
        Format::Bgrx => {
            for (row, o) in f
                .data
                .chunks_exact(f.stride)
                .zip(out.chunks_exact_mut(w * 4))
            {
                for (s, d) in row.chunks_exact(4).zip(o.chunks_exact_mut(4)) {
                    d.copy_from_slice(&[s[2], s[1], s[0], 255]);
                }
            }
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(subtype: Subtype, width: u32, height: u32, fps: f32) -> Mode {
        Mode {
            subtype,
            width,
            height,
            fps,
        }
    }

    #[test]
    fn chooses_720p_at_full_rate_never_larger() {
        // A C920's modes (abridged): YUY2 720p only at 10 fps, MJPG at 30.
        let modes = [
            m(Subtype::Yuy2, 640, 480, 30.0),
            m(Subtype::Yuy2, 1280, 720, 10.0),
            m(Subtype::Yuy2, 1920, 1080, 5.0),
            m(Subtype::Mjpg, 1920, 1080, 30.0),
            m(Subtype::Mjpg, 1280, 720, 30.0),
            m(Subtype::Mjpg, 640, 360, 30.0),
            m(Subtype::Yuy2, 640, 360, 30.0),
        ];
        assert_eq!(choose(&modes, 1280, 720, 30.0), Some(4));
        // Uncompressed at the same size and rate wins.
        let mut more = modes.to_vec();
        more.push(m(Subtype::Nv12, 1280, 720, 30.0));
        assert_eq!(choose(&more, 1280, 720, 30.0), Some(7));
        // 16:9 beats 4:3 of a larger area.
        let modes = [
            m(Subtype::Yuy2, 640, 480, 30.0),
            m(Subtype::Yuy2, 640, 360, 30.0),
        ];
        assert_eq!(choose(&modes, 1280, 720, 30.0), Some(1));
        // Only slow modes: the largest that fits.
        let modes = [
            m(Subtype::Yuy2, 1280, 720, 10.0),
            m(Subtype::Yuy2, 1920, 1080, 5.0),
        ];
        assert_eq!(choose(&modes, 1280, 720, 30.0), Some(0));
        // 60 fps is no better than 30 at the same size.
        let modes = [
            m(Subtype::Mjpg, 1280, 720, 60.0),
            m(Subtype::Nv12, 1280, 720, 30.0),
        ];
        assert_eq!(choose(&modes, 1280, 720, 30.0), Some(1));
        assert_eq!(
            choose(&[m(Subtype::Other, 1280, 720, 30.0)], 1280, 720, 30.0),
            None
        );
    }

    #[test]
    fn latest_keeps_only_the_newest() {
        let latest = Latest::default();
        let frame = |index| RawFrame {
            format: Format::Bgrx,
            width: 1,
            height: 1,
            stride: 4,
            data: vec![0; 4],
            limited: false,
            arrived: Instant::now(),
            capture_to_arrival: None,
            index,
        };
        latest.put(frame(1));
        latest.put(frame(2));
        assert_eq!(latest.take(Duration::ZERO).map(|f| f.index), Some(2));
        assert!(latest.take(Duration::from_millis(1)).is_none());
        assert_eq!(latest.dropped.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn yuv_formats_to_rgba() {
        let (w, h) = (4usize, 2usize);
        let frame = |format, stride, data: Vec<u8>, limited| RawFrame {
            format,
            width: w,
            height: h,
            stride,
            data,
            limited,
            arrived: Instant::now(),
            capture_to_arrival: None,
            index: 0,
        };
        let mut out = Vec::new();
        // Mid grey, no chroma: grey in every format.
        assert!(to_rgba(
            &frame(Format::Nv12, w, vec![128; w * h + w * h / 2], false),
            &mut out
        ));
        assert!(out.chunks_exact(4).all(|p| p[0].abs_diff(128) <= 2
            && p[1].abs_diff(128) <= 2
            && p[2].abs_diff(128) <= 2
            && p[3] == 255));
        assert!(to_rgba(
            &frame(Format::Yuy2, w * 2, vec![128; w * h * 2], false),
            &mut out
        ));
        assert!(
            out.chunks_exact(4)
                .all(|p| p[0].abs_diff(128) <= 2 && p[2].abs_diff(128) <= 2)
        );
        // Studio-swing white (235) is full white.
        let mut white = vec![235u8; w * h];
        white.extend(vec![128u8; w * h / 2]);
        assert!(to_rgba(&frame(Format::Nv12, w, white, true), &mut out));
        assert!(
            out.chunks_exact(4)
                .all(|p| p[0] >= 250 && p[1] >= 250 && p[2] >= 250)
        );
        let bgrx: Vec<u8> = (0..w * h).flat_map(|_| [10u8, 20, 30, 0]).collect();
        assert!(to_rgba(&frame(Format::Bgrx, w * 4, bgrx, false), &mut out));
        assert_eq!(&out[..4], &[30, 20, 10, 255]);
    }
}
