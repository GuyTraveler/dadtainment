//! Recordings of camera frames, for benchmarks and comparisons on identical
//! footage (ports of ReplaySource, FrameRecorder and ResultLog.java; the
//! same files, so recordings made before still play):
//!
//! - a recording is a folder of `frame_00000.jpg` ... (raw camera frames, as
//!   captured, before rotation), `frames.csv` (`index,timestamp_ms,
//!   rotation,width,height`) and `poses.csv` (`timestamp_ms,pose_count,
//!   x,y,visibility,...`, upright normalized);
//! - `--es replay <dir>` plays one in real time (looping) instead of the
//!   live image, while the camera keeps running (benchmarks then cost what
//!   play costs); `--ei replayfirst/replaycount` preloads a window of it at
//!   half resolution (count 0 decodes each frame as it plays, which adds
//!   CPU work per frame);
//! - the results per replayed frame go to `results/<tag>.csv`
//!   (`frame_index,pose_count,x,y,visibility,...`) for accuracy scores;
//! - `--ei record <seconds>` records frames and poses.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const FPS: u64 = 30;
const JPEG_QUALITY: u8 = 90;
/// Frames waiting to be written; beyond this new frames are dropped.
const MAX_PENDING: usize = 45;

/// An RGBA image.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

pub fn decode_jpeg(bytes: &[u8]) -> Result<Image, String> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let mut decoder = JpegDecoder::new_with_options(
        bytes,
        DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA),
    );
    let rgba = decoder.decode().map_err(|e| format!("{e:?}"))?;
    let (width, height) = decoder.dimensions().ok_or("no dimensions")?;
    Ok(Image {
        width,
        height,
        rgba,
    })
}

/// Half size, each pixel the mean of 2x2 (as Android's decoder at
/// inSampleSize 2).
pub fn half(img: &Image) -> Image {
    let (w, h) = (img.width / 2, img.height / 2);
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            for c in 0..4 {
                let at = |yy: usize, xx: usize| img.rgba[(yy * img.width + xx) * 4 + c] as u32;
                let s = at(2 * y, 2 * x)
                    + at(2 * y, 2 * x + 1)
                    + at(2 * y + 1, 2 * x)
                    + at(2 * y + 1, 2 * x + 1);
                rgba[(y * w + x) * 4 + c] = ((s + 2) / 4) as u8;
            }
        }
    }
    Image {
        width: w,
        height: h,
        rgba,
    }
}

/// A replayed frame.
pub struct ReplayFrame<'a> {
    pub index: u32,
    pub rotation: u32,
    pub image: std::borrow::Cow<'a, Image>,
}

pub struct ReplaySource {
    dir: PathBuf,
    /// (index, rotation) per frame played.
    frames: Vec<(u32, u32)>,
    /// Decoded up front (preload mode), parallel to `frames`.
    preloaded: Vec<Image>,
    start: Option<Instant>,
    pub decode_ns: u64,
}

/// `frames.csv`: index and rotation of each frame (the header skipped).
fn parse_frames(csv: &str, first: u32, count: u32) -> Vec<(u32, u32)> {
    csv.lines()
        .skip(1)
        .filter_map(|line| {
            let mut f = line.split(',');
            let index = f.next()?.trim().parse().ok()?;
            let rotation = f.nth(1)?.trim().parse().ok()?;
            (count == 0 || (index >= first && index < first + count)).then_some((index, rotation))
        })
        .collect()
}

impl ReplaySource {
    pub fn open(dir: &Path, first: u32, count: u32) -> Result<ReplaySource, String> {
        let csv = std::fs::read_to_string(dir.join("frames.csv"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let frames = parse_frames(&csv, first, count);
        if frames.is_empty() {
            return Err(format!("no frames in {}", dir.display()));
        }
        let mut source = ReplaySource {
            dir: dir.to_path_buf(),
            frames,
            preloaded: Vec::new(),
            start: None,
            decode_ns: 0,
        };
        if count > 0 {
            // Half resolution (640x360) keeps ~300 frames to ~280 MB.
            for &(index, _) in &source.frames {
                let bytes = std::fs::read(source.frame_file(index)).map_err(|e| e.to_string())?;
                source.preloaded.push(half(&decode_jpeg(&bytes)?));
            }
        }
        bevy::log::info!(
            "ReplaySource: replaying {} frames from {}{}",
            source.frames.len(),
            dir.display(),
            if count > 0 {
                " (preloaded at half resolution)"
            } else {
                ""
            }
        );
        Ok(source)
    }

    fn frame_file(&self, index: u32) -> PathBuf {
        self.dir.join(format!("frame_{index:05}.jpg"))
    }

    /// The recorded frame for the current moment (paced by the clock, looping).
    pub fn next(&mut self) -> Option<ReplayFrame<'_>> {
        let start = *self.start.get_or_insert_with(Instant::now);
        let i =
            (start.elapsed().as_millis() as u64 * FPS / 1000 % self.frames.len() as u64) as usize;
        let (index, rotation) = self.frames[i];
        if !self.preloaded.is_empty() {
            return Some(ReplayFrame {
                index,
                rotation,
                image: std::borrow::Cow::Borrowed(&self.preloaded[i]),
            });
        }
        let t0 = Instant::now();
        let image = std::fs::read(self.frame_file(index))
            .ok()
            .and_then(|b| decode_jpeg(&b).ok())?;
        self.decode_ns += t0.elapsed().as_nanos() as u64;
        Some(ReplayFrame {
            index,
            rotation,
            image: std::borrow::Cow::Owned(image),
        })
    }
}

/// A line of floats as `prefix,count,v,v,...`.
fn pose_line(prefix: impl std::fmt::Display, count: usize, data: &[f32]) -> String {
    let mut line = format!("{prefix},{count}");
    for v in data {
        line.push(',');
        line.push_str(&v.to_string());
    }
    line.push('\n');
    line
}

/// Writes lines to a file on a thread of its own (results per replayed frame).
pub struct ResultLog {
    tx: mpsc::Sender<String>,
}

impl ResultLog {
    pub fn create(path: PathBuf) -> Option<ResultLog> {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut out = std::io::BufWriter::new(std::fs::File::create(&path).ok()?);
        bevy::log::info!("ResultLog: logging results to {}", path.display());
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::Builder::new()
            .name("ResultLog".into())
            .spawn(move || {
                while let Ok(line) = rx.recv() {
                    let _ = out.write_all(line.as_bytes());
                    let _ = out.flush();
                }
            })
            .ok()?;
        Some(ResultLog { tx })
    }

    pub fn log(&self, frame_index: u32, data: &[f32], count: usize) {
        let _ = self.tx.send(pose_line(frame_index, count, data));
    }
}

enum Job {
    Frame {
        index: usize,
        image: Image,
        timestamp_ms: u64,
        rotation: u32,
    },
    Poses(String),
    Finish {
        frames: usize,
        dropped: usize,
    },
}

/// Records raw frames and the live poses (FrameRecorder.java's format).
pub struct FrameRecorder {
    tx: mpsc::Sender<Job>,
    pending: Arc<AtomicUsize>,
    end_ms: u64,
    index: usize,
    dropped: usize,
    active: bool,
}

impl FrameRecorder {
    /// Records for `seconds` into `<root>/recordings/<YYYYMMDD_HHMMSS>`.
    pub fn start(root: &Path, seconds: u32, now_ms: u64) -> Option<FrameRecorder> {
        let dir = root.join("recordings").join(timestamp_name());
        std::fs::create_dir_all(&dir).ok()?;
        let mut frames_csv = std::fs::File::create(dir.join("frames.csv")).ok()?;
        let _ = frames_csv.write_all(b"index,timestamp_ms,rotation,width,height\n");
        let mut poses_csv = std::fs::File::create(dir.join("poses.csv")).ok()?;
        bevy::log::info!("FrameRecorder: recording {seconds} s to {}", dir.display());
        let pending = Arc::new(AtomicUsize::new(0));
        let pending_w = pending.clone();
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("FrameRecorder".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        Job::Frame { index, image, timestamp_ms, rotation } => {
                            let file = dir.join(format!("frame_{index:05}.jpg"));
                            let written = jpeg_encoder::Encoder::new_file(&file, JPEG_QUALITY)
                                .map_err(|e| e.to_string())
                                .and_then(|enc| {
                                    enc.encode(&image.rgba, image.width as u16, image.height as u16, jpeg_encoder::ColorType::Rgba).map_err(|e| e.to_string())
                                });
                            match written {
                                Ok(()) => {
                                    let _ = writeln!(frames_csv, "{index},{timestamp_ms},{rotation},{},{}", image.width, image.height);
                                }
                                Err(e) => bevy::log::warn!("FrameRecorder: frame {index} not written: {e}"),
                            }
                            pending_w.fetch_sub(1, Ordering::Relaxed);
                        }
                        Job::Poses(line) => {
                            let _ = poses_csv.write_all(line.as_bytes());
                        }
                        Job::Finish { frames, dropped } => {
                            bevy::log::info!("FrameRecorder: recording finished: {frames} frames, {dropped} dropped, in {}", dir.display());
                            break;
                        }
                    }
                }
            })
            .ok()?;
        Some(FrameRecorder {
            tx,
            pending,
            end_ms: now_ms + seconds as u64 * 1000,
            index: 0,
            dropped: 0,
            active: true,
        })
    }

    /// Queues a raw frame (before rotation).
    pub fn offer_frame(&mut self, image: &Image, timestamp_ms: u64, rotation: u32) {
        if !self.active {
            return;
        }
        if timestamp_ms >= self.end_ms {
            self.active = false;
            let _ = self.tx.send(Job::Finish {
                frames: self.index,
                dropped: self.dropped,
            });
            return;
        }
        if self.pending.load(Ordering::Relaxed) >= MAX_PENDING {
            self.dropped += 1;
            return;
        }
        self.pending.fetch_add(1, Ordering::Relaxed);
        let index = self.index;
        self.index += 1;
        let _ = self.tx.send(Job::Frame {
            index,
            image: image.clone(),
            timestamp_ms,
            rotation,
        });
    }

    /// The live poses for a frame.
    pub fn offer_poses(&self, timestamp_ms: u64, data: &[f32], count: usize) {
        if self.active {
            let _ = self
                .tx
                .send(Job::Poses(pose_line(timestamp_ms, count, data)));
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }
}

/// Seconds east of UTC in the phone's time zone at `secs` (0 if unknown).
fn utc_offset(secs: i64) -> i64 {
    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        // struct tm (bionic, glibc, macOS) with its tm_gmtoff extension.
        #[repr(C)]
        struct Tm {
            fields: [std::ffi::c_int; 9],
            gmtoff: std::ffi::c_long,
            zone: *const std::ffi::c_char,
        }
        unsafe extern "C" {
            fn localtime_r(t: *const i64, tm: *mut Tm) -> *mut Tm;
        }
        let mut tm = Tm {
            fields: [0; 9],
            gmtoff: 0,
            zone: std::ptr::null(),
        };
        // SAFETY: a valid time_t (64-bit here) and an out-struct of tm's layout.
        if !unsafe { localtime_r(&secs, &mut tm) }.is_null() {
            return tm.gmtoff as i64;
        }
    }
    let _ = secs;
    0
}

/// Local time as YYYYMMDD_HHMMSS (UTC when the time zone is unknown).
fn timestamp_name() -> String {
    let utc = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs() as i64;
    let secs = utc + utc_offset(utc);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}{m:02}{d:02}_{:02}{:02}{:02}",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_frame_list() {
        let csv = "index,timestamp_ms,rotation,width,height\n0,100,180,1280,720\n1,133,180,1280,720\n2,166,90,1280,720\n";
        assert_eq!(parse_frames(csv, 0, 0), vec![(0, 180), (1, 180), (2, 90)]);
        assert_eq!(parse_frames(csv, 1, 1), vec![(1, 180)]);
    }

    #[test]
    fn halves_by_averaging() {
        let img = Image {
            width: 2,
            height: 2,
            rgba: vec![
                0, 0, 0, 255, 100, 100, 100, 255, 200, 200, 200, 255, 100, 100, 100, 255,
            ],
        };
        let h = half(&img);
        assert_eq!((h.width, h.height), (1, 1));
        assert_eq!(h.rgba, vec![100, 100, 100, 255]);
    }

    #[test]
    fn jpeg_round_trip() {
        let (w, h) = (32usize, 16usize);
        let rgba: Vec<u8> = (0..w * h)
            .flat_map(|i| [(i % 256) as u8, 128, 64, 255])
            .collect();
        let mut bytes = Vec::new();
        jpeg_encoder::Encoder::new(&mut bytes, 95)
            .encode(&rgba, w as u16, h as u16, jpeg_encoder::ColorType::Rgba)
            .unwrap();
        let img = decode_jpeg(&bytes).unwrap();
        assert_eq!((img.width, img.height, img.rgba.len()), (w, h, w * h * 4));
        // Lossy, but close (green channel is flat).
        assert!(img.rgba.chunks_exact(4).all(|p| p[1].abs_diff(128) < 12));
    }

    #[test]
    fn recording_names_are_dates() {
        let n = timestamp_name();
        assert_eq!(n.len(), 15);
        assert_eq!(&n[8..9], "_");
    }

    #[test]
    fn pose_lines() {
        assert_eq!(pose_line(7, 1, &[0.5, 1.0]), "7,1,0.5,1\n");
    }
}
