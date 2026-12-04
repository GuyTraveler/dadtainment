//! Pose model calibration data, evaluation and scoring for the NPU model
//! pipeline (tools/npu/build_models.sh, tools/npu/movenet/build_movenet.sh,
//! tools/qnn-dsp-probe). Recordings are the app's record mode output
//! (frames.csv + frame_NNNNN.jpg); results files hold one line per frame:
//! frame_index,pose_count,33*[x,y,vis] (upright normalized).
//!
//! Frames are decoded and scaled with OpenCV's arithmetic (libjpeg-turbo's
//! IDCT and upsampling, cv2.resize INTER_AREA / INTER_LINEAR), so arrays
//! made here are the bytes the earlier Python steps made.
//!
//!   pose-eval frames bin|npy <out> <n per recording> <offset> <recording> [...]
//!       Evenly spaced frames as the phone makes them (640x360 area, then
//!       bilinear 512x288, RGBA): raw uint8 back to back (the probe's
//!       frames.bin) or float32 NHWC .npy. <offset> (0..1) shifts them by
//!       that fraction of the spacing, so calibration and test frames from
//!       the same recordings stay disjoint.
//!   pose-eval calib <out.npy> <W> <H> <frames per recording> <recording> [...] [--rgba]
//!       Calibration inputs: every (len / n)-th frame, area-scaled to WxH,
//!       float32 NHWC 0..255 (alpha 255 with --rgba).
//!   pose-eval make-quad <recording> <reference.csv> <out dir> <first> <count>
//!       A synthetic four-player recording: four 320-px strips, each
//!       centred on the player at a different moment, JPEG quality 90, and
//!       quad_reference.csv (the reference mapped into the strips).
//!   pose-eval score <reference.csv> <results.csv> [...]
//!       Results vs a reference on the frames all of them have; on the
//!       reference's one-player frames: found%, median mean joint error
//!       and wrist error (torso lengths), PCK@0.1.
//!   pose-eval score-multi <quad dir> <results.csv> [...]
//!       Multi-player: each reference player matched to the nearest pose
//!       by hip centre (within 0.08).
//!   pose-eval live <recording> <out.csv>
//!       The recording's live poses.csv as a results file.
//!   pose-eval fit-offsets <reference.csv> <results.csv> <out.json>
//!       MoveNet's per-joint offsets to BlazePose's placement (median
//!       signed error in torso lengths).
//!
//! With `--features ort` (ONNX Runtime: the engine's onnxruntime.dll or
//! ORT_DYLIB_PATH):
//!   pose-eval run-blazepose <recording> <det.onnx> <lmk.onnx> <out.csv>
//!             [--hybrid | --confirm] [--poses N] [--every N] [--no-refine]
//!             [--nearest] [--half] [--calib <dir> [--calib-n N]]
//!       The BlazePose pipeline (detector, ROI, landmarks, heatmap
//!       refinement, tracking) over a recording; --calib saves the model
//!       inputs it saw (dir/det.npy, dir/lmk.npy, N of each, default 300)
//!       for the w8a16 quantization.
//!   pose-eval run-blazepose-quad <quad dir> <det.onnx> <lmk.onnx> <out.csv>
//!             [--tiles N] [--nearest] [--half]
//!       The same for up to four people (one detector tile per check).
//!   pose-eval run-movenet <heads.onnx> <recording> <out.csv> [--min-score S]
//!             [--max-poses N] [--bias <offsets.json>] [--window N] [--prescale WxH]
//!       A MoveNet head model plus the CPU decode over a recording.
//!   pose-eval heads ref <model.onnx> <frames.bin> <out.bin>
//!       A model's outputs on frames.bin, dumped as the probe dumps them.
//!   pose-eval heads score <ref model> <ref.bin> <model> <test.bin> [...]
//!       Per dump: heads SQNR, largest centre/heatmap logit difference,
//!       people found, and keypoint agreement after the app's decode.

#[cfg(feature = "ort")]
mod blazepose;
#[cfg(feature = "ort")]
mod decode;
mod image;
mod jpeg;
mod jpegenc;
#[cfg(feature = "ort")]
mod npmath;
#[cfg(feature = "ort")]
mod nprng;
#[cfg(feature = "ort")]
mod ortrun;
mod prep;
mod rec;
#[cfg(feature = "ort")]
mod run;
mod score;
#[cfg(feature = "ort")]
mod tflite;

use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: pose-eval frames bin|npy <out> <n> <offset> <recording> [...]
       pose-eval calib <out.npy> <W> <H> <n> <recording> [...] [--rgba]
       pose-eval make-quad <recording> <reference.csv> <out dir> <first> <count>
       pose-eval score <reference.csv> <results.csv> [...]
       pose-eval score-multi <quad dir> <results.csv> [...]
       pose-eval live <recording> <out.csv>
       pose-eval fit-offsets <reference.csv> <results.csv> <out.json>
       pose-eval run-blazepose <recording> <det.onnx> <lmk.onnx> <out.csv> [options]  (--features ort)
       pose-eval run-blazepose-quad <quad dir> <det.onnx> <lmk.onnx> <out.csv> [options]  (--features ort)
       pose-eval run-movenet <heads.onnx> <recording> <out.csv> [options]  (--features ort)
       pose-eval heads ref|score ...  (--features ort)";

fn num<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("{s}: not a number"))
}

/// The value after `flag`, if given.
#[cfg(feature = "ort")]
fn opt<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

#[cfg(feature = "ort")]
fn with_ort(args: &[String]) -> Option<Result<(), String>> {
    use blazepose::Confirm;
    let has = |f: &str| args.iter().any(|a| a == f);
    let blaze = |quad: bool| -> Result<(), String> {
        let a = &args[1..];
        if a.len() < 4 {
            return Err(USAGE.into());
        }
        let o = run::BlazeOptions {
            mode: if quad || has("--hybrid") {
                Confirm::Hybrid
            } else if has("--confirm") {
                Confirm::Every
            } else {
                Confirm::Off
            },
            poses: if quad {
                4
            } else {
                opt(args, "--poses").map(num).transpose()?.unwrap_or(1)
            },
            every: opt(args, "--every").map(num).transpose()?.unwrap_or(1),
            refine: !has("--no-refine"),
            nearest: has("--nearest"),
            half: has("--half"),
            tiles: opt(args, "--tiles").map(num).transpose()?.unwrap_or(3),
            calib: opt(args, "--calib").map(String::from),
            calib_n: opt(args, "--calib-n").map(num).transpose()?.unwrap_or(300),
            quad,
        };
        run::run_blazepose(Path::new(&a[0]), &a[1], &a[2], Path::new(&a[3]), &o)
    };
    Some(match args[0].as_str() {
        "run-blazepose" => blaze(false),
        "run-blazepose-quad" => blaze(true),
        "run-movenet" if args.len() >= 4 => (|| {
            let prescale = match opt(args, "--prescale") {
                Some(s) => {
                    let (w, h) = s.split_once('x').ok_or("--prescale WxH")?;
                    Some((num(w)?, num(h)?))
                }
                None => None,
            };
            run::run_movenet(
                &args[1],
                Path::new(&args[2]),
                Path::new(&args[3]),
                opt(args, "--min-score")
                    .map(num)
                    .transpose()?
                    .unwrap_or(0.2),
                opt(args, "--max-poses").map(num).transpose()?.unwrap_or(4),
                opt(args, "--bias").map(Path::new),
                opt(args, "--window").map(num).transpose()?,
                prescale,
            )
        })(),
        "heads" if args.len() == 5 && args[1] == "ref" => {
            run::heads_ref(&args[2], Path::new(&args[3]), Path::new(&args[4]))
        }
        "heads" if args.len() >= 6 && args[1] == "score" && args.len() % 2 == 0 => {
            let pairs: Vec<(String, String)> = args[4..]
                .chunks(2)
                .map(|p| (p[0].clone(), p[1].clone()))
                .collect();
            run::heads_score(&args[2], Path::new(&args[3]), &pairs)
        }
        _ => return None,
    })
}

#[cfg(not(feature = "ort"))]
fn with_ort(args: &[String]) -> Option<Result<(), String>> {
    matches!(
        args[0].as_str(),
        "run-blazepose" | "run-blazepose-quad" | "run-movenet" | "heads"
    )
    .then(|| Err("this step needs ONNX Runtime: build with --features ort".into()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    }
    let result = with_ort(&args).unwrap_or_else(|| {
        let a = &args;
        match (a[0].as_str(), a.len()) {
            ("frames", 6..) => {
                (|| prep::frames(&a[1], Path::new(&a[2]), num(&a[3])?, num(&a[4])?, &a[5..]))()
            }
            ("calib", 6..) => (|| {
                let rgba = a.iter().any(|x| x == "--rgba");
                let rest: Vec<String> = a.iter().filter(|x| *x != "--rgba").cloned().collect();
                prep::calib(
                    Path::new(&rest[1]),
                    num(&rest[2])?,
                    num(&rest[3])?,
                    num(&rest[4])?,
                    &rest[5..],
                    rgba,
                )
            })(),
            ("make-quad", 6) => (|| {
                prep::make_quad(
                    Path::new(&a[1]),
                    Path::new(&a[2]),
                    Path::new(&a[3]),
                    num(&a[4])?,
                    num(&a[5])?,
                )
            })(),
            ("score", 3..) => score::score(Path::new(&a[1]), &a[2..]),
            ("score-multi", 3..) => score::score_multi(Path::new(&a[1]), &a[2..]),
            ("live", 3) => score::live(Path::new(&a[1]), Path::new(&a[2])),
            ("fit-offsets", 4) => {
                score::fit_offsets(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]))
            }
            _ => Err(USAGE.into()),
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pose-eval: {e}");
            ExitCode::FAILURE
        }
    }
}
