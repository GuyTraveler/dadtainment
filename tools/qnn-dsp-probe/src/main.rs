//! Runs an ONNX model on a phone from `adb shell` through ONNX Runtime:
//! the QNN execution provider with a given backend library (libQnnDsp.so
//! for Hexagon v66 DSPs such as the Snapdragon 855/865's, libQnnHtp.so for
//! v68 and newer NPUs) or the CPU EP. Each input frame is run once and its
//! outputs appended to a file (to compare against the CPU or a desktop
//! reference), then one frame is timed.
//!
//! usage: qnn-dsp-probe <model.onnx> <cpu|backend .so> <frames.bin> <out.bin>
//!        [runs] [fallback] [unsigned] [perf=<htp_performance_mode>] [<qnn option>=<value> ...]
//!    or: qnn-dsp-probe <model.tflite> <cpu|xnnpack[:threads]|nnapi|nnapi:<device>|hexagon[:debug]>
//!        <frames.bin> <out.bin> [runs]
//!        (LiteRT; libtensorflowlite_jni.so next to the probe; "hexagon" also
//!        needs the tensorflow-lite-hexagon AAR's libraries and Qualcomm's
//!        hexagon_nn skeletons there, which are under Qualcomm's PKLA and are
//!        not kept in this repository)
//!
//! frames.bin holds raw input tensors back to back (uint8 RGBA for the
//! app's MoveNet models; uint8 frames are converted for a float input).
//! "fallback" lets nodes the backend rejects run on the CPU (to see how
//! much of a graph the backend takes; the app never allows it).
//! Push libonnxruntime.so and the QNN libraries next to the probe and run
//! with LD_LIBRARY_PATH and ADSP_LIBRARY_PATH set to that folder.

mod tflite;

use std::io::Write;
use std::time::Instant;

use ort::ep::{ArbitrarilyConfigurableExecutionProvider, QNN};
use ort::logging::LogLevel;
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// User + system CPU time of this process, in ms.
fn cpu_ms() -> f64 {
    #[repr(C)]
    struct Timeval {
        sec: i64,
        usec: i64,
    }
    #[repr(C)]
    struct Rusage {
        utime: Timeval,
        stime: Timeval,
        rest: [i64; 14],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    let mut r = Rusage {
        utime: Timeval { sec: 0, usec: 0 },
        stime: Timeval { sec: 0, usec: 0 },
        rest: [0; 14],
    };
    // SAFETY: getrusage fills the struct (RUSAGE_SELF).
    unsafe { getrusage(0, &mut r) };
    (r.utime.sec + r.stime.sec) as f64 * 1e3 + (r.utime.usec + r.stime.usec) as f64 / 1e3
}

/// Asks FastRPC for an unsigned protection domain on the compute DSP for
/// this process (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)),
/// as Hexagon SDK apps do before opening a session, ahead of the QNN stub's
/// own request.
fn unsigned_pd_on_cdsp() -> Result<(), String> {
    unsafe extern "C" {
        fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
        fn dlsym(
            handle: *mut std::ffi::c_void,
            name: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_void;
    }
    #[repr(C)]
    struct UnsignedModule {
        domain: i32,
        enable: i32,
    }
    // SAFETY: a public vendor library and its documented entry point.
    unsafe {
        let lib = dlopen(c"libcdsprpc.so".as_ptr(), 2);
        if lib.is_null() {
            return Err("no libcdsprpc.so".into());
        }
        let f = dlsym(lib, c"remote_session_control".as_ptr());
        if f.is_null() {
            return Err("no remote_session_control".into());
        }
        let f: extern "C" fn(u32, *mut std::ffi::c_void, u32) -> i32 = std::mem::transmute(f);
        let mut data = UnsignedModule {
            domain: 3,
            enable: 1,
        };
        let r = f(
            7,
            (&mut data as *mut UnsignedModule).cast(),
            std::mem::size_of::<UnsignedModule>() as u32,
        );
        println!("remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, cdsp) = {r:#x}");
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("FAILED: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        return Err("usage: qnn-dsp-probe <model.onnx> <cpu|backend .so> <frames.bin> <out.bin> [runs] [fallback] [perf=mode] [key=value ...]".into());
    }
    let (model, backend, frames_path, out_path) = (&args[0], &args[1], &args[2], &args[3]);
    if model.ends_with(".tflite") {
        let runs = args.get(4).and_then(|r| r.parse().ok()).unwrap_or(100);
        return tflite::run(model, backend, frames_path, out_path, runs);
    }
    let mut runs = 100usize;
    let mut fallback = false;
    let mut options: Vec<(String, String)> = Vec::new();
    for a in &args[4..] {
        if a == "fallback" {
            fallback = true;
        } else if a == "unsigned" {
            unsigned_pd_on_cdsp()?;
        } else if let Some((k, v)) = a.split_once('=') {
            let k = if k == "perf" {
                "htp_performance_mode"
            } else {
                k
            };
            options.push((k.to_string(), v.to_string()));
        } else {
            runs = a.parse().map_err(err)?;
        }
    }
    let here = std::env::current_exe()
        .map_err(err)?
        .parent()
        .ok_or("no folder")?
        .to_path_buf();
    let env = ort::init_from(here.join("libonnxruntime.so"))
        .map_err(err)?
        .with_name("probe")
        .build()
        .map_err(err)?;
    let mut builder = Session::builder(&env)
        .map_err(err)?
        .with_log_level(LogLevel::Info)
        .map_err(err)?;
    if backend != "cpu" {
        let mut qnn = QNN::default().with_arbitrary_config("backend_path", backend);
        for (k, v) in &options {
            qnn = qnn.with_arbitrary_config(k, v);
        }
        builder = builder
            .with_execution_providers([qnn.build().error_on_failure()])
            .map_err(err)?;
        if !fallback {
            builder = builder
                .with_config_entry("session.disable_cpu_ep_fallback", "1")
                .map_err(err)?;
        }
    }
    let t0 = Instant::now();
    let mut session = builder.commit_from_file(model).map_err(err)?;
    println!(
        "session: {backend} {options:?} fallback={fallback} in {} ms",
        t0.elapsed().as_millis()
    );

    let input = session.inputs().first().ok_or("no input")?;
    let in_name = input.name().to_string();
    let shape: Vec<i64> = input
        .dtype()
        .tensor_shape()
        .ok_or("input is not a tensor")?
        .to_vec();
    let in_float = matches!(
        input.dtype(),
        ValueType::Tensor {
            ty: TensorElementType::Float32,
            ..
        }
    );
    let size: usize = shape.iter().map(|&d| d.max(1) as usize).product();
    let out_names: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();
    println!("input {in_name} {shape:?} float={in_float}; outputs {out_names:?}");

    let frames = std::fs::read(frames_path).map_err(|e| format!("{frames_path}: {e}"))?;
    let n_frames = frames.len() / size;
    if n_frames == 0 {
        return Err(format!(
            "{frames_path}: smaller than one input ({size} bytes)"
        ));
    }
    let mut out = std::fs::File::create(out_path).map_err(err)?;
    let run_frame = |session: &mut Session,
                     frame: &[u8],
                     dump: Option<&mut std::fs::File>|
     -> Result<(), String> {
        let outputs = if in_float {
            let data: Vec<f32> = frame.iter().map(|&b| b as f32).collect();
            session.run(ort::inputs![in_name.as_str() => Tensor::from_array((shape.clone(), data)).map_err(err)?]).map_err(err)?
        } else {
            session.run(ort::inputs![in_name.as_str() => Tensor::from_array((shape.clone(), frame.to_vec())).map_err(err)?]).map_err(err)?
        };
        if let Some(file) = dump {
            for name in &out_names {
                let v = &outputs[name.as_str()];
                let bytes: Vec<u8> = if let Ok((_, d)) = v.try_extract_tensor::<u8>() {
                    d.to_vec()
                } else if let Ok((_, d)) = v.try_extract_tensor::<u16>() {
                    d.iter().flat_map(|x| x.to_le_bytes()).collect()
                } else {
                    let (_, d) = v.try_extract_tensor::<f32>().map_err(err)?;
                    d.iter().flat_map(|x| x.to_le_bytes()).collect()
                };
                file.write_all(&bytes).map_err(err)?;
            }
        }
        Ok(())
    };
    for i in 0..n_frames {
        run_frame(
            &mut session,
            &frames[i * size..(i + 1) * size],
            Some(&mut out),
        )?;
    }
    println!("dumped {n_frames} frames to {out_path}");

    let frame = &frames[..size];
    for _ in 0..10 {
        run_frame(&mut session, frame, None)?;
    }
    let mut times = Vec::with_capacity(runs);
    let (wall0, cpu0) = (Instant::now(), cpu_ms());
    for _ in 0..runs {
        let s = Instant::now();
        run_frame(&mut session, frame, None)?;
        times.push(s.elapsed().as_secs_f64() * 1e3);
    }
    let (wall, cpu) = (wall0.elapsed().as_secs_f64() * 1e3, cpu_ms() - cpu0);
    times.sort_by(f64::total_cmp);
    let avg = times.iter().sum::<f64>() / runs as f64;
    println!(
        "RESULT {backend} runs={runs} avg={avg:.2} median={:.2} p95={:.2} min={:.2} ms; process CPU {:.2} ms/run ({:.0}% of one core)",
        times[runs / 2],
        times[runs * 95 / 100],
        times[0],
        cpu / runs as f64,
        100.0 * cpu / wall
    );
    Ok(())
}
