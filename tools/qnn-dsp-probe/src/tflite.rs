//! The same measurement through LiteRT (libtensorflowlite_jni.so's C API,
//! as src/pose/rustpipe/litert.rs loads it): the CPU, or NNAPI, optionally
//! on one named NNAPI device ("nnapi:qti-dsp", "nnapi:qti-hta", ...).

use std::ffi::{CString, c_char, c_int, c_void};
use std::io::Write;
use std::time::Instant;

type P = *mut c_void;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> P;
    fn dlsym(handle: P, name: *const c_char) -> P;
}

#[repr(C)]
struct NnapiOptions {
    execution_preference: c_int,
    accelerator_name: *const c_char,
    cache_dir: *const c_char,
    model_token: *const c_char,
    disallow_nnapi_cpu: c_int,
    allow_fp16: c_int,
    max_number_delegated_partitions: c_int,
    nnapi_support_library_handle: P,
    _reserved: [u8; 256],
}

unsafe fn sym<T>(lib: P, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    // SAFETY: the caller names a symbol whose C signature matches `T`.
    unsafe {
        let p = dlsym(lib, c.as_ptr());
        if p.is_null() {
            return Err(format!("no {name}"));
        }
        Ok(std::mem::transmute_copy::<P, T>(&p))
    }
}

pub fn run(
    model_path: &str,
    accelerator: &str,
    frames_path: &str,
    out_path: &str,
    runs: usize,
) -> Result<(), String> {
    let model_bytes = std::fs::read(model_path).map_err(|e| format!("{model_path}: {e}"))?;
    let frames = std::fs::read(frames_path).map_err(|e| format!("{frames_path}: {e}"))?;
    // SAFETY: LiteRT's C API (c_api.h, nnapi_delegate_c_api.h) with handles it returned.
    unsafe {
        let here = std::env::current_exe()
            .map_err(|e| e.to_string())?
            .parent()
            .unwrap()
            .join("libtensorflowlite_jni.so");
        let lib = dlopen(
            CString::new(here.to_string_lossy().as_bytes())
                .unwrap()
                .as_ptr(),
            2,
        );
        if lib.is_null() {
            return Err("no libtensorflowlite_jni.so next to the probe".into());
        }
        let model_create: unsafe extern "C" fn(*const c_void, usize) -> P =
            sym(lib, "TfLiteModelCreate")?;
        let options_create: unsafe extern "C" fn() -> P =
            sym(lib, "TfLiteInterpreterOptionsCreate")?;
        let options_threads: unsafe extern "C" fn(P, i32) =
            sym(lib, "TfLiteInterpreterOptionsSetNumThreads")?;
        let add_delegate: unsafe extern "C" fn(P, P) =
            sym(lib, "TfLiteInterpreterOptionsAddDelegate")?;
        let interpreter_create: unsafe extern "C" fn(P, P) -> P =
            sym(lib, "TfLiteInterpreterCreate")?;
        let allocate: unsafe extern "C" fn(P) -> c_int =
            sym(lib, "TfLiteInterpreterAllocateTensors")?;
        let invoke: unsafe extern "C" fn(P) -> c_int = sym(lib, "TfLiteInterpreterInvoke")?;
        let input_tensor: unsafe extern "C" fn(P, i32) -> P =
            sym(lib, "TfLiteInterpreterGetInputTensor")?;
        let output_count: unsafe extern "C" fn(P) -> i32 =
            sym(lib, "TfLiteInterpreterGetOutputTensorCount")?;
        let output_tensor: unsafe extern "C" fn(P, i32) -> P =
            sym(lib, "TfLiteInterpreterGetOutputTensor")?;
        let byte_size: unsafe extern "C" fn(P) -> usize = sym(lib, "TfLiteTensorByteSize")?;
        let data: unsafe extern "C" fn(P) -> P = sym(lib, "TfLiteTensorData")?;
        let nnapi_default: unsafe extern "C" fn() -> NnapiOptions =
            sym(lib, "TfLiteNnapiDelegateOptionsDefault")?;
        let nnapi_create: unsafe extern "C" fn(*const NnapiOptions) -> P =
            sym(lib, "TfLiteNnapiDelegateCreate")?;

        let model = model_create(model_bytes.as_ptr().cast(), model_bytes.len());
        if model.is_null() {
            return Err("not a LiteRT model".into());
        }
        let options = options_create();
        let name;
        if let Some(rest) = accelerator.strip_prefix("nnapi") {
            let mut o = nnapi_default();
            o.disallow_nnapi_cpu = 1;
            o.allow_fp16 = 1;
            o.execution_preference = 2;
            if let Some(device) = rest.strip_prefix(':') {
                name = CString::new(device).unwrap();
                o.accelerator_name = name.as_ptr();
            }
            let d = nnapi_create(&o);
            if d.is_null() {
                return Err("NNAPI delegate failed".into());
            }
            add_delegate(options, d);
        } else if accelerator.starts_with("hexagon") {
            // TensorFlow's Hexagon delegate (tensorflow-lite-hexagon AAR:
            // libtensorflowlite_hexagon_jni.so + libhexagon_interface.so next
            // to the probe) with the hexagon_nn skeletons in that folder too.
            let dir = std::env::current_exe()
                .map_err(|e| e.to_string())?
                .parent()
                .unwrap()
                .to_path_buf();
            let hex = dlopen(
                CString::new(
                    dir.join("libtensorflowlite_hexagon_jni.so")
                        .to_string_lossy()
                        .as_bytes(),
                )
                .unwrap()
                .as_ptr(),
                2,
            );
            if hex.is_null() {
                return Err("no libtensorflowlite_hexagon_jni.so next to the probe".into());
            }
            let init: unsafe extern "C" fn(*const c_char) = sym(hex, "TfLiteHexagonInitWithPath")?;
            let defaults: unsafe extern "C" fn() -> [u8; 256] =
                sym(hex, "TfLiteHexagonDelegateOptionsDefault")?;
            let create: unsafe extern "C" fn(*const [u8; 256]) -> P =
                sym(hex, "TfLiteHexagonDelegateCreate")?;
            let path = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
            init(path.as_ptr());
            let mut o = defaults();
            // debug_level, powersave_level (ints), then print_graph_profile,
            // print_graph_debug (bools): "hexagon:debug" prints the graph.
            if accelerator.contains(":debug") {
                o[9] = 1;
            }
            let d = create(&o);
            if d.is_null() {
                return Err(
                    "Hexagon delegate unavailable (TfLiteHexagonDelegateCreate returned NULL)"
                        .into(),
                );
            }
            add_delegate(options, d);
            // "hexagon+xnn<N>": the ops left on the CPU through XNNPACK, N threads.
            if let Some(n) = accelerator.split('+').find_map(|p| p.strip_prefix("xnn")) {
                let xnn_default: unsafe extern "C" fn() -> [u8; 512] =
                    sym(lib, "TfLiteXNNPackDelegateOptionsDefault")?;
                let xnn_create: unsafe extern "C" fn(*const [u8; 512]) -> P =
                    sym(lib, "TfLiteXNNPackDelegateCreate")?;
                let mut o = xnn_default();
                o[0..4].copy_from_slice(&n.parse::<i32>().unwrap_or(2).to_ne_bytes());
                add_delegate(options, xnn_create(&o));
            } else {
                options_threads(options, 2);
            }
        } else if let Some(rest) = accelerator.strip_prefix("xnnpack") {
            // TfLiteXNNPackDelegateOptions: num_threads first, then flags; padded.
            let xnn_default: unsafe extern "C" fn() -> [u8; 512] =
                sym(lib, "TfLiteXNNPackDelegateOptionsDefault")?;
            let xnn_create: unsafe extern "C" fn(*const [u8; 512]) -> P =
                sym(lib, "TfLiteXNNPackDelegateCreate")?;
            let mut o = xnn_default();
            let threads: i32 = rest
                .strip_prefix(':')
                .and_then(|t| t.parse().ok())
                .unwrap_or(4);
            o[0..4].copy_from_slice(&threads.to_ne_bytes());
            println!(
                "xnnpack: {threads} threads, flags {:#x}",
                u32::from_ne_bytes(o[4..8].try_into().unwrap())
            );
            let d = xnn_create(&o);
            if d.is_null() {
                return Err("XNNPACK delegate failed".into());
            }
            add_delegate(options, d);
        } else {
            options_threads(options, 4);
        }
        let t0 = Instant::now();
        let interp = interpreter_create(model, options);
        if interp.is_null() {
            return Err("interpreter failed".into());
        }
        if allocate(interp) != 0 {
            return Err("allocate failed".into());
        }
        println!(
            "interpreter: {accelerator} in {} ms",
            t0.elapsed().as_millis()
        );
        let input = input_tensor(interp, 0);
        let size = byte_size(input);
        let n_out = output_count(interp);
        let n_frames = frames.len() / size;
        let mut out = std::fs::File::create(out_path).map_err(|e| e.to_string())?;
        let run_frame = |frame: &[u8]| -> Result<(), String> {
            std::ptr::copy_nonoverlapping(frame.as_ptr(), data(input).cast::<u8>(), size);
            if invoke(interp) != 0 {
                return Err("invoke failed".into());
            }
            Ok(())
        };
        for i in 0..n_frames {
            run_frame(&frames[i * size..(i + 1) * size])?;
            for o in 0..n_out {
                let t = output_tensor(interp, o);
                out.write_all(std::slice::from_raw_parts(
                    data(t).cast::<u8>(),
                    byte_size(t),
                ))
                .map_err(|e| e.to_string())?;
            }
        }
        println!("dumped {n_frames} frames ({n_out} outputs) to {out_path}");
        for _ in 0..5 {
            run_frame(&frames[..size])?;
        }
        let mut times = Vec::with_capacity(runs);
        let (wall0, cpu0) = (Instant::now(), crate::cpu_ms());
        for _ in 0..runs {
            let s = Instant::now();
            run_frame(&frames[..size])?;
            times.push(s.elapsed().as_secs_f64() * 1e3);
        }
        let (wall, cpu) = (wall0.elapsed().as_secs_f64() * 1e3, crate::cpu_ms() - cpu0);
        times.sort_by(f64::total_cmp);
        let avg = times.iter().sum::<f64>() / runs as f64;
        println!(
            "RESULT {accelerator} runs={runs} avg={avg:.2} median={:.2} p95={:.2} min={:.2} ms; process CPU {:.2} ms/run ({:.0}% of one core)",
            times[runs / 2],
            times[runs * 95 / 100],
            times[0],
            cpu / runs as f64,
            100.0 * cpu / wall
        );
    }
    Ok(())
}
