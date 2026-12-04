//! litert-npu-probe: run a .tflite model through LiteRT's CompiledModel API
//! on a phone (from `adb shell`), on the NPU, GPU or CPU, time it and check
//! the NPU/GPU outputs against the CPU's.
//!
//! The LiteRT runtime and the vendor's compiler plugin and dispatch library
//! (Google's Maven packages `litert` and `litert-npu-runtime-<vendor>`,
//! Apache-2.0) are loaded at run time from one folder, so nothing here is
//! vendor-specific. With a compiler cache folder, a model compiled for the
//! NPU on the device is kept for later runs (and for the app, which may
//! only be allowed to run, not compile, NPU code).
//!
//! usage: litert-npu-probe <lib dir> <model.tflite> <npu|gpu|cpu> [runs] [cache dir]

use std::ffi::{CString, c_char, c_void};
use std::time::Instant;

type Status = i32;
type H = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct Any {
    ty: i32,
    value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EnvOption {
    tag: i32,
    value: Any,
}

const ANY_STRING: i32 = 8;
const TAG_COMPILER_PLUGIN_DIR: i32 = 0;
const TAG_DISPATCH_DIR: i32 = 1;
const TAG_COMPILER_CACHE_DIR: i32 = 18;
const TAG_RUNTIME_LIBRARY_DIR: i32 = 22;

const ACCEL_CPU: i32 = 1;
const ACCEL_GPU: i32 = 2;
const ACCEL_NPU: i32 = 4;

const LOCK_READ: i32 = 0;
const LOCK_WRITE: i32 = 1;

const ELEMENT_FLOAT32: u32 = 1;

/// AHardwareBuffer_Desc (android/hardware_buffer.h).
#[repr(C)]
struct AhbDesc {
    width: u32,
    height: u32,
    layers: u32,
    format: u32,
    usage: u64,
    stride: u32,
    rfu0: u32,
    rfu1: u64,
}
const AHB_FORMAT_BLOB: u32 = 0x21;
const AHB_CPU_READ_OFTEN: u64 = 3;
const AHB_CPU_WRITE_OFTEN: u64 = 3 << 4;

#[link(name = "nativewindow")]
unsafe extern "C" {
    fn AHardwareBuffer_allocate(desc: *const AhbDesc, out: *mut H) -> i32;
}

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> H;
    fn dlsym(lib: H, name: *const c_char) -> H;
    fn dlerror() -> *const c_char;
}

/// The LiteRT C functions this tool uses.
struct Api {
    create_env: unsafe extern "C" fn(i32, *const EnvOption, *mut H) -> Status,
    model_from_file: unsafe extern "C" fn(H, *const c_char, *mut H) -> Status,
    create_options: unsafe extern "C" fn(*mut H) -> Status,
    set_accel: unsafe extern "C" fn(H, i32) -> Status,
    create_compiled: unsafe extern "C" fn(H, H, H, *mut H) -> Status,
    fully_accelerated: unsafe extern "C" fn(H, *mut bool) -> Status,
    error_messages: unsafe extern "C" fn(H, *mut *mut c_char) -> Status,
    signature: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    num_inputs: unsafe extern "C" fn(H, *mut usize) -> Status,
    num_outputs: unsafe extern "C" fn(H, *mut usize) -> Status,
    input_tensor: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    output_tensor: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    ranked_type: unsafe extern "C" fn(H, *mut [u32; 18]) -> Status,
    input_reqs: unsafe extern "C" fn(H, usize, usize, *mut H) -> Status,
    output_reqs: unsafe extern "C" fn(H, usize, usize, *mut H) -> Status,
    managed_buffer: unsafe extern "C" fn(H, *const [u32; 18], H, *mut H) -> Status,
    buffer_size: unsafe extern "C" fn(H, *mut usize) -> Status,
    lock: unsafe extern "C" fn(H, *mut *mut c_void, i32) -> Status,
    unlock: unsafe extern "C" fn(H) -> Status,
    run: unsafe extern "C" fn(H, usize, usize, *mut H, usize, *mut H) -> Status,
    managed_typed: unsafe extern "C" fn(H, i32, *const [u32; 18], usize, *mut H) -> Status,
    from_ahwb: unsafe extern "C" fn(H, *const [u32; 18], H, usize, *const c_void, *mut H) -> Status,
    reqs_size: unsafe extern "C" fn(H, *mut usize) -> Status,
    num_types: unsafe extern "C" fn(H, *mut i32) -> Status,
    type_at: unsafe extern "C" fn(H, i32, *mut i32) -> Status,
    buffer_type: unsafe extern "C" fn(H, *mut i32) -> Status,
}

fn sym<T: Copy>(lib: H, name: &str) -> T {
    let c = CString::new(name).unwrap();
    // SAFETY: looked up by name in libLiteRt; the types match litert/c headers (v2.3.0).
    unsafe {
        let p = dlsym(lib, c.as_ptr());
        assert!(!p.is_null(), "libLiteRt.so has no {name}");
        std::mem::transmute_copy(&p)
    }
}

fn check(what: &str, s: Status) -> Result<(), String> {
    if s == 0 {
        Ok(())
    } else {
        Err(format!("{what}: LiteRT status {s}"))
    }
}

/// One compiled model with its input and output buffers.
struct Run {
    compiled: H,
    inputs: Vec<H>,
    outputs: Vec<H>,
    input_types: Vec<[u32; 18]>,
}

fn compile(api: &Api, env: H, model: H, accel: i32) -> Result<(Run, f64), String> {
    // SAFETY: LiteRT C API calls with handles it returned.
    unsafe {
        let mut opts: H = std::ptr::null_mut();
        check("create options", (api.create_options)(&mut opts))?;
        check("set accelerators", (api.set_accel)(opts, accel))?;
        let t0 = Instant::now();
        let mut compiled: H = std::ptr::null_mut();
        let s = (api.create_compiled)(env, model, opts, &mut compiled);
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;
        if s != 0 {
            return Err(format!(
                "create compiled model: LiteRT status {s} after {compile_ms:.0} ms"
            ));
        }
        let mut sig: H = std::ptr::null_mut();
        check("signature", (api.signature)(model, 0, &mut sig))?;
        let (mut ni, mut no) = (0usize, 0usize);
        check("inputs", (api.num_inputs)(sig, &mut ni))?;
        check("outputs", (api.num_outputs)(sig, &mut no))?;
        let mut run = Run {
            compiled,
            inputs: Vec::new(),
            outputs: Vec::new(),
            input_types: Vec::new(),
        };
        for (n, is_input) in [(ni, true), (no, false)] {
            for i in 0..n {
                let mut tensor: H = std::ptr::null_mut();
                let get = if is_input {
                    api.input_tensor
                } else {
                    api.output_tensor
                };
                check("tensor", get(sig, i, &mut tensor))?;
                let mut ty = [0u32; 18];
                check("tensor type", (api.ranked_type)(tensor, &mut ty))?;
                let mut reqs: H = std::ptr::null_mut();
                let get_reqs = if is_input {
                    api.input_reqs
                } else {
                    api.output_reqs
                };
                check("buffer requirements", get_reqs(compiled, 0, i, &mut reqs))?;
                let mut buf: H = std::ptr::null_mut();
                // BUFTYPE=<n>: that LiteRtTensorBufferType for outputs
                // instead of the requirements' first choice.
                // BUFTYPE=99: our own AHardwareBuffers, cached for the CPU
                // (CPU_READ_OFTEN | CPU_WRITE_OFTEN), inputs and outputs.
                let forced = std::env::var("BUFTYPE")
                    .ok()
                    .and_then(|s| s.parse::<i32>().ok())
                    .filter(|&t| t == 99 || !is_input);
                if forced == Some(99) {
                    let mut size = 0usize;
                    check("required size", (api.reqs_size)(reqs, &mut size))?;
                    let desc = AhbDesc {
                        width: size as u32,
                        height: 1,
                        layers: 1,
                        format: AHB_FORMAT_BLOB,
                        usage: AHB_CPU_READ_OFTEN | AHB_CPU_WRITE_OFTEN,
                        stride: 0,
                        rfu0: 0,
                        rfu1: 0,
                    };
                    let mut ahb: H = std::ptr::null_mut();
                    if AHardwareBuffer_allocate(&desc, &mut ahb) != 0 {
                        return Err("AHardwareBuffer_allocate failed".into());
                    }
                    check(
                        "buffer from AHB",
                        (api.from_ahwb)(env, &ty, ahb, 0, std::ptr::null(), &mut buf),
                    )?;
                } else if let Some(t) = forced {
                    let mut size = 0usize;
                    check("required size", (api.reqs_size)(reqs, &mut size))?;
                    check(
                        "typed buffer",
                        (api.managed_typed)(env, t, &ty, size, &mut buf),
                    )?;
                } else {
                    check("buffer", (api.managed_buffer)(env, &ty, reqs, &mut buf))?;
                }
                let mut n = 0i32;
                let _ = (api.num_types)(reqs, &mut n);
                let types: Vec<i32> = (0..n)
                    .map(|k| {
                        let mut t = 0i32;
                        let _ = (api.type_at)(reqs, k, &mut t);
                        t
                    })
                    .collect();
                let mut chosen = 0i32;
                let _ = (api.buffer_type)(buf, &mut chosen);
                println!(
                    "{} {i}: supported buffer types {types:?}, allocated {chosen}",
                    if is_input { "input" } else { "output" }
                );
                if is_input {
                    run.inputs.push(buf);
                    run.input_types.push(ty);
                } else {
                    run.outputs.push(buf);
                }
            }
        }
        Ok((run, compile_ms))
    }
}

fn fill_inputs(api: &Api, run: &Run) -> Result<(), String> {
    // SAFETY: lock/unlock on buffers this run owns; sizes from LiteRT.
    unsafe {
        for (buf, ty) in run.inputs.iter().zip(&run.input_types) {
            let mut size = 0usize;
            check("size", (api.buffer_size)(*buf, &mut size))?;
            let mut p: *mut c_void = std::ptr::null_mut();
            check("lock", (api.lock)(*buf, &mut p, LOCK_WRITE))?;
            // A fixed pseudo-image: the same input for every accelerator.
            let mut x = 12345u32;
            if ty[0] == ELEMENT_FLOAT32 {
                let s = std::slice::from_raw_parts_mut(p as *mut f32, size / 4);
                for v in s {
                    x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    *v = ((x >> 16) & 255) as f32;
                }
            } else {
                let s = std::slice::from_raw_parts_mut(p as *mut u8, size);
                for v in s {
                    x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    *v = (x >> 16) as u8;
                }
            }
            check("unlock", (api.unlock)(*buf))?;
        }
    }
    Ok(())
}

fn read_outputs(api: &Api, run: &Run) -> Result<Vec<Vec<f32>>, String> {
    let mut out = Vec::new();
    // SAFETY: as fill_inputs.
    unsafe {
        for buf in &run.outputs {
            let mut size = 0usize;
            check("size", (api.buffer_size)(*buf, &mut size))?;
            let mut p: *mut c_void = std::ptr::null_mut();
            check("lock", (api.lock)(*buf, &mut p, LOCK_READ))?;
            out.push(std::slice::from_raw_parts(p as *const f32, size / 4).to_vec());
            check("unlock", (api.unlock)(*buf))?;
        }
    }
    Ok(out)
}

fn time_runs(api: &Api, run: &mut Run, n: usize) -> Result<Vec<f64>, String> {
    let mut times = Vec::with_capacity(n);
    for k in 0..n + 5 {
        let t0 = Instant::now();
        // SAFETY: buffers belong to this compiled model.
        let s = unsafe {
            (api.run)(
                run.compiled,
                0,
                run.inputs.len(),
                run.inputs.as_mut_ptr(),
                run.outputs.len(),
                run.outputs.as_mut_ptr(),
            )
        };
        check("run", s)?;
        if k >= 5 {
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    Ok(times)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "usage: {} <lib dir> <model.tflite> <npu|gpu|cpu> [runs] [cache dir]",
            args[0]
        );
        std::process::exit(2);
    }
    let (dir, model_path) = (&args[1], &args[2]);
    let accel = match args[3].as_str() {
        "npu" => ACCEL_NPU,
        "gpu" => ACCEL_GPU,
        _ => ACCEL_CPU,
    };
    let runs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(100);
    let cache = args.get(5);

    let lib_path = CString::new(format!("{dir}/libLiteRt.so")).unwrap();
    // SAFETY: loading the runtime; RTLD_NOW | RTLD_GLOBAL so its plugins resolve against it.
    let lib = unsafe { dlopen(lib_path.as_ptr(), 2 | 0x100) };
    if lib.is_null() {
        // SAFETY: dlerror's message after a failed dlopen.
        let e = unsafe { std::ffi::CStr::from_ptr(dlerror()) };
        eprintln!("dlopen libLiteRt.so: {}", e.to_string_lossy());
        std::process::exit(1);
    }
    let api = Api {
        create_env: sym(lib, "LiteRtCreateEnvironment"),
        model_from_file: sym(lib, "LiteRtCreateModelFromFile"),
        create_options: sym(lib, "LiteRtCreateOptions"),
        set_accel: sym(lib, "LiteRtSetOptionsHardwareAccelerators"),
        create_compiled: sym(lib, "LiteRtCreateCompiledModel"),
        fully_accelerated: sym(lib, "LiteRtCompiledModelIsFullyAccelerated"),
        error_messages: sym(lib, "LiteRtCompiledModelGetErrorMessages"),
        signature: sym(lib, "LiteRtGetModelSignature"),
        num_inputs: sym(lib, "LiteRtGetNumSignatureInputs"),
        num_outputs: sym(lib, "LiteRtGetNumSignatureOutputs"),
        input_tensor: sym(lib, "LiteRtGetSignatureInputTensorByIndex"),
        output_tensor: sym(lib, "LiteRtGetSignatureOutputTensorByIndex"),
        ranked_type: sym(lib, "LiteRtGetRankedTensorType"),
        input_reqs: sym(lib, "LiteRtGetCompiledModelInputBufferRequirements"),
        output_reqs: sym(lib, "LiteRtGetCompiledModelOutputBufferRequirements"),
        managed_buffer: sym(lib, "LiteRtCreateManagedTensorBufferFromRequirements"),
        buffer_size: sym(lib, "LiteRtGetTensorBufferSize"),
        lock: sym(lib, "LiteRtLockTensorBuffer"),
        unlock: sym(lib, "LiteRtUnlockTensorBuffer"),
        run: sym(lib, "LiteRtRunCompiledModel"),
        num_types: sym(
            lib,
            "LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes",
        ),
        type_at: sym(
            lib,
            "LiteRtGetTensorBufferRequirementsSupportedTensorBufferType",
        ),
        buffer_type: sym(lib, "LiteRtGetTensorBufferType"),
        managed_typed: sym(lib, "LiteRtCreateManagedTensorBuffer"),
        from_ahwb: sym(lib, "LiteRtCreateTensorBufferFromAhwb"),
        reqs_size: sym(lib, "LiteRtGetTensorBufferRequirementsBufferSize"),
    };

    let cstr = |s: &str| CString::new(s).unwrap();
    let dir_c = cstr(dir);
    let cache_c = cache.map(|c| cstr(c));
    let string = |c: &CString| Any {
        ty: ANY_STRING,
        value: c.as_ptr() as u64,
    };
    let mut options = vec![
        EnvOption {
            tag: TAG_COMPILER_PLUGIN_DIR,
            value: string(&dir_c),
        },
        EnvOption {
            tag: TAG_DISPATCH_DIR,
            value: string(&dir_c),
        },
        EnvOption {
            tag: TAG_RUNTIME_LIBRARY_DIR,
            value: string(&dir_c),
        },
    ];
    if let Some(c) = &cache_c {
        options.push(EnvOption {
            tag: TAG_COMPILER_CACHE_DIR,
            value: string(c),
        });
    }

    let result = (|| -> Result<(), String> {
        // SAFETY: LiteRT C API calls.
        unsafe {
            let mut env: H = std::ptr::null_mut();
            check(
                "environment",
                (api.create_env)(options.len() as i32, options.as_ptr(), &mut env),
            )?;
            let path = cstr(model_path);
            let mut model: H = std::ptr::null_mut();
            check(
                "model",
                (api.model_from_file)(env, path.as_ptr(), &mut model),
            )?;

            let (mut run, compile_ms) = compile(&api, env, model, accel)
                .map_err(|e| format!("{} compile failed: {e}", args[3]))?;
            let mut full = false;
            let _ = (api.fully_accelerated)(run.compiled, &mut full);
            println!(
                "{}: compiled in {compile_ms:.0} ms, fully accelerated: {full}",
                args[3]
            );
            let mut msg: *mut c_char = std::ptr::null_mut();
            if (api.error_messages)(run.compiled, &mut msg) == 0 && !msg.is_null() {
                let m = std::ffi::CStr::from_ptr(msg).to_string_lossy();
                if !m.trim().is_empty() {
                    println!("messages: {m}");
                }
            }
            fill_inputs(&api, &run)?;
            let mut t = time_runs(&api, &mut run, runs)?;
            t.sort_by(f64::total_cmp);
            let mean = t.iter().sum::<f64>() / t.len() as f64;
            println!(
                "{}: {runs} runs: mean {mean:.2} ms, median {:.2}, min {:.2}, p90 {:.2}",
                args[3],
                t[t.len() / 2],
                t[0],
                t[t.len() * 9 / 10]
            );
            let t0 = Instant::now();
            let got = read_outputs(&api, &run)?;
            println!(
                "{}: lock + copy all outputs (first): {:.2} ms",
                args[3],
                t0.elapsed().as_secs_f64() * 1e3
            );
            // Steady state: run, then read every output, as a game frame does.
            let mut reads = Vec::new();
            for _ in 0..20 {
                time_runs(&api, &mut run, 0).ok();
                let t = Instant::now();
                read_outputs(&api, &run)?;
                reads.push(t.elapsed().as_secs_f64() * 1e3);
            }
            reads.sort_by(f64::total_cmp);
            println!(
                "{}: lock + copy all outputs after each run: median {:.2} ms, min {:.2}",
                args[3], reads[10], reads[0]
            );
            // Where the time goes: locking alone, and reading just the
            // smaller heads in place (as a decoder that scans those does).
            let (mut lock_only, mut small_read) = (Vec::new(), Vec::new());
            for _ in 0..20 {
                time_runs(&api, &mut run, 0).ok();
                let t = Instant::now();
                for buf in &run.outputs {
                    let mut p: *mut c_void = std::ptr::null_mut();
                    check("lock", (api.lock)(*buf, &mut p, LOCK_READ))?;
                    check("unlock", (api.unlock)(*buf))?;
                }
                lock_only.push(t.elapsed().as_secs_f64() * 1e3);
                time_runs(&api, &mut run, 0).ok();
                let t = Instant::now();
                let mut sum = 0.0f32;
                for buf in &run.outputs {
                    let mut size = 0usize;
                    check("size", (api.buffer_size)(*buf, &mut size))?;
                    let mut p: *mut c_void = std::ptr::null_mut();
                    check("lock", (api.lock)(*buf, &mut p, LOCK_READ))?;
                    // The heads up to 160k floats: centre and heatmap.
                    if size / 4 <= 160_000 {
                        sum += std::slice::from_raw_parts(p as *const f32, size / 4)
                            .iter()
                            .sum::<f32>();
                    }
                    check("unlock", (api.unlock)(*buf))?;
                }
                std::hint::black_box(sum);
                small_read.push(t.elapsed().as_secs_f64() * 1e3);
            }
            lock_only.sort_by(f64::total_cmp);
            small_read.sort_by(f64::total_cmp);
            println!(
                "{}: lock+unlock all outputs: median {:.2} ms; + reading the small heads in place: median {:.2} ms",
                args[3], lock_only[10], small_read[10]
            );

            if accel != ACCEL_CPU {
                let (mut cpu, _) = compile(&api, env, model, ACCEL_CPU)?;
                fill_inputs(&api, &cpu)?;
                time_runs(&api, &mut cpu, 1)?;
                let want = read_outputs(&api, &cpu)?;
                for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                    let diff = a
                        .iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let range = b.iter().fold(f32::MIN, |m, v| m.max(*v))
                        - b.iter().fold(f32::MAX, |m, v| m.min(*v));
                    println!(
                        "output {k}: max |{} - cpu| {diff:.3} (range {range:.1}, {} values)",
                        args[3],
                        b.len()
                    );
                }
            }
        }
        Ok(())
    })();
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
