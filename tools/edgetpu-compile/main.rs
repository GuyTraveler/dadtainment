//! Compiles a .tflite into TPU code for Google Tensor with the phone's own
//! compiler (the public vendor library /vendor/lib64/libedgetpu_litert.so;
//! EdgeTpuCompiler* from LiteRT's edgetpu_compiler_api.h, Apache-2.0).
//!
//! The vendor service lets only its own apps and the shell compile, so this
//! runs from `adb shell` (tools/edgetpu/compile.sh) and the game ships the
//! result (src/pose/rustpipe/edgetpu.rs). The output is our own model
//! translated by the phone's compiler, for that chip's TPU.
//!
//! usage: edgetpu-compile <model.tflite> <out.bin>

use std::ffi::{CStr, c_char, c_int, c_void};

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Create = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type Compile = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    usize,
    *const c_char,
    usize,
    *mut *mut *mut c_char,
    *mut *mut usize,
    *mut usize,
    *mut *mut c_char,
) -> c_int;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: edgetpu-compile <model.tflite> <out.bin>");
        std::process::exit(2);
    }
    let model = std::fs::read(&args[1]).unwrap_or_else(|e| {
        eprintln!("{}: {e}", args[1]);
        std::process::exit(1)
    });
    // SAFETY: the vendor library's exported compiler API, signatures as in
    // edgetpu_compiler_api.h; buffers outlive the calls.
    unsafe {
        let lib = dlopen(c"/vendor/lib64/libedgetpu_litert.so".as_ptr(), 2);
        if lib.is_null() {
            eprintln!("no /vendor/lib64/libedgetpu_litert.so: not a Google Tensor phone?");
            std::process::exit(1);
        }
        let find = |name: &CStr| {
            let p = dlsym(lib, name.as_ptr());
            if p.is_null() {
                eprintln!("missing {}", name.to_string_lossy());
                std::process::exit(1);
            }
            p
        };
        let create: Create = std::mem::transmute(find(c"EdgeTpuCompilerCreate"));
        let compile: Compile = std::mem::transmute(find(c"EdgeTpuCompilerCompileFlatbuffer"));
        let mut ctx = std::ptr::null_mut();
        if create(&mut ctx) != 0 {
            eprintln!("EdgeTpuCompilerCreate failed");
            std::process::exit(1);
        }
        let (mut code, mut sizes, mut count, mut err) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0usize,
            std::ptr::null_mut(),
        );
        let t0 = std::time::Instant::now();
        let s = compile(
            ctx,
            model.as_ptr() as *const c_char,
            model.len(),
            c"".as_ptr(),
            0,
            &mut code,
            &mut sizes,
            &mut count,
            &mut err,
        );
        if s != 0 || count == 0 {
            let msg = if err.is_null() {
                String::new()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            };
            eprintln!("compile failed ({s}): {msg}");
            std::process::exit(1);
        }
        let bytes = std::slice::from_raw_parts(*code as *const u8, *sizes);
        std::fs::write(&args[2], bytes).unwrap_or_else(|e| {
            eprintln!("{}: {e}", args[2]);
            std::process::exit(1)
        });
        println!(
            "{} -> {}: {} bytes of TPU code in {:.0} ms",
            args[1],
            args[2],
            bytes.len(),
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}
